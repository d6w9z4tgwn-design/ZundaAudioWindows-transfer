"""Read Spotify's current track locally and map changes onto captured audio."""

from dataclasses import dataclass
import math
import sqlite3
import sys
import subprocess
import threading
import time

from .song_range import track_id


SPOTIFY_STATE = '''
if application id "com.spotify.client" is not running then return ""
tell application id "com.spotify.client"
    if player state is not playing then return ""
    set theId to id of current track
    set thePosition to player position
    if (id of current track) is not theId then return "changing"
    return theId & tab & (thePosition as text)
end tell
'''


def playback_state():
    if sys.platform != "darwin":
        return None
    try:
        call = subprocess.run(["/usr/bin/osascript", "-e", SPOTIFY_STATE], capture_output=True,
                              text=True, encoding="utf-8", timeout=3)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("Spotifyが応答しませんでした。macOSのオートメーション許可を確認してください") from error
    if call.returncode:
        raise RuntimeError(call.stderr.strip() or "Spotifyの曲情報を取得できませんでした")
    raw = call.stdout.strip()
    if raw == "changing":
        raise RuntimeError("Spotifyの曲切り替え中です")
    if not raw:
        return None
    raw_id, _, position = raw.partition("\t")
    try:
        position = float(position.replace(",", "."))
        if not math.isfinite(position) or position < 0:
            return None
        return track_id(raw_id), position
    except ValueError:
        # Ads and local Spotify tracks have no usable Spotify recording ID.
        return None


@dataclass(frozen=True)
class Song:
    track: str | None = None
    semitones: int | None = None


class SpotifyTimeline:
    """Keep decisions attached to input time, independent of playback latency."""

    def __init__(self, registry, emit):
        self.registry, self.emit = registry, emit
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.events = []
        self.previous_seen = None
        self.remembered = Song()

    def observe(self, now, playback):
        # Only the polling thread changes playback state. Hold the lock
        # just long enough to publish an event, never during disk access.
        playing = self.events[-1][1] if self.events else Song()
        key = playback[0] if playback else None
        if key != playing.track:
            resumed = key is not None and key == self.remembered.track
            if key is None:
                song = Song()
            elif resumed:
                song = self.remembered
            else:
                try:
                    semitones = self.registry.read_shift(key)
                except sqlite3.Error as error:
                    self.emit({"spotify_error": f"音域データを読み込めませんでした ({error})"})
                    semitones = None
                song = self.remembered = Song(key, semitones)
            changed = now - playback[1] if playback and not resumed else now
            if self.previous_seen is not None:
                changed = max(self.previous_seen, changed)
            with self.lock:
                self.events.append((changed, song))
                self.events = self.events[-256:]
        self.previous_seen = now

    def window(self, timestamp, frames, rate):
        current = Song()
        sections = []
        with self.lock:
            events = tuple(self.events)
        for when, song in events:
            offset = round((when - timestamp) * rate)
            if offset <= 0:
                current = song
            elif offset < frames:
                sections.append((offset, song))
            else:
                break
        return [(0, current), *sections]

    def _poll(self):
        reported = False
        while not self.stop.is_set():
            try:
                playback = playback_state()
                self.observe(time.monotonic(), playback)
                reported = False
            except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                now = time.monotonic()
                if self.previous_seen is not None and now - self.previous_seen >= 5:
                    self.observe(now, None)
                if not reported and str(error) != "Spotifyの曲切り替え中です":
                    self.emit({"spotify_error": f"Spotify曲情報を取得できませんでした。macOSのオートメーション権限を確認してください ({error})"})
                    reported = True
            self.stop.wait(1)

    def __enter__(self):
        self.thread = threading.Thread(target=self._poll, name="spotify-metadata", daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=3.1)
