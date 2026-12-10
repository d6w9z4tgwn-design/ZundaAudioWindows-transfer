"""Local per-recording vocal pitch profiles and fixed RVC transposition."""

from contextlib import closing
import json
import math
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlsplit

import numpy as np


def track_id(value):
    value = value.strip()
    if value.startswith("spotify:track:"):
        value = value.removeprefix("spotify:track:")
    elif value.startswith("https://"):
        url = urlsplit(value)
        parts = url.path.strip("/").split("/")
        if url.hostname == "open.spotify.com" and len(parts) >= 2 and parts[-2] == "track":
            value = parts[-1]
    if not re.fullmatch(r"[0-9A-Za-z]{22}", value):
        raise ValueError("Spotifyの曲ID、spotify:track URI、または曲の共有URLを指定してください")
    return value


def note_number(value):
    parsed = re.fullmatch(r"([A-Ga-g])([#b♯♭]?)(-?\d)", value)
    if not parsed:
        raise ValueError(f"音名を C4、F#4、A3 の形式で指定してください ({value!r})")
    name, accidental, octave = parsed.groups()
    note = 12 * (int(octave) + 1) + {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[name.upper()]
    note += {"#": 1, "♯": 1, "b": -1, "♭": -1, "": 0}[accidental]
    if not 0 <= note <= 127:
        raise ValueError("音名がMIDIの範囲外です")
    return note


def best_shift(histogram):
    """Maximize the in-range voiced duration, then minimize remaining overflow."""
    if not histogram:
        raise ValueError("音域データに有声音がありません")
    low, high = note_number("A3"), note_number("D5")

    def cost(steps):
        distances = [(max(low - note - steps, note + steps - high, 0), weight)
                     for note, weight in histogram.items()]
        return (sum(weight for distance, weight in distances if distance),
                sum(distance * weight for distance, weight in distances), abs(steps), steps)

    return min(range(-24, 25), key=cost)


class SongRanges:
    def __init__(self, directory):
        self.path = (Path(directory) / "spotify-ranges.sqlite3").resolve()

    def read_shift(self, key):
        if not self.path.is_file():
            return None
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=.5)) as db:
            row = db.execute("SELECT semitones FROM songs WHERE track_id = ?", (key,)).fetchone()
        return row[0] if row else None

    def register(self, key, histogram):
        key = track_id(key)
        chosen = best_shift(histogram)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=3)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS songs (
                track_id TEXT PRIMARY KEY, histogram TEXT NOT NULL,
                semitones INTEGER NOT NULL CHECK (semitones BETWEEN -24 AND 24))""")
            db.execute("""INSERT INTO songs VALUES (?, ?, ?)
                ON CONFLICT(track_id) DO UPDATE SET histogram=excluded.histogram, semitones=excluded.semitones""",
                       (key, json.dumps(histogram), chosen))
        return chosen


def analyze_vocals(source, models):
    """Measure an isolated local vocal file, accumulating each voiced frame once."""
    import soundfile as sf
    from scipy import signal

    from .audio import resample
    from .frication import confidence
    from .pitch import correct_octaves
    from .voice_models import _add_vendor

    _add_vendor(models)
    from rvc_mlx.lib.mlx.rmvpe import RMVPE0Predictor

    predictor = RMVPE0Predictor(str(models.rvc_checkout / "rvc_mlx/models/predictors/rmvpe_mlx.npz"))
    predictor.model.eval()
    highpass = signal.butter(5, 48, btype="high", fs=16000, output="sos")
    counts = np.zeros(128, dtype=np.int64)
    with sf.SoundFile(source) as reader:
        rate = reader.samplerate
        overlap = max(1, round(rate * .25))
        for start in range(0, len(reader), 15 * rate):
            left = max(start - overlap, 0)
            reader.seek(left)
            width = min(15 * rate, len(reader) - start)
            samples = reader.read(start - left + width + overlap, dtype="float32", always_2d=True)
            x = resample(samples.mean(axis=1), rate, 16000)
            if len(x) < 512 or not np.isfinite(x).all() or abs(x).max() < 1e-5:
                continue
            x = signal.sosfiltfilt(highpass, x).astype(np.float32)
            hz = correct_octaves(x, predictor.infer_from_audio(x, thred=.03))
            f = confidence(x)
            frames = min(len(hz), len(f))
            hz[:frames][f[:frames] >= .67] = 0
            start_frame = round((start - left) * 100 / rate)
            hz = hz[start_frame:start_frame + math.ceil(width * 100 / rate)]
            midi = np.rint(69 + 12 * np.log2(hz[hz > 0] / 440)).astype(int)
            counts += np.bincount(midi[(midi >= 0) & (midi < 128)], minlength=128)
    if counts.sum() < 70:
        raise ValueError("有声音が十分に検出できません。歌声だけのローカル音源を指定してください")
    return {int(note): int(counts[note]) for note in np.flatnonzero(counts)}
