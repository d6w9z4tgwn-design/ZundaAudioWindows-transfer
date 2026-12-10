import ctypes
import json
import sys
from queue import Empty, SimpleQueue
import threading
import time

import numpy as np
import psutil
import sounddevice as sd

from .audio import Crossfade, rms
from .pipeline import Pipeline
from .song_range import SongRanges
from .spotify import SpotifyTimeline
from .voice_models import DEFAULT


class Ring:
    """Store stereo frames, leaving synchronization to the audio bridge."""

    def __init__(self, capacity):
        self.data = np.empty((capacity, 2), dtype=np.float32)
        self.start = 0
        self.size = 0

    def clear(self):
        self.start = self.size = 0

    def append(self, audio):
        if len(audio) > len(self.data) - self.size:
            return False
        pos = (self.start + self.size) % len(self.data)
        first = min(len(audio), len(self.data) - pos)
        self.data[pos:pos + first] = audio[:first]
        self.data[:len(audio) - first] = audio[first:]
        self.size += len(audio)
        return True

    def append_silence(self, frames):
        pos = (self.start + self.size) % len(self.data)
        first = min(frames, len(self.data) - pos)
        self.data[pos:pos + first].fill(0)
        self.data[:frames - first].fill(0)
        self.size += frames

    def peek_into(self, audio, start):
        first = min(len(audio), len(self.data) - start)
        audio[:first] = self.data[start:start + first]
        audio[first:] = self.data[:len(audio) - first]

    def advance(self, frames):
        self.start = (self.start + frames) % len(self.data)
        self.size -= frames


def devices():
    return [(i, d) for i, d in enumerate(sd.query_devices())]


def resolve_device(value, is_input, *, listing=None, default_ids=None):
    key = "max_input_channels" if is_input else "max_output_channels"
    if listing is None:
        listing = devices()
    candidates = [(i, d) for i, d in listing if d[key] >= 2]
    if not value:
        if default_ids is None:
            default_ids = sd.default.device
        default = default_ids[0 if is_input else 1]
        matches = [(i, d) for i, d in candidates if i == default]
    elif str(value).isdigit():
        matches = [(i, d) for i, d in candidates if i == int(value)]
    else:
        normalized = value.casefold()
        matches = [(i, d) for i, d in candidates if d["name"].casefold() == normalized]
        saved_id, separator, saved_name = normalized.partition(" · ")
        if not matches and separator and saved_id.isdigit():
            matches = [(i, d) for i, d in candidates if d["name"].casefold() == saved_name]
            if len(matches) > 1:
                matches = [(i, d) for i, d in matches if i == int(saved_id)]
        elif not matches:
            matches = [(i, d) for i, d in candidates if normalized in d["name"].casefold()]
        if is_input and normalized == "blackhole" and len(matches) > 1:
            preferred = [item for item in matches if item[1]["name"].casefold() == "blackhole 2ch"]
            matches = preferred or matches
    if len(matches) != 1:
        role = "入力" if is_input else "再生先"
        options = "、".join(f"{i} · {d['name']}" for i, d in candidates) or "なし"
        raise ValueError(f"{role}のデバイスを特定できません ({value!r})。現在の候補は {options} です")
    return matches[0]


class Bridge:
    def __init__(self, audio, reserve_seconds=2.0):
        self.audio = audio
        self.input = Ring(audio.window + 2 * audio.hop)
        self.output = SimpleQueue()
        self.input_lock = threading.Lock()
        self.play_chunk = None
        self.play_offset = 0
        self.generation = 0
        self.output_generation = None
        self.started = False
        self.has_played = False
        self.has_published = False
        rate = audio.sample_rate
        self.reserve_frames = round(max(reserve_seconds, audio.headroom_seconds) * rate)
        self.max_reserve_frames = max(self.reserve_frames, round(8 * rate))
        self.delay_frames = self.reserve_frames
        self.rebuffer_events = 0
        self.first_capture = None
        self.latency = None
        self.captured_until = None
        self.skipped = 0
        self.pending_input_frames = 0
        self.input_device_gap = False
        self.dropped_frames = 0
        self.rejected_output = 0
        self.underruns = 0
        self.input_statuses = 0
        self.output_statuses = 0
        self.input_overflow_margin = min(audio.hop, round(.25 * rate))

    def reset_input(self):
        self.dropped_frames += self.input.size
        self.input.clear()
        self.generation += 1

    def capture(self, indata, frames, times, status):
        if status:
            self.input_statuses += 1
            self.input_device_gap |= status.input_overflow or status.input_underflow
        if not self.input_lock.acquire(blocking=False):
            self.skipped += 1
            self.pending_input_frames += frames
            self.dropped_frames += frames
            return
        try:
            pending = self.pending_input_frames
            self.pending_input_frames = 0
            if self.input_device_gap:
                self.reset_input()
                self.input_device_gap = False
                pending = 0
            if len(indata) > len(self.input.data):
                self.reset_input()
                self.dropped_frames += len(indata) - len(self.input.data)
                indata = indata[-len(self.input.data):]
                pending = 0
            if pending + len(indata) > len(self.input.data):
                self.reset_input()
                pending = 0
            needed = self.input.size + pending + len(indata) - len(self.input.data)
            if needed > 0:
                # Leave space for a few callbacks without throwing away an
                # entire processing hop for a momentary overrun.
                skip = min(self.input.size, max(needed, self.input_overflow_margin))
                self.input.advance(skip)
                self.dropped_frames += skip
                self.generation += 1
            if pending:
                # A contended callback has a known length. Keep the rest of
                # the captured window and its timeline intact.
                self.input.append_silence(pending)
            self.input.append(indata)
            self.captured_until = time.monotonic() + times.inputBufferAdcTime - times.currentTime
            self.captured_until += frames / self.audio.sample_rate
        finally:
            self.input_lock.release()

    def playback(self, outdata, frames, times, status):
        outdata.fill(0)
        if status:
            self.output_statuses += 1
        filled = 0
        while filled < frames:
            if self.play_chunk is None:
                try:
                    generation, timestamp, chunk = self.output.get_nowait()
                except Empty:
                    if self.started:
                        self.started = False
                        self.rebuffer_events += 1
                    if self.has_played:
                        self.underruns += frames - filled
                    break
                self.play_chunk = chunk
                self.play_offset = 0
                if not self.started or generation != self.output_generation:
                    self.first_capture = timestamp
                self.output_generation = generation
            # Reserve time applies only to startup. After starvation the
            # next rendered hop is already enough audio to resume playback.
            delay = min(frames - filled, self.delay_frames)
            self.delay_frames -= delay
            filled += delay
            available = min(frames - filled, len(self.play_chunk) - self.play_offset)
            if available and self.first_capture is not None:
                self.latency = (
                    time.monotonic() + times.outputBufferDacTime - times.currentTime
                    + filled / self.audio.sample_rate - self.first_capture
                )
                self.first_capture = None
            if available:
                end = self.play_offset + available
                outdata[filled:filled + available] = self.play_chunk[self.play_offset:end]
                self.started = True
                self.has_played = True
                self.play_offset = end
                filled += available
                if end == len(self.play_chunk):
                    self.play_chunk = None

    def take(self, chunk):
        # Apply backpressure before consuming an input window. There is one
        # producer and playback can only shrink the output queue during work.
        if self.output.qsize() >= 2:
            return None
        with self.input_lock:
            if self.input.size < self.audio.window:
                return None
            timestamp = self.captured_until - self.input.size / self.audio.sample_rate
            position, generation = self.input.start, self.generation
        self.input.peek_into(chunk, position)
        with self.input_lock:
            if generation != self.generation:
                return None
            self.input.advance(self.audio.hop)
            return generation, timestamp

    def publish(self, audio, generation, timestamp, *, compute_seconds=None):
        if self.output.qsize() >= 2:
            self.rejected_output += len(audio)
            return
        if not self.has_published:
            if compute_seconds is not None:
                # Silence before playback starts is processed almost instantly;
                # it must not determine the reserve for the first music window.
                if not np.any(audio):
                    return
                rate = self.audio.sample_rate
                # A slow first window leaves less margin for future spikes.
                extra = max(0, round(compute_seconds * rate) - round(.75 * self.audio.hop))
                self.reserve_frames = min(self.max_reserve_frames, self.reserve_frames + extra)
                self.delay_frames = self.reserve_frames
            self.has_published = True
        # A capture gap invalidates overlap state for subsequent windows, but
        # audio from a window already copied by take() is still playable.
        self.output.put((generation, timestamp, audio))

    def stats(self):
        current = self.play_chunk
        remaining = 0 if current is None else max(0, len(current) - self.play_offset)
        queued = self.output.qsize() * self.audio.hop + remaining
        return {
            "input_buffer_s": round(self.input.size / self.audio.sample_rate, 3),
            "output_buffer_s": round(queued / self.audio.sample_rate, 3),
            "latency_s": None if self.latency is None else round(self.latency, 3),
            "dropped_input_frames": self.dropped_frames,
            "output_missing_frames": self.underruns,
            "rebuffer_events": self.rebuffer_events,
            "reserve_s": round(self.reserve_frames / self.audio.sample_rate, 3),
            "callback_contention": self.skipped,
            "input_device_statuses": self.input_statuses,
            "output_device_statuses": self.output_statuses,
            "device_statuses": self.input_statuses + self.output_statuses,
            "dropped_output_frames": self.rejected_output,
        }


def thermal_reader():
    try:
        ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        get_class = objc.objc_getClass
        get_class.argtypes = [ctypes.c_char_p]
        get_class.restype = ctypes.c_void_p
        selector = objc.sel_registerName
        selector.argtypes = [ctypes.c_char_p]
        selector.restype = ctypes.c_void_p
        send = objc.objc_msgSend
        send.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        send.restype = ctypes.c_void_p
        process = send(get_class(b"NSProcessInfo"), selector(b"processInfo"))
        thermal = selector(b"thermalState")

        def read():
            return {None: "nominal", 1: "fair", 2: "serious", 3: "critical"}.get(send(process, thermal), "unknown")

        return read
    except (OSError, AttributeError):
        return lambda: "unknown"


def require_audio_permission():
    if sys.platform != "darwin":
        return
    # CoreAudio can return zero-valued input with no stream error when TCC
    # denies microphone access. AVFoundation reports the effective permission
    # of the launch host, including Terminal/VS Code for a CLI invocation.
    framework = ctypes.CDLL("/System/Library/Frameworks/AVFoundation.framework/AVFoundation")
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    get_class = objc.objc_getClass
    get_class.argtypes = [ctypes.c_char_p]
    get_class.restype = ctypes.c_void_p
    selector = objc.sel_registerName
    selector.argtypes = [ctypes.c_char_p]
    selector.restype = ctypes.c_void_p
    send = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
        ("objc_msgSend", objc)
    )
    status = send(
        get_class(b"AVCaptureDevice"), selector(b"authorizationStatusForMediaType:"),
        ctypes.c_void_p.in_dll(framework, "AVMediaTypeAudio"),
    )
    if status != 3:
        raise PermissionError(
            "音声入力の許可がありません。Finder から ZundaAudioMac.app を開き、"
            "macOS のマイクアクセスを許可してください。"
        )


def receive_voice_requests(stream, requests):
    for line in stream:
        requests.put(line.strip())


def apply_voice_request(pipeline, requests, emit):
    key = None
    while True:
        try:
            key = requests.get_nowait()
        except Empty:
            break
    if key is None:
        return
    try:
        voice = pipeline.select_voice(key)
    except Exception as error:
        emit({"voice_error": str(error), "active_voice": pipeline.voice.model.key})
    else:
        emit({"active_voice": voice.key, "active_voice_name": voice.name})


def live(audio, models, voice_key=DEFAULT, control=None):
    capture, input_info = resolve_device(audio.input, True)
    playback, output_info = resolve_device(audio.output, False)
    if capture == playback or "blackhole" in output_info["name"].casefold():
        raise ValueError("出力にはヘッドホンまたはスピーカーのデバイスを指定してください")
    if sys.platform == "darwin" and sd.default.device[1] != capture:
        raise ValueError(
            f"macOS のサウンド出力に「{input_info['name']}」を選んでから開始してください。"
            "ここでは再生先にヘッドホンなどを指定します。"
        )
    require_audio_permission()
    sd.check_input_settings(device=capture, channels=2, samplerate=audio.sample_rate, dtype="float32")
    sd.check_output_settings(device=playback, channels=2, samplerate=audio.sample_rate, dtype="float32")
    print(f"入力 {input_info['name']} → 出力 {output_info['name']} ({audio.sample_rate} Hz)", flush=True)
    print("ローカルモデルを読み込んでいます…", flush=True)
    multi_stage = any((models.duet, models.karaoke, models.dereverb, models.ensemble, models.singer_splitter))
    bridge = Bridge(audio, reserve_seconds=4.5 if multi_stage else 2.0)
    fade = Crossfade(audio)
    chunk = np.empty((audio.window, 2), dtype=np.float32)
    process = psutil.Process()
    thermal = thermal_reader()
    current_generation = -1
    preloading_cutoff = audio.window - round(.65 * audio.sample_rate)
    import mlx.core as mx

    requests = SimpleQueue()
    if control is not None:
        threading.Thread(target=receive_voice_requests, args=(control, requests), daemon=True).start()

    def emit(message):
        print(json.dumps(message, ensure_ascii=False), flush=True)

    with SpotifyTimeline(SongRanges(models.directory), emit) as spotify, \
            Pipeline(audio, models, voice_key) as pipeline, sd.InputStream(
        device=capture, samplerate=audio.sample_rate, channels=2, dtype="float32",
        latency="low", callback=bridge.capture,
    ) as input_stream, sd.OutputStream(
        device=playback, samplerate=audio.sample_rate, channels=2, dtype="float32",
        latency="low", callback=bridge.playback,
    ) as output_stream:
        print("録音・変換を開始します。停止は Ctrl+C。", flush=True)
        emit({"active_voice": pipeline.voice.model.key, "active_voice_name": pipeline.voice.model.name})
        next_report = time.monotonic() + 3
        sequence = 0
        while input_stream.active and output_stream.active:
            item = bridge.take(chunk)
            if item is None:
                # Load cached weights while capture is filling the next window,
                # when the recorded audio leaves enough time to do so.
                if not requests.empty() and bridge.input.size < preloading_cutoff:
                    apply_voice_request(pipeline, requests, emit)
                if time.monotonic() >= next_report:
                    print(json.dumps(bridge.stats(), ensure_ascii=False), flush=True)
                    next_report = time.monotonic() + 3
                time.sleep(0.008)
                continue
            generation, timestamp = item
            if generation != current_generation:
                fade.reset()
                pipeline.reset()
                current_generation = generation
            start = time.perf_counter()
            apply_voice_request(pipeline, requests, emit)
            songs = spotify.window(timestamp, len(chunk), audio.sample_rate)
            song_shifts = [(frame, song.semitones) for frame, song in songs] if pipeline.voice.model.key == DEFAULT else ()
            rendered = pipeline.process(chunk, song_shifts=song_shifts)
            output = fade.push(rendered)
            elapsed = time.perf_counter() - start
            bridge.publish(output, generation, timestamp, compute_seconds=elapsed)
            sequence += 1
            descendants = process.children()
            rss = process.memory_info().rss
            for child in descendants:
                try:
                    rss += child.memory_info().rss
                except psutil.NoSuchProcess:
                    continue
            print(json.dumps({
                "chunk": sequence, "compute_s": round(elapsed, 3),
                "input_dbfs": round(20 * np.log10(max(rms(chunk), 1e-9)), 1),
                "mlx_active_mib": round(mx.get_active_memory() / 1024**2),
                "rtf": round(elapsed / (audio.hop / audio.sample_rate), 3),
                "rss_mib": round(rss / 1024**2),
                "thermal": thermal(), **pipeline.details, **bridge.stats(),
                "spotify_tracks": [{"frame": frame, "track_id": song.track,
                                    "rvc_shift": song.semitones if song_shifts else None}
                                   for frame, song in songs if song.track],
            }, ensure_ascii=False), flush=True)
            next_report = time.monotonic() + 3
    raise RuntimeError("CoreAudio ストリームが終了しました")
