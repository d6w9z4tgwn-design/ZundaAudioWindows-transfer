import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import psutil
import soundfile as sf

from .audio import Crossfade, fit, stereo
from .pipeline import Pipeline


def render(source, target, audio, models, seconds, voice_key="zundamon"):
    source, target = Path(source).resolve(), Path(target).resolve()
    if source == target:
        raise ValueError("入力と出力には別のファイルを指定してください")
    if target.exists():
        raise FileExistsError(f"出力ファイルは既に存在します: {target}")
    if not source.is_file():
        raise FileNotFoundError(source)
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    process = psutil.Process()
    with tempfile.TemporaryDirectory(prefix=".zunda-", dir=parent) as temp:
        decoded = Path(temp) / "decoded.wav"
        result = Path(temp) / "converted.wav"
        command = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(source), "-map", "0:a:0"]
        if seconds:
            command += ["-t", str(seconds)]
        subprocess.run(command + ["-vn", "-ar", str(audio.sample_rate), "-ac", "2",
                                  "-c:a", "pcm_f32le", str(decoded)], check=True)
        start = time.perf_counter()
        fade = Crossfade(audio)
        with Pipeline(audio, models, voice_key) as pipeline, sf.SoundFile(decoded) as reader, sf.SoundFile(
            result, "w", audio.sample_rate, 2, subtype="PCM_24", format="WAV"
        ) as writer:
            print(f"model_load_s={time.perf_counter() - start:.3f}", flush=True)
            length = len(reader)
            if not length:
                raise ValueError("入力に音声が含まれていません")
            offset = 0
            seq = 0
            while True:
                reader.seek(offset)
                samples = stereo(reader.read(audio.window, dtype="float32", always_2d=True))
                start = time.perf_counter()
                converted = pipeline.process(fit(samples, audio.window))
                stitched = fade.push(converted)
                elapsed = time.perf_counter() - start
                remaining = length - offset
                writer.write(stitched[:remaining])
                seq += 1
                print(json.dumps({
                    "chunk": seq, "compute_s": round(elapsed, 3),
                    "rtf": round(elapsed / (audio.hop / audio.sample_rate), 3),
                    "rss_mib": round(process.memory_info().rss / 1024**2),
                    **pipeline.details,
                }, ensure_ascii=False), flush=True)
                if remaining <= audio.window:
                    writer.write(fade.tail[:max(0, remaining - audio.hop)])
                    break
                offset += audio.hop
        # Link only when the target is still unoccupied, then clean up the temporary directory.
        os.link(result, target)
    print(target, flush=True)


def scores(estimate, reference, residual_reference=None):
    from .audio import resample

    estimate, rate = sf.read(estimate, dtype="float32", always_2d=True)
    reference, sr = sf.read(reference, dtype="float32", always_2d=True)
    reference = resample(stereo(reference), sr, rate)
    estimate = stereo(estimate)
    n = min(len(estimate), len(reference))
    if not n:
        raise ValueError("評価には音声を含むファイルが必要です")
    estimate, reference = (wave[:n].astype(np.float64).ravel() for wave in (estimate, reference))
    eps = 1e-18
    centered_ref = reference - reference.mean()
    centered_est = estimate - estimate.mean()
    projection = np.dot(centered_est, centered_ref) / max(np.dot(centered_ref, centered_ref), eps) * centered_ref
    if np.dot(reference, reference) <= eps:
        raise ValueError("基準音声が無音のため指標を計算できません")
    metrics = {
        "compared_seconds": n / rate,
        "sdr_db": float(10 * np.log10(np.dot(reference, reference) / max(np.sum((reference - estimate)**2), eps))),
        "si_sdr_db": float(10 * np.log10(max(np.dot(projection, projection), eps) /
                                          max(np.sum((centered_est - projection)**2), eps))),
    }
    if residual_reference:
        original, sr = sf.read(residual_reference, dtype="float32", always_2d=True)
        original = resample(stereo(original), sr, rate)[:n].astype(np.float64).ravel()
        if len(original) != len(estimate) or np.dot(original, original) <= eps:
            raise ValueError("残留ボーカルの基準音声は比較区間を含む必要があります")
        fraction = np.dot(estimate - reference, original) / np.dot(original, original)
        metrics["correlated_vocal_residual_db"] = float(20 * np.log10(max(abs(fraction), 1e-9)))
    return metrics
