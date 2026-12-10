"""Use Applio's HSVC generator with the shared MLX ContentVec and F0."""

import struct
import subprocess
import sys
import weakref

import numpy as np

from .audio import fit


def inspect_hsvc(checkpoint):
    config = checkpoint.get("config")
    if not isinstance(config, dict) or not isinstance(checkpoint.get("weight"), dict):
        raise ValueError("HSVCの推論用チェックポイントを指定してください")
    if (config.get("sample_rate"), config.get("hop_in"), config.get("content_dim"),
            checkpoint.get("embedder_model"), checkpoint.get("f0")) != (48000, 480, 768, "contentvec", 1):
        raise ValueError("48 kHz・標準ContentVec・F0付きのHSVCモデルを指定してください")
    return {"architecture": "hsvc", "rate": 48000, "version": "v1", "dimension": 768, "f0": True}


class HSVC:
    def __init__(self, path):
        # Keep PyTorch's OpenMP runtime separate from FAISS in the live process.
        self.child = subprocess.Popen(
            [sys.executable, "-m", "zundaaudiomac.hsvc_worker", str(path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        self.close = weakref.finalize(self, _close, self.child)
        try:
            status = self.child.stdout.readline().decode("utf-8", errors="replace").strip()
            if status != "OK":
                raise ValueError(status or "HSVCモデルを読み込めませんでした")
        except BaseException:
            self.close()
            raise

    def generate(self, hubert, content, control, hz):
        import mlx.core as mx

        frames = len(hz)
        features = np.asarray(hubert(mx.array(content)[None, :])[0], dtype=np.float32)
        output_size = frames * 480
        try:
            writer = self.child.stdin
            writer.write(struct.pack("<II", frames, len(features)))
            writer.write(features.tobytes())
            writer.write(fit(control, output_size).astype(np.float32, copy=False).tobytes())
            writer.write(hz.astype(np.float32, copy=False).tobytes())
            writer.flush()
            result = self.child.stdout.read(4 * output_size)
        except (OSError, ValueError) as error:
            raise RuntimeError("HSVCの推論プロセスと通信できませんでした") from error
        if len(result) != 4 * output_size:
            raise RuntimeError("HSVCが音声データを返す前に終了しました")
        return np.frombuffer(result, dtype=np.float32).copy()


def _close(child):
    if child.poll() is None:
        child.terminate()
    try:
        child.wait(timeout=3)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()
    child.stdin.close()
    child.stdout.close()
