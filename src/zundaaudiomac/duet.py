import subprocess
import sys

import numpy as np
from scipy import signal

from .audio import checked, fit, resample, rms


class Duet:
    def __init__(self, checkpoint, audio):
        self.rate = audio.sample_rate
        self.length = round(audio.window * 24000 / self.rate)
        self.child = subprocess.Popen(
            [sys.executable, "-m", "zundaaudiomac.duet_worker", str(checkpoint), str(self.length)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        try:
            if self.child.stdout.read(2) != b"OK":
                raise RuntimeError("MedleyVox モデルを読み込めません。duet 依存関係を確認してください")
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.child.poll() is None:
            self.child.terminate()
        try:
            self.child.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.child.kill()
            self.child.wait()
        self.child.stdin.close()
        self.child.stdout.close()

    def split(self, audio):
        mono = fit(resample(audio.mean(axis=1), self.rate, 24000), self.length)
        if rms(mono) < 1e-7:
            return [audio]
        self.child.stdin.write(np.asarray(mono, dtype=np.float32).tobytes())
        self.child.stdin.flush()
        data = self.child.stdout.read(2 * self.length * 4)
        if len(data) != 2 * self.length * 4:
            raise RuntimeError("MedleyVox が音声データを返す前に終了しました")
        tracks = checked(np.frombuffer(data, dtype=np.float32).reshape(2, self.length).T)
        strength = np.array([rms(track) for track in tracks.T])
        correlation = np.dot(tracks[:, 0], tracks[:, 1]) / max(np.prod(strength) * len(tracks), 1e-8)
        if strength.min() < strength.max() * 0.16 or correlation > 0.80:
            return [audio]

        # Map both estimates onto stereo with complementary time-frequency masks.
        full = fit(resample(tracks, 24000, self.rate), len(audio))
        params = dict(nperseg=1024, noverlap=768)
        _, _, estimated = signal.stft(full.T, **params)
        _, _, original = signal.stft(audio.T, **params)
        power = np.abs(estimated) ** 2
        # Above the model's 12 kHz Nyquist limit, use the last reliable band.
        cut = round(11200 * params["nperseg"] / self.rate)
        power[:, cut:, :] = power[:, cut - 10:cut, :].mean(axis=1, keepdims=True)
        weight = (power[0] + 1e-12) / (power.sum(axis=0) + 2e-12)
        _, output = signal.istft(original * weight, **params)
        main = fit(output.T, len(audio)).astype(np.float32, copy=False)
        return [main, audio - main]
