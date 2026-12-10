import numpy as np
from scipy.ndimage import maximum_filter1d
import soxr


def rms(audio):
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def resample(audio, source, target):
    if source == target:
        return audio
    return soxr.resample(audio, source, target, quality="HQ")


def fit(audio, length):
    if len(audio) >= length:
        return audio[:length]
    return np.pad(audio, [(0, length - len(audio))] + [(0, 0)] * (audio.ndim - 1))


def stereo(audio):
    if audio.ndim == 1:
        return np.repeat(audio[:, None], 2, axis=1)
    if audio.shape[1] == 1:
        return np.repeat(audio, 2, axis=1)
    if audio.shape[1] != 2:
        raise ValueError("入力はモノラルまたはステレオで指定してください")
    return audio


def checked(audio):
    if not np.isfinite(audio).all():
        raise ValueError("オーディオに非有限値が含まれています")
    return audio


def limit(audio, rate, peak=0.95):
    envelope = np.max(np.abs(checked(audio)), axis=1)
    # Linked stereo gain with a short look-ahead and a smooth release.
    look = max(1, round(rate * 0.003))
    future = maximum_filter1d(envelope, look * 2 + 1, origin=-look, mode="nearest")
    release = max(1, round(rate * 0.024))
    gain = np.minimum(1.0, peak / np.maximum(future, 1e-8))
    summed = np.cumsum(np.pad(gain, (release, 0), mode="edge"), dtype=np.float64)
    smoothed = (summed[release:] - summed[:-release]) / release
    # Retain the peak ceiling even on sudden transients.
    gain = np.minimum(smoothed, peak / np.maximum(envelope, 1e-8))
    return (audio * gain[:, None]).astype(np.float32)


def mix_with_headroom(backing, vocal, rate, peak=.95):
    """Use available headroom on the vocal bus before the stereo limiter."""
    target = backing + vocal
    if np.max(np.abs(target)) <= peak:
        return checked(target), 0.0
    # Largest vocal gain that keeps both channels inside the sample ceiling.
    sign = np.sign(vocal)
    capacity = np.where(sign == 0, 1, (peak - backing * sign) / np.maximum(abs(vocal), 1e-8))
    gain = np.clip(np.min(capacity, axis=1), 0, 1)
    # Anticipate vocal peaks and recover gradually on both channels together.
    look = max(1, round(.004 * rate))
    gain = -maximum_filter1d(-gain, 2 * look + 1, origin=-look, mode="nearest")
    release = max(1, round(.024 * rate))
    summed = np.cumsum(np.pad(gain, (release, 0), mode="edge"), dtype=np.float64)
    gain = np.minimum(gain, (summed[release:] - summed[:-release]) / release)
    mixed = backing + vocal * gain.astype(np.float32)[:, None]
    if np.max(np.abs(mixed)) > peak + 1e-6:
        mixed = limit(mixed, rate, peak)
    reduction = -20 * np.log10(max(.0001, float(np.percentile(gain, 5))))
    return checked(mixed), reduction


class Crossfade:
    def __init__(self, audio):
        self.hop = audio.hop
        phase = (np.arange(audio.overlap, dtype=np.float32) + 0.5) / audio.overlap
        self.fade = (0.5 - 0.5 * np.cos(np.pi * phase))[:, None]
        self.tail = None

    def push(self, audio):
        output = audio[:self.hop].copy()
        if self.tail is not None:
            output[:len(self.fade)] = self.tail * (1 - self.fade) + output[:len(self.fade)] * self.fade
        self.tail = audio[self.hop:].copy()
        return output

    def reset(self):
        self.tail = None
