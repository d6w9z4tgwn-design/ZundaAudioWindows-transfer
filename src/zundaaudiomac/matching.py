"""Stateful vocal EQ, K-weighted level, and stereo matching for overlap windows."""

from functools import lru_cache

import numpy as np
from scipy import fft, ndimage, signal

from .audio import resample, rms
from .room import estimate_room

_EQ_TAPS = 769
_EQ = np.array([125, 250, 500, 1000, 2000, 4000, 8000], dtype=float)
_K48 = np.array([
    [1.53512485958697, -2.69169618940638, 1.19839281085285, 1, -1.69065929318241, .73248077421585],
    [1, -2, 1, 1, -1.99004745483398, .99007225036621],
], dtype=np.float32)


def _db(power):
    return 10 * np.log10(np.maximum(power, 1e-12))


def _window_power(audio, size, starts):
    x = np.square(audio, dtype=np.float64)
    if x.ndim > 1:
        x = x.sum(axis=1)
    summed = np.r_[0, np.cumsum(x)]
    end = np.minimum(starts + size, len(x))
    return (summed[end] - summed[starts]) / np.maximum(1, end - starts)


def _weighted(audio, rate):
    weighted = resample(np.asarray(audio, dtype=np.float32), rate, 48000)
    return signal.sosfilt(_K48, weighted, axis=0)


def _gated(weighted):
    # BS.1770-5 Annex 1, front mono/stereo channels. The first partial
    # block is useful for very short vocal segments in the gain estimator.
    starts = np.arange(0, max(1, len(weighted) - 19200 + 1), 4800)
    energy = _window_power(weighted, 19200, starts)
    above = energy[_db(energy) - .691 >= -70]
    if not len(above):
        return float("-inf")
    gated = above[above >= np.mean(above) * .1]
    return float(_db(np.mean(gated)) - .691)


def loudness(audio, rate):
    """K-weighted gated LKFS for front stereo or mono."""
    return _gated(_weighted(audio, rate))


def analyze_accompaniment(audio, rate):
    """Share the backing track's K-weighted measurements among the voices."""
    weighted = _weighted(audio, rate)
    starts = np.maximum(0, np.arange(0, len(weighted), 4800) - 4800)
    return _gated(weighted), _window_power(weighted, 9600, starts)


def _spectrum(audio, n, hop, mask):
    windows = np.lib.stride_tricks.sliding_window_view(audio, n)[::hop]
    selected = windows[mask]
    if len(selected) > 80:
        selected = selected[np.linspace(0, len(selected) - 1, 80, dtype=int)]
    weights = signal.windows.hann(n, sym=False).astype(np.float32)
    power = np.mean(np.abs(fft.rfft(selected * weights, axis=1)) ** 2, axis=0)
    return power


@lru_cache(maxsize=4)
def _eq_bands(rate, n):
    f = fft.rfftfreq(n, 1 / rate)[1:]
    masks = np.exp(-0.5 * (np.log2(f[None, :] / _EQ[:, None]) / .52) ** 2)
    return masks / masks.sum(axis=1, keepdims=True)


def estimate_eq(dry, converted, rate):
    n, hop = 4096, 4096
    if len(dry) < n:
        return np.zeros(len(_EQ))
    starts = np.arange(0, len(dry) - n + 1, hop)
    p, q = (_window_power(x, n, starts) for x in (dry, converted))
    active = (p > max(1e-8, .012 * np.percentile(p, 90))) & (q > max(1e-8, .012 * np.percentile(q, 90)))
    if active.sum() < 3:
        return np.zeros(len(_EQ))
    masks = _eq_bands(rate, n)
    ref, dst = (masks @ _spectrum(x, n, hop, active)[1:] for x in (dry, converted))
    difference = _db(ref) - _db(dst)
    # Normalize overall level separately. A broad fractional-octave
    # comparison and a restrained correction preserve characteristic formants.
    relative = difference - np.average(difference, weights=np.sqrt(ref + 1e-9))
    support = np.clip(np.minimum(ref / max(ref.max(), 1e-9), dst / max(dst.max(), 1e-9)) / .008, 0, 1)
    return np.clip(ndimage.gaussian_filter1d(relative, .65) * .48 * support, -3.0, 3.0)


def masking_eq(converted, backing, rate, voiced):
    """Estimate broad-band masking on voiced frames, excluding sibilance."""
    n = 4096
    if voiced is None or len(converted) < n:
        return np.zeros(len(_EQ))
    starts = np.arange(0, len(converted) - n + 1, n)
    bounds = np.minimum(len(voiced), (starts + n // 2) * 100 // rate)
    active = np.r_[voiced, False][bounds]
    power = _window_power(converted, n, starts)
    active &= power > max(1e-8, .015 * np.percentile(power, 90))
    if np.count_nonzero(active) < 4:
        return np.zeros(len(_EQ))
    masks = _eq_bands(rate, n)
    lead = masks @ _spectrum(converted, n, n, active)[1:]
    # Sum channel powers so hard-panned or antiphase instruments still count.
    band = sum(masks @ _spectrum(channel, n, n, active)[1:] for channel in backing.T) / 2
    overall = band.sum()
    if overall <= 1e-8:
        return np.zeros(len(_EQ))
    l, b = lead / max(lead.sum(), 1e-8), band / overall
    overlap = np.clip(((_db(b) - _db(l)) + 3) / 10, 0, 1)
    support = np.clip(l / max(l.max() * .06, 1e-8), 0, 1)
    # Moderate formant-scale correction centered below the main sibilant band.
    profile = np.interp(_EQ, [0, 220, 420, 900, 1700, 3200, 4500], [0, -.25, -.8, -.15, 1.1, .65, 0])
    return profile * overlap * support


def widen_room(ir, rate, cues):
    """Increase lateral energy in the estimated late field at constant wet energy."""
    if ir is None:
        return ir
    mid = ir.mean(axis=1)
    side = (ir[:, 0] - ir[:, 1]) * .5
    lateral = np.dot(side, side)
    energy = np.dot(mid, mid) + lateral
    if energy <= 1e-10 or lateral / energy > .43:
        return ir
    # Spread late energy smoothly after existing early reflections.
    time = np.arange(len(ir)) / rate
    onset = max(.055, float(cues.get("predelay_ms", 0)) / 1000 + .035)
    late = np.clip((time - onset) / .055, 0, 1).astype(np.float32)
    late_mid = mid * late
    delay = round(rate * .013)
    diffuse = np.zeros_like(mid)
    diffuse[delay:] = late_mid[:-delay] * late[delay:]
    diffuse -= late_mid * (np.dot(diffuse, late_mid) / max(1e-10, np.dot(late_mid, late_mid)))
    confidence = float(cues.get("confidence", 0))
    width = (.18 + .16 * confidence) * (1 - lateral / (.43 * energy))
    if np.dot(diffuse, diffuse) <= 1e-10:
        return ir
    widened = side + width * diffuse
    normalized = np.sqrt(energy / max(1e-10, np.dot(mid, mid) + np.dot(widened, widened)))
    return np.column_stack((mid + widened, mid - widened)).astype(np.float32) * normalized


def _eq_filter(shape, rate):
    response = 10 ** (shape / 20)
    return signal.firwin2(_EQ_TAPS, np.r_[0, _EQ, rate / 2],
                          np.r_[1, response, 1], fs=rate).astype(np.float32)


def _smooth_head(previous, current, rate, overlap):
    length = min(len(current), overlap, round(rate * .42))
    if length:
        weight = (.5 - .5 * np.cos(np.linspace(0, np.pi, length))).astype(np.float32)
        if current.ndim == 2:
            weight = weight[:, None]
        current[:length] = previous[:length] * (1 - weight) + current[:length] * weight
    return current


def _spatial_parameters(reference):
    power = np.mean(reference ** 2, axis=0, dtype=np.float64)
    pan = 10 * np.log10((power[1] + 1e-12) / (power[0] + 1e-12))
    rho = np.clip(np.mean(reference[:, 0] * reference[:, 1]) / max(np.sqrt(np.prod(power)), 1e-12), -.55, 1)
    return np.array([pan, rho])


def _direct(mono, parameters, rate):
    pan, rho = parameters
    ratio = 10 ** (pan / 10)
    amp = np.sqrt(2 * np.array([1, ratio]) / (1 + ratio))
    offset = min(len(mono), round(.0047 * rate))
    side = np.zeros_like(mono)
    side[offset:] = mono[:-offset] if offset else mono
    side -= mono * (np.dot(mono, side) / max(np.dot(mono, mono), 1e-12))
    side *= min(4.0, rms(mono) / max(rms(side), 1e-9))
    common = mono * np.sqrt((1 + rho) / 2)
    half = side * np.sqrt((1 - rho) / 2)
    placed = np.column_stack((common + half, common - half)) * amp
    return placed.astype(np.float32)


def _apply_gain(candidate, reference, rate, previous_gain, hop, voiced, accompaniment=None,
                backing_power=None):
    x, y = _weighted(reference, rate), _weighted(candidate, rate)
    target, current = _gated(x), _gated(y)
    pos = np.arange(len(candidate))
    if not np.isfinite(target):
        return np.zeros_like(candidate), 0.0, target, current, 0.0
    if not np.isfinite(current):
        return candidate, 0.0, target, current, 0.0
    integrated = np.clip(target - current, -24, 12)
    step, size = 4800, 9600
    centers = np.arange(0, len(x), step)
    starts = np.maximum(0, centers - size // 2)
    px, py = (_window_power(a, size, starts) for a in (x, y))
    active = (_db(px) > max(-65, target - 24)) & (_db(py) > max(-65, current - 26))
    dynamic = np.zeros(len(centers))
    dynamic[active] = .68 * np.clip((_db(px) - _db(py) - integrated)[active], -8, 8)
    # Use full-band energetic frames to keep a small contribution from RMS,
    # since heavily breathy consonants can have disproportionate K-energy.
    raw_size = round(.20 * rate)
    raw_start = np.minimum(len(candidate) - 1, (starts * rate / 48000).astype(int))
    r, q = (_window_power(a, raw_size, raw_start) for a in (reference, candidate))
    energy_mask = active
    if voiced is not None and len(voiced):
        first = np.minimum(starts // 480, len(voiced))
        last = np.minimum(first + 20, len(voiced))
        counts = np.r_[0, np.cumsum(voiced, dtype=int)]
        energy_mask = active & (counts[last] - counts[first] >= .25 * np.maximum(1, last - first))
    if accompaniment is not None and voiced is not None and energy_mask.any():
        backing = (backing_power if backing_power is not None
                   else _window_power(_weighted(accompaniment, rate), size, starts))
        masked = np.clip((_db(backing) - _db(px) + 2) / 14, 0, 1)
        quiet_phrase = np.clip((target - _db(px) - 3) / 14, 0, 1)
        # Gently lift weak voiced phrases only when the original is masked.
        dynamic[energy_mask] += .9 * (masked * quiet_phrase)[energy_mask]
    dynamic = ndimage.gaussian_filter1d(dynamic, sigma=1.05, mode="nearest")
    if energy_mask.any():
        integrated += .18 * np.clip(np.median((_db(r) - _db(q))[energy_mask]) - integrated, -5, 5)
    support = ndimage.gaussian_filter1d(np.clip((_db(px) + 70) / 20, 0, 1), .85, mode="nearest")
    control = np.clip(integrated + dynamic, -25, 12 * support)
    original_crest = 20 * np.log10(max(np.max(np.abs(reference)), 1e-8) / max(rms(reference), 1e-8))
    output_crest = 20 * np.log10(max(np.max(np.abs(candidate)), 1e-8) / max(rms(candidate), 1e-8))
    if output_crest > original_crest + 6:
        centers_native = np.minimum(len(candidate) - 1, (centers * rate / 48000).astype(int))
        peak_by_sample = ndimage.maximum_filter1d(np.max(np.abs(candidate), axis=1), size=raw_size)
        block_peak = peak_by_sample[centers_native]
        ceiling = min(.95, max(.15, np.max(np.abs(reference)) * 2.0))
        control = np.minimum(control, 20 * np.log10(ceiling / np.maximum(block_peak, 1e-8)))
    gain_db = np.interp(pos, centers * rate / 48000, control).astype(np.float32)
    if previous_gain is not None:
        length = min(len(gain_db), round(rate * .32))
        weight = np.linspace(0, 1, length, dtype=np.float32)
        gain_db[:length] = (1 - weight) * previous_gain + weight * gain_db[:length]
    adjusted = candidate * (10 ** (gain_db / 20))[:, None]
    return adjusted, float(gain_db[min(len(gain_db) - 1, hop)]), target, current, float(np.median(gain_db))


def song_boundaries(mix, rate):
    # A pause followed by activity is observable with any audio source.
    # Gapless playback has no reliable track marker on BlackHole.
    hop = rate // 10
    starts = np.arange(0, len(mix), hop)
    power = _window_power(mix, hop, starts)
    quiet = power < 10 ** (-58 / 10)
    switches = np.diff(np.r_[False, quiet, False].astype(int))
    lengths = zip(np.flatnonzero(switches == 1), np.flatnonzero(switches == -1))
    return [int(stop * hop) for start, stop in lengths if stop - start >= 12 and stop < len(starts) - 3]


class VocalMatcher:
    def __init__(self, rate, hop, overlap):
        self.rate, self.hop, self.overlap = rate, hop, overlap
        self.eq = None
        self.ir = None
        self.gain = None
        self.spatial = None
        self.history = np.empty(0, np.float32)
        self.eq_history = np.empty(0, np.float32)

    def render(self, mono, dry, original, residual, accompaniment_loudness, *, voiced=None, accompaniment=None,
               allow_room=True, backing_power=None):
        rate = self.rate
        history = self.history
        dry_mono = dry.mean(axis=1)
        if rms(dry_mono) < .22 * rms(dry):
            dry_mono = dry[:, np.argmax(np.mean(dry ** 2, axis=0))]
        level = estimate_eq(dry_mono, mono, rate)
        mask = masking_eq(mono, accompaniment, rate, voiced) if accompaniment is not None else np.zeros_like(level)
        if np.isfinite(accompaniment_loudness):
            original_level = loudness(dry, rate)
            mask *= np.clip((accompaniment_loudness - original_level + 4) / 12, 0, 1)
        else:
            mask *= 0
        level = np.clip(level + mask, -3.2, 3.2)
        # Each block shares source samples with its neighbour. Filter history
        # is taken just before the next hop, so those samples are never fed twice.
        shape = level if self.eq is None else .55 * self.eq + .45 * level
        context = np.concatenate((self.eq_history, mono))
        def equalize(curve):
            return signal.oaconvolve(context, _eq_filter(curve, rate), mode="same")[len(self.eq_history):]

        equalized = equalize(shape)
        if self.eq is not None:
            old = equalize(self.eq)
            equalized = _smooth_head(old, equalized, rate, self.overlap)
        self.eq = shape
        spatial = _spatial_parameters(dry)
        if self.spatial is not None:
            spatial = .55 * self.spatial + .45 * spatial
        positioned = _direct(equalized, spatial, rate)
        if self.spatial is not None:
            positioned = _smooth_head(_direct(equalized, self.spatial, rate), positioned, rate, self.overlap)
        self.spatial = spatial
        pan, rho = spatial
        if allow_room:
            ir, _, room = estimate_room(dry, original, residual, rate)
        else:
            ir, room = None, {"method": "bypass", "confidence": 0.0}
        ir = widen_room(ir, rate, room)
        if ir is not None and self.ir is not None:
            if len(ir) != len(self.ir):
                size = max(len(ir), len(self.ir))
                ir = np.pad(ir, ((0, size - len(ir)), (0, 0)))
                old_ir = np.pad(self.ir, ((0, size - len(self.ir)), (0, 0)))
            else:
                old_ir = self.ir
            ir = .62 * old_ir + .38 * ir

        def reverb(kernel):
            if kernel is None:
                return np.zeros_like(positioned)
            prior = history[-(len(kernel) - 1):]
            combined = np.concatenate((prior, equalized))
            return signal.oaconvolve(combined[:, None], kernel, axes=0)[len(prior):len(combined)]

        if ir is not None or self.ir is not None:
            bloom = reverb(ir)
            if self.ir is not None:
                bloom = _smooth_head(reverb(self.ir), bloom, rate, self.overlap)
            positioned += bloom
        self.ir = ir
        if ir is not None:
            late = ir[round(rate * .1):]
            if len(late):
                room["late_side_to_mid_db"] = round(float(_db(
                    np.mean((late[:, 0] - late[:, 1]) ** 2) /
                    max(1e-10, np.mean((late[:, 0] + late[:, 1]) ** 2)))), 2)
        context = round(rate * 1.5)
        at = min(self.hop, len(equalized))
        self.history = np.concatenate((history, equalized[:at]))[-context:]
        self.eq_history = np.concatenate((self.eq_history, mono[:at]))[-(_EQ_TAPS // 2):]
        output, self.gain, target, candidate, change = _apply_gain(
            positioned, original, rate, self.gain, at, voiced, accompaniment, backing_power,
        )
        ratio = 10 ** (pan / 20)
        mid_side = (1 + ratio**2 - 2 * ratio * rho) / max(1 + ratio**2 + 2 * ratio * rho, 1e-9)
        room.update(pan_db=round(pan, 2), correlation=round(rho, 3),
                    direct_side_to_mid_db=round(float(_db(mid_side)), 2), eq_db=shape.round(2).tolist(),
                    masking_eq_db=mask.round(2).tolist(), gain_db=round(change, 2))
        if np.isfinite(accompaniment_loudness):
            if np.isfinite(target):
                room["original_vocal_to_backing_lu"] = round(target - accompaniment_loudness, 2)
            if np.isfinite(candidate):
                room["matched_vocal_to_backing_lu"] = round(loudness(output, rate) - accompaniment_loudness, 2)
        return output.astype(np.float32, copy=False), room
