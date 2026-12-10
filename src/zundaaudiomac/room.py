"""Stereo room identification and synthesized reverb for converted vocals."""

import numpy as np
from scipy import fft, ndimage, signal

from .audio import resample, rms

ANALYSIS_RATE = 24000
BANDS = ((125, 500), (500, 2000), (2000, 8000))


def decay_time(energy, rate):
    """Schroeder T20 extrapolated to 60 dB, qualified by the fit."""
    total = np.sum(energy)
    if total < 1e-12:
        return None
    remaining = np.cumsum(energy[::-1], dtype=np.float64)[::-1]
    decay = 10 * np.log10(np.maximum(remaining / total, 1e-12))
    ix = np.flatnonzero((decay <= -5) & (decay >= -25))[::max(1, rate // 1000)]
    if len(ix) < 15:
        return None
    x, y = ix / rate, decay[ix]
    slope, offset = np.polyfit(x, y, 1)
    error = np.mean((y - (slope * x + offset)) ** 2)
    estimate = -60 / slope if slope < 0 else 0
    if 0.12 <= estimate <= 4.5 and error < 4:
        return float(estimate)
    return None


def _correlation(a, b):
    return float(np.clip(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12), -1, 1))


def _describe(ir, rate):
    energy = np.sum(ir ** 2, axis=1)
    smooth = np.convolve(energy, np.ones(max(1, rate // 1000)), mode="same")
    significant = np.flatnonzero(smooth >= smooth.max() * 0.018)
    early = late = np.empty(0, dtype=int)
    if len(significant):
        onset = max(0, int(significant[0]) + rate // 2000)
        peaks, _ = signal.find_peaks(smooth, distance=max(1, rate // 100), prominence=smooth.max() * 0.025)
        early = peaks[(peaks >= onset - rate // 500) & (peaks < onset + round(rate * 0.08))]
        late_peaks, _ = signal.find_peaks(smooth, distance=max(1, rate // 60), prominence=smooth.max() * .006)
        local = ndimage.uniform_filter1d(smooth, max(1, rate // 30))
        late = late_peaks[(late_peaks >= onset + round(rate * .08))
                         & (smooth[late_peaks] >= 4 * local[late_peaks])]
    else:
        onset = 0
    strongest = int(late[np.argmax(smooth[late])]) if len(late) else None
    decays = {}
    for low, high in BANDS:
        band = signal.butter(2, (low, high), btype="bandpass", fs=rate, output="sos")
        filtered = signal.sosfilt(band, ir, axis=0)
        decays[f"{low}-{high}"] = decay_time(np.sum(filtered ** 2, axis=1), rate)
    early = sorted(sorted(early, key=lambda i: -smooth[i])[:4])
    return {
        "predelay_ms": round(1000 * onset / rate, 1),
        "early_reflections_ms": [round(1000 * i / rate, 1) for i in early],
        "echo_peak_ms": None if strongest is None else round(1000 * strongest / rate, 1),
        "echo_decay_db": None if strongest is None else round(float(10 * np.log10(
            max(smooth[strongest] / max(smooth.max(), 1e-12), 1e-9))), 1),
        "rt60_estimate_s": decay_time(energy, rate),
        "rt60_bands_s": decays,
        "reverb_correlation": round(_correlation(ir[:, 0], ir[:, 1]), 3),
        "reverb_side_to_mid_db": round(20 * np.log10(
            max(rms(ir[:, 0] - ir[:, 1]), 1e-9) / max(rms(ir[:, 0] + ir[:, 1]), 1e-9)), 2),
    }


def _transfer(reference, residual):
    # Tapered, overlapping blocks keep the inverse conditioned and let the
    # cross-spectrum reject incoherent separation leakage.
    n = min(len(reference), 2 * ANALYSIS_RATE)
    size = fft.next_fast_len(2 * n)
    taper = signal.windows.tukey(n, alpha=0.22).astype(np.float32)
    input_power = np.zeros(size // 2 + 1, dtype=np.float32)
    wet_power = np.zeros((len(input_power), 2), dtype=np.float32)
    cross = np.zeros_like(wet_power, dtype=np.complex64)
    starts = list(range(0, len(reference) - n + 1, n // 2))
    if starts[-1] != len(reference) - n:
        starts.append(len(reference) - n)
    usable = 0
    for start in starts:
        x = reference[start:start + n]
        if rms(x) < 0.12 * rms(reference):
            continue
        X = fft.rfft(x * taper, size)
        Y = fft.rfft(residual[start:start + n] * taper[:, None], size, axis=0)
        input_power += np.abs(X) ** 2
        wet_power += np.abs(Y) ** 2
        cross += X.conj()[:, None] * Y
        usable += 1
    regularizer = max(float(input_power.max()) * 0.0006, 1e-9)
    transfer = cross / (input_power[:, None] + regularizer)
    coherence = np.minimum(1, np.abs(cross) ** 2 / np.maximum(input_power[:, None] * wet_power, 1e-12))
    bins = (fft.rfftfreq(size, 1 / ANALYSIS_RATE) >= 140) & (input_power > regularizer)
    coherent = float(np.average(coherence[bins].mean(axis=1), weights=input_power[bins])) if bins.any() else 0
    full = fft.irfft(transfer, size, axis=0)
    length = min(round(1.45 * ANALYSIS_RATE), n * 3 // 4)
    ir = full[:length].copy()
    ir[:round(0.002 * ANALYSIS_RATE)] = 0
    ir *= np.minimum(1, np.arange(length)[::-1] / (0.065 * ANALYSIS_RATE))[:, None]
    causal = float(np.sum(ir ** 2) / max(np.sum(full ** 2), 1e-12))
    negative = np.sum(full[-length:-ANALYSIS_RATE // 10] ** 2, axis=1)
    if len(negative):
        floor = float(np.mean(negative))
        envelope = ndimage.uniform_filter1d(np.sum(ir ** 2, axis=1), ANALYSIS_RATE // 80)
        ir *= np.sqrt(np.clip(1 - 1.45 * floor / np.maximum(envelope, 1e-15), 0, 1))[:, None]
    return ir, coherent, causal, usable


def _fallback(length, rate, cues, wet):
    """Generate an impulse response from time, decay and stereo descriptors."""
    duration = cues["rt60_estimate_s"]
    if duration is None:
        # The late/early energy ratio of the measured residual sets the decay
        # bound when the inverse transfer is unreliable.
        level = np.mean(np.square(wet, dtype=np.float64), axis=1)
        hop = max(1, rate // 50)
        power = np.add.reduceat(level, np.arange(0, len(level), hop)) / hop
        falling = (power[5:] > 1e-10) & (power[:-5] > 4 * power[5:])
        change = 10 * np.log10(np.maximum(power[:-5][falling] / power[5:][falling], 1))
        duration = float(np.clip(6 / np.median(change), .22, 1.35)) if len(change) >= 3 else None
    if duration is None:
        return None
    duration = float(np.clip(duration, .18, 1.65))
    delay = round(rate * np.clip(cues["predelay_ms"] / 1000, .004, .115))
    seconds = np.maximum(0, np.arange(length) - delay) / rate
    rng = np.random.default_rng(173)
    common, left, right = rng.standard_normal((3, length)).astype(np.float32)
    corr = float(np.clip(_correlation(wet[:, 0], wet[:, 1]), -.85, .85))
    shared = np.sqrt(abs(corr)) * common
    independent = np.sqrt(1 - abs(corr))
    noise = np.column_stack((shared + independent * left, np.sign(corr) * shared + independent * right))
    result = np.zeros((length, 2), dtype=np.float32)
    for low, high in BANDS:
        filters = signal.butter(2, (low, high), btype="bandpass", fs=rate, output="sos")
        band = signal.sosfilt(filters, noise, axis=0)
        band_decay = np.clip(cues["rt60_bands_s"].get(f"{low}-{high}") or duration, .18, 1.85)
        envelope = np.exp(-np.log(1000) * seconds / band_decay)
        weight = rms(signal.sosfilt(filters, wet, axis=0)) / max(rms(band), 1e-9)
        result += (band * (envelope * weight)[:, None]).astype(np.float32)
    result[:delay] = 0
    peak = np.max(np.abs(result))
    for ms in cues["early_reflections_ms"][:3]:
        index = round(ms * rate / 1000)
        if delay <= index < length:
            result[index] += .65 * peak
    if cues["echo_peak_ms"] is not None:
        index = round(cues["echo_peak_ms"] * rate / 1000)
        if delay <= index < length:
            result[index] += peak * min(.55, 10 ** (cues["echo_decay_db"] / 20))
    return result


def dereverb_loss(before, dry, rate):
    """Measure the typical attenuation in loud vocal blocks, excluding quiet tails."""
    block = max(1, round(.10 * rate))
    starts = np.arange(0, len(before), block)
    lengths = np.minimum(block, len(before) - starts)

    def power(track):
        samples = np.mean(np.square(track, dtype=np.float64), axis=1)
        return np.add.reduceat(samples, starts) / lengths

    reference, removed = power(before), power(dry)
    active = reference >= max(1e-10, np.max(reference) * .025)
    if not active.any():
        return 0.0
    ratio = np.maximum(removed[active], 1e-16) / reference[active]
    return float(-10 * np.log10(np.median(ratio)))


def estimate_room(dry, before, wet, rate):
    """Return a stereo IR, wet/dry RMS ratio, and identification diagnostics."""
    explicit = wet is not None
    # A dry+wet decomposition is available in the quality profile. Live can
    # identify only the delayed component observable in the stereo residual.
    residual = wet if explicit else before
    d = resample(dry, rate, ANALYSIS_RATE).astype(np.float32, copy=False)
    w = resample(residual, rate, ANALYSIS_RATE).astype(np.float32, copy=False)
    if len(d) < ANALYSIS_RATE or rms(w) < 2e-5:
        return None, 0.0, {"method": "dry", "confidence": 0.0}
    mono = d.mean(axis=1)
    if rms(mono) < .20 * rms(d):
        mono = d[:, np.argmax(np.mean(d ** 2, axis=0))]
    # Instantaneous projection removes direct vocal leaked into the residual.
    w = w - mono[:, None] * (mono @ w / max(np.dot(mono, mono), 1e-9))
    ratio = rms(w) / max(rms(d), 1e-8)
    ceiling = .92 if explicit else .22
    if ratio < (.023 if explicit else .11):
        return None, 0.0, {"method": "dry", "confidence": 0.0}
    ir, coherence, causal, blocks = _transfer(mono, w)
    cues = _describe(ir, ANALYSIS_RATE)
    confidence = float(np.sqrt(coherence * causal))
    reliable = blocks >= 3 and confidence >= (.56 if explicit else .78) and causal >= .52
    if not explicit:
        power = np.sum(ir ** 2, axis=1)
        late_fraction = power[ANALYSIS_RATE // 20:].sum() / max(power.sum(), 1e-12)
        reliable = reliable and cues["predelay_ms"] >= 8 and late_fraction >= .20
    method = "identified"
    if not reliable:
        if not explicit:
            return None, 0.0, {"method": "dry", "confidence": round(confidence, 3)}
        ir = _fallback(len(ir), ANALYSIS_RATE, cues, w)
        if ir is None:
            return None, 0.0, {"method": "dry", "confidence": round(confidence, 3)}
        cues = _describe(ir, ANALYSIS_RATE)
        ceiling = .33
        method = "parametric"
    ratio = min(ceiling, ratio)
    cues.update(method=method, confidence=round(confidence, 3),
                direct_to_reverb_db=round(-20 * np.log10(ratio), 2))
    ir = resample(ir.astype(np.float32, copy=False), ANALYSIS_RATE, rate)
    # Calibrate filter strength using its response to the source, rather than
    # normalizing against the listener's transformed signal.
    source = resample(mono, ANALYSIS_RATE, rate)
    measured = rms(signal.oaconvolve(source[:, None], ir, axes=0)[:len(source)])
    if measured < 1e-8:
        return None, 0.0, {"method": "dry", "confidence": round(confidence, 3)}
    ir *= min(5.0, ratio * rms(d) / measured)
    return ir, ratio, cues
