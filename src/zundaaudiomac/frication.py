"""Identify aperiodic consonants and cautiously rebalance their noise spectrum."""

import numpy as np
from scipy import fft, ndimage, signal


def _frames(audio, size, hop, mode):
    padded = np.pad(audio, size // 2, mode=mode)
    return np.lib.stride_tricks.sliding_window_view(padded, size)[::hop]


def _ramp(values, low, high):
    return np.clip((values - low) / (high - low), 0, 1)


def confidence(audio):
    """Aperiodic frication confidence on the 16 kHz, 10 ms RVC grid."""
    size, hop = 512, 160
    frames = _frames(audio, size, hop, "reflect")
    weighted = frames * signal.windows.hann(size, sym=False).astype(np.float32)
    power = abs(fft.rfft(weighted, axis=1)) ** 2
    bins = fft.rfftfreq(size, 1 / 16000)
    total = np.maximum(power.sum(axis=1), 1e-12)
    centroid = (power @ bins) / total
    middle = power[:, (bins >= 1850) & (bins < 4700)].sum(axis=1) / total
    high = power[:, bins >= 3950].sum(axis=1) / total
    # The union of the shifted /sh/ and /s/ bands avoids favoring one phoneme.
    tilted = np.maximum(_ramp(middle, .30, .65), _ramp(high, .28, .65))
    def flatness_in_band(low, high):
        region = power[:, (bins >= low) & (bins < high)] + 1e-10
        return np.exp(np.log(region).mean(axis=1)) / region.mean(axis=1)

    broadband = flatness_in_band(1700, 8100)
    lower = .82 * flatness_in_band(2100, 4550) * _ramp(middle, .40, .63)
    upper = .82 * flatness_in_band(4450, 7380) * _ramp(high, .40, .63)
    flatness = np.maximum.reduce([broadband, lower, upper])
    energy = np.mean(weighted ** 2, axis=1)
    floor = max(7e-9, float(np.percentile(energy, 90)) * .00012)
    evidence = tilted * _ramp(centroid, 1750, 2950) * _ramp(flatness, .028, .20) * _ramp(energy, floor, 4 * floor)
    candidates = np.flatnonzero(evidence > .12)
    if len(candidates):
        # A vowel with strong upper harmonics can have a high centroid.
        # Reject it when a realistic period still explains the waveform.
        wide = abs(fft.rfft(weighted[candidates], n=1024, axis=1)) ** 2
        acf = fft.irfft(wide, n=1024, axis=1)
        repeat = np.max(acf[:, 11:201], axis=1) / np.maximum(acf[:, 0], 1e-10)
        evidence[candidates] *= 1 - _ramp(repeat, .28, .56)
    stable = ndimage.median_filter(evidence, size=3, mode="nearest")
    return np.minimum(evidence, ndimage.gaussian_filter1d(stable, .65)).astype(np.float32)


def feature_protection(score, pitch_hz, base=.33):
    """The official scalar protect rule with extra protection for verified noise."""
    evidence = _ramp(score[:len(pitch_hz)], .16, .72)
    return np.where(pitch_hz > 0, 1.0, base - (base - .055) * evidence).astype(np.float32)


def rebalance(converted, dry, rate, score, voiced, allow_noise=False):
    """Correct only the observed frication; synthesized noise uses no source phase."""
    selected = np.flatnonzero(score > .13)
    if not len(selected):
        return converted
    size = 2 * round(rate * .012)
    hop = rate // 100
    window = signal.windows.hann(size, sym=False).astype(np.float32)
    reference = _frames(dry, size, hop, "reflect")
    current = _frames(converted, size, hop, "reflect")
    count = min(len(score), len(reference), len(current))
    selected = selected[selected < count]
    if not len(selected):
        return converted
    # Normalize to nearby voiced RMS to isolate spectral balance from the
    # model's raw gain. The downstream loudness matcher still applies once.
    energy_frames = np.arange(count)
    dry_rms = np.mean(reference[:count] ** 2, axis=1)
    out_rms = np.mean(current[:count] ** 2, axis=1)
    vocal = np.zeros(count, bool)
    vocal[:min(count, len(voiced))] = voiced[:count]
    vocal &= dry_rms > max(1e-8, np.percentile(dry_rms, 90) * .018)
    if vocal.any():
        log_ratio = np.log(np.clip(out_rms[vocal] / dry_rms[vocal], .025, 100))
        nearby = np.interp(energy_frames, energy_frames[vocal], log_ratio)
        ratio = np.exp(ndimage.gaussian_filter1d(nearby, 17)[selected, None])
    else:
        ratio = np.array([[np.clip(np.mean(out_rms) / max(np.mean(dry_rms), 1e-9), .025, 100)]])
    ref = fft.rfft(reference[selected] * window, axis=1)
    dst = fft.rfft(current[selected] * window, axis=1)
    # Only broad spectral envelopes are compared. Spectrum from the dry
    # vocal supplies a magnitude target; the original waveform is never mixed.
    ref_power = ndimage.gaussian_filter1d(abs(ref) ** 2, 4, axis=1) * ratio
    dst_power = ndimage.gaussian_filter1d(abs(dst) ** 2, 4, axis=1)
    bins = fft.rfftfreq(size, 1 / rate)
    band = _ramp(bins, 1900, 2850) * (1 - _ramp(bins, 10500, 14000))
    strength = _ramp(score[selected], .13, .42)[:, None] * band
    # Reserve space for the +4 dB vocal trim where an identified fricative
    # is already over-bright. The lower frication band keeps its old ceiling.
    upper = _ramp(bins, 6800, 8450)
    ceiling = 1.40 - 1.15 * upper
    excess = np.sqrt(np.clip(ceiling * ref_power / np.maximum(dst_power, 1e-12), .045, 1))
    high_confidence = _ramp(score[selected], .13, .33)[:, None]
    attenuation = strength * (1 - upper) + high_confidence * band * upper
    correction = dst * (excess - 1) * attenuation
    if allow_noise:
        deficit = np.maximum(0, (.68 - .32 * _ramp(bins, 6300, 8450)) * ref_power - dst_power)
        # Bound the added noise by the source envelope and keep it below
        # the expected sibilant level even when the vocoder drops the sound.
        amplitude = np.sqrt(np.minimum(deficit, .50 * ref_power)) * strength
        # Independent, repeatable phases prevent transmission of source
        # periodicity, singer identity cues, or residual room waveform.
        rng = np.random.default_rng(75901)
        phases = rng.uniform(-np.pi, np.pi, size=correction.shape)
        correction += amplitude * np.exp(1j * phases)
    rendered = fft.irfft(correction, size, axis=1) * window
    output = np.zeros(len(converted) + size, dtype=np.float32)
    norm = np.zeros_like(output)
    for start in range(0, hop * count, hop):
        norm[start:start + size] += window ** 2
    for number, row in zip(selected, rendered):
        start = number * hop
        output[start:start + size] += row
    span = slice(size // 2, size // 2 + len(converted))
    return converted + output[span] / np.maximum(norm[span], .30)
