"""Conservative octave checks and range planning on the 10 ms RVC grid."""

from itertools import groupby

import numpy as np
from scipy.ndimage import median_filter


def _periodicity(audio, frames, hz):
    # Compare normalized waveforms one (fractional) cycle apart.
    padded = np.pad(audio, (1056, 1056), mode="reflect")
    samples = frames[:, None] * 160 + 1056 + np.arange(-384, 384)
    delayed = samples - (16000 / hz)[:, None]
    indices = delayed.astype(np.int32)
    frac = delayed - indices
    reference = padded[samples]
    phase = padded[indices] * (1 - frac) + padded[indices + 1] * frac
    power = np.mean(reference * reference, axis=1)
    norm = np.sqrt(power * np.mean(phase * phase, axis=1))
    corr = np.mean(reference * phase, axis=1) / np.maximum(norm, 1e-12)
    return corr, power


def correct_octaves(audio, hz):
    corrected = np.asarray(hz, dtype=np.float32).copy()
    # For octave-up corrections the shorter period must explain almost all
    # the waveform. At low pitches prefer the longer period only if it is
    # substantially better than the initial estimate.
    for ratio, eligible in (
        (2, (hz >= 490) & (hz <= 985)),
        (0.5, (hz >= 65) & (hz <= 165)),
    ):
        frames = np.flatnonzero(eligible)
        if not len(frames):
            continue
        base, _ = _periodicity(audio, frames, hz[frames])
        alternate, power = _periodicity(audio, frames, hz[frames] * ratio)
        if ratio == 2:
            evidence = (alternate >= 0.88) & (alternate >= base - 0.035)
        else:
            evidence = (alternate >= 0.84) & (alternate > base + 0.15)
        decision = np.zeros(len(hz), dtype=bool)
        decision[frames] = evidence & (power >= 1e-7)
        # Reject isolated indications, but only edit frames with evidence.
        decision &= median_filter(decision, size=5, mode="nearest")
        corrected[decision] *= ratio

    # Recover a brief detector dropout only between compatible voiced
    # neighbours and after checking that the waveform remains periodic.
    for start, stop, voiced in runs(corrected > 0):
        if voiced or start == 0 or stop == len(corrected) or stop - start > 4:
            continue
        left, right = corrected[start - 1], corrected[stop]
        if not (min(left, right) < 110 or max(left, right) > 620):
            continue
        if abs(np.log2(left / right)) > 1 / 6:
            continue
        frames = np.arange(start, stop)
        f0 = np.geomspace(left, right, len(frames) + 2)[1:-1]
        correlation, power = _periodicity(audio, frames, f0)
        if np.all((correlation >= 0.77) & (power >= 1e-7)):
            corrected[frames] = f0
    return corrected


def runs(values):
    start = 0
    for value, group in groupby(values):
        stop = start + sum(1 for _ in group)
        yield start, stop, value
        start = stop


ZUNDAMON_BAND = (220.0, 440.0 * 2 ** (5 / 12))  # A3–D5 at A4 = 440 Hz


def apply_song_shifts(hz, local, sections, rate, pad_frames, manual_pitch):
    """Override the note-wise plan for registered song sections, including zero shifts."""
    if not any(steps is not None for _, steps in sections):
        return local, local
    output = local.copy()
    content = local.copy()
    for i, (offset, steps) in enumerate(sections):
        if steps is None:
            continue
        left = 0 if i == 0 else pad_frames + round(offset * 100 / rate)
        right = (pad_frames + round(sections[i + 1][0] * 100 / rate)
                 if i + 1 < len(sections) else len(hz))
        hz[left:right] *= 2 ** (-manual_pitch / 12)
        output[left:right] = steps
        content[left:right] = 0
    return output, content


def range_plan(hz, band=()):
    """Map sustained edge notes into the measured band without smoothing F0."""
    offsets = np.zeros(len(hz), dtype=np.int8)
    if band is None:
        return offsets
    low, high = band or ZUNDAMON_BAND
    steps = 0
    silence = 0
    for i, note in enumerate(hz):
        if note == 0:
            silence += 1
            if silence >= 7:
                steps = 0
            offsets[i] = steps
            continue
        silence = 0
        if band:
            if low * (.95 if steps <= 0 else 1.05) <= note <= high * (1.05 if steps >= 0 else .95):
                steps = 0
            else:
                allowed = [semitones for semitones in (steps, 12, -12, 24, -24)
                           if semitones and low <= note * 2 ** (semitones / 12) <= high]
                steps = allowed[0] if allowed else 0
        elif note < low * (1.0 if steps > 0 else .98):
            steps = next((n for n in (12, 24, 36) if low <= note * 2 ** (n / 12) <= high), 0)
        elif note > high * (1.0 if steps < 0 else 1.02):
            # Very high notes previously measured better two octaves down.
            shifts = (-24, -19, -12) if note > (1430 if steps == -24 else 1500) else (-12, -19, -24)
            steps = next((n for n in shifts if low <= note * 2 ** (n / 12) <= high), 0)
        else:
            steps = 0
        offsets[i] = steps
    # About 70 ms of temporal context prevents one-frame correction islands.
    offsets = median_filter(offsets, size=7, mode="nearest")
    for start, stop, steps in runs(offsets):
        if steps and np.count_nonzero(hz[start:stop]) < 7:
            offsets[start:stop] = 0
    return offsets
