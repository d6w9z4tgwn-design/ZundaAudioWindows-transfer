"""Formant-preserving, duration-matched pitch shifting through Rubber Band R3."""

import ctypes as ct
from ctypes.util import find_library
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def _rubberband():
    for path in ("/opt/homebrew/opt/rubberband/lib/librubberband.dylib", find_library("rubberband")):
        if path:
            try:
                library = ct.CDLL(path)
                break
            except OSError:
                continue
    else:
        raise RuntimeError("音域補正には Rubber Band が必要です。brew install rubberband を実行してください。")
    state, count, flag = ct.c_void_p, ct.c_uint, ct.c_int
    samples = ct.POINTER(ct.POINTER(ct.c_float))
    declarations = {
        "new": ([count, count, flag, ct.c_double, ct.c_double], state),
        "delete": ([state], None),
        "get_engine_version": ([state], flag),
        "set_expected_input_duration": ([state, count], None),
        "set_max_process_size": ([state, count], None),
        "study": ([state, samples, count, flag], None),
        "process": ([state, samples, count, flag], None),
        "available": ([state], flag),
        "retrieve": ([state, samples, count], count),
    }
    for name, (args, result) in declarations.items():
        try:
            function = getattr(library, "rubberband_" + name)
        except AttributeError as error:
            raise RuntimeError("音域補正には Rubber Band 3 以降が必要です") from error
        function.argtypes, function.restype = args, result
    return library


def shift(audio, rate, ratio, preserve_formants=True):
    """Shift mono audio at a constant ratio with no change in duration."""
    if ratio == 1 or not len(audio):
        return audio
    lib = _rubberband()
    # EngineFiner | FormantPreserved | ThreadingNever, in offline mode.
    options = 0x20010000 | (0x01000000 if preserve_formants else 0)
    process = lib.rubberband_new(rate, 1, options, 1.0, ratio)
    if not process:
        raise RuntimeError("Rubber Band を初期化できません")
    try:
        if lib.rubberband_get_engine_version(process) < 3:
            raise RuntimeError("音域補正には Rubber Band 3 以降が必要です")
        # R3 may finish a few hundred frames early for extreme ratios.
        # Supply context on both ends so the retained interval is complete.
        guard = round(rate * 0.08)
        samples = np.pad(np.asarray(audio, dtype=np.float32), (guard, guard), mode="reflect")
        size = len(samples)
        block = 1024
        lib.rubberband_set_expected_input_duration(process, size)
        lib.rubberband_set_max_process_size(process, block)
        pointer = ct.POINTER(ct.c_float)
        result = np.empty(size, dtype=np.float32)
        written = 0
        for function in (lib.rubberband_study, lib.rubberband_process):
            for i in range(0, size, block):
                part = samples[i:i + block]
                data = (pointer * 1)(part.ctypes.data_as(pointer))
                function(process, data, len(part), int(i + len(part) == size))
                if function != lib.rubberband_process:
                    continue
                while written < size:
                    count = min(size - written, lib.rubberband_available(process))
                    if count <= 0:
                        break
                    data = (pointer * 1)(result[written:].ctypes.data_as(pointer))
                    received = lib.rubberband_retrieve(process, data, count)
                    if not received:
                        break
                    written += received
        end = guard + len(audio)
        if written < end:
            raise RuntimeError(f"Rubber Band の出力長が一致しません ({written}/{end})")
        return result[guard:end]
    finally:
        lib.rubberband_delete(process)
