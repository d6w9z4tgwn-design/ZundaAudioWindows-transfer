import logging
import os

import numpy as np

from .audio import checked, fit, resample
from .frication import confidence, feature_protection, rebalance
from .pitch import apply_song_shifts, correct_octaves, range_plan, runs
from .pitch_shift import shift
from .voice_models import DEFAULT, load_engine, read_index, resolve


class Roformer:
    def __init__(self, config, checkpoint, yaml):
        from mlx_audio_separator import Separator

        # Give the library its local model paths directly. It normally queries an
        # online catalog even when loading known models.
        class LocalSeparator(Separator):
            def download_model_files(self, filename):
                return filename, "MDXC", filename, str(config.directory / filename), str(config.directory / yaml)

        # The packaged separator's independent band projections can run in
        # groups with the same weights, FP32 calculation and overlap plan.
        grouped = checkpoint == "model_bs_roformer_ep_317_sdr_12.9755.safetensors"
        performance = {
            "experimental_roformer_grouped_band_split": True,
            "experimental_roformer_grouped_mask_estimator": True,
            "experimental_roformer_grouped_weight_cache": True,
        } if grouped else None
        separator = LocalSeparator(
            model_file_dir=str(config.directory), log_level=logging.ERROR,
            mdxc_params={"overlap": config.overlap, "batch_size": config.batch_size},
            save_converted_safetensors=True,
            performance_params=performance,
        )
        # The pinned dependency exports explicit flags while constructing its
        # model. Restore them so karaoke and dereverb keep their own settings.
        flags = ("MLX_AUDIO_SEPARATOR_ROFORMER_GROUPED_BAND_SPLIT",
                 "MLX_AUDIO_SEPARATOR_ROFORMER_GROUPED_MASK_ESTIMATOR",
                 "MLX_AUDIO_SEPARATOR_ROFORMER_GROUPED_WEIGHT_CACHE") if grouped else ()
        previous = {key: os.environ.get(key) for key in flags}
        try:
            separator.load_model(checkpoint)
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        self.model = separator.model_instance
        if checkpoint == "dereverb-echo_mel_band_roformer_sdr_13.4843_v2.safetensors":
            # The pinned Mel-Band model uses the same projections as BS-RoFormer
            # but does not wire the MDXC grouping flags into these modules.
            network = self.model.model
            masks = (getattr(network, f"mask_estimators_{i}") for i in range(network.num_stems))
            for projection in (network.band_split, *masks):
                projection.use_grouped = True
                projection.use_grouped_weight_cache = True
        if checkpoint in ("model_bs_roformer_ep_317_sdr_12.9755.safetensors",
                          "dereverb-echo_mel_band_roformer_sdr_13.4843_v2.safetensors"):
            from .roformer_linear import compact_projections

            compact_projections(self.model.model)
        self.rate = self.model.model_data.get("audio", {}).get("sample_rate", 44100)

    def split(self, audio, rate):
        mix = np.ascontiguousarray(resample(audio, rate, self.rate).T)
        stems = self._demix(mix)
        if not isinstance(stems, dict):
            raise RuntimeError("RoFormer が名前付きのステムを返しませんでした")
        return {
            name.casefold(): checked(fit(resample(stem.T, self.rate, rate), len(audio)))
            for name, stem in stems.items()
        }

    def _demix(self, mix):
        backend = self.model
        flags = (
            backend.override_model_segment_size, backend.experimental_vectorized_chunking,
            backend.experimental_roformer_static_compiled_demix,
            backend._fixed_batch_compiled_forward, os.environ.get("MLX_FIXED_CHUNK_SAMPLES"),
        )
        inference = backend.model_data.get("inference", {})
        hop = backend.model_data.get("model", {}).get("stft_hop_length")
        frames = inference.get("dim_t")
        if (any(flags) or backend.batch_size != 1 or backend.model_data.get("backend")
                or backend.model_type not in ("bs_roformer", "mel_band_roformer")
                or getattr(backend.model, "num_stems", None) != 1
                or not backend.model_data.get("training", {}).get("target_instrument")
                or not hop or not frames):
            return backend._demix_mlx(mix)

        tile = hop * (frames - 1)
        if tile <= 0 or mix.shape[-1] <= tile:
            return backend._demix_mlx(mix)
        step = min(tile, max(1, int(backend.overlap * self.rate)))
        starts = backend._chunk_starts(mix.shape[-1], tile, step)
        silent = [not np.any(mix[:, start:start + tile]) for start in starts]
        if not any(silent):
            return backend._demix_mlx(mix)

        import mlx.core as mx

        # A RoFormer mask multiplied by an all-zero STFT yields zero.
        # Keep the backend's overlap-add weights even for those tiles.
        tiles = iter(silent)
        run = backend.model_run

        def run_tile(batch):
            if next(tiles, False) and batch.shape == (1, mix.shape[0], tile):
                return mx.zeros_like(batch)
            return run(batch)

        backend.model_run = run_tile
        try:
            return backend._demix_mlx(mix)
        finally:
            backend.model_run = run


class Voice:
    def __init__(self, config, model=None, shared=None):
        self.model = model or resolve(config, DEFAULT)
        self.engine = load_engine(config, self.model, shared)
        self.pitch = config.pitch
        self.index_rate = config.index_rate if self.model.index else 0
        self.index, self.vectors = (read_index(self.model.index, self.model.dimension)
                                    if self.index_rate else (None, None))

    def close(self):
        if self.model.architecture == "hsvc":
            self.engine.net_g.close()

    def measure_band(self):
        """Find a contiguous verified band with a fixed local calibration phrase."""
        notes = np.array([65, 82, 98, 123, 147, 185, 233, 294, 370, 466, 587, 698, 880])
        duration = 64  # 10 ms frames per note
        hz = np.repeat(notes.astype(np.float32), duration)
        sample_hz = np.repeat(hz, 160)
        phase = np.cumsum(sample_hz, dtype=np.float64) * (2 * np.pi / 16000)
        audio = np.zeros(len(phase), dtype=np.float32)
        for harmonic in range(1, 15):
            frequency = harmonic * sample_hz
            gain = (.85 * np.exp(-((frequency - 700) / 440) ** 2)
                    + .40 * np.exp(-((frequency - 1400) / 620) ** 2) + .15)
            audio += np.sin(harmonic * phase) * gain / harmonic
        audio *= .14
        engine = self.engine
        if self.model.architecture == "hsvc":
            result = engine.net_g.generate(engine.hubert_model, audio, resample(audio, 16000, 48000), hz)
        else:
            result = engine.pipeline.voice_conversion(
                engine.hubert_model, engine.net_g, 0, audio, self._quantize_pitch(hz), hz,
                None, None, 0, self.model.version, .33,
            )
        result = checked(result)
        if abs(len(result) / engine.tgt_sr - len(audio) / 16000) > .04:
            raise ValueError("RVC試験出力の長さが学習構成と一致しません")
        out = resample(result, engine.tgt_sr, 16000)
        measured = engine.rmvpe_model.infer_from_audio(out, thred=.03)
        stats = []
        for i, note in enumerate(notes):
            a, b = i * duration + 12, (i + 1) * duration - 12
            frequency = measured[a:b]
            stats.append((np.mean(abs(np.log2(np.maximum(frequency, 1) / note)) < 1/12),
                          np.sqrt(np.mean(out[a * 160:b * 160] ** 2))))
        accuracy, level = np.asarray(stats).T
        good = (accuracy >= .75) & (level >= max(.0005, np.max(level) * .12))
        spans = list(runs(good))
        viable = [(a, b) for a, b, valid in spans if valid and notes[b - 1] / notes[a] >= 2]
        if viable:
            a, b = max(viable, key=lambda span: span[1] - span[0])
            return [int(notes[a]), int(notes[b - 1])]
        return None

    def convert(self, samples, rate, *, match_envelope=True, return_voicing=False,
                dry_frication_reference=False, song_shifts=()):
        from scipy import signal

        engine = self.engine
        pipeline = engine.pipeline
        audio = resample(samples, rate, 16000).astype(np.float32, copy=False)
        scale = max(1, np.max(np.abs(audio)) / 0.95)
        audio = audio / scale
        # Follow the upstream PipelineMLX front-end, reuse the index across chunks.
        filtered = signal.sosfiltfilt(self.highpass, audio).astype(np.float32)
        pad = 1600
        padded = np.pad(filtered, pad, mode="reflect")
        frames = len(padded) // pipeline.window
        _, original_hz = self.pitch_contour(padded)
        friction = confidence(padded)
        hz = original_hz[:frames].copy()
        score = friction[:len(hz)]
        # Revoke F0 only for strong aperiodic evidence. Milder detections
        # deepen the baseline consonant protection on already-unvoiced frames.
        hz[score >= .67] = 0
        semitones = (range_plan(hz) if self.model.key == DEFAULT else range_plan(hz, self.model.band))
        semitones[(score >= .24) & (hz == 0)] = 0
        content_shifts = semitones
        if self.model.key == DEFAULT and song_shifts:
            semitones, content_shifts = apply_song_shifts(hz, semitones, song_shifts, rate,
                                                         pad // pipeline.window, self.pitch)
        pitch_hz = hz * np.exp2(semitones.astype(np.float32) / 12)
        adapt = np.any(semitones)
        # For the bundled voice, preserve the phoneme input for the newly
        # included lower notes. Keep waveform conditioning for extreme lows.
        content = padded
        low_content = np.maximum(content_shifts, 0)
        if self.model.key == DEFAULT:
            low_content = np.where((hz < 82) & (hz > 0), low_content, 0)
        if np.any(low_content):
            content = self._shift_pitch_segments(content, 16000, low_content)
        if self.model.key == DEFAULT and np.any(content_shifts == -24):
            extreme = np.where(content_shifts == -24, content_shifts, 0)
            content = self._shift_pitch_segments(content, 16000, extreme, preserve_formants=False)
        if self.model.architecture == "hsvc":
            control = resample(samples, rate, 48000).astype(np.float32, copy=False) / scale
            control = np.pad(control, 3 * pad, mode="reflect")
            result = engine.net_g.generate(engine.hubert_model, content, control, pitch_hz)
        else:
            result = pipeline.voice_conversion(
                engine.hubert_model, engine.net_g, 0, content, self._quantize_pitch(pitch_hz), pitch_hz,
                self.index, self.vectors, self.index_rate, self.model.version, 0.33,
                protect_curve=feature_protection(score, hz),
            )
        if adapt:
            result = self._shift_pitch_segments(result, engine.tgt_sr, -semitones)
        trim = pad * engine.tgt_sr // 16000
        result = checked(result[trim:-trim])
        if not len(result) or abs(len(result) / engine.tgt_sr - len(samples) / rate) > 0.04:
            raise RuntimeError("RVC が想定外の長さの結果を返しました")
        if match_envelope:
            from rvc_mlx.infer.pipeline_mlx import AudioProcessor

            result = AudioProcessor.change_rms(filtered, 16000, result, engine.tgt_sr, 0.25)
        output = checked(fit(resample(result, engine.tgt_sr, rate), len(samples)))
        offset = pad // pipeline.window
        length = (len(audio) + pipeline.window - 1) // pipeline.window
        voiced = hz[offset:offset + length] > 0
        mask = friction[offset:offset + length] * ~voiced
        output = checked(rebalance(output, np.asarray(samples, dtype=np.float32), rate,
                                   mask, voiced, allow_noise=dry_frication_reference))
        return (output, voiced) if return_voicing else output

    def pitch_contour(self, audio):
        # The vendor's lazy pitch extractor resolves a relative path again at
        # inference time. Use the trained RMVPE instance loaded at startup.
        hz = self.engine.rmvpe_model.infer_from_audio(audio, thred=0.03)
        hz = correct_octaves(audio, hz) * (2 ** (self.pitch / 12))
        return self._quantize_pitch(hz), hz

    def _quantize_pitch(self, hz):
        pipeline = self.engine.pipeline
        mel = 1127 * np.log1p(hz / 700)
        scaled = 1 + (mel - pipeline.f0_mel_min) * 254 / (pipeline.f0_mel_max - pipeline.f0_mel_min)
        return np.rint(np.clip(scaled, 1, 255)).astype(np.int32)

    @staticmethod
    def _shift_pitch_segments(audio, rate, semitones, preserve_formants=True):
        result = audio.copy()
        margin = round(0.18 * rate)
        for start, stop, steps in runs(semitones):
            if not steps:
                continue
            left, right = min(len(audio), start * rate // 100), min(len(audio), stop * rate // 100)
            if right <= left:
                continue
            lo, hi = max(0, left - margin), min(len(audio), right + margin)
            pitched = shift(audio[lo:hi], rate, 2.0 ** (int(steps) / 12), preserve_formants)
            pitched = pitched[left - lo:right - lo]
            fade = min(round(rate * 0.015), len(pitched) // 2)
            if fade:
                weight = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fade))).astype(np.float32)
                if left:
                    pitched[:fade] = audio[left:left + fade] * (1 - weight) + pitched[:fade] * weight
                if right < len(audio):
                    pitched[-fade:] = audio[right - fade:right] * weight + pitched[-fade:] * (1 - weight)
            result[left:right] = pitched
        return result

    @property
    def highpass(self):
        if not hasattr(self, "_highpass"):
            from scipy.signal import butter

            self._highpass = butter(5, 48, btype="high", fs=16000, output="sos")
        return self._highpass
