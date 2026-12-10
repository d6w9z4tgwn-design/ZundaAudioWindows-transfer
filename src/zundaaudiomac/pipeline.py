import importlib
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from .audio import checked, mix_with_headroom, rms
from .matching import VocalMatcher, analyze_accompaniment, song_boundaries
from .models import Roformer, Voice
from .room import dereverb_loss
from .voice_models import DEFAULT, resolve


VOCAL_PRESENCE_GAIN = 10 ** (4 / 20)


class SingerTracker:
    def __init__(self, overlap):
        self.overlap = overlap
        self.reset()

    def reset(self):
        self.next_id = 1
        self.previous = {}

    def assign(self, tracks):
        heads = [track[:self.overlap].mean(axis=1)[::8] for track in tracks]
        labels = list(self.previous)
        scores = np.zeros((len(labels), len(tracks)))
        for row, label in enumerate(labels):
            tail = self.previous[label]
            for col, head in enumerate(heads):
                scores[row, col] = np.dot(tail, head) / max(
                    np.linalg.norm(tail) * np.linalg.norm(head), 1e-8
                )
        matches = {}
        rows, cols = linear_sum_assignment(scores, maximize=True)
        for row, col in zip(rows, cols):
            if scores[row, col] >= 0.25:
                matches[col] = labels[row]
        result = {}
        for i, track in enumerate(tracks):
            label = matches.get(i)
            if label is None:
                label = self.next_id
                self.next_id += 1
            result[label] = track
        self.previous = {
            label: track[-self.overlap:].mean(axis=1)[::8] for label, track in result.items()
        }
        return sorted(result.items())


def stem(stems, *names):
    for name in names:
        if name in stems:
            return stems[name]
    raise RuntimeError(f"期待するステム {names} が見つかりません。利用可能: {tuple(stems)}")


class Pipeline:
    def __init__(self, audio, config, voice_key=DEFAULT):
        missing = [str(path) for path in config.required_files(include_default_voice=voice_key == DEFAULT) if not path.is_file()]
        if missing:
            raise FileNotFoundError("ローカルモデルがありません\n" + "\n".join(missing))
        self.audio = audio
        self.rate = audio.sample_rate
        self.separator, self.karaoke, self.dereverb, self.ensemble = [
            Roformer(config, model, yaml) if model else None for model, yaml in config.stages()
        ]
        self.split_singers = None
        if config.singer_splitter:
            module, function = config.singer_splitter.split(":", 1)
            self.split_singers = getattr(importlib.import_module(module), function)
        self.config = config
        self.voice = Voice(config, resolve(config, voice_key))
        self.tracker = SingerTracker(audio.overlap)
        self.floor = 10 ** (config.voice_floor_db / 20)
        self.vocal_gain = VOCAL_PRESENCE_GAIN * 10 ** (config.vocal_gain_db / 20)
        self.instrumental_gain = 10 ** (config.instrumental_gain_db / 20)
        self.details = {}
        self.matchers = {}
        self.duet = None
        if config.duet:
            from .duet import Duet

            self.duet = Duet(config.directory / config.duet, audio)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        try:
            self.voice.close()
        finally:
            if self.duet:
                self.duet.close()

    def select_voice(self, key):
        if key != self.voice.model.key:
            import mlx.core as mx

            previous = self.voice
            self.voice = Voice(self.config, resolve(self.config, key), shared=previous.engine)
            previous.close()
            self.matchers.clear()
            mx.clear_cache()
        return self.voice.model

    def reset(self):
        self.tracker.reset()
        self.matchers.clear()

    def process(self, mix, *, song_shifts=()):
        self.details = {}
        if mix.shape != (self.audio.window, 2):
            raise ValueError("処理窓の長さが設定と一致しません")
        checked(mix)
        if rms(mix) < 1e-7:
            self.reset()
            return np.zeros_like(mix)
        started = time.perf_counter()
        stems = self.separator.split(mix, self.rate)
        vocals = stem(stems, "vocals")
        instrumental = stem(stems, "instrumental")
        if self.ensemble:
            alternate = self.ensemble.split(mix, self.rate)
            vocals = (vocals + stem(alternate, "vocals")) * 0.5
            instrumental = (instrumental + stem(alternate, "instrumental")) * 0.5
        self.details["separation_s"] = round(time.perf_counter() - started, 3)
        split_start = time.perf_counter()
        tracks = []
        if rms(vocals) >= self.floor:
            tracks = [vocals]
            if self.duet:
                tracks = self.duet.split(vocals)
            elif self.karaoke:
                karaoke = self.karaoke.split(vocals, self.rate)
                tracks = [stem(karaoke, "vocals", "lead vocals"), stem(karaoke, "instrumental", "backing vocals")]
            if self.split_singers:
                tracks = [part for group in tracks if rms(group) >= self.floor
                          for part in self.split_singers(group, self.rate)]
        tracks = [track for track in tracks if rms(checked(track)) >= self.floor]
        if any(track.shape != mix.shape for track in tracks):
            raise ValueError("歌手分離のステムは処理窓と同じ長さのステレオが必要です")

        self.details["singer_split_s"] = round(time.perf_counter() - split_start, 3)
        voice_seconds = 0.0
        dereverb_seconds = 0.0
        backing = instrumental * self.instrumental_gain
        vocal_bus = np.zeros_like(backing)
        rooms = {}
        dereverb_status = {}
        next_matchers = {}
        matching_start = time.perf_counter()
        boundaries = [0, *song_boundaries(mix, self.rate), len(mix)]
        backing_analysis = [analyze_accompaniment(backing[left:right], self.rate)
                            for left, right in zip(boundaries, boundaries[1:])] if tracks else []
        matching_seconds = time.perf_counter() - matching_start
        for label, vocal in self.tracker.assign(tracks):
            dry = vocal
            wet = None
            allow_room = True
            if self.dereverb:
                dereverb_start = time.perf_counter()
                candidate = stem(self.dereverb.split(vocal, self.rate), "dry", "no reverb", "no echo", "vocals")
                loss = dereverb_loss(vocal, candidate, self.rate)
                # An unreliable residual can contain the original singer.
                # Preserve the conditioning audio and skip room reconstruction.
                allow_room = loss < 14 and rms(candidate) >= self.floor
                if allow_room:
                    dry, wet = candidate, vocal - candidate
                dereverb_status[label] = {"loss_db": round(loss, 2), "bypassed": not allow_room}
                dereverb_seconds += time.perf_counter() - dereverb_start
            lead = dry.mean(axis=1)
            if rms(lead) < self.floor:
                # Center extraction can cancel an anti-phase vocal.
                channel = np.argmax([rms(dry[:, i]) for i in range(2)])
                lead = dry[:, channel]
            if rms(lead) < self.floor:
                continue
            voice_start = time.perf_counter()
            converted, voiced = self.voice.convert(
                lead, self.rate, match_envelope=False, return_voicing=True,
                dry_frication_reference=wet is not None, song_shifts=song_shifts,
            )
            voice_seconds += time.perf_counter() - voice_start
            matcher = self.matchers.get(label)
            for i, (left, right) in enumerate(zip(boundaries, boundaries[1:])):
                hop = max(0, self.audio.hop - left)
                if matcher is None or i:
                    matcher = VocalMatcher(self.rate, hop, self.audio.overlap)
                matcher.hop = hop
                region = slice(left, right)
                residual = None if wet is None else wet[region]
                backing_loudness, backing_power = backing_analysis[i]
                matching_start = time.perf_counter()
                spatial, info = matcher.render(
                    converted[region], dry[region], vocal[region], residual, backing_loudness,
                    accompaniment=backing[region], voiced=voiced[left * 100 // self.rate:(right * 100 + self.rate - 1) // self.rate],
                    allow_room=allow_room, backing_power=backing_power,
                )
                # One post-match trim covers direct sound and reverb for
                # every singer. The accompaniment bypasses this gain.
                vocal_bus[region] += spatial * self.vocal_gain
                matching_seconds += time.perf_counter() - matching_start
                rooms[label] = info
                if left <= self.audio.hop < right:
                    next_matchers[label] = matcher
        self.matchers = next_matchers
        self.details.update(active_tracks=len(rooms), room=rooms,
                            dereverb_guard=dereverb_status,
                            rvc_s=round(voice_seconds, 3), dereverb_s=round(dereverb_seconds, 3),
                            matching_s=round(matching_seconds, 3), processing_s=round(time.perf_counter() - started, 3))
        output, headroom = mix_with_headroom(backing, vocal_bus, self.rate)
        self.details["vocal_headroom_db"] = round(headroom, 2)
        return output
