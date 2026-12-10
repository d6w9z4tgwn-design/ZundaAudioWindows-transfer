from dataclasses import dataclass
import math
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class Audio:
    sample_rate: int = 48000
    window_seconds: float = 12
    overlap_seconds: float = 2
    input: str = "BlackHole"
    output: str = ""
    headroom_seconds: float = 0.6

    def __post_init__(self):
        if self.sample_rate not in (44100, 48000):
            raise ValueError("サンプルレートは 44100 または 48000 Hz を指定してください")
        if not 0 < self.overlap_seconds <= self.window_seconds / 2 or not 1 <= self.window_seconds <= 20:
            raise ValueError("処理窓は1〜20秒、重複はウィンドウの半分以下にしてください")
        if not 0 <= self.headroom_seconds <= 3 or self.overlap < 1:
            raise ValueError("出力予備時間は0〜3秒、重複は1サンプル以上にしてください")

    @property
    def window(self):
        return round(self.window_seconds * self.sample_rate)

    @property
    def overlap(self):
        return round(self.overlap_seconds * self.sample_rate)

    @property
    def hop(self):
        return self.window - self.overlap


@dataclass(frozen=True)
class Models:
    directory: Path
    rvc_checkout: Path
    separator: str
    separator_config: str
    karaoke: str = ""
    karaoke_config: str = ""
    dereverb: str = ""
    dereverb_config: str = ""
    ensemble: str = ""
    ensemble_config: str = ""
    singer_splitter: str = ""
    duet: str = ""
    overlap: float = 4.5
    batch_size: int = 1
    index_rate: float = 0.5
    pitch: int = 0
    vocal_gain_db: float = 0
    instrumental_gain_db: float = 0
    voice_floor_db: float = -48

    def __post_init__(self):
        if not 0 <= self.index_rate <= 1 or not -24 <= self.pitch <= 24:
            raise ValueError("index_rate は0〜1、pitch は-24〜24を指定してください")
        if not 0 < self.overlap <= 12 or self.batch_size not in (1, 2, 3, 4):
            raise ValueError("モデルの区間間隔とバッチサイズを確認してください")
        for gains in (self.vocal_gain_db, self.instrumental_gain_db, self.voice_floor_db):
            if not math.isfinite(gains) or not -100 <= gains <= 24:
                raise ValueError("dB設定は -100〜24 の範囲で指定してください")
        for model, config in self.stages():
            if bool(model) != bool(config):
                raise ValueError(f"各分離段に重みとYAMLの両方を指定してください ({model}, {config})")

    def stages(self):
        return (
            (self.separator, self.separator_config), (self.karaoke, self.karaoke_config),
            (self.dereverb, self.dereverb_config), (self.ensemble, self.ensemble_config),
        )

    def required_files(self, *, include_default_voice=True):
        for name, yaml in self.stages():
            if name:
                yield self.directory / name
                yield self.directory / yaml
        if self.duet:
            yield self.directory / self.duet
        if include_default_voice:
            yield self.directory / "zundamon.npz"
            yield self.directory / "zundamon.json"
        yield self.rvc_checkout / "rvc_mlx/infer/infer_mlx.py"
        yield self.rvc_checkout / "rvc/models/embedders/contentvec/hubert_mlx.npz"
        yield self.rvc_checkout / "rvc_mlx/models/predictors/rmvpe_mlx.npz"


def load(path):
    path = Path(path).expanduser().resolve()
    with path.open("rb") as file:
        config = tomllib.load(file)
    models = config["models"]
    for key in ("directory", "rvc_checkout"):
        models[key] = (path.parent / Path(models[key]).expanduser()).resolve()
    return Audio(**config["audio"]), Models(**models)
