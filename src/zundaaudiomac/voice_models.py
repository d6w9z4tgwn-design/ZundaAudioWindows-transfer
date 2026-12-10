"""Local RVC model registry and MLX loading."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import pickle
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace


DEFAULT = "zundamon"
RATES = {"32k": 32000, "40k": 40000, "48k": 48000, 32000: 32000, 40000: 40000, 48000: 48000}
CACHE_VERSION = b"zunda-rvc-nsf-v2\0"


@dataclass(frozen=True)
class VoiceModel:
    key: str
    name: str
    weights: Path
    index: Path | None
    rate: int
    version: str
    dimension: int
    f0: bool
    band: tuple | None = None
    architecture: str = "rvc"


def _entry(folder):
    data = json.loads((folder / "registration.json").read_text())
    index = folder / "voice.index"
    architecture = data.get("architecture", "rvc")
    weights = folder / ("source.pth" if architecture == "hsvc" else "voice.npz")
    return VoiceModel(folder.name, data["name"], weights,
                      index if index.is_file() else None, data["rate"], data["version"],
                      data["dimension"], data["f0"], tuple(data["band"]) if data["band"] else None,
                      architecture)


def resolve(models, key):
    if key == DEFAULT:
        index = models.directory / "zundamon.index"
        config = models.directory / "zundamon.json"
        rate = RATES.get(json.loads(config.read_text())[-1]) if config.is_file() else 40000
        if rate is None:
            raise ValueError("標準RVCモデルのサンプルレートが非対応です")
        return VoiceModel(key, "ずんだもん", models.directory / "zundamon.npz",
                          index if index.is_file() else None, rate, "v2", 768, True)
    if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{64}", key):
        raise ValueError("登録済みのRVCモデルを指定してください")
    folder = models.directory / "voices" / key
    if not (folder / "registration.json").is_file():
        raise ValueError("指定したRVCモデルは登録されていません")
    return _entry(folder)


def registered(models):
    root = models.directory / "voices"
    return [resolve(models, DEFAULT), *sorted((_entry(p.parent) for p in root.glob("*/registration.json")
            if re.fullmatch(r"[a-f0-9]{64}", p.parent.name)), key=lambda voice: (voice.name.casefold(), voice.key))]


def _add_vendor(models):
    checkout = str(models.rvc_checkout)
    if checkout not in sys.path:
        sys.path.insert(0, checkout)


def _inspect(checkpoint):
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("weight"), dict):
        raise ValueError("RVCの推論用 .pth を指定してください（学習再開用の重みは対象外）")
    weights = checkpoint["weight"]
    params = checkpoint.get("config")
    if not isinstance(params, (list, tuple)) or len(params) != 18:
        raise ValueError("RVCの18項目の推論構成が見つかりません")
    params = list(params)
    phone = weights.get("enc_p.emb_phone.weight")
    speaker = weights.get("emb_g.weight")
    if getattr(phone, "ndim", 0) != 2 or getattr(speaker, "ndim", 0) != 2:
        raise ValueError("RVCの音声特徴または話者埋め込みが見つかりません")
    dimension = int(phone.shape[1])
    version = {256: "v1", 768: "v2"}.get(dimension)
    if version is None or checkpoint.get("version", version) != version:
        raise ValueError(f"RVCバージョンと特徴次元が一致しません（{dimension}次元）")
    f0 = "enc_p.emb_pitch.weight" in weights
    if checkpoint.get("f0", f0) not in (0, 1) or bool(checkpoint.get("f0", f0)) != f0:
        raise ValueError("RVCのF0メタデータと重みが一致しません")
    if version == "v1":
        raise ValueError("RVC v1（256次元）には専用の学習済み特徴投影が必要です。この環境はv2専用です")
    if not f0:
        raise ValueError("F0なしのモデルは原曲の音程を維持する推論に対応していません")
    if str(checkpoint.get("vocoder") or "HiFi-GAN").casefold() != "hifi-gan":
        raise ValueError("HiFi-GAN NSF のRVCモデルを指定してください")
    if (checkpoint.get("embedder_model") or "contentvec") != "contentvec":
        raise ValueError("標準ContentVecを使用するRVCモデルを指定してください")
    rate = RATES.get(params[-1])
    declared = RATES.get(checkpoint.get("sr", params[-1]))
    strides = params[12]
    if (rate is None or declared != rate or not isinstance(strides, (tuple, list))
            or not all(isinstance(stride, int) and stride > 0 for stride in strides)
            or math.prod(strides) != rate // 100):
        raise ValueError("RVCのサンプルレートまたはアップサンプリング構成が非対応です（32/40/48 kHz）")
    params[-3] = speaker.shape[0]
    params[-1] = rate
    return params, {"rate": rate, "version": version, "dimension": dimension, "f0": f0}


def read_index(path, dimension):
    import faiss
    import numpy as np

    try:
        index = faiss.read_index(str(path))
        if (not index.is_trained or index.ntotal < 8 or index.d != dimension
                or index.metric_type != faiss.METRIC_L2):
            raise ValueError(f"L2の{dimension}次元・8件以上の登録済みベクトルが必要です")
        vectors = index.reconstruct_n(0, index.ntotal)
        if vectors.shape != (index.ntotal, dimension) or not np.isfinite(vectors).all():
            raise ValueError("インデックスに有効な特徴ベクトルがありません")
        return index, vectors
    except (RuntimeError, ValueError) as error:
        raise ValueError(f"FAISSインデックスを読み込めません（{path.name}）: {error}") from error


def _load_rvc_network(voice):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from rvc_mlx.infer.infer_mlx import remap_keys
    from rvc_mlx.lib.mlx.synthesizers import Synthesizer

    params = json.loads(voice.weights.with_suffix(".json").read_text())
    weights = remap_keys(mx.load(str(voice.weights)))
    params[-3] = weights["emb_g.weight"].shape[0]
    params[-1] = voice.rate
    weights.setdefault("dec.conv_post.bias", mx.zeros((1,)))  # PyTorch NSF convolution is bias-free.
    network = Synthesizer(*params, use_f0=voice.f0, text_enc_hidden_dim=voice.dimension)
    # The posterior encoder is only used in training. Check every live tensor.
    expected = {}
    compatible = {}
    for key, value in tree_flatten(network.parameters()):
        if not key.startswith("enc_q.") and not key.endswith(".n_channels_tensor"):
            expected[id(value)] = key
            if key in weights and weights[key].shape == value.shape:
                compatible[id(value)] = key
    unavailable = [key for identity, key in expected.items() if identity not in compatible]
    if unavailable:
        raise ValueError(f"MLX推論と互換性のないRVC構造です。重みの欠損・形状不一致: {', '.join(unavailable[:5])}")
    network.load_weights([(key, weights[key]) for key in compatible.values()], strict=False)
    del network["enc_q"]
    network.eval()
    mx.eval(network.parameters())
    for block in network.dec.resblocks:
        prepare = getattr(block, "prepare_inference", None)
        if prepare is not None:
            prepare()
    return network


def _read_checkpoint(path):
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, EOFError, pickle.UnpicklingError) as error:
        raise ValueError(".pth の重みを読み取れません。推論用チェックポイントを指定してください") from error


def load_engine(models, voice, shared=None):
    import mlx.core as mx

    _add_vendor(models)
    from rvc_mlx.infer.pipeline_mlx import PipelineMLX
    from rvc_mlx.lib.mlx.hubert import HubertConfig, HubertModel
    from rvc_mlx.lib.mlx.rmvpe import RMVPE0Predictor

    if voice.architecture == "hsvc":
        from .hsvc_engine import HSVC

        network = HSVC(voice.weights)
    else:
        network = _load_rvc_network(voice)
    if shared is None:
        hubert = HubertModel(HubertConfig(classifier_proj_size=768))
        hubert.load_weights(str(models.rvc_checkout / "rvc/models/embedders/contentvec/hubert_mlx.npz"), strict=False)
        hubert.eval()
        mx.eval(hubert.parameters())
        rmvpe = RMVPE0Predictor(str(models.rvc_checkout / "rvc_mlx/models/predictors/rmvpe_mlx.npz"))
        rmvpe.model.eval()
    else:
        hubert, rmvpe = shared.hubert_model, shared.rmvpe_model
    config = SimpleNamespace(x_pad=1, x_query=6, x_center=38, x_max=41, device="gpu", is_half=False)
    return SimpleNamespace(net_g=network, tgt_sr=voice.rate, hubert_model=hubert, rmvpe_model=rmvpe,
                           pipeline=PipelineMLX(voice.rate, config, hubert, rmvpe))


def register(models, source, index=None):
    if source.suffix.lower() != ".pth" or not source.is_file():
        raise ValueError("読み取り可能なRVC .pth を指定してください")
    if index is not None and (index.suffix.lower() != ".index" or not index.is_file()):
        raise ValueError("読み取り可能なFAISS .index を指定してください")
    root = models.directory / "voices"
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=".import-") as staging:
        folder = Path(staging)
        digest = hashlib.sha256(CACHE_VERSION)
        for path, name in ((source, "source.pth"), (index, "voice.index")):
            if path is None:
                continue
            asset = folder / name
            shutil.copyfile(path, asset)
            with asset.open("rb") as file:
                digest.update(hashlib.file_digest(file, "sha256").digest())
        destination = root / digest.hexdigest()
        if destination.is_dir():
            return _entry(destination)
        checkpoint = _read_checkpoint(folder / "source.pth")
        if isinstance(checkpoint, dict) and checkpoint.get("architecture") == "hsvc":
            from .hsvc_engine import inspect_hsvc

            metadata = inspect_hsvc(checkpoint)
            del checkpoint
            if index is not None:
                raise ValueError("HSVCモデルはFAISSインデックスなしで登録してください")
            weights = folder / "source.pth"
        else:
            params, metadata = _inspect(checkpoint)
            del checkpoint
            if index is not None:
                read_index(folder / "voice.index", metadata["dimension"])
            _add_vendor(models)
            from tools.convert_rvc_model import convert_weights

            weights = folder / "voice.npz"
            convert_weights(str(folder / "source.pth"), str(weights))
            (folder / "source.pth").unlink()
            weights.with_suffix(".json").write_text(json.dumps(params))
        probe = VoiceModel(destination.name, source.stem, weights, None, **metadata)
        from .models import Voice

        voice = Voice(models, probe)
        try:
            band = voice.measure_band()
        finally:
            voice.close()
        (folder / "registration.json").write_text(json.dumps(dict(metadata, name=source.stem, band=band),
                                                      ensure_ascii=False, indent=2))
        try:
            folder.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
        return _entry(destination)
