"""Run the PyTorch duet model in a process separate from MLX and FAISS."""

import sys

import numpy as np
import torch
from asteroid.masknn import TDConvNet
from asteroid.models.base_models import BaseEncoderMaskerDecoder
from asteroid_filterbanks import make_enc_dec


def main():
    checkpoint, count = sys.argv[1], int(sys.argv[2])
    # A single CPU thread avoids parallel scheduling overhead on the live
    # 12-second blocks while the main process runs MLX on the GPU.
    torch.set_num_threads(1)
    encoder, decoder = make_enc_dec(
        "torch_stft", n_filters=2048, kernel_size=2048, stride=512, sample_rate=24000
    )
    masker = TDConvNet(encoder.n_feats_out, 2, n_blocks=6, n_repeats=4, bn_chan=256,
                       hid_chan=1024, skip_chan=256, mask_act="linear")
    model = BaseEncoderMaskerDecoder(encoder, masker, decoder)
    weights = torch.load(checkpoint, weights_only=True, map_location="cpu")
    prefix = "ema_model.module."
    model.load_state_dict({k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}, strict=True)
    del weights
    model.eval()
    writer = sys.stdout.buffer
    reader = sys.stdin.buffer
    writer.write(b"OK")
    writer.flush()
    with torch.inference_mode():
        while data := reader.read(count * 4):
            if len(data) != count * 4:
                raise ValueError("歌手分離の入力サイズが一致しません")
            mono = torch.from_numpy(np.frombuffer(data, dtype=np.float32).copy())[None, :]
            estimates = model(mono)
            # Equal residual allocation is the mixture-consistency rule used in training.
            estimates = estimates + (mono[:, None, :] - estimates.sum(dim=1, keepdim=True)) / 2
            writer.write(estimates.numpy().tobytes())
            writer.flush()


if __name__ == "__main__":
    main()
