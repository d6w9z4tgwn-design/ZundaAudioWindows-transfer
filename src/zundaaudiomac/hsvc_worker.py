"""Run the upstream HSVC waveform generator without loading MLX or FAISS."""

import struct
import sys

import numpy as np

from .hsvc_engine import inspect_hsvc


def main():
    writer, reader = sys.stdout.buffer, sys.stdin.buffer
    try:
        import torch
        import torch.nn.functional as F
        from hsvc.audio import clean_hsvc_controls, compute_energy_100hz_torch
        from hsvc.model import HSVCGenerator

        torch.set_num_threads(1)
        checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
        inspect_hsvc(checkpoint)
        # The upstream phase integrator uses float64, which Metal cannot run.
        generator, speakers = HSVCGenerator.from_checkpoint_dict(checkpoint, device="cpu")
        del checkpoint
        if not isinstance(speakers, dict) or len(speakers) != 1:
            raise ValueError("話者が1人のHSVCモデルを指定してください")
        speaker = next(iter(speakers.values()))
        if not isinstance(speaker, int) or not 0 <= speaker < generator.config.num_speakers:
            raise ValueError("HSVCの話者IDが無効です")
        speaker_id = torch.tensor([speaker], dtype=torch.long)
    except Exception as error:
        print(f"HSVCモデルを読み込めませんでした（{str(error).splitlines()[0]}）", flush=True)
        return 1

    def read_floats(count):
        data = reader.read(4 * count)
        if len(data) != 4 * count:
            raise EOFError("HSVCの入力サイズが一致しません")
        return torch.from_numpy(np.frombuffer(data, dtype=np.float32).copy())

    writer.write(b"OK\n")
    writer.flush()
    with torch.inference_mode():
        while header := reader.read(8):
            frames, feature_frames = struct.unpack("<II", header)
            features = read_floats(feature_frames * 768).reshape(1, feature_frames, 768)
            audio = read_floats(frames * 480).unsqueeze(0)
            pitch = read_floats(frames).unsqueeze(0)
            features = F.interpolate(features.transpose(1, 2), size=frames, mode="linear",
                                     align_corners=False).transpose(1, 2)
            energy, high = compute_energy_100hz_torch(audio, 48000, frames)
            pitch, voiced, energy, high, _ = clean_hsvc_controls(
                pitch, (pitch > 0).float(), energy, high, min_voiced_frames=1, max_gap_frames=0,
            )
            y = generator(features, pitch, voiced, energy, high, speaker_id)
            writer.write(y[0, 0].numpy().tobytes())
            writer.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
