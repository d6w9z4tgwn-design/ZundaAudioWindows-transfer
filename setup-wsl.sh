#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip python3-tk git libportaudio2 portaudio19-dev libsndfile1 librubberband2 ffmpeg pulseaudio-utils
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install -e .
.venv/bin/python -c 'import mlx.core as mx; print(mx.device_info()); import torch; print("PyTorch CUDA",torch.cuda.is_available())'
