#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
exec .venv/bin/python -m zundaaudiomac.cli --config config/live.toml gui
