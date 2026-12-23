#!/usr/bin/env bash
# Run from the repository root in a clean Python 3.12 environment.
set -euo pipefail

python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0+cpu'
# Match the compiler revision in tilelang/tenstorrent/contracts.py. The S3
# endpoint requires the '+' in the wheel filename to be percent-encoded.
python -m pip install -r requirements.txt -r requirements-dev.txt pytest 'numpy==1.26.4' \
    'tt-lang @ https://pypi.eng.aws.tenstorrent.com/tt-lang/tt_lang-1.1.9.dev20260824%2Blight-cp312-cp312-manylinux_2_34_x86_64.whl#sha256=0d562db2d8b80e6a12854b9f8c699d06c179cbd196b1453c70c96c530319d784'
