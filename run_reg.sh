#!/usr/bin/env bash
set -euo pipefail
VENV="/Users/ntiruviluamala/math-wave/bio-benchmarks/tdc-herg/.venv"
export DYLD_LIBRARY_PATH="${VENV}/lib/python3.11/site-packages/torch/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export SSL_CERT_FILE="${VENV}/lib/python3.11/site-packages/certifi/cacert.pem"
export HF_HUB_DISABLE_XET=1
export FORCE_CPU=1
exec "${VENV}/bin/python" "/Users/ntiruviluamala/math-wave/bio-benchmarks/tdc-admet-suite/core/run_regression.py" "$@"
