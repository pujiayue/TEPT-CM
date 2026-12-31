#!/usr/bin/env bash
# Use the active vLLM environment. Run both builders first.
# TEPT_MODELS_DIR=/path/to/models CUDA_VISIBLE_DEVICES=0 bash acl_push/launch_fast.sh
set -eu
: "${TEPT_MODELS_DIR:?Set TEPT_MODELS_DIR to the local model root}"
here=$(cd "$(dirname "$0")" && pwd)
status=0
for stage in 1 2 3 4 5; do
    printf 'Launching stage %s\n' "$stage"
    if ! "${PYTHON:-python3}" -u "$here/run_acl_fast.py" "$stage"; then
        printf 'Stage %s failed\n' "$stage" >&2
        status=1
    fi
done
exit "$status"
