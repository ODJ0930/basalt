#!/bin/bash
# Converts OpenUncensored's NemoChonk Nano weights (Mistral's consolidated safetensors, MXFP4 routed experts) into a NInfer-all
# v4 artifact with NInfer-all's own converter, on the CPU: the published artifact was made from the first weights, and the
# repository's v2 weights came after it. Run it in the background while the server is up (it does not use the GPU):
#
#     nohup bash /content/basalt/colab/ninfer_convert.sh > /content/ninfer_convert.log 2>&1 &
#
# Steps: the source checkpoint at a pinned revision (~59 GiB, aria2) -> NInfer-all's source at the release the server runs ->
# a Python 3.11 environment with PyTorch (CPU) and NumPy -> tools.convert (recipe mistral5_mxfp4: MXFP4 codes and scales kept
# bit for bit, the tool-call chat template, vision encoder and MTP block included) -> tools.artifact.pack verify -> size and
# SHA-256 in OUT.meta.json -> upload to the 小网盘 file server (when its key is on the VM). Prints CONVERT_DONE.
# The source checkpoint is deleted afterwards unless KEEP_SRC=1. Needs ~125 GiB of free disk.
set -euo pipefail
REPO=${REPO:-OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored}
REV=${REV:-ebe02149e9b716be26b00563031bbeed35c69ba2}   # "v2 weights (v2_pcasub_s1.15)", 2026-12-17
NINFER_REF=${NINFER_REF:-2026-12-18.6}                  # the release ninfer_image.sh unpacks
SRC=${SRC:-/content/src/NemoChonk-Nano-95B-A7B-Uncensored}
OUT=${OUT:-/content/models/NemoChonk-Nano-95B-A7B-Uncensored-v2-MXFP4-ninferall-v4.ninfer}
NAME=${NAME:-NemoChonk Nano 95B A7B Uncensored v2 MXFP4}
CODE=${CODE:-/content/ninfer-src}
VENV=${VENV:-/content/ninfer-venv}
KEEP_SRC=${KEEP_SRC:-0}
HERE=$(cd "$(dirname "$0")" && pwd)

if [ -s "$OUT" ] && [ -s "$OUT.meta.json" ]; then
  echo "$OUT is already converted"
  echo CONVERT_DONE
  exit 0
fi
mkdir -p "$(dirname "$SRC")" "$(dirname "$OUT")"
need=125; [ -s "$SRC.files.json" ] && need=65
free=$(df --output=avail -BG "$(dirname "$OUT")" | tail -1 | tr -dc 0-9)
[ "$free" -ge "$need" ] || { echo "only $free GiB free under $(dirname "$OUT"); the conversion needs ~$need GiB" >&2; exit 1; }

echo "== $(date +%T) source checkpoint $REPO@${REV:0:10}"
python3 "$HERE/hf_model.py" fetch "$REPO" "$SRC" --revision "$REV"
for f in params.json tekken.json consolidated.safetensors.index.json; do
  [ -s "$SRC/$f" ] || { echo "$SRC/$f is missing" >&2; exit 1; }
done

echo "== $(date +%T) NInfer-all $NINFER_REF and its Python 3.11 environment"
if [ ! -d "$CODE/.git" ] || [ "$(cat "$CODE/.ref" 2>/dev/null)" != "$NINFER_REF" ]; then
  rm -rf "$CODE"
  git clone -q --depth 1 --branch "$NINFER_REF" https://github.com/iamwavecut/ninfer-all "$CODE"
  echo "$NINFER_REF" > "$CODE/.ref"
fi
if [ ! -x "$VENV/bin/python" ] || ! "$VENV/bin/python" -c "import torch, numpy, safetensors, gguf" 2>/dev/null; then
  command -v uv > /dev/null || flock /tmp/basalt-pip.lock pip install -q uv
  rm -rf "$VENV"
  uv venv -q --python 3.11 "$VENV"
  uv pip install -q --python "$VENV/bin/python" --index-url https://download.pytorch.org/whl/cpu torch
  uv pip install -q --python "$VENV/bin/python" numpy safetensors gguf   # with torch, every third-party import of tools/convert and tools/artifact (it has no requirements file)
fi
"$VENV/bin/python" -c "import sys, torch, numpy, safetensors, gguf; print('python', sys.version.split()[0], 'torch', torch.__version__, 'numpy', numpy.__version__)"

echo "== $(date +%T) converting (CPU)"
rm -f "$OUT" "$OUT.meta.json"
cd "$CODE"
nice -n 10 "$VENV/bin/python" -m tools.convert --model "$SRC" --recipe mistral5_mxfp4 --device cpu --rows-per-chunk 4096 \
  --artifact-version 4 --name "$NAME" --out "$OUT"

echo "== $(date +%T) verifying"
nice -n 10 "$VENV/bin/python" -m tools.artifact.pack verify "$OUT"
ls -l "$OUT"

echo "== $(date +%T) size and SHA-256"
cd "$HERE"
REPO="$REPO" REV="$REV" NINFER_REF="$NINFER_REF" OUT="$OUT" python3 -c '
import os
from pathlib import Path
import ninfer_model
m = ninfer_model.write_meta(Path(os.environ["OUT"]), source_repo=os.environ["REPO"], source_revision=os.environ["REV"],
                            converter="iamwavecut/ninfer-all@" + os.environ["NINFER_REF"], recipe="mistral5_mxfp4")
print(m["size"], m["sha256"])'

if [ "$KEEP_SRC" != 1 ]; then
  rm -rf "$SRC" "$SRC.files.json"
  echo "deleted the source checkpoint ($SRC)"
fi
if [ -s /content/simple_drive.env ] || [ -n "${SIMPLE_DRIVE_KEY:-}" ]; then
  echo "== $(date +%T) uploading to the file server"
  python3 "$HERE/ninfer_model.py" save --weights v2 --dir "$(dirname "$OUT")" \
    || echo "the upload did not finish: run 'python3 $HERE/ninfer_model.py save --weights v2' again to resume"
fi
echo "== $(date +%T) done: $OUT"
echo CONVERT_DONE
