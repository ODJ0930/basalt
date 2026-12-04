#!/bin/bash
# Unpacks a vLLM Docker image into a root file system that vllm_serve.sh runs in with chroot: Colab has no Docker, and
# vLLM's Qwen4 support ships only as the image vllm/vllm-openai:qwen4 (no PyPI release or wheel yet).
# Pulls with crane (go-containerregistry; flattens the layers, whiteouts included), ~10 GB compressed, ~25 GB unpacked.
# The host's NVIDIA driver libraries are copied to /usr/local/nvidia/lib64 inside, which the image's LD_LIBRARY_PATH reads
# first (what nvidia-container-toolkit does under Docker). The image's CUDA 13.2 runs on a CUDA 13.0 driver (580+) through
# CUDA's minor version compatibility.
set -euo pipefail
IMAGE=${IMAGE:-vllm/vllm-openai:qwen4}
ROOT=${ROOT:-/content/vllm-root}
CRANE=/content/crane

copy_driver() {
  local d=""
  for c in /usr/lib64-nvidia /usr/lib/x86_64-linux-gnu /usr/local/nvidia/lib64 /usr/lib64; do
    [ -e "$c/libcuda.so.1" ] && { d=$c; break; }
  done
  [ -n "$d" ] || { echo "no libcuda.so.1 on the host" >&2; exit 1; }
  mkdir -p "$ROOT/usr/local/nvidia/lib64" "$ROOT/usr/local/nvidia/bin"
  cp -a "$d"/libcuda.so* "$d"/libnvidia-*.so* "$ROOT/usr/local/nvidia/lib64/"
  cp -a "$d"/libcudadebugger.so* "$ROOT/usr/local/nvidia/lib64/" 2>/dev/null || true
  cp -L "$(command -v nvidia-smi)" "$ROOT/usr/local/nvidia/bin/" 2>/dev/null || true
  cp --remove-destination /etc/resolv.conf "$ROOT/etc/resolv.conf"
  cp --remove-destination /etc/hosts "$ROOT/etc/hosts"
  echo "driver libraries from $d: $(ls "$ROOT/usr/local/nvidia/lib64" | wc -l) files"
}

if [ -s "$ROOT/.image" ] && [ "$(cat "$ROOT/.image")" = "$IMAGE" ]; then
  echo "$IMAGE is already unpacked in $ROOT"
  copy_driver
  echo IMAGE_DONE
  exit 0
fi
# vllm_serve.sh bind-mounts /proc, /sys, /dev and the models into the root: never delete through a mount
if grep -q " $ROOT/" /proc/mounts; then
  pkill -f "[v]llm serve" || true; sleep 5
  grep " $ROOT/" /proc/mounts | awk '{print $2}' | sort -r | xargs -r -n1 umount -l
fi
if grep -q " $ROOT/" /proc/mounts; then echo "$ROOT still has mounts; not deleting it" >&2; exit 1; fi
rm -rf "$ROOT"
mkdir -p "$ROOT"

[ -x "$CRANE" ] || curl -fsSL https://github.com/google/go-containerregistry/releases/latest/download/go-containerregistry_Linux_x86_64.tar.gz \
  | tar -xz -C /content crane
date
for i in 1 2 3; do
  if "$CRANE" export --platform linux/amd64 "$IMAGE" - | tar -x -C "$ROOT" --numeric-owner; then break; fi
  [ "$i" = 3 ] && { echo IMAGE_FAILED; exit 1; }
  echo "pull attempt $i failed; retrying in 30 s"; rm -rf "${ROOT:?}"/*; sleep 30
done
date
# the image's environment (PATH, LD_LIBRARY_PATH, CUDA_HOME, ...) for `env -i` in vllm_serve.sh; NVIDIA_REQUIRE_CUDA is for
# the container runtime only
"$CRANE" config --platform linux/amd64 "$IMAGE" | python3 -c '
import json, sys
for e in json.load(sys.stdin)["config"]["Env"]:
    if not e.startswith("NVIDIA_REQUIRE_CUDA="):
        print(e)' > "$ROOT/.image_env"
grep -E "^VLLM_BUILD_COMMIT|^CUDA_VERSION" "$ROOT/.image_env" || true
copy_driver
echo "$IMAGE" > "$ROOT/.image"
du -sh "$ROOT" 2>/dev/null | tail -1
echo IMAGE_DONE
