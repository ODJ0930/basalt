#!/bin/bash
# Unpacks an NInfer-all release image into a root file system that ninfer_serve.sh runs in with chroot: Colab has no Docker,
# and NInfer-all's Linux binaries are built on Debian 13 (glibc 2.41), newer than Colab's Ubuntu. Pulls with crane
# (go-containerregistry; flattens the layers). The image is small (binaries + Debian slim; the CUDA runtime is linked in).
# The host's NVIDIA driver libraries are copied to /usr/local/nvidia/lib64 inside (what nvidia-container-toolkit does under
# Docker); ninfer_serve.sh puts that folder on LD_LIBRARY_PATH. The cuda13.4 build needs a driver of the CUDA 13 family (580+).
# The image has no tools/: the Mistral 5 chat template with tool calls is fetched from the repository at the same release.
set -euo pipefail
IMAGE=${IMAGE:-ghcr.io/iamwavecut/ninfer-all:cuda13.4-3ce70303a806}   # release 2026-12-18.6
NINFER_REF=${NINFER_REF:-2026-12-18.6}                                 # the repository tag of that image
ROOT=${ROOT:-/content/ninfer-root}
CRANE=/content/crane
BIN=/opt/ninfer/multi

in_root() {   # PIDs of the processes that run inside the root
  for p in /proc/[0-9]*; do
    [ "$(readlink "$p/root" 2>/dev/null)" = "$ROOT" ] && echo "${p#/proc/}"
  done
  return 0
}

copy_driver() {
  local d=""
  for c in /usr/lib64-nvidia /usr/lib/x86_64-linux-gnu /usr/local/nvidia/lib64 /usr/lib64; do
    [ -e "$c/libcuda.so.1" ] && { d=$c; break; }
  done
  [ -n "$d" ] || { echo "no libcuda.so.1 on the host" >&2; exit 1; }
  mkdir -p "$ROOT/usr/local/nvidia/lib64" "$ROOT/usr/local/nvidia/bin"
  # --remove-destination: step 2 is re-run with a server up (to switch weights); writing into the mapped files could crash it
  cp -a --remove-destination "$d"/libcuda.so* "$d"/libnvidia-*.so* "$ROOT/usr/local/nvidia/lib64/"
  cp -a --remove-destination "$d"/libcudadebugger.so* "$ROOT/usr/local/nvidia/lib64/" 2>/dev/null || true
  cp -L --remove-destination "$(command -v nvidia-smi)" "$ROOT/usr/local/nvidia/bin/" 2>/dev/null || true
  cp --remove-destination /etc/resolv.conf "$ROOT/etc/resolv.conf"
  cp --remove-destination /etc/hosts "$ROOT/etc/hosts"
  echo "driver libraries from $d: $(ls "$ROOT/usr/local/nvidia/lib64" | wc -l) files"
}

chat_template() {
  local dst="$ROOT/opt/ninfer/chat_templates/mistral5.jinja"
  [ -s "$dst" ] && return 0
  mkdir -p "$(dirname "$dst")"
  curl -fsSL --retry 5 --retry-delay 5 -o "$dst.tmp" \
    "https://raw.githubusercontent.com/iamwavecut/ninfer-all/$NINFER_REF/tools/chat_templates/mistral5.jinja" \
    && mv "$dst.tmp" "$dst" \
    || { rm -f "$dst.tmp"; echo "could not fetch mistral5.jinja: the server starts with the artifact's own template" >&2; }
}

smoke() {   # --version does not load CUDA: it shows that the binary runs on this root's glibc and names its toolkit
  mkdir -p "$ROOT/proc"   # the launcher finds its backends/ through /proc/self/exe
  # a bind of the host's /proc: Colab's container may not mount a new proc ("cannot mount proc read-only")
  mountpoint -q "$ROOT/proc" || mount --rbind /proc "$ROOT/proc"
  chroot "$ROOT" /usr/bin/env -i PATH=/usr/sbin:/usr/bin:/sbin:/bin LD_LIBRARY_PATH=/usr/local/nvidia/lib64 \
    "$BIN/ninfer-serve" --version
}

if [ -s "$ROOT/.image" ] && [ "$(cat "$ROOT/.image")" = "$IMAGE" ]; then
  echo "$IMAGE is already unpacked in $ROOT"
  copy_driver
  chat_template
  smoke
  echo IMAGE_DONE
  exit 0
fi
# ninfer_serve.sh bind-mounts /proc, /sys, /dev, the models and the cache into the root: never delete through a mount
if grep -q " $ROOT/" /proc/mounts; then
  left=$(in_root)
  # shellcheck disable=SC2086
  [ -n "$left" ] && { kill -TERM $left 2>/dev/null || true; sleep 5; }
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
[ -x "$ROOT$BIN/ninfer-serve" ] || { echo "no $BIN/ninfer-serve in $IMAGE" >&2; echo IMAGE_FAILED; exit 1; }
copy_driver
chat_template
smoke
echo "$IMAGE" > "$ROOT/.image"
du -shx "$ROOT" 2>/dev/null | tail -1 || true   # -x: /proc is bound inside by now, and du fails on PIDs that vanish
echo IMAGE_DONE
