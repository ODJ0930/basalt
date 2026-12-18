#!/bin/bash
# Starts vLLM in the background, inside the root file system from vllm_image.sh, on a checkpoint folder from hf_model.py.
# OpenAI-compatible API on 127.0.0.1:$PORT with the key from /content/basalt_api_key.txt (the same key as the basalt
# notebooks, so clients keep working); the log goes to /content/vllm-server.log. Running it again restarts the server with
# the new settings. The settings are saved to /content/vllm_serve.env, which keepalive.py uses to start a dead server again.
#
# Defaults follow vLLM's Qwen4-35B-A3B recipe for one RTX PRO 6000: NVFP4 KV cache (FP8 indexer keys), MTP drafting 3 tokens
# with the indexer shared across draft steps, prefix caching, the qwen4 tool-call and reasoning parsers, the Rust frontend.
set -euo pipefail
ROOT=${ROOT:-/content/vllm-root}
MODEL_DIR=${MODEL_DIR:?set MODEL_DIR to the checkpoint folder under /content/models}
NAME=${NAME:-$(basename "$MODEL_DIR")}   # the model id clients send
PORT=${PORT:-8090}              # Colab itself listens on 8080
MAX_LEN=${MAX_LEN:-auto}        # auto: the longest context the KV cache holds (up to the model's 1,048,576)
KV=${KV:-nvfp4}                 # nvfp4, fp8 or auto (= BF16)
MTP=${MTP:-3}                   # draft tokens per step; 0 turns drafting off
GPU_UTIL=${GPU_UTIL:-0.92}      # share of the card's memory vLLM may take (weights + KV cache + activations)
MAX_SEQS=${MAX_SEQS:-16}        # concurrent requests
VISION=${VISION:-on}            # on: images and video accepted; off: text only (the vision encoder is not run)
RUST=${RUST:-1}                 # vLLM's Rust frontend (the recipe's default); 0 = the Python one
EXTRA=${EXTRA:-}                # more `vllm serve` flags, space separated
KEYFILE=/content/basalt_api_key.txt
LOG=/content/vllm-server.log
PIDFILE=/content/vllm.pid

[ -s "$ROOT/.image" ] || { echo "no vLLM root in $ROOT: wait for vllm_image.sh" >&2; exit 1; }
[ -s "$MODEL_DIR/config.json" ] || { echo "no checkpoint in $MODEL_DIR: wait for hf_model.py fetch" >&2; exit 1; }
case "$MODEL_DIR" in /content/models/*) ;; *) echo "MODEL_DIR must be under /content/models" >&2; exit 1 ;; esac
[ -s "$KEYFILE" ] || python3 -c "import secrets; print(secrets.token_urlsafe(24))" > "$KEYFILE"

cat > /content/vllm_serve.env <<EOF
ROOT='$ROOT'
MODEL_DIR='$MODEL_DIR'
NAME='$NAME'
PORT='$PORT'
MAX_LEN='$MAX_LEN'
KV='$KV'
MTP='$MTP'
GPU_UTIL='$GPU_UTIL'
MAX_SEQS='$MAX_SEQS'
VISION='$VISION'
RUST='$RUST'
EXTRA='$EXTRA'
EOF

# a restart: stop the running server, then anything still running inside the root (vLLM's engine processes), and wait for
# the card's memory to be free
in_root() {
  for p in /proc/[0-9]*; do
    [ "$(readlink "$p/root" 2>/dev/null)" = "$ROOT" ] && echo "${p#/proc/}"
  done
  return 0
}
if [ -s "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  kill -TERM "$(cat "$PIDFILE")" || true
  for _ in $(seq 60); do kill -0 "$(cat "$PIDFILE")" 2>/dev/null || break; sleep 1; done
  echo "stopped the running server"
fi
left=$(in_root)
if [ -n "$left" ]; then
  kill -TERM $left 2>/dev/null || true; sleep 5
  left=$(in_root); [ -n "$left" ] && kill -KILL $left 2>/dev/null || true
fi
for _ in $(seq 60); do
  [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && break
  sleep 1
done

# the root sees the host's processes, devices (GPU, /dev/shm) and the models
bind() {   # bind SRC DST [mount options]
  local src=$1 dst=$ROOT$2; shift 2
  mkdir -p "$dst"
  mountpoint -q "$dst" || mount "$@" "$src" "$dst"
}
bind /proc /proc --rbind   # not `-t proc`: Colab's container may not mount a new proc
bind /sys /sys --rbind
bind /dev /dev --rbind
bind /content/models /models --bind
cp --remove-destination /etc/resolv.conf "$ROOT/etc/resolv.conf"

ARGS=(serve "/models/${MODEL_DIR#/content/models/}" --served-model-name "$NAME"
      --host 127.0.0.1 --port "$PORT"
      --trust-remote-code --enable-prefix-caching --max-model-len "$MAX_LEN" --disable-flashinfer-autotune
      --gpu-memory-utilization "$GPU_UTIL" --max-num-seqs "$MAX_SEQS"
      --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4)
if [ "$KV" != auto ]; then ARGS+=(--kv-cache-dtype "$KV" --attention-config.indexer_kv_dtype fp8); fi
if [ "$MTP" -gt 0 ]; then
  ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP,\"index_share_for_mtp_iteration\":true}")
fi
if [ "$VISION" = off ]; then ARGS+=(--limit-mm-per-prompt '{"image":0,"video":0}'); fi
# shellcheck disable=SC2206
[ -n "$EXTRA" ] && ARGS+=($EXTRA)

mapfile -t IMG_ENV < "$ROOT/.image_env"
IMG_ENV+=(HOME=/root HF_HOME=/root/.cache/huggingface HF_HUB_OFFLINE=1 VLLM_USE_RUST_FRONTEND="$RUST"
      VLLM_API_KEY="$(cat "$KEYFILE")" VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1)

# setsid, nohup, chroot, env and exec keep one PID, the server's own: it goes to $PIDFILE
setsid nohup chroot "$ROOT" /usr/bin/env -i "${IMG_ENV[@]}" /bin/bash -c 'cd /root && exec vllm "$@"' vllm "${ARGS[@]}" \
  > "$LOG" 2>&1 < /dev/null &
echo $! > "$PIDFILE"
echo "vLLM started (pid $!), model id \"$NAME\", port $PORT; log: $LOG"
echo "flags: ${ARGS[*]:2}"
