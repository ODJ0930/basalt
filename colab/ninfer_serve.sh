#!/bin/bash
# Starts NInfer-all's server in the background, inside the root file system from ninfer_image.sh, on a .ninfer artifact under
# /content/models. OpenAI-compatible API on 127.0.0.1:$PORT with the key from /content/basalt_api_key.txt (the same key as the
# basalt and vLLM notebooks, so clients keep working); the log goes to /content/ninfer-server.log. Running it again restarts
# the server with the new settings. The settings are saved to /content/ninfer_serve.env, which keepalive.py uses to start a
# dead server again.
#
# With IMAGE_NOTES=on (the default while VISION is on) clients talk to image_notes_proxy.py on $PORT and the server itself
# listens on the next port: the proxy replaces the images of earlier turns with text, without which a conversation that
# holds an image reuses no prompt at all. `ninfer_serve.sh proxy` starts only the proxy again.
#
# Defaults are for Mistral 5 Nano (NemoChonk Nano 95B-A7B) on one RTX PRO 6000 Blackwell: every weight on the card, the
# model's own FP8 (E4M3) KV rows, two MTP drafts a round (the fastest in NInfer-all's measurements; drafts run while one
# request is active), the image encoder resident. See colab/DESIGN_NemoChonk_Nano_NInfer.md.
set -euo pipefail
ROOT=${ROOT:-/content/ninfer-root}
MODEL=${MODEL:?set MODEL to the .ninfer file under /content/models}
NAME=${NAME:-NemoChonk-Nano-95B-A7B-Uncensored}   # the model id clients send
PORT=${PORT:-8090}                # Colab itself listens on 8080
CONTEXT=${CONTEXT:-1048576}       # tokens per request, up to the model's 1,048,576. On a G4 with 4 requests: 88.8 GiB of the card used at 1,048,576, 68.5 GiB at 262,144
CONCURRENCY=${CONCURRENCY:-4}     # requests served at the same time
KV=${KV:-fp8}                     # fp8 = the model's own E4M3 rows (lossless); bf16 the same values in twice the bytes
DRAFTS=${DRAFTS:-2}               # MTP draft tokens a round, 1..3; 0 turns drafting off. G4 tok/s for 0/1/2 drafts: v2 artifact 143/178/192, v1 142/163/144-161
EXPERTS=${EXPERTS:-device}        # device: routed experts on the card; host: in pinned RAM; disk: read from the file
VISION=${VISION:-on}              # on: images accepted (3.1 GiB on the card); off: text only
MEDIA_URLS=${MEDIA_URLS:-0}       # largest image the server may fetch from an http(s) URL, e.g. 20M; 0: only inline images
IMAGE_NOTES=${IMAGE_NOTES:-on}    # on: image_notes_proxy.py in front (see above); off: clients reach the server directly
EXTRA=${EXTRA:-}                  # more ninfer-serve flags, space separated
KEYFILE=/content/basalt_api_key.txt
LOG=/content/ninfer-server.log
PIDFILE=/content/ninfer.pid
BIN=/opt/ninfer/multi
TEMPLATE=/opt/ninfer/chat_templates/mistral5.jinja
PROXY_PIDFILE=/content/ninfer_proxy.pid
PROXY_LOG=/content/ninfer-proxy.log
[ "$VISION" = on ] || IMAGE_NOTES=off
SERVER_PORT=$PORT
[ "$IMAGE_NOTES" = on ] && SERVER_PORT=$((PORT + 1))

# (re)starts the proxy on $PORT, or stops it when IMAGE_NOTES is off
proxy() {
  if [ -s "$PROXY_PIDFILE" ] && kill -0 "$(cat "$PROXY_PIDFILE")" 2>/dev/null; then
    kill -TERM "$(cat "$PROXY_PIDFILE")" 2>/dev/null || true
    for _ in $(seq 20); do kill -0 "$(cat "$PROXY_PIDFILE")" 2>/dev/null || break; sleep 0.5; done
  fi
  rm -f "$PROXY_PIDFILE"
  [ "$IMAGE_NOTES" = on ] || return 0
  setsid nohup python3 "$(dirname "$(readlink -f "$0")")/image_notes_proxy.py" --listen "$PORT" --upstream "$SERVER_PORT" \
    --server-log "$LOG" \
    >> "$PROXY_LOG" 2>&1 < /dev/null &
  echo $! > "$PROXY_PIDFILE"
  echo "image notes proxy started (pid $!): port $PORT -> $SERVER_PORT; log: $PROXY_LOG"
}
if [ "${1:-}" = proxy ]; then proxy; exit 0; fi

[ -s "$ROOT/.image" ] || { echo "no NInfer-all root in $ROOT: wait for ninfer_image.sh" >&2; exit 1; }
[ -s "$MODEL" ] || { echo "no artifact at $MODEL: wait for ninfer_model.py fetch" >&2; exit 1; }
case "$MODEL" in /content/models/*) ;; *) echo "MODEL must be under /content/models" >&2; exit 1 ;; esac
[ -s "$KEYFILE" ] || python3 -c "import secrets; print(secrets.token_urlsafe(24))" > "$KEYFILE"

cat > /content/ninfer_serve.env <<EOF
ROOT='$ROOT'
MODEL='$MODEL'
NAME='$NAME'
PORT='$PORT'
CONTEXT='$CONTEXT'
CONCURRENCY='$CONCURRENCY'
KV='$KV'
DRAFTS='$DRAFTS'
EXPERTS='$EXPERTS'
VISION='$VISION'
MEDIA_URLS='$MEDIA_URLS'
IMAGE_NOTES='$IMAGE_NOTES'
EXTRA='$EXTRA'
EOF

# a restart: stop the running server, then anything still running inside the root, and wait for the card's memory to be free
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
  # shellcheck disable=SC2086
  kill -TERM $left 2>/dev/null || true; sleep 5
  left=$(in_root)
  # shellcheck disable=SC2086
  [ -n "$left" ] && kill -KILL $left 2>/dev/null || true
fi
for _ in $(seq 60); do
  [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && break
  sleep 1
done

# the root sees the host's processes, devices (GPU, /dev/shm), the models and the device-profile cache
bind() {   # bind SRC DST [mount options]
  local src=$1 dst=$ROOT$2; shift 2
  mkdir -p "$dst"
  mountpoint -q "$dst" || mount "$@" "$src" "$dst"
}
mkdir -p /content/ninfer-cache
bind /proc /proc --rbind   # not `-t proc`: Colab's container may not mount a new proc
bind /sys /sys --rbind
bind /dev /dev --rbind
bind /content/models /models --bind
bind /content/ninfer-cache /cache --bind
cp --remove-destination /etc/resolv.conf "$ROOT/etc/resolv.conf"

# The options go into a launch file, the API key with them, so that the key is not on the command line (ps shows that).
CONF_DIR=$ROOT/run/ninfer
CONF=$CONF_DIR/serve.ini
mkdir -p "$CONF_DIR"
( umask 077
  {
    echo "; written by ninfer_serve.sh"
    echo "model = /models/${MODEL#/content/models/}"
    echo "model-id = $NAME"
    echo "host = 127.0.0.1"
    echo "port = $SERVER_PORT"
    echo "api-key = $(cat "$KEYFILE")"
    echo "max-context = $CONTEXT"
    echo "max-concurrency = $CONCURRENCY"
    echo "expert-residency = $EXPERTS"
    [ "$EXPERTS" = device ] && echo "embedding-residency = device"
    echo "kv-dtype = $KV"
    if [ "$DRAFTS" -gt 0 ]; then
      echo "spec = mtp"
      echo "draft-tokens = $DRAFTS"
    else
      echo "spec = none"
    fi
    if [ "$VISION" = on ]; then
      echo "vision = true"
      [ "$EXPERTS" = device ] && echo "vision-residency = resident"
      [ "$MEDIA_URLS" != 0 ] && echo "media-urls = $MEDIA_URLS"
    fi
    # the published artifacts' own template predates tool calls
    [ -s "$ROOT$TEMPLATE" ] && echo "chat-template = $TEMPLATE"
    true
  } > "$CONF" )
chmod 600 "$CONF"

# shellcheck disable=SC2206
ARGS=($EXTRA)
# setsid, nohup, chroot, env and exec keep one PID, the server's own: it goes to $PIDFILE. `ulimit -l` lets the engine pin
# host memory (host experts, mapped embedding).
setsid nohup chroot "$ROOT" /usr/bin/env -i \
  PATH=/usr/local/nvidia/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root \
  LD_LIBRARY_PATH=/usr/local/nvidia/lib64 NINFER_DEVICE_PROFILES=/cache/device-profiles.json \
  /bin/bash -c 'ulimit -l unlimited 2>/dev/null; cd /models && exec "$0" --config /run/ninfer/serve.ini "$@"' \
  "$BIN/ninfer-serve" "${ARGS[@]}" > "$LOG" 2>&1 < /dev/null &
echo $! > "$PIDFILE"
echo "NInfer-all started (pid $!), model id \"$NAME\", port $SERVER_PORT; log: $LOG"
proxy
grep -v "^api-key" "$CONF" | sed 's/^/  /'
[ -n "$EXTRA" ] && echo "  extra flags: $EXTRA"
true
