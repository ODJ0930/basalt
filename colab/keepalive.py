"""Keeps a Colab runtime busy and the LLM server (basalt, vLLM from vllm_serve.sh, or NInfer-all from ninfer_serve.sh) and the
tunnel up. Run it as the notebook's last cell and leave it running:

    !python3 /content/basalt/colab/keepalive.py

A running cell is what keeps Colab from treating the runtime as idle. Every minute it checks the server and, when a tunnel was
opened (/content/basalt_public_url.txt), the public URL: a server that exited is started again from the same config and key,
and a tunnel that stopped answering is reopened (a quick tunnel gets a NEW URL, printed here). Ctrl+C / the stop button ends
only this watcher; the server and tunnel keep running.
"""
import json
import subprocess
import time
import urllib.request
from datetime import datetime
from pathlib import Path

URL_FILE = Path("/content/basalt_public_url.txt")
# vllm_serve.sh and ninfer_serve.sh save their settings to an env file and the server's PID to a pid file; the engine whose
# settings were written last is the one this VM serves. Without either file it is basalt.
ENGINES = {"vllm": ("/content/vllm_serve.env", "/content/vllm.pid", "/content/vllm-server.log", "vllm_serve.sh"),
           "ninfer": ("/content/ninfer_serve.env", "/content/ninfer.pid", "/content/ninfer-server.log", "ninfer_serve.sh")}
ENGINE = max((e for e in ENGINES if Path(ENGINES[e][0]).exists()),
             key=lambda e: Path(ENGINES[e][0]).stat().st_mtime, default="basalt")
if ENGINE != "basalt":
    ENV_FILE, PID_FILE, SERVER_LOG, SCRIPT = ENGINES[ENGINE]
    START = f"set -a; . {ENV_FILE}; set +a; bash /content/basalt/colab/{SCRIPT}"
else:
    SERVER_LOG = "/content/basalt-server.log"
    START = ('cd /content/basalt && setsid nohup bin/basalt serve --config /content/basalt_config.json '
             '--api-key "$(cat /content/basalt_api_key.txt)" > /content/basalt-server.log 2>&1 < /dev/null &')
MAX_RESTARTS = 3          # per hour, so a server that crashes on start does not loop
# ninfer_serve.sh may put image_notes_proxy.py in front of the server; its PID file is there while it should be running
PROXY_PID = Path("/content/ninfer_proxy.pid")
PROXY_START = "set -a; . /content/ninfer_serve.env; set +a; bash /content/basalt/colab/ninfer_serve.sh proxy"


def get(url):
    """GET with the API key: a server may ask for it on /health too."""
    try:
        key = Path("/content/basalt_api_key.txt").read_text().strip()
    except OSError:
        key = ""
    # Cloudflare answers urllib's own User-Agent with 403 (error 1010), which read as a dead tunnel and reopened it every 3 minutes
    headers = {"User-Agent": "basalt-keepalive/1"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=15)


def now():
    return datetime.now().strftime("%H:%M")


def running(pattern):
    return subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode == 0


def server_running():
    if ENGINE == "basalt":
        return running("[s]erve.server")
    try:   # the serve script keeps the server's PID
        return Path(f"/proc/{int(Path(PID_FILE).read_text())}").exists()
    except Exception:
        return False


def loaded():
    try:
        with get("http://127.0.0.1:8090/health") as r:
            return bool(json.load(r).get("loaded")) if ENGINE == "basalt" else r.status == 200
    except Exception:
        return False


def answers(url):
    try:
        with get(url + "/health") as r:
            return r.status == 200
    except Exception:
        return False


restarts = []
tunnel_misses = 0
print(f"{now()} keepalive on ({ENGINE}): checks every minute, a status line every 10 minutes", flush=True)
try:
    for minute in range(10 ** 9):
        if not server_running():
            restarts = [t for t in restarts if time.time() - t < 3600]
            if len(restarts) < MAX_RESTARTS:
                print(f"\n{now()} the server is gone; starting it again (log: {SERVER_LOG})", flush=True)
                subprocess.run(["bash", "-c", START])
                restarts.append(time.time())
            elif minute % 10 == 0:
                print(f"\n{now()} the server keeps exiting; not restarting. See: tail -50 {SERVER_LOG}", flush=True)
        if ENGINE == "ninfer" and PROXY_PID.exists() and server_running():
            try:
                proxy_up = Path(f"/proc/{int(PROXY_PID.read_text())}").exists()
            except Exception:
                proxy_up = False
            if not proxy_up:
                print(f"\n{now()} the image notes proxy is gone; starting it again", flush=True)
                subprocess.run(["bash", "-c", PROXY_START], capture_output=True)
        if URL_FILE.exists():
            if running("[c]loudflared tunnel") and answers(URL_FILE.read_text().strip()):
                tunnel_misses = 0
            else:
                tunnel_misses += 1
                if tunnel_misses >= 3:   # three minutes without an answer: reopen
                    print(f"\n{now()} the tunnel stopped answering; reopening it", flush=True)
                    subprocess.run(["bash", "/content/basalt/colab/tunnel.sh"], capture_output=True)
                    if URL_FILE.exists():
                        print(f"{now()} NEW web panel URL: {URL_FILE.read_text().strip()}/  (same API key)", flush=True)
                    tunnel_misses = 0
        if minute % 10 == 0:
            server = "loaded" if loaded() else ("starting" if server_running() else "down")
            tunnel = URL_FILE.read_text().strip() if URL_FILE.exists() else "none"
            print(f"{now()} server {server}, tunnel {tunnel}", flush=True)
        time.sleep(60)
except KeyboardInterrupt:
    try:   # Colab's stop button may interrupt twice
        print("\nkeepalive stopped (the server and tunnel keep running)", flush=True)
    except KeyboardInterrupt:
        pass
