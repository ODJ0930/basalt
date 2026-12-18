#!/usr/bin/env python3
"""The call panel of the NInfer-all server, on your own computer.

    python3 colab/panel.py https://<the server's public address>     # the first time; the address is remembered
    python3 colab/panel.py                                           # afterwards

It serves colab/panel.html at http://127.0.0.1:8377/panel and passes the page's four reads (/stats, /metrics, /slots and
/panel/requests) on to the server with the API key added. Nothing is started, stopped or changed on the server: these are
the same GET requests any client with the key may send. A page opened from a file cannot read the server directly, because
the server answers no cross-origin requests; that is why this small relay exists.

The key is read from the 小网盘 (basalt/basalt_api_key.txt, as tunnel.sh stores it) or from --key-file, and is kept in
memory only. The address is kept in ~/.config/basalt/panel_url (mode 600), outside the repository. The relay listens on
127.0.0.1 and answers only requests addressed to that name, so another site open in the browser cannot read through it.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
REMEMBERED = Path("~/.config/basalt/panel_url").expanduser()
READS = {"/stats", "/metrics", "/slots", "/panel/requests"}
# what the page may do: read from where it came, and run its own inline script and style
PAGE_HEADERS = {"Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store", "X-Frame-Options": "DENY",
                "Referrer-Policy": "no-referrer",
                "Content-Security-Policy": "default-src 'none'; connect-src 'self'; script-src 'unsafe-inline'; "
                                           "style-src 'unsafe-inline'"}

ap = argparse.ArgumentParser(description="the call panel of the NInfer-all server, on your own computer")
ap.add_argument("url", nargs="?", help="the server's public address; remembered after the first time")
ap.add_argument("--port", type=int, default=8377)
ap.add_argument("--key-file", help="a file that holds the API key; default: read it from the 小网盘")
ap.add_argument("--no-open", action="store_true", help="do not open the browser")


def address(given):
    if given:
        url = given.rstrip("/")
        if not url.startswith(("http://", "https://")):
            url = "https://" + url
        REMEMBERED.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(REMEMBERED, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(url + "\n")
        return url
    try:
        return REMEMBERED.read_text().strip()
    except OSError:
        sys.exit("give the server's address once: python3 colab/panel.py https://<address>")


def api_key(key_file):
    if key_file:
        return Path(key_file).read_text().strip()
    sys.path.insert(0, str(HERE))
    import sdrive
    got = sdrive.read_bytes("basalt/basalt_api_key.txt")
    if not got:
        sys.exit("no basalt/basalt_api_key.txt on the 小网盘: pass --key-file")
    return got[0].decode().strip()


class Panel(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def answer(self, status, body, headers):
        self.send_response_only(status)
        for k, v in headers.items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def error(self, status, message):
        self.answer(status, json.dumps({"error": {"message": message}}).encode(),
                    {"Content-Type": "application/json", "Cache-Control": "no-store"})

    def do_GET(self):
        port = self.server.server_address[1]
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return self.error(403, "this panel answers only on 127.0.0.1")
        path = self.path.split("?")[0]
        if path in ("/", "/panel/"):
            return self.answer(302, b"", {"Location": "/panel"})
        if path == "/panel":
            return self.answer(200, (HERE / "panel.html").read_bytes(), PAGE_HEADERS)
        if path not in READS:
            return self.error(404, "not a part of the panel")
        # Cloudflare refuses Python's own User-Agent (error 1010)
        req = urllib.request.Request(URL + path, headers={"Authorization": "Bearer " + KEY, "User-Agent": "basalt-panel/1"})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                status, kind, body = r.status, r.headers.get("Content-Type", "application/octet-stream"), r.read()
        except urllib.error.HTTPError as e:
            if e.code == 401:
                return self.error(502, "the server refuses the API key this panel holds")
            status, kind, body = e.code, e.headers.get("Content-Type", "application/octet-stream"), e.read()
        except (OSError, ValueError) as e:
            return self.error(502, f"the server does not answer ({type(e).__name__})")
        self.answer(status, body, {"Content-Type": kind, "Cache-Control": "no-store"})


if __name__ == "__main__":
    args = ap.parse_args()
    URL = address(args.url)
    KEY = api_key(args.key_file)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Panel)
    server.daemon_threads = True
    page = f"http://127.0.0.1:{args.port}/panel"
    print(f"call panel: {page}  (Ctrl-C stops it; the server is not touched)", flush=True)
    if not args.no_open:
        webbrowser.open(page)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        sys.exit(0)
