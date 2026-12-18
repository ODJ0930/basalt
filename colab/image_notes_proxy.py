#!/usr/bin/env python3
"""A local proxy in front of NInfer-all that keeps images out of the conversation history, so that prompts are reused.

    python3 colab/image_notes_proxy.py --listen 8090 --upstream 8091

Why: with Mistral 5 Nano, NInfer-all reuses no part of a prompt that holds an image (its issue #971), so one screenshot in an
agent session makes every later request compute the whole history again (9 s for 100,000 tokens on a G4).

What it does to a chat completion request (`messages` with `image_url` parts); every other request and all responses pass
through unchanged, streamed as they arrive:
  - An image after the last assistant message is new: the model has not answered it yet, so it stays as it is. In the
    background the proxy asks the model for a description of it (the "note") and keeps that by the image's SHA-256.
  - An image before the last assistant message is old: it is replaced with a text part holding its note. The prompt is then
    text only, the same text every time, and the server reuses it.
So the model sees each image itself once, for its first answer, and the note from then on. The request that carries the new
image is still computed in full.

The notes are kept in --notes (JSON, mode 600), so the same image gives the same text after a restart. The API key is the
client's own: the proxy forwards the Authorization header, also for the note requests, and holds no key itself.

It also serves the call panel: GET /panel is colab/panel.html, and GET /panel/requests gives the request records of the
server's log (--server-log) to a client whose API key the server accepts.
"""
import argparse
import hashlib
import http.client
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--listen", type=int, default=8090)
ap.add_argument("--upstream", type=int, default=8091)
ap.add_argument("--notes", default="/content/image_notes.json")
ap.add_argument("--note-tokens", type=int, default=900, help="the most tokens a note may take")
ap.add_argument("--server-log", default="/content/ninfer-server.log", help="the server's log, for the panel's request list")
args = ap.parse_args()

# headers that describe one connection, not the message: never copied to the other side
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "transfer-encoding",
       "upgrade", "content-length", "host", "expect"}
ASK = ("Describe this image for a reader who cannot see it and will have to work from your description alone. "
       "Copy all visible text exactly, including numbers, names and code; then describe the layout, the parts and their "
       "states, colors and anything unusual. Give the description only, with no introduction.")
NOTE = "[Image removed from the conversation history. Description written when it was shown:\n{}\n]"
NO_NOTE = "[Image removed from the conversation history; no description of it is available.]"
MAX_TRIES = 2          # note requests per image before the proxy settles for NO_NOTE
PANEL = Path(__file__).resolve().with_name("panel.html")
# what the panel page may do: read from where it came, and run its own inline script and style
PANEL_HEADERS = {"Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store", "X-Frame-Options": "DENY",
                 "Referrer-Policy": "no-referrer",
                 "Content-Security-Policy": "default-src 'none'; connect-src 'self'; script-src 'unsafe-inline'; "
                                            "style-src 'unsafe-inline'"}


def log(text):
    print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)


class Notes:
    """Image SHA-256 -> its note. One request per image at a time; a note, once given out, never changes."""

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.busy = {}       # digest -> a lock held while its note is being written
        self.failed = {}     # digest -> failed note requests
        try:
            self.notes = json.loads(self.path.read_text())
        except (OSError, ValueError):
            self.notes = {}

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(self.notes, f, ensure_ascii=False)
        os.replace(tmp, self.path)

    def text(self, url, model, auth):
        """The text that stands for the image at `url` (a data: or http(s) URL); asks the model the first time."""
        digest = hashlib.sha256(url.encode()).hexdigest()
        with self.lock:
            if digest in self.notes:
                return NOTE.format(self.notes[digest])
            if self.failed.get(digest, 0) >= MAX_TRIES:
                return NO_NOTE
            one = self.busy.setdefault(digest, threading.Lock())
        with one:
            with self.lock:
                if digest in self.notes:   # another request wrote it while this one waited
                    return NOTE.format(self.notes[digest])
            started = time.time()
            note = describe(url, model, auth)
            with self.lock:
                if note:
                    self.notes[digest] = note
                    self.save()
                    log(f"note for image {digest[:12]}: {len(note)} characters in {time.time() - started:.1f} s")
                    return NOTE.format(note)
                self.failed[digest] = self.failed.get(digest, 0) + 1
                return NO_NOTE

    def start(self, url, model, auth):
        """Write the note of a new image in the background, so that it is there when the image has become old."""
        digest = hashlib.sha256(url.encode()).hexdigest()
        with self.lock:
            if digest in self.notes or digest in self.busy or self.failed.get(digest, 0) >= MAX_TRIES:
                return
        threading.Thread(target=self.text, args=(url, model, auth), daemon=True).start()


def describe(url, model, auth):
    """Asks the model behind the proxy to describe one image; None when that fails."""
    body = {"model": model, "max_tokens": args.note_tokens, "reasoning_effort": "low", "temperature": 0.2,
            "messages": [{"role": "user", "content": [{"type": "text", "text": ASK},
                                                      {"type": "image_url", "image_url": {"url": url}}]}]}
    headers = {"Content-Type": "application/json"}
    if auth:
        headers["Authorization"] = auth
    conn = http.client.HTTPConnection("127.0.0.1", args.upstream, timeout=300)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(), headers)
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status != 200:
            log(f"note request refused: HTTP {resp.status}")
            return None
        choice = json.loads(raw)["choices"][0]
        note = (choice["message"].get("content") or "").strip()
        if note and choice.get("finish_reason") == "length":
            note += " […]"
        return note or None
    except (OSError, ValueError, KeyError, IndexError, http.client.HTTPException) as e:
        log(f"note request failed: {type(e).__name__}")
        return None
    finally:
        conn.close()


def image_url(part):
    """The URL of an OpenAI `image_url` content part, else None."""
    if not isinstance(part, dict) or part.get("type") != "image_url":
        return None
    value = part.get("image_url")
    url = value.get("url") if isinstance(value, dict) else value
    return url if isinstance(url, str) and url else None


def rewrite(raw, auth):
    """The request body with its old images replaced by their notes; `raw` itself when there is nothing to replace."""
    try:
        data = json.loads(raw)
    except ValueError:
        return raw
    messages = data.get("messages") if isinstance(data, dict) else None
    if not isinstance(messages, list):
        return raw
    model = data.get("model")
    last_answer = max((i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "assistant"), default=-1)
    replaced = kept = 0
    for i, message in enumerate(messages):
        parts = message.get("content") if isinstance(message, dict) else None
        if not isinstance(parts, list):
            continue
        for j, part in enumerate(parts):
            url = image_url(part)
            if url is None:
                continue
            if i > last_answer:
                NOTES.start(url, model, auth)
                kept += 1
            else:
                parts[j] = {"type": "text", "text": NOTES.text(url, model, auth)}
                replaced += 1
    if replaced or kept:
        log(f"{len(messages)} messages: {replaced} old image(s) replaced by notes, {kept} new image(s) passed on")
    # member order is kept, which the server's prompt reuse needs; only a changed body is written out again
    return json.dumps(data, ensure_ascii=False).encode() if replaced else raw


def request_records(limit=400, span=4 << 20):
    """The last `limit` request records ("req#N started | …", "req#N done | …") in the end of the server's log. The server
    writes no prompt, no generated text and no credential into them."""
    try:
        with open(args.server_log, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - span))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    return [line for line in text.splitlines() if " req#" in line][-limit:]


def key_status(auth):
    """What the server answers to a read with the client's API key: 200 when it accepts the key."""
    conn = http.client.HTTPConnection("127.0.0.1", args.upstream, timeout=20)
    try:
        conn.request("GET", "/v1/models", headers={"Authorization": auth} if auth else {})
        resp = conn.getresponse()
        resp.read()
        return resp.status
    except (OSError, http.client.HTTPException):
        return 502
    finally:
        conn.close()


class Proxy(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def body(self):
        if "chunked" in self.headers.get("Transfer-Encoding", "").lower():
            out = b""
            while True:
                size = int(self.rfile.readline().split(b";")[0].strip() or b"0", 16)
                if size == 0:
                    while self.rfile.readline().strip():   # trailers
                        pass
                    return out
                out += self.rfile.read(size)
                self.rfile.readline()
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length else b""

    def forward(self):
        try:
            body = self.body()
        except (OSError, ValueError):
            self.close_connection = True
            return
        path = self.path.split("?")[0]
        if self.command == "GET" and path.rstrip("/") == "/panel":
            try:
                return self.plain(200, PANEL.read_bytes(), PANEL_HEADERS)
            except OSError:
                return self.plain(404, {"error": {"message": "panel.html is not next to the proxy", "type": "not_found"}})
        if self.command == "GET" and path == "/panel/requests":
            status = key_status(self.headers.get("Authorization"))
            if status != 200:
                return self.plain(status if status in (401, 503) else 502,
                                  {"error": {"message": "the model server did not accept this read", "type": "refused"}})
            return self.plain(200, {"lines": request_records()})
        if self.command == "POST" and path.rstrip("/").endswith("/chat/completions") and b"image_url" in body:
            body = rewrite(body, self.headers.get("Authorization"))
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        conn = http.client.HTTPConnection("127.0.0.1", args.upstream, timeout=3600)
        try:
            try:
                conn.request(self.command, self.path, body or None, headers)
                resp = conn.getresponse()
            except (OSError, http.client.HTTPException):
                return self.plain(502, {"error": {"message": "the model server does not answer (it may be starting)",
                                                  "type": "upstream_unavailable"}})
            no_body = self.command == "HEAD" or resp.status in (204, 304) or 100 <= resp.status < 200
            length = resp.getheader("Content-Length")
            chunked = not no_body and length is None and self.request_version != "HTTP/1.0"
            self.send_response_only(resp.status, resp.reason)
            for k, v in resp.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            if length is not None:
                self.send_header("Content-Length", length)
            elif chunked:
                self.send_header("Transfer-Encoding", "chunked")
            elif not no_body:
                self.close_connection = True
                self.send_header("Connection", "close")
            self.end_headers()
            if no_body:
                return
            try:
                while True:
                    data = resp.read1(65536)   # what has arrived, so a stream is passed on token by token
                    if not data:
                        break
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data) if chunked else data)
                    self.wfile.flush()
                if chunked:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
            except (OSError, http.client.HTTPException):
                # the client left (closing `conn` below makes the server stop generating) or the server broke off
                self.close_connection = True
        finally:
            conn.close()

    def plain(self, status, obj, headers=None):
        """An answer of the proxy's own: `obj` as JSON, or bytes with their own `headers`."""
        data = obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response_only(status)
        for k, v in (headers or {"Content-Type": "application/json", "Cache-Control": "no-store"}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_HEAD = forward


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64

    def handle_error(self, request, client_address):
        error = sys.exc_info()[1]
        if not isinstance(error, (ConnectionError, TimeoutError)):   # a client that left is not worth a traceback
            log(f"request failed: {type(error).__name__}: {error}")


if __name__ == "__main__":
    NOTES = Notes(args.notes)
    log(f"image notes proxy: 127.0.0.1:{args.listen} -> 127.0.0.1:{args.upstream}, {len(NOTES.notes)} notes in {args.notes}")
    try:
        Server(("127.0.0.1", args.listen), Proxy).serve_forever()
    except KeyboardInterrupt:
        sys.exit(0)
