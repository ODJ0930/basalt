"""Acceptance checks for the NemoChonk Nano server (colab/DESIGN_NemoChonk_Nano_NInfer.md, section 8): thinking levels,
a tool call, an image, and the summed speed of several requests at once. Standard library only.

    python3 colab/ninfer_check.py [--url http://127.0.0.1:8090] [--parallel 4] [--no-vision]

Prints one line per check and a summary; exits 1 when a check failed. The answers are printed, so a look at them tells more
than the PASS/FAIL marks, which test only the shape of each response.
"""
import argparse
import base64
import json
import struct
import threading
import time
import urllib.error
import urllib.request
import zlib

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8090")
ap.add_argument("--parallel", type=int, default=4)
ap.add_argument("--no-vision", action="store_true")
args = ap.parse_args()

KEY = open("/content/basalt_api_key.txt").read().strip()
AUTH = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
results = []


def call(path, body=None, timeout=600):
    req = urllib.request.Request(args.url + path, json.dumps(body).encode() if body is not None else None, AUTH)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode("utf-8", "replace")[:500]}


def chat(messages, **extra):
    t = time.time()
    status, data = call("/v1/chat/completions", {"model": MODEL, "messages": messages, **extra})
    msg = (data.get("choices") or [{}])[0].get("message", {}) if status == 200 else {}
    return status, data, msg, time.time() - t


def record(name, ok, detail):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def short(text, n=160):
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[:n] + "…"


def png(width, height, rgb):
    """A one-colour PNG."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    raw = (b"\x00" + bytes(rgb) * width) * height
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


status, models = call("/v1/models")
if status != 200:
    raise SystemExit(f"/v1/models answered {status}: {models}")
MODEL = models["data"][0]["id"]
print(f"model: {MODEL}\n")

# 1. thinking levels
for effort in ("low", "high", "max"):
    status, data, msg, dt = chat([{"role": "user", "content": "A farmer has 17 sheep and all but 9 run away. How many are left? "
                                   "Answer with the number."}], reasoning_effort=effort, max_tokens=2000)
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    usage = data.get("usage") or {}
    record(f"reasoning_effort={effort}", status == 200 and "9" in (msg.get("content") or ""),
           f"HTTP {status}, {dt:.1f} s, {usage.get('completion_tokens', '?')} tokens, reasoning {len(reasoning)} chars, "
           f"answer: {short(msg.get('content') or data.get('error'))}")

# 2. a tool call
tools = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
status, data, msg, dt = chat([{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}],
                             tools=tools, reasoning_effort="low", max_tokens=1000)
calls = msg.get("tool_calls") or []
try:
    city = json.loads(calls[0]["function"]["arguments"]).get("city", "")
except Exception:
    city = ""
record("tool call", status == 200 and bool(calls) and calls[0]["function"]["name"] == "get_weather" and "paris" in city.lower(),
       f"HTTP {status}, {dt:.1f} s, tool_calls: {short(json.dumps(calls, ensure_ascii=False)) if calls else 'none'}"
       + ("" if calls else f", content: {short(msg.get('content') or data.get('error'))}"))

# 3. an image
if not args.no_vision:
    url = "data:image/png;base64," + base64.b64encode(png(128, 128, (220, 20, 20))).decode()
    status, data, msg, dt = chat([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "What colour fills this image? Answer with one word."}]}],
        reasoning_effort="low", max_tokens=500)
    record("image", status == 200 and "red" in (msg.get("content") or "").lower(),
           f"HTTP {status}, {dt:.1f} s, answer: {short(msg.get('content') or data.get('error'))}")

# 4. several requests at once
topics = ["the history of the bicycle", "how tides work", "a recipe for tomato soup", "binary search in Python",
          "the rules of chess", "why the sky is blue", "how a refrigerator works", "the water cycle"]
out = [None] * args.parallel


def one(i):
    status, data, msg, dt = chat([{"role": "user", "content": f"Write about 250 words on {topics[i % len(topics)]}."}],
                                 reasoning_effort="low", max_tokens=400)
    out[i] = (status, (data.get("usage") or {}).get("completion_tokens", 0), dt)


for n in sorted({1, args.parallel}):
    threads = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    start = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.time() - start
    done = out[:n]
    tokens = sum(d[1] for d in done)
    record(f"{n} request{'s' if n > 1 else ''} at once", all(d[0] == 200 for d in done) and tokens > 0,
           f"{tokens} tokens in {wall:.1f} s = {tokens / wall:.0f} tok/s summed (prompt time included), "
           f"HTTP {sorted({d[0] for d in done})}")

print(f"\n{sum(results)}/{len(results)} checks passed")
raise SystemExit(0 if all(results) else 1)
