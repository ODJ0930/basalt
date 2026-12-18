"""Fetches a NemoChonk Nano .ninfer artifact (one file) onto the VM disk and keeps a copy on the 小网盘 file server.

    python3 ninfer_model.py fetch [--weights auto|v2|v1|base] [--dir /content/models] [--no-sdrive] [--verify]
    python3 ninfer_model.py save  [--weights v2|v1|base]     [--dir /content/models]

Weights:
  v1    WaveCut's published artifact of OpenUncensored's first weights (pl2_8_35_s1.0): Hugging Face or the file server.
  v2    our own conversion of OpenUncensored's v2 weights (ninfer_convert.sh): the VM disk or the file server only.
  base  WaveCut's artifact of Mistral's own Nano Preview (not uncensored): for comparison.
  auto  v2 when the VM disk or the file server has it, else v1.

`fetch` writes the artifact's path to /content/ninfer_model.path and where it came from ("local", "sdrive" or "hf") to
/content/ninfer_model.source, then prints FETCH_DONE. A Hugging Face download goes through aria2 (8 ranged connections,
resumable: Hugging Face rate-limits large downloads even with a token) at a pinned revision and is checked against the
published SHA-256. On the file server an artifact is NAME plus NAME.meta.json (size, sha256), the latter uploaded last, so an
interrupted upload is never taken for a complete copy. `save` uploads the local artifact that way and prints SAVE_DONE.
Set HF_TOKEN (or save one to /content/hf_token) for a higher rate limit.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sdrive  # noqa: E402

SDRIVE_DIR = "models/ninfer"
STATE = Path(os.environ.get("NINFER_STATE_DIR", "/content"))   # where fetch leaves ninfer_model.path and .source
ARTIFACTS = {
    "v1": {
        "file": "NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-ninferall-v4.ninfer",
        "repo": "WaveCut/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-NInfer-all",
        "revision": "1a7bf2ac4eacbc970157424d4d5d6382d101bcad",
        "size": 63301177606,
        "sha256": "1b2ef4e35964b5c6cd33e3a7506e1c49ef1d564267c79a10cca63a23fb92939d",
    },
    "v2": {   # made by ninfer_convert.sh; size and sha256 come from its .meta.json
        "file": "NemoChonk-Nano-95B-A7B-Uncensored-v2-MXFP4-ninferall-v4.ninfer",
    },
    "base": {
        "file": "NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer",
        "repo": "WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all",
        "revision": "7c3b5105175baf0baac7d33f9a2452de9808f1dc",
        "size": 62048888064,
        "sha256": "06a4c23e2bcc795ef43c30f51a374a99ffd536a4a9190b25999b9b7b05c73098",
    },
}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def hf_token():
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok and Path("/content/hf_token").exists():
        tok = Path("/content/hf_token").read_text().strip()
    return tok


def sha256_of(path):
    h = hashlib.sha256()
    done, size, last = 0, path.stat().st_size, time.time()
    with open(path, "rb") as f:
        while chunk := f.read(64 << 20):
            h.update(chunk)
            done += len(chunk)
            if time.time() - last > 60:
                log(f"sha256: {done / size:.0%}")
                last = time.time()
    return h.hexdigest()


def read_meta(path):
    """The local .meta.json of an artifact: {"size", "sha256", ...}, or None."""
    meta = Path(f"{path}.meta.json")
    try:
        return json.loads(meta.read_text())
    except Exception:
        return None


def write_meta(path, **extra):
    """Hashes the artifact and writes its .meta.json; returns the meta."""
    log(f"hashing {path.name} ({path.stat().st_size / 2**30:.2f} GiB)")
    meta = {"file": path.name, "size": path.stat().st_size, "sha256": sha256_of(path), **extra}
    Path(f"{path}.meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def local_ok(path, spec):
    """A complete local artifact: of the published size, or (v2) of the size its meta records; no aria2 or part file left."""
    if not path.exists() or Path(f"{path}.aria2").exists():
        return False
    size = spec.get("size") or (read_meta(path) or {}).get("size")
    return size is not None and path.stat().st_size == size


def sdrive_catalog(use):
    if not use:
        return None
    try:
        return sdrive.catalog(SDRIVE_DIR)
    except Exception as e:
        log(f"file server not used ({e})")
        return None


def on_sdrive(cat, spec):
    return bool(cat) and f"{SDRIVE_DIR}/{spec['file']}" in cat and f"{SDRIVE_DIR}/{spec['file']}.meta.json" in cat


def fetch_sdrive(cat, spec, path):
    remote = f"{SDRIVE_DIR}/{spec['file']}"
    sdrive.get(f"{remote}.meta.json", f"{path}.meta.json", cat, force=True)
    meta = read_meta(path)
    log(f"file server copy found: {remote} ({meta['size'] / 2**30:.2f} GiB)")
    os.environ.setdefault("SDRIVE_WORKERS", "6")
    sdrive.get(remote, str(path), cat)
    if path.stat().st_size != meta["size"]:
        raise SystemExit(f"{path} has {path.stat().st_size} bytes, the file server's meta says {meta['size']}: "
                         "delete it and run again")


def fetch_hf(spec, path):
    if subprocess.run(["which", "aria2c"], capture_output=True).returncode != 0:
        subprocess.run("flock /tmp/basalt-apt.lock apt-get -qq install -y aria2 > /dev/null", shell=True, check=True)
    url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{spec['file']}"
    auth = [f"--header=Authorization: Bearer {hf_token()}"] if hf_token() else []
    log(f"{spec['repo']}: {spec['file']}, {spec['size'] / 1e9:.1f} GB, token: {'yes' if auth else 'no (anonymous)'}")
    for attempt in range(1, 31):
        r = subprocess.run(["aria2c", "-c", "-x", "8", "-s", "8", "-k", "64M", "--file-allocation=none",
                            "--console-log-level=warn", "--summary-interval=60", "--max-tries=0", "--retry-wait=20",
                            "--auto-file-renaming=false", "--allow-overwrite=true", *auth,
                            "-d", str(path.parent), "-o", path.name, url])
        if r.returncode == 0 and local_ok(path, spec):
            break
        log(f"attempt {attempt} stopped; resuming in 30 s")
        time.sleep(30)
    else:
        raise SystemExit("download incomplete")
    meta = write_meta(path, repo=spec["repo"], revision=spec["revision"])
    if meta["sha256"] != spec["sha256"]:
        raise SystemExit(f"{path}: sha256 {meta['sha256']} is not the published {spec['sha256']}: delete it and run again")
    log("sha256 matches the published one")


def cmd_fetch(a):
    root = Path(a.dir)
    root.mkdir(parents=True, exist_ok=True)
    cat = sdrive_catalog(not a.no_sdrive)
    which = a.weights
    if which == "auto":
        v2 = ARTIFACTS["v2"]
        which = "v2" if local_ok(root / v2["file"], v2) or on_sdrive(cat, v2) else "v1"
        log(f"auto: {which}")
    spec = ARTIFACTS[which]
    path = root / spec["file"]
    if local_ok(path, spec):
        log(f"already on the VM disk: {path}")
        source = "local"
    elif on_sdrive(cat, spec):
        fetch_sdrive(cat, spec, path)
        source = "sdrive"
    elif "repo" in spec:
        fetch_hf(spec, path)
        source = "hf"
    else:
        raise SystemExit(f"{which} is neither on the VM disk nor on the file server: make it with ninfer_convert.sh")
    if a.verify and source != "hf":
        meta = read_meta(path) or {}
        want = spec.get("sha256") or meta.get("sha256")
        got = sha256_of(path)
        if not want or got != want:
            raise SystemExit(f"{path}: sha256 {got}, expected {want}")
        log("sha256 verified")
    (STATE / "ninfer_model.path").write_text(str(path) + "\n")
    (STATE / "ninfer_model.source").write_text(source + "\n")
    log(f"{which}: {path} ({path.stat().st_size / 2**30:.2f} GiB, from {source})")
    print("FETCH_DONE", flush=True)


def cmd_save(a):
    if a.weights == "auto":
        raise SystemExit("save needs --weights v2, v1 or base")
    spec = ARTIFACTS[a.weights]
    path = Path(a.dir) / spec["file"]
    if not local_ok(path, spec):
        raise SystemExit(f"no complete {path}; not uploading")
    meta = read_meta(path) or write_meta(path)
    if meta["size"] != path.stat().st_size:
        raise SystemExit(f"{path}.meta.json does not match the file; delete it and run again")
    remote = f"{SDRIVE_DIR}/{spec['file']}"
    cat = sdrive.catalog(SDRIVE_DIR)
    sdrive.put(str(path), remote, cat)
    cat = sdrive.catalog(SDRIVE_DIR)
    if (cat.get(remote) or {}).get("size") != meta["size"]:
        raise SystemExit(f"{remote} did not reach the file server whole: run again to resume")
    sdrive.put(f"{path}.meta.json", f"{remote}.meta.json", cat, overwrite=True)
    log(f"uploaded {remote} ({meta['size'] / 2**30:.2f} GiB)")
    print("SAVE_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fetch", "save"):
        s = sub.add_parser(name)
        s.add_argument("--weights", choices=["auto", "v2", "v1", "base"], default="auto")
        s.add_argument("--dir", default="/content/models")
        if name == "fetch":
            s.add_argument("--no-sdrive", action="store_true", help="skip the file server")
            s.add_argument("--verify", action="store_true", help="also hash a local or file-server copy")
    args = ap.parse_args()
    {"fetch": cmd_fetch, "save": cmd_save}[args.cmd](args)
