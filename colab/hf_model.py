"""Fetches a Hugging Face checkpoint (a folder of safetensors shards) onto the VM disk, and keeps a copy on the 小网盘 file server.

    python3 hf_model.py fetch REPO DEST [--sdrive PREFIX] [--revision REV]   # from the file server when a complete copy is
                                                                             # there, else Hugging Face (REV: a commit or branch)
    python3 hf_model.py save DEST PREFIX                      # upload DEST to the file server, then its manifest

Hugging Face downloads go through aria2 (several files at once, 8 ranged connections each, resumable): Hugging Face rate-limits
large downloads (HTTP 429) even with a token, and aria2 keeps what it has and continues where `hf download` would restart a file.
Set HF_TOKEN (or save one to /content/hf_token) for a higher rate limit.

The manifest (file name -> size) is written next to DEST as DEST.files.json and uploaded as PREFIX.files.json only after every
file is on the file server, so a copy whose upload was interrupted is never taken for a complete one.
Prints FETCH_DONE / SAVE_DONE on success.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sdrive  # noqa: E402

SKIP = {".gitattributes", "edit.safetensors"}   # edit.safetensors: the abliteration's own directions, not model weights


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def hf_token():
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok and Path("/content/hf_token").exists():
        tok = Path("/content/hf_token").read_text().strip()
    return tok


def hf_listing(repo, revision="main"):
    """{path: size} of every file in the repo at a revision (a branch or a commit)."""
    headers = {"Authorization": f"Bearer {hf_token()}"} if hf_token() else {}
    url = f"https://huggingface.co/api/models/{repo}/tree/{revision}?recursive=1"
    for i in range(10):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                tree = json.load(r)
            return {f["path"]: f["size"] for f in tree
                    if f.get("type") == "file" and os.path.basename(f["path"]) not in SKIP}
        except Exception as e:
            log(f"listing {repo} failed ({e}); retrying in 30 s")
            time.sleep(30)
    raise SystemExit(f"could not list {repo}")


def missing(dest, files):
    return [p for p, size in files.items()
            if not (dest / p).exists() or (dest / p).stat().st_size != size or Path(f"{dest / p}.aria2").exists()]


def fetch_hf(repo, dest, files, revision="main"):
    if subprocess.run(["which", "aria2c"], capture_output=True).returncode != 0:
        subprocess.run("flock /tmp/basalt-apt.lock apt-get -qq install -y aria2 > /dev/null", shell=True, check=True)
    total = sum(files.values())
    log(f"{repo}@{revision}: {len(files)} files, {total / 1e9:.1f} GB")
    for attempt in range(1, 31):
        todo = missing(dest, files)
        if not todo:
            return
        lst = dest.parent / f".{dest.name}.aria2-input"
        lst.write_text("".join(f"https://huggingface.co/{repo}/resolve/{revision}/{p}\n  out={p}\n" for p in todo))
        auth = [f"--header=Authorization: Bearer {hf_token()}"] if hf_token() else []
        log(f"attempt {attempt}: {len(todo)} files to go")
        subprocess.run(["aria2c", "-c", "-j", "4", "-x", "8", "-s", "8", "-k", "64M", "--file-allocation=none",
                        "--console-log-level=warn", "--summary-interval=60", "--max-tries=0", "--retry-wait=20",
                        "--auto-file-renaming=false", "--allow-overwrite=true", *auth, "-d", str(dest), "-i", str(lst)])
        lst.unlink(missing_ok=True)
        if missing(dest, files):
            time.sleep(30)
    raise SystemExit(f"download incomplete: {missing(dest, files)[:5]} ...")


def cmd_fetch(a):
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    manifest = Path(f"{dest}.files.json")
    files = None
    if a.sdrive:
        prefix = a.sdrive.strip("/")
        cat = sdrive.catalog(os.path.dirname(prefix))
        if f"{prefix}.files.json" in cat:
            log(f"file server copy found: {prefix}")
            sdrive.get(f"{prefix}.files.json", str(manifest), cat, force=True)
            files = json.loads(manifest.read_text())
            os.environ.setdefault("SDRIVE_WORKERS", "6")
            sdrive.sync_down(prefix, str(dest))
        else:
            log("no complete copy on the file server: downloading from Hugging Face")
    if files is None:
        files = hf_listing(a.repo, a.revision)
        fetch_hf(a.repo, dest, files, a.revision)
        manifest.write_text(json.dumps(files, indent=1))
    bad = missing(dest, files)
    if bad:
        raise SystemExit(f"{len(bad)} files missing or of the wrong size, e.g. {bad[:3]}: delete them and run again")
    log(f"{len(files)} files, {sum(files.values()) / 1e9:.1f} GB in {dest}")
    print("FETCH_DONE", flush=True)


def cmd_save(a):
    dest, prefix = Path(a.dest), a.prefix.strip("/")
    manifest = Path(f"{dest}.files.json")
    files = json.loads(manifest.read_text())
    if missing(dest, files):
        raise SystemExit("the local copy is incomplete; not uploading")
    n = sdrive.sync_up(str(dest), prefix)
    cat = sdrive.catalog(prefix)
    lost = [p for p, size in files.items() if (cat.get(f"{prefix}/{p}") or {}).get("size") != size]
    if lost:
        raise SystemExit(f"{len(lost)} files did not reach the file server, e.g. {lost[:3]}: run again to resume")
    sdrive.put(str(manifest), f"{prefix}.files.json", overwrite=True)
    log(f"uploaded {n} files to {prefix}")
    print("SAVE_DONE", flush=True)


ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
sub = ap.add_subparsers(dest="cmd", required=True)
s = sub.add_parser("fetch"); s.add_argument("repo"); s.add_argument("dest"); s.add_argument("--sdrive")
s.add_argument("--revision", default="main")
s = sub.add_parser("save"); s.add_argument("dest"); s.add_argument("prefix")
args = ap.parse_args()
{"fetch": cmd_fetch, "save": cmd_save}[args.cmd](args)
