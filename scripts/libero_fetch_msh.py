"""Fetch the 6 remaining .msh assets directly into sources/LIBERO (infinite curl retries)."""
import hashlib
import json
import subprocess
import time
from pathlib import Path

TARGET = Path("/home/aaa/kairos32-rocm-repro/tools/closed_loop_benchmarks/env/sources/LIBERO")
TOKEN = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True).stdout.strip()
tree = json.load(open("/tmp/libero_tree.json"))
blobs = {e["path"]: e for e in tree["tree"] if e["type"] == "blob"}
paths = [p for p in blobs if p.endswith(".msh") and not (TARGET / p).is_file()]
print("missing:", len(paths), flush=True)


def git_blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


for path in paths:
    sha, size = blobs[path]["sha"], blobs[path]["size"]
    dest = TARGET / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://api.github.com/repos/Lifelong-Robot-Learning/LIBERO/git/blobs/{sha}"
    t0 = time.time()
    r = subprocess.run(
        ["curl", "-sS", "--fail", "--http1.1", "--max-time", "2400",
         "--speed-time", "45", "--speed-limit", "1024",
         "--retry", "120", "--retry-delay", "5", "--retry-all-errors",
         "-H", f"Authorization: Bearer {TOKEN}",
         "-H", "Accept: application/vnd.github.raw", "-H", "User-Agent: libero-fetcher",
         "-o", str(dest), url],
        capture_output=True, text=True)
    ok = r.returncode == 0 and dest.is_file() and git_blob_sha(dest.read_bytes()) == sha
    print(("OK " if ok else "FAIL ") + path + f" {size/1e6:.1f}MB {time.time()-t0:.0f}s", flush=True)
print("DONE")
