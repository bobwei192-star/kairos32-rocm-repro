"""Fetch the pinned LIBERO tree file-by-file via api.github.com git/blobs
(raw accept header, N-way parallel), then assemble the staging tree and
verify it against sources.lock.json.

Rationale: codeload tar.gz transfers get cut after ~15 min on this network
(no Range support, single connection ~20KB/s).  Short per-file requests in
parallel bypass that (~105-200KB/s aggregate measured).
"""
import base64
import concurrent.futures
import json
import subprocess
import sys
import time
from pathlib import Path

COMMIT = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
TREE_JSON = Path("/tmp/libero_tree.json")
ENVROOT = Path("/home/aaa/kairos32-rocm-repro/tools/closed_loop_benchmarks/env")
STAGING = ENVROOT / "sources" / "LIBERO.staging"
LOCK = Path("/home/aaa/kairos32-rocm-repro/upstream/kairos32-official/tools/closed_loop_benchmarks/simulators/sources.lock.json")
WORKERS = 6

token = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True).stdout.strip()
t = json.loads(TREE_JSON.read_text())
blobs = [e for e in t["tree"] if e["type"] == "blob"]
sha_by_path = {e["path"]: e["sha"] for e in blobs}
print(f"{len(blobs)} blobs, {sum(e['size'] for e in blobs)/1e6:.0f} MB raw", flush=True)

STAGING.mkdir(parents=True, exist_ok=True)
# resume support: skip files already fetched with the right blob sha
def have(path, sha):
    p = STAGING / path
    if not p.is_file():
        return False
    import hashlib
    data = p.read_bytes()
    git_sha = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    return git_sha == sha

todo = [e for e in blobs if not have(e["path"], e["sha"])]
print(f"{len(blobs)-len(todo)} already present, {len(todo)} to fetch", flush=True)

failed, done = [], 0
t0 = time.time()

def fetch(e):
    target = STAGING / e["path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        r = subprocess.run([
            "gh", "api",
            f"repos/Lifelong-Robot-Learning/LIBERO/git/blobs/{e['sha']}",
            "-H", "Accept: application/vnd.github.raw",
        ], capture_output=True, timeout=300)
        if r.returncode == 0 and r.stdout:
            target.write_bytes(r.stdout)
            if have(e["path"], e["sha"]):
                return e, True
        time.sleep(3 * (attempt + 1))
    return e, False

(STAGING.parent / ".fetch_progress").write_text("start")
with concurrent.futures.ThreadPoolExecutor(WORKERS) as ex:
    for i, (e, ok) in enumerate(ex.map(fetch, todo)):
        done += 1
        if not ok:
            failed.append(e["path"])
        if (i + 1) % 50 == 0 or i + 1 == len(todo):
            rate = sum(x["size"] for x in todo[:i+1]) / max(time.time() - t0, 1) / 1024
            print(f"[{i+1}/{len(todo)}] failed={len(failed)} rate={rate:.0f}KB/s "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)

print(f"done in {time.time()-t0:.0f}s, failed {len(failed)}")
if failed:
    Path("/tmp/libero_failed.json").write_text(json.dumps(failed))
    print("failed paths written to /tmp/libero_failed.json")
    sys.exit(2)

# final verification against the official lock (518 files)
import hashlib
lock = json.loads(LOCK.read_text())
files = lock["sources"]["LIBERO"]["files"]
bad = []
for name, expected in files.items():
    p = STAGING / name
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
        bad.append(name)
print(f"lock verify: {len(files)} files, {len(bad)} bad")
if bad:
    print(bad[:10])
    sys.exit(3)
target = ENVROOT / "sources" / "LIBERO"
if target.exists():
    print("target exists, keeping staging (manual mv needed)")
else:
    STAGING.rename(target)
    print(f"assembled {target}")
print("FETCH-OK")
