"""Fetch the pinned LIBERO tree file-by-file over api.github.com git/blobs,
v2: raw Python HTTPS with per-thread keep-alive connections (no per-request
TLS handshake, no subprocess spawn), 12 workers, largest files first.
Verifies git blob sha per file and the official sources.lock.json at the end.
"""
import concurrent.futures
import hashlib
import http.client
import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

COMMIT = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
TREE_JSON = Path("/tmp/libero_tree.json")
ENVROOT = Path("/home/aaa/kairos32-rocm-repro/tools/closed_loop_benchmarks/env")
STAGING = ENVROOT / "sources" / "LIBERO.staging"
LOCK = Path("/home/aaa/kairos32-rocm-repro/upstream/kairos32-official/tools/closed_loop_benchmarks/simulators/sources.lock.json")
WORKERS = 4
ATTEMPT_BUDGET = 1800  # seconds per attempt: slow connections need ~15+ min for 12MB
CHUNK = 65536
TOKEN = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True).stdout.strip()
HEADERS = {"Authorization": f"Bearer {TOKEN}", "Accept": "application/vnd.github.raw",
           "User-Agent": "libero-fetcher"}


def git_blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def have(path: str, sha: str) -> bool:
    p = STAGING / path
    if not p.is_file():
        return False
    return git_blob_sha(p.read_bytes()) == sha


def worker(jobq: "queue.Queue[dict]", stats: dict, lock: threading.Lock):
    conn = None
    while True:
        try:
            e = jobq.get_nowait()
        except queue.Empty:
            return
        path, sha, size = e["path"], e["sha"], e["size"]
        target = STAGING / path
        ok = False
        for attempt in range(12):
            try:
                if conn is None:
                    conn = http.client.HTTPSConnection("api.github.com", timeout=45)
                conn.request("GET", f"/repos/Lifelong-Robot-Learning/LIBERO/git/blobs/{sha}",
                             headers=HEADERS)
                resp = conn.getresponse()
                if resp.status in (403, 429):  # rate limited: back off and reconnect
                    resp.read()
                    conn.close(); conn = None
                    time.sleep(min(45, 8 * (attempt + 1)))
                    continue
                if resp.status != 200:
                    resp.read()
                    conn.close(); conn = None
                    time.sleep(5 * (attempt + 1))
                    continue
                deadline = time.time() + ATTEMPT_BUDGET
                parts = []
                while True:
                    chunk = resp.read(CHUNK)
                    if not chunk:
                        break
                    parts.append(chunk)
                    if time.time() > deadline:  # stalled transfer: retry fresh
                        parts = None
                        break
                if parts is None:
                    conn.close(); conn = None
                    continue
                data = b"".join(parts)
                if git_blob_sha(data) == sha:  # empty files valid: blob 0\0
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
                    ok = True
                    break
            except Exception:
                try:
                    if conn: conn.close()
                except Exception: pass
                conn = None
                time.sleep(4 * (attempt + 1))
        with lock:
            stats["done"] += 1
            stats["bytes"] += size
            if not ok:
                stats["failed"].append(path)
            n = stats["done"]
            if n % 50 == 0 or n == stats["total"]:
                el = max(time.time() - stats["t0"], 1)
                print(f"[{n}/{stats['total']}] failed={len(stats['failed'])} "
                      f"{stats['bytes']/el/1024:.0f}KB/s elapsed={el:.0f}s", flush=True)
        jobq.task_done()


def main() -> None:
    t = json.loads(TREE_JSON.read_text())
    blobs = [e for e in t["tree"] if e["type"] == "blob"]
    blobs.sort(key=lambda e: -e["size"])  # largest first: parallelize long transfers
    STAGING.mkdir(parents=True, exist_ok=True)
    todo = [e for e in blobs if not have(e["path"], e["sha"])]
    print(f"{len(blobs)} blobs {sum(e['size'] for e in blobs)/1e6:.0f}MB raw; "
          f"{len(blobs)-len(todo)} present, {len(todo)} to fetch", flush=True)
    if not todo:
        print("FETCH-OK (nothing to do)")
        return

    jobq: "queue.Queue[dict]" = queue.Queue()
    for e in todo:
        jobq.put(e)
    stats = {"done": 0, "bytes": 0, "failed": [], "total": len(todo), "t0": time.time()}
    lock = threading.Lock()
    threads = [threading.Thread(target=worker, args=(jobq, stats, lock), daemon=True)
               for _ in range(WORKERS)]
    for th in threads: th.start()
    for th in threads: th.join()
    el = time.time() - stats["t0"]
    print(f"done in {el:.0f}s, failed {len(stats['failed'])}", flush=True)
    if stats["failed"]:
        Path("/tmp/libero_failed.json").write_text(json.dumps(stats["failed"]))
        print("failed paths -> /tmp/libero_failed.json")
        sys.exit(2)

    files = json.loads(LOCK.read_text())["sources"]["LIBERO"]["files"]
    bad = [n for n, expected in files.items()
           if not (STAGING / n).is_file()
           or hashlib.sha256((STAGING / n).read_bytes()).hexdigest() != expected]
    print(f"lock verify: {len(files)} files, {len(bad)} bad")
    if bad:
        print(bad[:10]); sys.exit(3)
    target = ENVROOT / "sources" / "LIBERO"
    if not target.exists():
        STAGING.rename(target)
    print(f"assembled {target}")
    print("FETCH-OK")


if __name__ == "__main__":
    main()
