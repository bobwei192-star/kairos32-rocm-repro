"""Fetch remaining failed LIBERO blobs with curl (robust HTTP/2 stack) instead of
Python http.client, whose long transfers stall and lose everything. Serial curl
runs, git-blob sha verified per file."""
import concurrent.futures
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

COMMIT = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
TREE_JSON = Path("/tmp/libero_tree.json")
STAGING = Path("/home/aaa/kairos32-rocm-repro/tools/closed_loop_benchmarks/env/sources/LIBERO.staging")
FAILED = Path("/tmp/libero_failed.json")
TOKEN = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True).stdout.strip()


def git_blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def fetch(entry) -> tuple[str, bool]:
    path, sha, size = entry["path"], entry["sha"], entry["size"]
    target = STAGING / path
    if target.is_file() and git_blob_sha(target.read_bytes()) == sha:
        return path, True
    url = f"https://api.github.com/repos/Lifelong-Robot-Learning/LIBERO/git/blobs/{sha}"
    t0 = time.time()
    # The proxy kills streams at random times; no endpoint supports Range.
    # Expect ~7MB per attempt, so 1-3 attempts usually suffice per file.
    # curl --retry loops internally on every failure.
    r = subprocess.run(
        ["curl", "-sS", "--fail", "--http1.1", "--max-time", "2400",
         "--speed-time", "45", "--speed-limit", "1024",
         "--retry", "80", "--retry-delay", "5", "--retry-all-errors",
         "-H", f"Authorization: Bearer {TOKEN}",
         "-H", "Accept: application/vnd.github.raw", "-H", "User-Agent: libero-fetcher",
         "-o", str(target), url],
        capture_output=True, text=True, timeout=2480)
    if r.returncode == 0 and target.is_file() and git_blob_sha(target.read_bytes()) == sha:
        print(f"OK {path} {size/1e6:.1f}MB in {time.time()-t0:.0f}s", flush=True)
        return path, True
    print(f"GIVEUP {path} rc={r.returncode} {r.stderr.strip()[-120:]}", flush=True)
    return path, False


def main() -> None:
    tree = json.loads(TREE_JSON.read_text())
    by_path = {e["path"]: e for e in tree["tree"] if e["type"] == "blob"}
    failed = json.loads(FAILED.read_text())
    todo = [by_path[p] for p in failed if p in by_path]
    todo.sort(key=lambda e: e["size"])  # smallest first: early wins
    print(f"{len(todo)} files {sum(e['size'] for e in todo)/1e6:.0f}MB via curl", flush=True)
    failed_out = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for path, ok in ex.map(fetch, todo):
            if not ok:
                failed_out.append(path)
    if failed_out:
        print(f"FAILED {len(failed_out)}: {failed_out[:10]}", flush=True)
        sys.exit(2)
    print("ALL-OK")


if __name__ == "__main__":
    main()
