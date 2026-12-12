"""Download the team's 20 AMI Headset-Mix recordings into data/input/.

Usage (from the project root):
    python scripts/download_ami.py            # download all 20
    python scripts/download_ami.py ES2004a    # download one (good for a first test)

Only downloads from the official AMI mirror. Skips files that already exist
and look complete, so it is safe to re-run if the connection drops.
"""
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror//amicorpus"
SESSIONS = ["ES2004", "ES2014", "IS1009", "TS3003", "TS3007"]
PARTS = "abcd"
MEETINGS = [f"{s}{p}" for s in SESSIONS for p in PARTS]
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "input"
MIN_VALID_BYTES = 10 * 1024 * 1024  # a real 1-hour WAV is far larger than 10 MB
MAX_ATTEMPTS = 4
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Accept": "*/*",
}


def download(meeting: str) -> bool:
    target = OUT_DIR / f"{meeting}.Mix-Headset.wav"
    if target.exists() and target.stat().st_size > MIN_VALID_BYTES:
        print(f"[skip] {meeting} already downloaded")
        return True
    url = f"{BASE}/{meeting}/audio/{meeting}.Mix-Headset.wav"
    tmp = target.with_suffix(".part")
    print(f"[down] {meeting} ...", flush=True)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            request = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(request, timeout=60) as resp, open(tmp, "wb") as out:
                total = int(resp.headers.get("Content-Length", 0))
                done = 0
                while chunk := resp.read(1024 * 1024):
                    out.write(chunk)
                    done += len(chunk)
                    if total:
                        print(f"\r       {done / 1e6:.0f}/{total / 1e6:.0f} MB", end="", flush=True)
            print()
            if tmp.stat().st_size <= MIN_VALID_BYTES:
                raise RuntimeError("downloaded file is suspiciously small")
            tmp.replace(target)
            return True
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            retryable = not isinstance(exc, urllib.error.HTTPError) or exc.code in (429, 500, 502, 503, 504)
            if attempt < MAX_ATTEMPTS and retryable:
                wait = 10 * attempt
                print(f"\n[retry {attempt}/{MAX_ATTEMPTS - 1}] {meeting}: {exc} - waiting {wait}s")
                time.sleep(wait)
                continue
            print(f"\n[FAIL] {meeting}: {exc}")
            return False
    return False


def main() -> None:
    wanted = sys.argv[1:] or MEETINGS
    unknown = [m for m in wanted if m not in MEETINGS]
    if unknown:
        sys.exit(f"Unknown meeting id(s): {unknown}. Allowed: {MEETINGS}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {m: download(m) for m in wanted}
    failed = [m for m, ok in results.items() if not ok]
    print(f"\nDone. OK: {len(results) - len(failed)}  Failed: {len(failed)}")
    if failed:
        print("Re-run the script to retry:", ", ".join(failed))
    print(f"Files are in: {OUT_DIR}")


if __name__ == "__main__":
    main()
