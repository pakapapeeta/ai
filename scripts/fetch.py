"""Stream Binance's public daily archives through tickforge, keeping only derived samples.

    python scripts/fetch.py                 # 10 symbols x 320 days, about 208 GB over the wire
    python scripts/fetch.py --symbols ETHUSDT --start 2023-10-01 --end 2023-10-07

Every archive is checked against the vendor's SHA-256 before use and deleted after.
Re-running skips finished days. Raw data is never redistributed with this repository.
"""

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data/futures/um/daily"
SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "ADAUSDT",
    "LINKUSDT",
    "AVAXUSDT",
    "LTCUSDT",
]
WITH_BARS = {"BTCUSDT", "ETHUSDT", "SOLUSDT"}


def curl(url: str, out: Path) -> None:
    subprocess.run(
        ["curl", "-fsS", "--retry", "6", "--retry-all-errors", "--retry-delay", "2", "-m", "900", "-o", str(out), url],
        check=True,
    )


def get_verified(url: str, out: Path) -> int:
    for _ in range(3):
        curl(url, out)
        curl(url + ".CHECKSUM", out.with_suffix(".sum"))
        want = out.with_suffix(".sum").read_text().split()[0]
        with open(out, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == want:
                return out.stat().st_size
    raise RuntimeError(f"checksum mismatch: {url}")


def run_day(sym: str, day: str, out: Path, cpu: threading.Semaphore) -> dict:
    with tempfile.TemporaryDirectory(prefix="tick_", dir=out) as tmp:
        tmp = Path(tmp)
        size = get_verified(f"{BASE}/bookTicker/{sym}/{sym}-bookTicker-{day}.zip", tmp / "b.zip")
        size += get_verified(f"{BASE}/aggTrades/{sym}/{sym}-aggTrades-{day}.zip", tmp / "t.zip")
        dst = out / sym / f"{day}.tf"
        with cpu:
            p = subprocess.run(
                ["nice", "-n", "10", str(ROOT / "cpp" / "tickforge"), str(tmp / "b.zip"), str(tmp / "t.zip"), str(dst)]
                + (["--bars"] if sym in WITH_BARS else []),
                capture_output=True,
                text=True,
            )
        if p.returncode:
            raise RuntimeError(p.stderr.strip())
    return {"symbol": sym, "day": day, "zip_mb": round(size / 1e6, 1), **json.loads(p.stdout)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", default=SYMBOLS)
    ap.add_argument("--start", default="2023-05-16")
    ap.add_argument("--end", default="2024-03-30")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "tf")
    ap.add_argument("--downloads", type=int, default=14)
    ap.add_argument("--cpu", type=int, default=2)
    a = ap.parse_args()
    d0, d1 = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)
    days = [(d0 + dt.timedelta(i)).isoformat() for i in range((d1 - d0).days + 1)]
    for s in a.symbols:
        (a.out / s).mkdir(parents=True, exist_ok=True)
    todo = [(s, d) for d in days for s in a.symbols if not (a.out / s / f"{d}.tf").exists()]
    print(f"{len(todo)} symbol-days to do", flush=True)
    cpu, lock, t0 = threading.Semaphore(a.cpu), threading.Lock(), time.time()
    done = mb = rows = failed = 0
    with ThreadPoolExecutor(a.downloads) as ex, open(a.out / "qc.jsonl", "a") as log:
        fut = {ex.submit(run_day, s, d, a.out, cpu): (s, d) for s, d in todo}
        for f in as_completed(fut):
            try:
                r = f.result()
            except Exception as e:  # keep going; a rerun picks up whatever is missing
                failed += 1
                print("FAILED", *fut[f], e, flush=True)
                continue
            with lock:
                log.write(json.dumps(r) + "\n")
                log.flush()
            done += 1
            mb += r["zip_mb"]
            rows += r["quotes"] + r["trades"]
            if done % 100 == 0:
                el = time.time() - t0
                print(
                    f"{done}/{len(todo)}  {mb / 1e3:.1f} GB  {rows / 1e9:.2f}B rows  {mb / el:.0f} MB/s  {el / 60:.1f} min",
                    flush=True,
                )
    print(
        f"finished: {done} ok, {failed} failed, {mb / 1e3:.1f} GB, {rows / 1e9:.2f}B rows, {(time.time() - t0) / 60:.1f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()
