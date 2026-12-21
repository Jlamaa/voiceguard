"""Download REAL Uzbek voices with speaker IDs (DavronSherbaev/uzbekvoice-filtered, Apache-2.0).

  python scripts/prepare_real.py --out data/real --n 1200

Writes data/real/uv_<client_id>/<clip>. These people did NOT agree to be cloned: use them only as real
samples, never as references for gen_fakes_*.py (see "Согласие" in PLAN.md).
"""
import argparse
import os
from collections import Counter

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO = "DavronSherbaev/uzbekvoice-filtered"
N_SHARDS = 28


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/real")
    ap.add_argument("--n", type=int, default=1200, help="total clips")
    ap.add_argument("--per_speaker", type=int, default=10)
    ap.add_argument("--shards", type=int, nargs="+", default=[0, 9, 18, 27])
    a = ap.parse_args()

    per_shard = -(-a.n // len(a.shards))
    per_spk, total = Counter(), 0
    for s in a.shards:
        f = hf_hub_download(REPO, f"data/train-{s:05d}-of-{N_SHARDS:05d}.parquet", repo_type="dataset")
        got = 0
        for batch in pq.ParquetFile(f).iter_batches(batch_size=64, columns=["path", "client_id", "duration"]):
            for r in batch.to_pylist():
                spk = r["client_id"]
                if not spk or not 3 <= (r["duration"] or 0) <= 15 or per_spk[spk] >= a.per_speaker:
                    continue
                d = os.path.join(a.out, "uv_" + spk)
                os.makedirs(d, exist_ok=True)
                ext = os.path.splitext(r["path"]["path"] or "")[1] or ".mp3"
                with open(os.path.join(d, f"{s:02d}_{got:05d}{ext}"), "wb") as h:
                    h.write(r["path"]["bytes"])
                per_spk[spk] += 1; got += 1
                if got >= per_shard:
                    break
            if got >= per_shard:
                break
        total += got
        print(f"shard {s}: {got} clips", flush=True)
    print(f"saved {total} clips from {len(per_spk)} speakers to {a.out}")


if __name__ == "__main__":
    main()
