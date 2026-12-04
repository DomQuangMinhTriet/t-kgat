"""Step 01b2: cut a shorter window out of the verified 14-day pairs file.

Pre-training helper, NOT part of decision 0021. Because 01b keeps each user-item
pair at its earliest timestamp in the window and the window start is unchanged,
the first k days of the 14-day file are exactly what 01b would produce for that
shorter window. The manifest names the parent pairs hash so 02b
--pretraining-subset-of can prove containment in the 14-day Freebase extraction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

DAY = 86400


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-pairs", default="data/raw/lastfm-v02-14d/pairs.tsv")
    parser.add_argument("--days", type=int, required=True, help="window length in days from the 0021 start (1..13)")
    parser.add_argument("--out", required=True, help="output pairs.tsv (manifest is written next to it)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    parent = Path(args.parent_pairs)
    parent_meta = json.loads(Path(str(parent) + ".meta.json").read_text(encoding="utf-8"))
    if not 1 <= args.days < (parent_meta["end_exclusive"] - parent_meta["start_inclusive"]) // DAY:
        parser.error("--days must be shorter than the parent window")
    out = Path(args.out)
    if out.exists() and not args.overwrite:
        parser.error(f"{out} exists; use --overwrite")
    if sha256_file(parent) != parent_meta["sha256"]:
        raise SystemExit("Parent pairs file does not match its manifest hash")
    end = parent_meta["start_inclusive"] + args.days * DAY
    frame = pd.read_csv(parent, sep="\t", dtype="int64")
    sub = frame[frame.ts < end]
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, sep="\t", index=False, lineterminator="\n")
    meta = {
        "source": f"subwindow of {parent.as_posix()}", "source_id_space": parent_meta["source_id_space"],
        "timestamp_policy": "earliest_in_window", "pair_universe": "raw_events",
        "start_inclusive": parent_meta["start_inclusive"], "end_exclusive": end,
        "window_months": None, "min_events_user": 0,
        "pairs": int(len(sub)), "users": int(sub.user.nunique()), "items": int(sub.item.nunique()),
        "min_ts": int(sub.ts.min()), "max_ts": int(sub.ts.max()), "sha256": sha256_file(out),
        "subset_of_sha256": parent_meta["sha256"], "subset_days": args.days,
        "selection_note": "pre-training subset; not decision-0021 data",
    }
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("pairs", "users", "items", "end_exclusive", "sha256")}, indent=2))


if __name__ == "__main__":
    main()
