"""Structural filter of a processed dataset's ``kg/default`` (rule C of the 0021 amendment).

Reads SRC/kg/default read-only and writes a renumbered copy to OUT/kg/default. Every rule uses only the KG's own
structure (relation counts, entity degrees, date coverage); no model score is read. Items stay first with the same ids,
so the split files and ``item`` keys of the source dataset remain valid. Requires t1 and t2 KG files to be identical
(true for lastfm-v02-14d, where all facts predate the cut).

Rules (``--rule``):
  dated-relations  keep relations whose share of dated triples >= --min-dated-frac (default 0.05) -- "rule C"
  freq             KGAT-style 10/50, one pass: keep triples whose relation has >= --relation-min triples and whose
                   two endpoints both have degree >= --entity-min on the source KG (default 10/50); comparison only
  recording-leaves drop non-item entities whose only triple is (e, relation 0, the most common relation-0 tail);
                   comparison only
Only ``dated-relations`` is proposed for the protocol (amendment of 0021); the other two exist to reproduce the
comparison numbers of the amendment. Entities with no kept triple are dropped (items never are). ``--drop-leaves``
additionally drops non-item entities left with degree 1 after the rule (one pass).
The output ``kg_meta.json`` carries a ``kg_filter`` block with the rule, its parameters, the counts before and after
and the SHA-256 of the source KG files; its status stays "amendment candidate" until the amendment is approved.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CANDIDATE_STATUS = "amendment candidate; not part of decision 0021 until approved"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def read_dated_flags(path: Path, h, r, t) -> np.ndarray:
    """Per-row flag (non-empty ts); also checks the dates file lists the same triples in the same order."""
    flags = np.zeros(len(h), bool)
    pos = 0
    for chunk in pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, chunksize=2_000_000):
        n = len(chunk)
        same = (
            (chunk["h"].astype(np.int64).to_numpy() == h[pos : pos + n]).all()
            and (chunk["r"].astype(np.int64).to_numpy() == r[pos : pos + n]).all()
            and (chunk["t"].astype(np.int64).to_numpy() == t[pos : pos + n]).all()
        )
        if not same:
            raise ValueError("kg_t1_dates.tsv does not list the kg_t1.tsv triples in the same order")
        flags[pos : pos + n] = chunk["ts"].to_numpy() != ""
        pos += n
    if pos != len(h):
        raise ValueError("dates file has a different number of rows than the triple file")
    return flags


def select_rows(rule, h, r, t, dated, n_entities, n_items, args):
    deg = np.bincount(h, minlength=n_entities) + np.bincount(t, minlength=n_entities)
    n_rel = int(r.max()) + 1
    info = {}
    if rule == "dated-relations":
        total = np.bincount(r, minlength=n_rel)
        with_date = np.bincount(r[dated], minlength=n_rel)
        frac = np.divide(with_date, total, out=np.zeros(n_rel), where=total > 0)
        keep_rel = frac >= args.min_dated_frac
        info = {
            "min_dated_frac": args.min_dated_frac,
            "dated_frac_by_relation": frac.round(6).tolist(),
            "kept_relations": np.flatnonzero(keep_rel).tolist(),
        }
        if not keep_rel.any():
            raise ValueError("rule would drop every relation")
        keep = keep_rel[r]
    elif rule == "freq":
        rel_count = np.bincount(r, minlength=n_rel)
        good_rel = rel_count >= args.relation_min
        good_ent = deg >= args.entity_min
        keep = good_rel[r] & good_ent[h] & good_ent[t]
        info = {
            "entity_min": args.entity_min,
            "relation_min": args.relation_min,
            "kept_relations": np.flatnonzero(good_rel).tolist(),
            "mode": "one pass on source-KG degrees",
        }
    elif rule == "recording-leaves":
        hub = int(np.bincount(t[r == 0], minlength=n_entities).argmax())
        keep = ~((r == 0) & (t == hub) & (h >= n_items) & (deg[h] == 1))
        info = {"hub_old_id": hub}
    else:
        raise ValueError(f"unknown rule {rule}")
    if args.drop_leaves:
        d2 = np.bincount(h[keep], minlength=n_entities) + np.bincount(t[keep], minlength=n_entities)
        leaf = (d2 == 1) & (np.arange(n_entities) >= n_items)
        keep = keep & ~leaf[h] & ~leaf[t]
        info["drop_leaves"] = "one pass after the rule"
    return keep, info


def run(src: Path, out: Path, rule: str, args, log=print) -> dict:
    kg = src / "kg" / "default"
    dst = out / "kg" / "default"
    if dst.exists() and any(dst.iterdir()):
        raise FileExistsError(f"{dst} is not empty")
    if dst.resolve() == kg.resolve():
        raise ValueError("OUT must not be the source dataset")
    dst.mkdir(parents=True, exist_ok=True)
    meta = json.loads((kg / "kg_meta.json").read_text(encoding="utf-8"))
    n_items, n_ent = meta["n_items"], meta["n_entities"]
    for name in ("kg_t1.tsv", "kg_t1_dates.tsv"):
        if _sha(kg / name) != _sha(kg / name.replace("t1", "t2")):
            raise ValueError(f"{name} differs from its t2 counterpart; this filter needs t1 == t2")
    h1, d1 = _sha(kg / "kg_t1.tsv"), _sha(kg / "kg_t1_dates.tsv")
    tri = pd.read_csv(kg / "kg_t1.tsv", sep="\t", dtype=np.int64).to_numpy()
    h, r, t = (tri[:, 0].astype(np.int32), tri[:, 1].astype(np.int16), tri[:, 2].astype(np.int32))
    del tri
    h64, r64, t64 = h.astype(np.int64), r.astype(np.int64), t.astype(np.int64)
    n_tri = len(h)
    dated = read_dated_flags(kg / "kg_t1_dates.tsv", h64, r64, t64)
    del h64, r64, t64
    log("loaded", n_tri, "triples,", int(dated.sum()), "dated")
    keep, info = select_rows(rule, h, r, t, dated, n_ent, n_items, args)
    keep_ent = np.zeros(n_ent, bool)
    keep_ent[:n_items] = True
    keep_ent[h[keep]] = True
    keep_ent[t[keep]] = True
    new_id = (np.cumsum(keep_ent) - 1).astype(np.int32)
    n_new = int(keep_ent.sum())
    if not (new_id[:n_items] == np.arange(n_items)).all():
        raise AssertionError("items must keep ids 0..n_items-1")
    nk = int(keep.sum())
    pd.DataFrame({"h": new_id[h[keep]], "r": r[keep].astype(np.int32), "t": new_id[t[keep]]}).to_csv(
        dst / "kg_t1.tsv", sep="\t", index=False, lineterminator="\n"
    )
    (dst / "kg_t2.tsv").write_bytes((dst / "kg_t1.tsv").read_bytes())
    # dates: same row mask, original ts strings kept
    pos, n_dated = 0, 0
    with open(dst / "kg_t1_dates.tsv", "w", encoding="utf-8", newline="") as handle:
        handle.write("h\tr\tt\tts\n")
        for chunk in pd.read_csv(
            kg / "kg_t1_dates.tsv", sep="\t", dtype=str, keep_default_na=False, chunksize=2_000_000
        ):
            n = len(chunk)
            m = keep[pos : pos + n]
            hh = chunk["h"].astype(np.int64).to_numpy()[m]
            tt = chunk["t"].astype(np.int64).to_numpy()[m]
            part = pd.DataFrame(
                {"h": new_id[hh], "r": chunk["r"].to_numpy()[m], "t": new_id[tt], "ts": chunk["ts"].to_numpy()[m]}
            )
            n_dated += int((part["ts"] != "").sum())
            part.to_csv(handle, sep="\t", index=False, header=False, lineterminator="\n")
            pos += n
    (dst / "kg_t2_dates.tsv").write_bytes((dst / "kg_t1_dates.tsv").read_bytes())
    item_touched = np.zeros(n_items, bool)
    item_touched[h[keep & (h < n_items)]] = True
    del h, r, t, dated
    gc.collect()
    written = 0
    with open(dst / "entities.csv", "w", encoding="utf-8", newline="") as handle:
        first = True
        for chunk in pd.read_csv(kg / "entities.csv", dtype=str, keep_default_na=False, chunksize=200_000):
            e = chunk["entity"].astype(np.int64).to_numpy()
            m = keep_ent[e]
            part = chunk[m].copy()
            part["entity"] = new_id[e[m]]
            part.to_csv(handle, index=False, header=first, lineterminator="\n")
            first = False
            written += len(part)
    if written != n_new:
        raise AssertionError((written, n_new))
    (dst / "relations.csv").write_bytes((kg / "relations.csv").read_bytes())
    info.update(
        {
            "rule": rule,
            "entities_before": n_ent,
            "entities_after": n_new,
            "triples_before": n_tri,
            "triples_after": nk,
            "dated_after": n_dated,
            "items_touched_after": int(item_touched.sum()),
            "meta_note": "n_entities, n_triples, n_dated_triples and this block describe the cut KG; every other field "
            "is copied from the source KG and describes the source",
            "source_kg_t1_sha256": h1,
            "source_dates_sha256": d1,
            "status": CANDIDATE_STATUS,
        }
    )
    meta = dict(meta)
    meta["n_entities"] = n_new
    meta["n_triples"] = {"t1": nk, "t2": nk}
    meta["n_dated_triples"] = {"t1": n_dated, "t2": n_dated}
    meta["kg_filter"] = info
    (dst / "kg_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log("done", {k: info[k] for k in ("entities_after", "triples_after", "dated_after")})
    return meta


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("src", type=Path, help="processed dataset dir (contains kg/default)")
    parser.add_argument("out", type=Path, help="new dataset dir to write kg/default into")
    parser.add_argument("--rule", required=True, choices=["dated-relations", "freq", "recording-leaves"])
    parser.add_argument("--min-dated-frac", type=float, default=0.05)
    parser.add_argument("--entity-min", type=int, default=10)
    parser.add_argument("--relation-min", type=int, default=50)
    parser.add_argument("--drop-leaves", action="store_true")
    args = parser.parse_args(argv)
    started = time.time()
    run(args.src, args.out, args.rule, args, log=lambda *a: print(f"[{time.time() - started:5.0f}s]", *a, flush=True))


if __name__ == "__main__":
    sys.exit(main())
