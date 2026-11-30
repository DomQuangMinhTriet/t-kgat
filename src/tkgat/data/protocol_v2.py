"""Data-only constants and input gates for decision 0021 (still proposed).

The regression test compares these values with the decision text. No training
parameters, model selection or test scores belong in this module.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tkgat.data.lastfm_raw import load_raw_pairs, source_sha256, utc_seconds
from tkgat.registry import sha256_file

WINDOW_START = utc_seconds("2014-03-18")
WINDOW_END = utc_seconds("2014-04-01")
Q_VAL = 0.8
Q_TEST = 0.9
KCORE = 10
MAPPING_TRACKS = 1_254_923
SNAPSHOT = "2015-04-16"
MAPPING_COPY = "https://drive.google.com/file/d/1SqoD1_3VgqjrsOo4TJfoR_AeKe_jHl6x/view"
ITEM_LINKS_DRIVE = "gdrive://1SqoD1_3VgqjrsOo4TJfoR_AeKe_jHl6x/lastfm-links-recbole/item_links.tsv"


def check_cut_manifest(meta: dict) -> None:
    expected = {
        "pair_universe": "raw_events", "timestamp_policy": "earliest_in_window",
        "start_inclusive": WINDOW_START, "end_exclusive": WINDOW_END, "min_events_user": 0,
    }
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"0021 requires {key}={value!r}; rebuild 01b from raw .inter, not a history cache")
    if not WINDOW_START <= meta["min_ts"] <= meta["max_ts"] < WINDOW_END:
        raise ValueError("Cut timestamps are outside the 0021 window")


def check_build_inputs(pairs, item_links, extraction, links: dict) -> dict:
    """Fail before creating outputs if a legacy source or rule was supplied."""
    cut = json.loads(Path(str(pairs) + ".meta.json").read_text(encoding="utf-8"))
    check_cut_manifest(cut)
    if len(links) != MAPPING_TRACKS:
        raise ValueError(f"0021 requires the new mapping of {MAPPING_TRACKS:,} tracks; got {len(links):,}")
    if extraction.get("source_snapshot") != SNAPSHOT:
        raise ValueError(f"0021 requires Freebase snapshot {SNAPSHOT}")
    if (extraction.get("seed_pairs_sha256") != cut["sha256"]
            or extraction.get("seed_scope") != "protocol-v2 train items"):
        raise ValueError("01c must be rebuilt with --pairs for this 14-day cut and train-only seeds")
    mapping_hash = source_sha256(item_links)
    if extraction.get("item_links_sha256") != mapping_hash:
        raise ValueError("01c extraction uses another mapping or lacks its SHA-256; rebuild with the new --item-links")
    fingerprint = extraction.get("source_fingerprint", {})
    if len(fingerprint.get("sha256", "")) != 64:
        raise ValueError("01c extraction is missing the source dump SHA-256")
    return {
        "decision": "0021-protocol-v2", "status": "proposed",
        "window": {"start_inclusive": WINDOW_START, "end_exclusive": WINDOW_END},
        "timestamp_policy": "earliest", "q_val": Q_VAL, "q_test": Q_TEST,
        "kcore": KCORE, "min_rating": 1, "target_interactions": 0,
        "kg_mode": "two-hop", "kg_entity_min": 1, "kg_relation_min": 1,
        "mapping_tracks": len(links), "item_links_sha256": mapping_hash,
        "dump_sha256": fingerprint["sha256"], "source_snapshot": SNAPSHOT,
    }


SUBSET_LABEL = "pre-training subset of the 0021 14-day window; NOT decision-0021 data"


def _read_parent_links(path: Path) -> dict[int, str]:
    """Raw item id -> MID ('' when unlinked) for every train item of the 14-day dataset."""
    links = {}
    with open(path, encoding="utf-8") as handle:
        if handle.readline().rstrip("\r\n").split("\t")[:2] != ["item", "freebase_id"]:
            raise ValueError(f"{path}: expected item,freebase_id columns")
        for line in handle:
            if line.strip():
                item, _, mid = line.rstrip("\r\n").partition("\t")
                links[int(item)] = "" if mid in {"", "NA"} else mid
    return links


def check_subset_inputs(pairs, parent_dir, extraction, parent_pairs):
    """Gate for a sub-window built from the existing 14-day Freebase extraction.

    The subset is a pre-training convenience (small-set experiments), not protocol
    data. It is accepted only when the *data* prove it is the first days of the
    14-day build, not merely when a manifest says so:

    * the 14-day pairs file is hashed and must be the one the extraction was seeded with;
    * the subset rows must equal the 14-day rows with ``ts`` before the subset end,
      exactly (no foreign rows, none missing), inside the 0021 window;
    * the manifest's counts and timestamp range are recomputed from the rows;
    * the parent dataset must be the 0021 build itself, its ``item_links.tsv`` must
      match the hash recorded when it was built, and its mapping and pairs hashes
      must be the ones the extraction recorded.

    Containment of the subset's own train items is checked later, when they are known.
    """
    cut = json.loads(Path(str(pairs) + ".meta.json").read_text(encoding="utf-8"))
    for key, value in {"pair_universe": "raw_events", "timestamp_policy": "earliest_in_window",
                       "start_inclusive": WINDOW_START, "min_events_user": 0}.items():
        if cut.get(key) != value:
            raise ValueError(f"Subset cut requires {key}={value!r}")
    if not WINDOW_START < cut["end_exclusive"] <= WINDOW_END:
        raise ValueError("Subset window must start at the 0021 start and end inside it")
    if cut.get("subset_of_sha256") != extraction.get("seed_pairs_sha256"):
        raise ValueError("Subset cut does not name the 14-day pairs hash used by the 01c extraction as its parent")
    if extraction.get("source_snapshot") != SNAPSHOT or extraction.get("seed_scope") != "protocol-v2 train items":
        raise ValueError("Extraction is not the 0021 14-day train-seed extraction")
    days = cut.get("subset_days")
    if days is None or cut["end_exclusive"] != WINDOW_START + days * 86400:
        raise ValueError("Subset end_exclusive must equal the 0021 start plus subset_days whole days")

    parent_dir = Path(parent_dir)
    parent_links = parent_dir / "item_links.tsv"
    recorded = json.loads((parent_dir / "meta.json").read_text(encoding="utf-8")).get(
        "artifact_sha256", {}).get("item_links.tsv")
    if sha256_file(parent_links) != recorded:
        raise ValueError("Parent item_links.tsv differs from the hash recorded when the 14-day dataset was built")
    inputs = json.loads((parent_dir / "kg" / "default" / "kg_meta.json").read_text(encoding="utf-8"))["inputs"]
    if not inputs.get("protocol_v2") or inputs.get("pretraining_subset"):
        raise ValueError("PARENT_DIR must be the 0021 14-day dataset itself, not another subset")
    if inputs.get("pairs_sha256") != cut["subset_of_sha256"]:
        raise ValueError("Parent dataset was built from other 14-day pairs than the subset names as its parent")
    if inputs.get("item_links_sha256") != extraction.get("item_links_sha256"):
        raise ValueError("Parent dataset mapping differs from the mapping the extraction was made with")
    links = _read_parent_links(parent_links)
    mids = {mid for mid in links.values() if mid}
    digest = hashlib.sha256("\n".join(sorted(mids)).encode()).hexdigest()
    if digest != extraction.get("seed_mids_sha256"):
        raise ValueError("Parent item_links.tsv MID set differs from the extraction seed set")

    parent_df, parent_cut = load_raw_pairs(parent_pairs)
    if parent_cut["sha256"] != cut["subset_of_sha256"]:
        raise ValueError("Parent pairs file is not the 14-day cut the subset manifest names as its parent")
    if parent_cut.get("start_inclusive") != WINDOW_START or parent_cut.get("end_exclusive") != WINDOW_END:
        raise ValueError("Parent pairs manifest is not the 0021 window")
    if int(parent_df.ts.min()) < WINDOW_START or int(parent_df.ts.max()) >= WINDOW_END:
        raise ValueError("Parent pairs contain timestamps outside the 0021 window")
    sub_df, _ = load_raw_pairs(pairs)
    end = cut["end_exclusive"]
    if int(sub_df.ts.min()) < WINDOW_START or int(sub_df.ts.max()) >= end:
        raise ValueError("Subset pairs contain timestamps outside its window")
    cols = ["user", "item", "ts"]
    merged = sub_df[cols].merge(parent_df.loc[parent_df.ts < end, cols], how="outer", on=cols, indicator=True)
    foreign, missing = int((merged["_merge"] == "left_only").sum()), int((merged["_merge"] == "right_only").sum())
    if foreign or missing:
        raise ValueError(f"Subset rows differ from the 14-day pairs before the window end: "
                         f"{foreign:,} rows not in the 14-day cut, {missing:,} 14-day rows missing")
    recomputed = {"pairs": len(sub_df), "users": int(sub_df.user.nunique()), "items": int(sub_df.item.nunique()),
                  "min_ts": int(sub_df.ts.min()), "max_ts": int(sub_df.ts.max())}
    for key, value in recomputed.items():
        if cut.get(key) != value:
            raise ValueError(f"Subset manifest says {key}={cut.get(key)!r} but the rows give {value}")
    info = {"label": SUBSET_LABEL, "parent_pairs_sha256": cut["subset_of_sha256"],
            "window": {"start_inclusive": WINDOW_START, "end_exclusive": end}, "subset_days": days,
            "rows_verified_against_parent": len(sub_df),
            "parent_dir": str(parent_dir), "parent_seed_mids": len(mids), "parent_seed_mids_sha256": digest,
            "parent_item_links_sha256": recorded,
            "kg_entity_min": 1, "kg_relation_min": 1, "snapshot_date_basis": extraction.get("snapshot_date_basis"),
            "dump_sha256": extraction.get("source_fingerprint", {}).get("sha256")}
    return info, mids, links


def check_subset_item_links(item_ids, links: dict[int, str], parent_links: dict[int, str]) -> None:
    """Every subset train item must be a 14-day train item with the same MID (or none)."""
    ids = [int(i) for i in item_ids]
    absent = [i for i in ids if i not in parent_links]
    if absent:
        raise ValueError(f"{len(absent):,} subset train items are not 14-day train items (first: {absent[:3]})")
    differ = [i for i in ids if links.get(i, "") != parent_links[i]]
    if differ:
        raise ValueError(f"{len(differ):,} subset items map to another Freebase MID than in the 14-day dataset "
                         f"(first: {differ[:3]})")


def _is_subset_output(folder: Path, kind: str) -> bool:
    name = Path("kg") / "default" / "kg_meta.json" if kind == "processed" else Path("dataset_meta.json")
    try:
        data = json.loads((folder / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    data = data.get("inputs", {}) if kind == "processed" else data
    return bool(data.get("pretraining_subset"))


def check_subset_outputs(output, export, parent_dir, parent_pairs) -> None:
    """Never let a subset build touch the 14-day data, with or without --overwrite.

    Output directories must not overlap the 14-day dataset or its raw cut, and a
    directory that already has files may only be reused if it is itself a labelled
    subset output (so a forgotten --out / --export-dir cannot hit 14-day files).
    """
    protected = (Path(parent_dir).resolve(), Path(parent_pairs).resolve().parent)
    for kind, folder in (("processed", Path(output)), ("export", Path(export))):
        target = folder.resolve()
        for other in protected:
            if target == other or other in target.parents or target in other.parents:
                raise ValueError(f"Subset {kind} directory {folder} overlaps the 14-day data at {other}; "
                                 "choose a new directory")
        if target.exists() and any(target.iterdir()) and not _is_subset_output(target, kind):
            raise ValueError(f"Subset {kind} directory {folder} already has files and is not a labelled "
                             "pre-training subset output; refusing to write into it, even with --overwrite")
