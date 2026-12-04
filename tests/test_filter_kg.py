"""Tests of scripts/17_filter_kg.py (rule C of the 0021 amendment) on a ten-triple KG."""

import json
import runpy
from argparse import Namespace
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
filter_kg = runpy.run_path(str(ROOT / "scripts/17_filter_kg.py"))
run = filter_kg["run"]

# 3 items (0,1,2), entities 3..9; relations 0 (types, undated) 1 (dated) 2 (undated, rare)
TRIPLES = [(0, 0, 9), (1, 0, 9), (3, 0, 9), (4, 0, 9), (5, 0, 8), (0, 1, 3), (1, 1, 4), (3, 1, 5), (2, 2, 6), (7, 0, 9)]
TS = ["", "", "", "", "", "100", "200", "300", "", ""]


def make(tmp_path):
    kg = tmp_path / "src" / "kg" / "default"
    kg.mkdir(parents=True)
    tri = pd.DataFrame(TRIPLES, columns=["h", "r", "t"])
    for c in ("t1", "t2"):
        tri.to_csv(kg / f"kg_{c}.tsv", sep="\t", index=False)
        tri.assign(ts=TS).to_csv(kg / f"kg_{c}_dates.tsv", sep="\t", index=False)
    pd.DataFrame(
        {
            "entity": range(10),
            "kind": ["item"] * 3 + ["freebase"] * 7,
            "key": range(10),
            "label": list("abcdefghij"),
        }
    ).to_csv(kg / "entities.csv", index=False)
    pd.DataFrame({"relation": [0, 1, 2], "name": ["types", "rel1", "rel2"]}).to_csv(kg / "relations.csv", index=False)
    (kg / "kg_meta.json").write_text(
        json.dumps(
            {
                "n_items": 3,
                "n_entities": 10,
                "n_relations": 3,
                "n_triples": {"t1": 10, "t2": 10},
                "n_dated_triples": {"t1": 3, "t2": 3},
            }
        )
    )
    return tmp_path / "src", tmp_path / "out"


def args(**kw):
    base = {"min_dated_frac": 0.05, "entity_min": 10, "relation_min": 50, "drop_leaves": False}
    return Namespace(**{**base, **kw})


def load(out):
    kg = out / "kg" / "default"
    return (
        pd.read_csv(kg / "kg_t1.tsv", sep="\t"),
        pd.read_csv(kg / "kg_t1_dates.tsv", sep="\t", keep_default_na=False),
        pd.read_csv(kg / "entities.csv"),
        json.loads((kg / "kg_meta.json").read_text()),
    )


def check_consistent(tri, dates, ent, meta):
    assert list(ent.entity) == list(range(len(ent))) and len(ent) == meta["n_entities"]
    assert list(ent.kind[:3]) == ["item"] * 3 and list(ent.key[:3]) == [0, 1, 2]
    assert tri.max().max() < len(ent) and (dates[["h", "r", "t"]].to_numpy() == tri.to_numpy()).all()
    assert len(tri) == meta["n_triples"]["t1"] and int((dates.ts != "").sum()) == meta["n_dated_triples"]["t1"]


def test_dated_relations_drops_undated_relations_and_renumbers(tmp_path):
    src, out = make(tmp_path)
    meta = run(src, out, "dated-relations", args(), log=lambda *a: None)
    tri, dates, ent, m = load(out)
    check_consistent(tri, dates, ent, m)
    assert set(tri.r) == {1} and len(tri) == 3 and m["kg_filter"]["dated_after"] == 3
    # kept: items 0,1,2 (2 has no kept triple but stays) plus old entities 3,4,5 -> ids 3,4,5
    assert list(ent.label) == list("abcdef") and meta["n_entities"] == 6


def test_dated_relations_records_provenance_and_leaves_the_source_untouched(tmp_path):
    src, out = make(tmp_path)
    kg = src / "kg" / "default"
    before = {p.name: p.read_bytes() for p in kg.iterdir()}
    run(src, out, "dated-relations", args(), log=lambda *a: None)
    assert {p.name: p.read_bytes() for p in kg.iterdir()} == before
    info = load(out)[3]["kg_filter"]
    assert info["rule"] == "dated-relations" and info["kept_relations"] == [1]
    assert info["triples_before"] == 10 and info["triples_after"] == 3 and info["entities_before"] == 10
    assert len(info["source_kg_t1_sha256"]) == 64 and len(info["source_dates_sha256"]) == 64
    assert "not part of decision 0021 until approved" in info["status"]
    assert info["items_touched_after"] == 2 and "describes the source" in info["meta_note"]  # items 0 and 1


def test_freq_keeps_only_frequent_entities(tmp_path):
    src, out = make(tmp_path)
    run(src, out, "freq", args(entity_min=2, relation_min=2), log=lambda *a: None)
    tri, dates, ent, m = load(out)
    check_consistent(tri, dates, ent, m)
    assert set(tri.r) <= {0, 1} and 2 not in set(tri.r)  # relation 2 has one triple


def test_recording_leaves_matches_manual_expectation(tmp_path):
    src, out = make(tmp_path)
    run(src, out, "recording-leaves", args(), log=lambda *a: None)
    tri, dates, ent, m = load(out)
    check_consistent(tri, dates, ent, m)
    # hub is entity 9; non-item degree-1 entities pointing only to it: 4? no (4 also in rel1). 7 is degree 1.
    assert m["kg_filter"]["hub_old_id"] == 9 and m["kg_filter"]["entities_after"] == 9


def test_refuses_when_t1_and_t2_differ(tmp_path):
    src, out = make(tmp_path)
    (src / "kg" / "default" / "kg_t2.tsv").write_text("h\tr\tt\n0\t0\t9\n")
    with pytest.raises(ValueError, match="t1 == t2"):
        run(src, out, "freq", args(), log=lambda *a: None)


def test_refuses_dates_in_other_order(tmp_path):
    src, out = make(tmp_path)
    for c in ("t1", "t2"):
        p = src / "kg" / "default" / f"kg_{c}_dates.tsv"
        d = pd.read_csv(p, sep="\t", keep_default_na=False)
        d.iloc[::-1].to_csv(p, sep="\t", index=False)
    with pytest.raises(ValueError, match="same order"):
        run(src, out, "freq", args(), log=lambda *a: None)


def test_refuses_to_write_into_the_source_or_a_non_empty_output(tmp_path):
    src, out = make(tmp_path)
    with pytest.raises(FileExistsError):
        run(src, src, "dated-relations", args(), log=lambda *a: None)
    run(src, out, "dated-relations", args(), log=lambda *a: None)
    with pytest.raises(FileExistsError):
        run(src, out, "dated-relations", args(), log=lambda *a: None)


def test_refuses_a_threshold_that_drops_every_relation(tmp_path):
    src, out = make(tmp_path)
    with pytest.raises(ValueError, match="drop every relation"):
        run(src, out, "dated-relations", args(min_dated_frac=1.1), log=lambda *a: None)
