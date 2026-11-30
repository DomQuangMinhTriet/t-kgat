"""Raw-event, source-provenance and leakage regressions for the data-only port."""

import gzip
import json
import runpy
import sqlite3
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from tkgat.data import drive
from tkgat.data import protocol_v2 as protocol
from tkgat.data.lastfm_check import check_clean_dataset
from tkgat.data.lastfm_raw import cut_pairs, load_raw_pairs, source_sha256, validate_pair_cache
from tkgat.kg.freebase_dump import extract_dump, validate_extract
from tkgat.kg.freebase_resume import ExtractionCheckpoint, cached_http_chunks, extraction_workspace
from tkgat.kg.lastfm import DATE_COLUMNS
from tkgat.kg.lastfm_freebase import PAPER_RELATIONS, read_freebase_source
from tkgat.kg.lastfm_twohop import build_twohop, reachable
from tkgat.pipeline.build import load_saved
from tkgat.pipeline.lastfm_raw import build_raw_dataset, read_item_links
from tkgat.registry import sha256_file

ROOT = Path(__file__).resolve().parents[1]


def rdf(head, relation, tail, *, literal=False):
    obj = tail if literal else f"<http://rdf.freebase.com/ns/{tail}>"
    return f"<http://rdf.freebase.com/ns/{head}>\t<http://rdf.freebase.com/ns/{relation}>\t{obj}\t.\n"


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    # A dense enough core to survive k=10, with warm and cold held-out pairs.
    rng = np.random.default_rng(5)
    times = rng.permutation(750)
    rows = [(100 + u, 1000 + i, protocol.WINDOW_START + int(times[u * 30 + i]) * 1500)
            for u in range(25) for i in range(30)]
    rows += [(100, 1000, protocol.WINDOW_START - 1), (100, 1000, protocol.WINDOW_END),
             (999, 1000, protocol.WINDOW_END - 1), (100, 9999, protocol.WINDOW_END - 2)]
    raw = tmp_path / "lfm1b-tracks.inter"
    raw.write_text("user_id:token\ttracks_id:token\ttimestamp:float\n" + "".join(
        f"{u}\t{i}\t{ts}\n" for u, i, ts in reversed(rows)), encoding="utf-8")
    pairs = tmp_path / "pairs.tsv"
    cut_pairs(raw, pairs, start=protocol.WINDOW_START, end=protocol.WINDOW_END, chunksize=91, progress=False)
    links = tmp_path / "item_links.tsv"
    links.write_text("item_id:token\tentity_id:token\n1000\t/m/track0\n1001\t/m/track1\n", encoding="utf-8")
    # Only the expected source SIZE is reduced in fixtures; the production gate
    # still requires the full mapping. All other v2 rules are exercised unchanged.
    monkeypatch.setattr(protocol, "MAPPING_TRACKS", 2)
    rdf_path = tmp_path / "freebase.nt.gz"
    pair_data, _ = load_raw_pairs(pairs)
    t1 = int(np.quantile(pair_data.ts, 0.8))
    # Existing conservative KG rule excludes dates on the cutoff's UTC day.
    between = pd.Timestamp(t1, unit="s", tz="UTC").strftime('%Y-%m-%d')
    rows = [
        rdf("m.track0", "music.recording.artist", "m.artist"),
        rdf("m.track1", "music.recording.releases", "m.old_release"),
        rdf("m.neighbor", "music.recording.artist", "m.artist"),  # incoming second hop
        rdf("m.too_far", "music.recording.artist", "m.neighbor"),  # third hop, excluded
        rdf("m.track0", "music.recording.releases", "m.new_release"),
        rdf("m.track0", "music.recording.releases", "m.future_release"),
        rdf("m.artist", "people.person.date_of_birth", '"1970-02-03"', literal=True),
        rdf("m.new_release", "music.release.release_date", f'"{between}"', literal=True),
        rdf("m.future_release", "music.release.release_date", '"2016-02-03"', literal=True),
        rdf("m.unrelated", "music.recording.artist", "m.elsewhere"),
    ]
    with gzip.open(rdf_path, "wt", encoding="utf-8") as handle:
        handle.write("".join(rows))
    freebase = tmp_path / "freebase.tsv"
    extract_dump(rdf_path, links, freebase, snapshot_date=protocol.SNAPSHOT, train_pairs=pairs)
    return {"raw": raw, "pairs": pairs, "links": links, "freebase": freebase, "dump": rdf_path}


def build(inputs, root, engine="pandas", **kwargs):
    return build_raw_dataset(inputs["pairs"], root / "processed", root / "export", inputs["freebase"],
                             item_links=inputs["links"], engine=engine, protocol_v2=True, **kwargs)


def test_constants_match_decision():
    text = (ROOT / "docs/decisions/0021-protocol-v2.md").read_text(encoding="utf-8")
    assert "14 days, 2014-03-18 to 2014-04-01 (end exclusive)" in text
    assert "10-core, iterative, on train only" in text
    assert "0.8 and 0.9 quantiles" in text
    assert "--target-interactions 0" in text
    assert "snapshot of 2015-04-16" in text
    assert f"{protocol.MAPPING_TRACKS:,} tracks" in text
    assert (protocol.WINDOW_END - protocol.WINDOW_START) == 14 * 86400
    assert (protocol.KCORE, protocol.Q_VAL, protocol.Q_TEST) == (10, 0.8, 0.9)


def test_earliest_is_selected_inside_window_not_from_history(inputs):
    pairs, meta = load_raw_pairs(inputs["pairs"])
    assert meta["events_before_start"] == meta["events_at_or_after_end"] == 1
    assert meta["accounting"]["output_pairs"] == len(pairs)
    assert pairs.ts.is_monotonic_increasing
    row = pairs[(pairs.user == 100) & (pairs.item == 1000)].iloc[0]
    assert row.ts >= protocol.WINDOW_START
    with pytest.raises(ValueError, match="other source/window"):
        validate_pair_cache(inputs["pairs"], inputs["raw"])


@pytest.mark.parametrize("engine", ["pandas", "duckdb"])
def test_full_pipeline_and_independent_checker(inputs, tmp_path, engine):
    root = tmp_path / engine
    meta = build(inputs, root, engine)
    split, _ = load_saved({"processed_dir": str(root / "processed")})
    assert split.config.kcore == 10
    assert split.train.groupby("user").size().min() >= 10
    assert split.train.groupby("item").size().min() >= 10
    assert set(split.val.user) <= set(split.train.user)
    assert set(split.test.item) <= set(split.train.item)
    assert meta["protocol_v2"]["target_interactions"] == 0
    assert meta["coverage"]["items_without_links"] > 0
    assert meta["coverage"]["item_mid_link_rate"] == 2 / 30
    assert tuple(pd.read_csv(root / "processed/kg/default/relations.csv").name) == PAPER_RELATIONS
    assert sum(v["dropped"] for v in meta["coverage"]["evaluation_retention"].values()) == 2
    checked = check_clean_dataset(root / "processed", root / "export")
    assert checked["passed"]
    assert checked["coverage"]["item_mid_link_rate"] < 1  # low coverage is allowed
    assert checked["checked_rows"]["train"] == len(split.train)


def test_temporal_twohop_is_train_seeded_and_keeps_new_t2_edges(inputs, tmp_path):
    meta = build(inputs, tmp_path / "build")
    sources = pd.read_csv(tmp_path / "build/export/fact_sources.tsv", sep="\t")
    assert not sources.raw_object.str.contains("m.too_far|m.elsewhere|m.future_release", regex=True).any()
    assert sources.raw_object.str.contains("m.artist", regex=False).any()
    assert not sources[sources.cutoff == "t1"].raw_object.str.contains("m.new_release", regex=False).any()
    assert sources[sources.cutoff == "t2"].raw_object.str.contains("m.new_release", regex=False).any()
    assert meta["kg_construction"]["entity_min"] == meta["kg_construction"]["relation_min"] == 1
    assert meta["coverage"]["triples"]["t2"] > meta["coverage"]["triples"]["t1"]
    dates = pd.read_csv(tmp_path / "build/processed/kg/default/kg_t2_dates.tsv", sep="\t")
    assert dates.ts.isna().any()  # undated facts stay undated


def test_both_engines_write_identical_artifact_hashes(inputs, tmp_path):
    a = build(inputs, tmp_path / "a", "pandas")
    b = build(inputs, tmp_path / "b", "duckdb")
    assert a["sha256"] == b["sha256"]
    assert a["coverage"] == b["coverage"]


@pytest.mark.parametrize("changed", [
    {"kcore": 5}, {"q_val": 0.7}, {"target_interactions": 100}, {"kg_entity_min": 10}, {"kg_relation_min": 50},
])
def test_unapproved_rules_fail_before_outputs(inputs, tmp_path, changed):
    root = tmp_path / "refused"
    with pytest.raises(ValueError, match="0021 requires"):
        build(inputs, root, **changed)
    assert not (root / "processed").exists()


def test_history_pair_cache_is_refused(inputs, tmp_path):
    manifest = Path(str(inputs["pairs"]) + ".meta.json")
    meta = json.loads(manifest.read_text())
    meta["start_inclusive"] = None
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="rebuild 01b from raw"):
        build(inputs, tmp_path / "refused")


def test_old_mapping_and_wrong_dump_snapshot_are_refused(inputs, tmp_path, monkeypatch):
    monkeypatch.setattr(protocol, "MAPPING_TRACKS", 1_254_923)
    with pytest.raises(ValueError, match="new mapping"):
        build(inputs, tmp_path / "refused")
    monkeypatch.setattr(protocol, "MAPPING_TRACKS", 2)
    manifest = Path(str(inputs["freebase"]) + ".meta.json")
    meta = json.loads(manifest.read_text())
    meta["source_snapshot"] = "2015-08-09"
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="snapshot 2015-04-16"):
        build(inputs, tmp_path / "refused")


def test_mapping_change_with_same_mid_set_is_detected(inputs, tmp_path):
    inputs["links"].write_text("item\tfreebase_id\n1001\tm.track0\n1000\tm.track1\n")
    with pytest.raises(ValueError, match="another mapping"):
        build(inputs, tmp_path / "refused")


@pytest.mark.parametrize("area,name", [("processed", "train.csv"), ("export", "item_list.txt")])
def test_checker_detects_tampered_artifacts(inputs, tmp_path, area, name):
    root = tmp_path / "build"
    build(inputs, root)
    with (root / area / name).open("a") as handle:
        handle.write("corruption\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        check_clean_dataset(root / "processed", root / "export")


def test_checker_detects_changed_split_even_if_hash_is_updated(inputs, tmp_path):
    root = tmp_path / "build"
    build(inputs, root)
    train = root / "processed/train.csv"
    rows = pd.read_csv(train)
    rows.loc[0, "ts"] += 1
    rows.to_csv(train, index=False, lineterminator="\n")
    manifest = root / "processed/meta.json"
    meta = json.loads(manifest.read_text())
    meta["artifact_sha256"]["train.csv"] = sha256_file(train)
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="differs from the raw-source"):
        check_clean_dataset(root / "processed", root / "export")


def test_extract_hashes_dump_and_mapping_and_rejects_corruption(inputs):
    manifest = validate_extract(inputs["freebase"])
    assert manifest["source_fingerprint"]["sha256"] == sha256_file(inputs["dump"])
    assert manifest["item_links_sha256"] == sha256_file(inputs["links"])
    with inputs["freebase"].open("a") as handle:
        handle.write("corruption\n")
    with pytest.raises(ValueError, match="SHA-256"):
        validate_extract(inputs["freebase"])


def test_rec_bole_and_kgat_mapping_headers(tmp_path):
    path = tmp_path / "links.tsv"
    for header in ("item_id:token\tentity_id:token", "item\tfreebase_id", "org_id\tfreebase_id"):
        path.write_text(header + "\n23\t/m/abc\n")
        assert read_item_links(path) == {23: "m.abc"}


def test_01b_cli_defaults_to_the_fixed_window(inputs, tmp_path):
    script = runpy.run_path(str(ROOT / "scripts/01b_cut_lastfm.py"))
    target = tmp_path / "cli-pairs.tsv"
    script["main"](["--interactions", str(inputs["raw"]), "--out", str(target)])
    protocol.check_cut_manifest(json.loads(Path(str(target) + ".meta.json").read_text()))


def test_output_cannot_overwrite_input_or_other_outputs(inputs, tmp_path):
    with pytest.raises(ValueError, match="contains input source"):
        build_raw_dataset(inputs["pairs"], tmp_path, tmp_path.parent / "separate-export", inputs["freebase"],
                          item_links=inputs["links"])


def test_zero_kg_coverage_does_not_stop_the_build(inputs, tmp_path):
    with gzip.open(inputs["dump"], "wt", encoding="utf-8") as handle:
        handle.write(rdf("m.unrelated", "music.recording.artist", "m.someone"))
    extract_dump(inputs["dump"], inputs["links"], inputs["freebase"],
                 snapshot_date=protocol.SNAPSHOT, overwrite=True, train_pairs=inputs["pairs"])
    root = tmp_path / "empty-kg"
    meta = build(inputs, root)
    assert meta["coverage"]["item_fact_rate"] == {"t1": 0, "t2": 0}
    assert meta["interactions"]["train"] > 0
    assert meta["kg_construction"]["cutoff_graph_stats"]["t1"]["max_degree"] == 0
    assert check_clean_dataset(root / "processed", root / "export")["passed"]


def test_mapped_cold_items_do_not_seed_the_kg(inputs, tmp_path, monkeypatch):
    with inputs["links"].open("a") as handle:
        handle.write("9999\t/m/cold\n")
    with gzip.open(inputs["dump"], "at", encoding="utf-8") as handle:
        handle.write(rdf("m.cold", "music.recording.artist", "m.cold_artist"))
    extract_dump(inputs["dump"], inputs["links"], inputs["freebase"],
                 snapshot_date=protocol.SNAPSHOT, overwrite=True, train_pairs=inputs["pairs"])
    monkeypatch.setattr(protocol, "MAPPING_TRACKS", 3)
    root = tmp_path / "cold-kg"
    build(inputs, root)
    sources = pd.read_csv(root / "export/fact_sources.tsv", sep="\t")
    assert not sources.raw_object.str.contains("m.cold", regex=False).any()


def test_truncated_dump_cannot_publish_extraction(inputs, tmp_path):
    damaged = tmp_path / "damaged.gz"
    damaged.write_bytes(inputs["dump"].read_bytes()[:-7])
    target = tmp_path / "incomplete.tsv"
    with pytest.raises((EOFError, OSError)):
        extract_dump(damaged, inputs["links"], target, snapshot_date=protocol.SNAPSHOT)
    assert not target.exists()
    assert not Path(str(target) + ".meta.json").exists()


def test_cli_extract_reuse_build_and_check(inputs, tmp_path):
    extract_script = runpy.run_path(str(ROOT / "scripts/01c_extract_freebase.py"))
    extract_script["main"]([
        "--dump", str(inputs["dump"]), "--snapshot-date", protocol.SNAPSHOT,
        "--pairs", str(inputs["pairs"]),
        "--item-links", str(inputs["links"]), "--out", str(inputs["freebase"]), "--reuse-existing",
    ])
    root = tmp_path / "cli"
    build_script = runpy.run_path(str(ROOT / "scripts/02b_build_lastfm_from_raw.py"))
    build_script["main"]([
        "--pairs", str(inputs["pairs"]), "--item-links", str(inputs["links"]),
        "--freebase", str(inputs["freebase"]), "--out", str(root / "processed"),
        "--export-dir", str(root / "export"),
    ])
    check_script = runpy.run_path(str(ROOT / "scripts/16_check_clean_dataset.py"))
    report = root / "report.json"
    check_script["main"]([
        "--processed-dir", str(root / "processed"), "--export-dir", str(root / "export"), "--report", str(report),
    ])
    assert json.loads(report.read_text())["passed"]


def test_no_linked_train_items_does_not_stop_the_pipeline(inputs, tmp_path):
    inputs["links"].write_text("item\tfreebase_id\n9000\tm.outside0\n9001\tm.outside1\n")
    extract_dump(inputs["dump"], inputs["links"], inputs["freebase"],
                 snapshot_date=protocol.SNAPSHOT, overwrite=True, train_pairs=inputs["pairs"])
    root = tmp_path / "no-linked-items"
    meta = build(inputs, root)
    assert meta["coverage"]["item_mid_link_rate"] == 0
    assert meta["coverage"]["item_fact_rate"] == {"t1": 0, "t2": 0}
    assert check_clean_dataset(root / "processed", root / "export")["passed"]


def test_mapping_member_hash_is_the_same_locally_and_on_drive(inputs, tmp_path, monkeypatch):
    archive_path = tmp_path / "mapping.zip"
    member = "lastfm-links-recbole/item_links.tsv"
    with ZipFile(archive_path, "w") as archive:
        archive.write(inputs["links"], member)
    with ZipFile(archive_path) as archive:
        monkeypatch.setattr(drive, "drive_archive", lambda file_id: archive)
        assert source_sha256(protocol.ITEM_LINKS_DRIVE) == sha256_file(inputs["links"])
        assert source_sha256(f"{archive_path}::{member}") == sha256_file(inputs["links"])
        assert read_item_links(protocol.ITEM_LINKS_DRIVE) == read_item_links(inputs["links"])


def test_cli_uses_drive_mapping_by_default_without_local_download(inputs, tmp_path, monkeypatch):
    archive_path = tmp_path / "mapping.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.write(inputs["links"], "lastfm-links-recbole/item_links.tsv")
    # The source file is removed to prove that neither CLI requires a local TSV.
    inputs["links"].unlink()
    root = tmp_path / "drive-cli"
    with ZipFile(archive_path) as archive:
        def supplied_archive(file_id):
            assert file_id == "1SqoD1_3VgqjrsOo4TJfoR_AeKe_jHl6x"
            return archive

        monkeypatch.setattr(drive, "drive_archive", supplied_archive)
        extract_script = runpy.run_path(str(ROOT / "scripts/01c_extract_freebase.py"))
        extract_script["main"]([
            "--dump", str(inputs["dump"]), "--snapshot-date", protocol.SNAPSHOT,
            "--pairs", str(inputs["pairs"]), "--out", str(inputs["freebase"]), "--overwrite",
        ])
        build_script = runpy.run_path(str(ROOT / "scripts/02b_build_lastfm_from_raw.py"))
        build_script["main"]([
            "--pairs", str(inputs["pairs"]), "--freebase", str(inputs["freebase"]),
            "--out", str(root / "processed"), "--export-dir", str(root / "export"),
        ])
        meta = json.loads((root / "export/dataset_meta.json").read_text())
        assert meta["item_links"] == protocol.ITEM_LINKS_DRIVE
        assert len(meta["item_links_sha256"]) == 64
        assert check_clean_dataset(root / "processed", root / "export")["passed"]


def test_extraction_and_build_record_hops_degrees_and_timings(inputs, tmp_path, capsys):
    extraction = validate_extract(inputs["freebase"])
    assert [report["graph_stats"] for report in extraction["passes"][:2]] == [
        {"triples": 4, "entities": 6, "max_degree": 3},
        {"triples": 5, "entities": 7, "max_degree": 3},
    ]
    assert all(report["elapsed_seconds"] >= 0 for report in extraction["passes"])
    assert extraction["timing_seconds"]["total"] >= sum(
        report["elapsed_seconds"] for report in extraction["passes"]
    )
    root = tmp_path / "logged"
    meta = build(inputs, root)
    assert [stats["triples"] for stats in meta["kg_construction"]["hop_stats"]] == [4, 5]
    assert meta["timing_seconds"]["total_before_metadata_finalization"] >= meta["timing_seconds"]["kg_construction"]
    for cut, stats in meta["kg_construction"]["cutoff_graph_stats"].items():
        assert stats["triples"] == meta["coverage"]["triples"][cut]
    kg_meta = json.loads((root / "processed/kg/default/kg_meta.json").read_text())
    assert kg_meta["timing_seconds"] == meta["timing_seconds"]
    assert kg_meta["date_semantics"]["fact_date"] == "max_available_endpoint_dates"
    assert kg_meta["date_semantics"]["both_endpoints_undated"] == "keep_fact_with_null_timestamp"
    log = capsys.readouterr().out
    assert "Train-seeded hop 1" in log and "Train-seeded hop 2" in log
    assert "max_degree=" in log and "KG construction complete: elapsed=" in log


def test_hop_degree_includes_incoming_parallel_edges_and_self_loops():
    graph = pd.DataFrame({"head": ["a", "a", "b", "hub"], "tail": ["hub"] * 4})
    stats = []
    result = reachable(graph, {"a"}, hop_stats=stats)
    assert len(result) == 4
    assert stats == [
        {"hop": 1, "triples": 2, "entities": 2, "max_degree": 2},
        {"hop": 2, "triples": 4, "entities": 3, "max_degree": 5},
    ]


def test_documented_date_rule_matches_two_dated_one_dated_and_undated_edges(inputs):
    primary = read_freebase_source(inputs["freebase"], {"m.track0", "m.track1"}, all_heads=True)
    evidence = primary.evidence.copy()
    evidence.loc["m.track0", [*DATE_COLUMNS, "tail_label"]] = ["2000-03-04", "", "1980-05-06", ""]
    items = pd.DataFrame({"h": [0, 1], "item": [1000, 1001], "freebase_id": ["m.track0", "m.track1"]})
    bundle = build_twohop(items, primary.graph, evidence, {"t1": protocol.WINDOW_START, "t2": protocol.WINDOW_END})
    facts = bundle.kept["t1"]
    # Head chooses its earlier birth date (1980), then max(head, artist 1970) is 1980.
    expected = int(pd.Timestamp("1980-05-06", tz="UTC").timestamp())
    assert facts.loc[(facts["head"] == "m.track0") & (facts["tail"] == "m.artist"), "ts"].item() == expected
    # Incoming neighbor/artist has only the artist's date; old release has neither.
    expected = int(pd.Timestamp("1970-02-03", tz="UTC").timestamp())
    assert facts.loc[facts["head"] == "m.neighbor", "ts"].item() == expected
    assert facts.loc[facts["head"] == "m.track1", "ts"].isna().all()


@pytest.mark.parametrize("interrupted_pass", [1, 2, 3])
def test_resume_inside_each_pass_keeps_frozen_frontier_and_exact_results(inputs, tmp_path, monkeypatch,
                                                                       interrupted_pass):
    from tkgat.kg import freebase_dump

    original = freebase_dump.rdf_rows
    work, output = tmp_path / "resume", tmp_path / "resumed.tsv"
    calls = 0

    def interrupt_rows(*args, **kwargs):
        nonlocal calls
        calls += 1
        for index, row in enumerate(original(*args, **kwargs), 1):
            yield row
            if calls == interrupted_pass and index == 3:
                raise KeyboardInterrupt

    monkeypatch.setattr(freebase_dump, "rdf_rows", interrupt_rows)
    options = {"train_pairs": inputs["pairs"], "snapshot_date": protocol.SNAPSHOT,
               "resume_dir": work, "checkpoint_every": 1}
    with pytest.raises(KeyboardInterrupt):
        extract_dump(inputs["dump"], inputs["links"], output, **options)
    assert not output.exists()
    with sqlite3.connect(work / "facts.sqlite") as db:
        state = json.loads(db.execute("SELECT value FROM checkpoint").fetchone()[0])
        assert state["step"] == interrupted_pass and state["line"] == 3
        assert len(state["reports"]) == interrupted_pass - 1
    monkeypatch.setattr(freebase_dump, "rdf_rows", original)
    result = extract_dump(inputs["dump"], inputs["links"], output, **options)
    baseline = validate_extract(inputs["freebase"])
    assert result["sha256"] == baseline["sha256"]
    for actual, expected in zip(result["passes"], baseline["passes"], strict=True):
        assert {k: v for k, v in actual.items() if k != "elapsed_seconds"} == {
            k: v for k, v in expected.items() if k != "elapsed_seconds"
        }


def test_resume_rolls_back_facts_when_checkpoint_commit_is_interrupted(inputs, tmp_path, monkeypatch):
    original = ExtractionCheckpoint.save
    work, output = tmp_path / "resume", tmp_path / "resumed.tsv"

    def interrupt_save(checkpoint):
        if checkpoint.state["step"] == 1 and checkpoint.state["line"] == 2:
            raise KeyboardInterrupt
        original(checkpoint)

    monkeypatch.setattr(ExtractionCheckpoint, "save", interrupt_save)
    options = {"train_pairs": inputs["pairs"], "resume_dir": work, "checkpoint_every": 2}
    with pytest.raises(KeyboardInterrupt):
        extract_dump(inputs["dump"], inputs["links"], output, **options)
    with sqlite3.connect(work / "facts.sqlite") as db:
        assert db.execute("SELECT count(*) FROM edges").fetchone()[0] == 0
        assert json.loads(db.execute("SELECT value FROM checkpoint").fetchone()[0])["line"] == 0
    monkeypatch.setattr(ExtractionCheckpoint, "save", original)
    result = extract_dump(inputs["dump"], inputs["links"], output, **options)
    assert result["sha256"] == sha256_file(inputs["freebase"])


def test_http_cache_continues_missing_bytes_and_reuses_them_for_later_passes(inputs, tmp_path, monkeypatch):
    from tkgat.kg import freebase_dump

    data = inputs["dump"].read_bytes()
    calls = []
    work, output = tmp_path / "resume", tmp_path / "resumed.tsv"

    def chunks(url, *, offset=0, total=None, validator=None, on_response=None):
        calls.append(offset)
        on_response(len(data), ["ETag", '"same-dump"'])
        if len(calls) == 1:
            yield data[:50]
            raise KeyboardInterrupt
        assert offset == 50 and validator == ["ETag", '"same-dump"']
        yield data[offset:]

    monkeypatch.setattr(freebase_dump, "http_chunks", chunks)
    options = {"train_pairs": inputs["pairs"], "resume_dir": work, "checkpoint_every": 1}
    with pytest.raises(KeyboardInterrupt):
        extract_dump("https://example.test/freebase.gz", inputs["links"], output, **options)
    assert (work / "dump.gz").read_bytes() == data[:50]
    result = extract_dump("https://example.test/freebase.gz", inputs["links"], output, **options)
    assert calls == [0, 50]  # no redownload of cached bytes or of passes 2/3
    assert (work / "dump.gz").read_bytes() == data
    assert result["sha256"] == sha256_file(inputs["freebase"])
    assert result["source_fingerprint"]["sha256"] == sha256_file(inputs["dump"])
    assert result["source_dump_saved_locally"]


def test_resume_rejects_changed_mapping_before_using_committed_facts(inputs, tmp_path, monkeypatch):
    from tkgat.kg import freebase_dump

    original = freebase_dump.rdf_rows
    work, output = tmp_path / "resume", tmp_path / "resumed.tsv"

    def interrupted(*args, **kwargs):
        for row in original(*args, **kwargs):
            yield row
            raise KeyboardInterrupt

    monkeypatch.setattr(freebase_dump, "rdf_rows", interrupted)
    options = {"train_pairs": inputs["pairs"], "resume_dir": work, "checkpoint_every": 1}
    with pytest.raises(KeyboardInterrupt):
        extract_dump(inputs["dump"], inputs["links"], output, **options)
    with inputs["links"].open("a") as handle:
        handle.write("1002\tm.additional\n")
    monkeypatch.setattr(freebase_dump, "rdf_rows", original)
    with pytest.raises(ValueError, match="inputs/rules changed"):
        extract_dump(inputs["dump"], inputs["links"], output, **options)
    assert not output.exists()


def test_resume_workspace_has_one_writer_and_completed_cache_needs_no_http(tmp_path, monkeypatch):
    from tkgat.kg import freebase_dump

    work = tmp_path / "resume"
    with extraction_workspace(tmp_path, work):
        with pytest.raises(ValueError, match="Another extraction"):
            with extraction_workspace(tmp_path, work):
                pytest.fail("Concurrent extraction acquired the same workspace")
    data = b"already downloaded"
    (work / "dump.gz").write_bytes(data)
    (work / "download.json").write_text(json.dumps({
        "version": 1, "source": "https://example.test/dump.gz", "total": len(data),
        "validator": ["ETag", '"same-dump"'], "complete": False,
    }))

    def no_http(*args, **kwargs):
        pytest.fail("Complete cache must not request an invalid range at EOF")

    monkeypatch.setattr(freebase_dump, "http_chunks", no_http)
    assert b"".join(cached_http_chunks("https://example.test/dump.gz", work)) == data
    assert json.loads((work / "download.json").read_text())["complete"]


@pytest.mark.parametrize("status,etag", [(200, '"same"'), (206, '"changed"')])
def test_http_cache_refuses_ignored_range_or_changed_etag(tmp_path, monkeypatch, status, etag):
    import requests

    (tmp_path / "dump.gz").write_bytes(b"ab")
    (tmp_path / "download.json").write_text(json.dumps({
        "version": 1, "source": "https://example.test/dump.gz", "total": 4,
        "validator": ["ETag", '"same"'], "complete": False,
    }))

    class Response:
        status_code = status
        headers = {"Content-Encoding": "identity", "Content-Length": "2", "Content-Range": "bytes 2-3/4",
                   "ETag": etag}

        def raise_for_status(self):
            pass

        def close(self):
            pass

        def iter_content(self, *args):
            pytest.fail("Unsafe response bytes must not be appended")

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get(self, url, *, headers, **kwargs):
            assert headers["Range"] == "bytes=2-" and headers["If-Range"] == '"same"'
            return Response()

    monkeypatch.setattr(requests, "Session", Session)
    with pytest.raises(RuntimeError, match="ignored resume|changed during streaming"):
        b"".join(cached_http_chunks("https://example.test/dump.gz", tmp_path))
    assert (tmp_path / "dump.gz").read_bytes() == b"ab"


def test_resume_cursor_counts_physical_lines_including_comments(inputs, tmp_path, monkeypatch):
    from tkgat.kg import freebase_dump

    with gzip.open(inputs["dump"], "rt", encoding="utf-8") as handle:
        text = handle.read()
    source = tmp_path / "comments.nt"
    source.write_text("# comment\n\n" + text + text.splitlines(keepends=True)[0], encoding="utf-8")
    baseline = extract_dump(source, inputs["links"], tmp_path / "baseline.tsv")
    original = freebase_dump.rdf_rows

    def interrupted(*args, **kwargs):
        for index, row in enumerate(original(*args, **kwargs), 1):
            yield row
            if index == 3:
                raise KeyboardInterrupt

    monkeypatch.setattr(freebase_dump, "rdf_rows", interrupted)
    output, work = tmp_path / "resumed.tsv", tmp_path / "resume"
    options = {"resume_dir": work, "checkpoint_every": 2}
    with pytest.raises(KeyboardInterrupt):
        extract_dump(source, inputs["links"], output, **options)
    with sqlite3.connect(work / "facts.sqlite") as db:
        state = json.loads(db.execute("SELECT value FROM checkpoint").fetchone()[0])
        assert state["line"] == 4 and state["report"]["rdf_rows"] == 2
    monkeypatch.setattr(freebase_dump, "rdf_rows", original)
    result = extract_dump(source, inputs["links"], output, **options)
    assert result["sha256"] == baseline["sha256"]
    assert [report["rdf_rows"] for report in result["passes"]] == [11, 11, 11]


def test_resume_recovers_publication_interrupted_before_manifest(inputs, tmp_path, monkeypatch):
    from tkgat.kg import freebase_dump

    output, work = tmp_path / "resumed.tsv", tmp_path / "resume"
    original = freebase_dump.write_json

    def interrupted(path, value):
        raise KeyboardInterrupt

    monkeypatch.setattr(freebase_dump, "write_json", interrupted)
    with pytest.raises(KeyboardInterrupt):
        extract_dump(inputs["dump"], inputs["links"], output, resume_dir=work)
    assert output.exists() and not Path(str(output) + ".meta.json").exists()
    monkeypatch.setattr(freebase_dump, "write_json", original)
    result = extract_dump(inputs["dump"], inputs["links"], output, resume_dir=work)
    assert result["sha256"] == validate_extract(output)["sha256"]


def test_cli_ctrl_c_preserves_checkpoint_and_the_same_command_continues(inputs, tmp_path, monkeypatch, capsys):
    from tkgat.kg import freebase_dump

    original = freebase_dump.rdf_rows

    def interrupted(*args, **kwargs):
        for row in original(*args, **kwargs):
            yield row
            raise KeyboardInterrupt

    output, work = tmp_path / "resumed.tsv", tmp_path / "resume"
    main = runpy.run_path(str(ROOT / "scripts/01c_extract_freebase.py"))["main"]
    args = ["--dump", str(inputs["dump"]), "--snapshot-date", protocol.SNAPSHOT,
            "--item-links", str(inputs["links"]), "--pairs", str(inputs["pairs"]),
            "--out", str(output), "--resume-dir", str(work), "--checkpoint-every", "1"]
    monkeypatch.setattr(freebase_dump, "rdf_rows", interrupted)
    with pytest.raises(SystemExit) as stopped:
        main(args)
    assert stopped.value.code == 130 and (work / "facts.sqlite").exists()
    assert "Rerun the same command to continue" in capsys.readouterr().err
    monkeypatch.setattr(freebase_dump, "rdf_rows", original)
    main(args)
    assert validate_extract(output)["sha256"] == sha256_file(inputs["freebase"])


DAY = 86400


def _write_cut(path, frame, end, **extra):
    """Write pairs.tsv plus a manifest that is consistent with the rows (hash, counts, range)."""
    frame.to_csv(path, sep="\t", index=False)
    manifest = {"pair_universe": "raw_events", "timestamp_policy": "earliest_in_window", "min_events_user": 0,
                "start_inclusive": protocol.WINDOW_START, "end_exclusive": end, "pairs": len(frame),
                "users": int(frame.user.nunique()), "items": int(frame.item.nunique()),
                "min_ts": int(frame.ts.min()), "max_ts": int(frame.ts.max()), "sha256": sha256_file(path), **extra}
    Path(str(path) + ".meta.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def _subset_world(tmp_path):
    """A 14-day parent (cut + processed dataset + extraction) and its 5-day subset, all consistent."""
    import hashlib

    start = protocol.WINDOW_START
    mids = ["m.1", "m.2", "m.3"]
    parent = tmp_path / "parent"
    (parent / "kg" / "default").mkdir(parents=True)
    links = parent / "item_links.tsv"
    links.write_text("item\tfreebase_id\n" + "".join(f"{i}\t{m}\n" for i, m in enumerate(mids, 1)) + "9\t\n",
                     encoding="utf-8")
    frame = pd.DataFrame([(1, 1, start), (1, 2, start + DAY), (2, 1, start + 2 * DAY), (2, 3, start + 4 * DAY),
                          (3, 2, start + 6 * DAY), (3, 3, start + 10 * DAY)], columns=["user", "item", "ts"])
    raw = tmp_path / "raw14"
    raw.mkdir()
    parent_pairs = raw / "pairs.tsv"
    parent_cut = _write_cut(parent_pairs, frame, protocol.WINDOW_END)
    extraction = {"seed_mids_sha256": hashlib.sha256("\n".join(sorted(mids)).encode()).hexdigest(),
                  "seed_pairs_sha256": parent_cut["sha256"], "item_links_sha256": "i" * 64,
                  "source_snapshot": protocol.SNAPSHOT, "seed_scope": "protocol-v2 train items",
                  "source_fingerprint": {"sha256": "d" * 64}}
    (parent / "meta.json").write_text(json.dumps({"artifact_sha256": {"item_links.tsv": sha256_file(links)}}),
                                      encoding="utf-8")
    (parent / "kg" / "default" / "kg_meta.json").write_text(json.dumps({"inputs": {
        "protocol_v2": {"status": "proposed"}, "pairs_sha256": parent_cut["sha256"], "item_links_sha256": "i" * 64,
    }}), encoding="utf-8")
    world = {"frame": frame, "parent": parent, "parent_pairs": parent_pairs, "extraction": extraction,
             "parent_sha": parent_cut["sha256"], "pairs": tmp_path / "sub5.tsv"}
    _write_subset(world, frame[frame.ts < start + 5 * DAY])
    return world


def _write_subset(world, frame, **changes):
    manifest = {"end_exclusive": protocol.WINDOW_START + 5 * DAY, "subset_of_sha256": world["parent_sha"],
                "subset_days": 5, **changes}
    _write_cut(world["pairs"], frame, manifest.pop("end_exclusive"), **manifest)


def _check(world, **overrides):
    world = {**world, **overrides}
    return protocol.check_subset_inputs(world["pairs"], world["parent"], world["extraction"], world["parent_pairs"])


def test_subset_gate_accepts_the_real_first_days_and_labels_them(tmp_path):
    info, mids, links = _check(_subset_world(tmp_path))
    assert mids == {"m.1", "m.2", "m.3"} and "NOT decision-0021" in info["label"]
    assert info["rows_verified_against_parent"] == 4 and links[9] == ""


def test_subset_gate_rejects_rows_that_are_not_in_the_14_day_pairs(tmp_path):
    world = _subset_world(tmp_path)
    forged = world["frame"][world["frame"].ts < protocol.WINDOW_START + 5 * DAY].copy()
    forged.loc[forged.index[0], "ts"] += 60  # a consistent manifest cannot hide a changed row
    _write_subset(world, forged)
    with pytest.raises(ValueError, match="not in the 14-day cut"):
        _check(world)


def test_subset_gate_rejects_a_subset_that_drops_14_day_rows(tmp_path):
    world = _subset_world(tmp_path)
    _write_subset(world, world["frame"][world["frame"].ts < protocol.WINDOW_START + 5 * DAY].iloc[:-1])
    with pytest.raises(ValueError, match="rows missing"):
        _check(world)


def test_subset_gate_rejects_timestamps_beyond_the_declared_end(tmp_path):
    world = _subset_world(tmp_path)
    _write_subset(world, world["frame"][world["frame"].ts < protocol.WINDOW_START + 7 * DAY])  # ts of 6 days
    with pytest.raises(ValueError, match="outside its window"):
        _check(world)


def test_subset_gate_recomputes_the_manifest_range_from_the_rows(tmp_path):
    world = _subset_world(tmp_path)
    manifest_path = Path(str(world["pairs"]) + ".meta.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["max_ts"] -= 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="max_ts"):
        _check(world)


def test_subset_gate_rejects_a_changed_14_day_pairs_file(tmp_path):
    world = _subset_world(tmp_path)
    with open(world["parent_pairs"], "a", encoding="utf-8") as handle:
        handle.write("4\t4\t1\n")
    with pytest.raises(ValueError, match="SHA-256"):
        _check(world)


@pytest.mark.parametrize("change", [
    {"subset_of_sha256": "x" * 64}, {"start_inclusive": protocol.WINDOW_START + 1},
    {"end_exclusive": protocol.WINDOW_END + 1}, {"timestamp_policy": "latest"}, {"subset_days": 4},
])
def test_subset_gate_rejects_cuts_not_contained_in_the_14_day_build(tmp_path, change):
    world = _subset_world(tmp_path)
    _write_subset(world, world["frame"][world["frame"].ts < protocol.WINDOW_START + 5 * DAY], **change)
    with pytest.raises(ValueError):
        _check(world)


def test_subset_gate_rejects_parent_mapping_that_is_not_the_extraction_seed_set(tmp_path):
    world = _subset_world(tmp_path)
    with pytest.raises(ValueError, match="seed set"):
        _check(world, extraction={**world["extraction"], "seed_mids_sha256": "0" * 64})


def test_subset_gate_rejects_an_item_links_file_edited_after_the_build(tmp_path):
    world = _subset_world(tmp_path)
    with open(world["parent"] / "item_links.tsv", "a", encoding="utf-8") as handle:
        handle.write("10\tm.9\n")
    with pytest.raises(ValueError, match="recorded when the 14-day dataset was built"):
        _check(world)


@pytest.mark.parametrize("inputs", [
    {"item_links_sha256": "z" * 64}, {"pairs_sha256": "z" * 64}, {"protocol_v2": None},
    {"pretraining_subset": {"label": "another subset"}},
])
def test_subset_gate_rejects_a_parent_that_is_not_the_0021_build(tmp_path, inputs):
    world = _subset_world(tmp_path)
    path = world["parent"] / "kg" / "default" / "kg_meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["inputs"].update(inputs)
    path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError):
        _check(world)


def test_subset_items_must_be_14_day_items_with_the_same_mid():
    parent_links = {1: "m.1", 2: "m.2", 9: ""}
    protocol.check_subset_item_links([1, 2, 9], {1: "m.1", 2: "m.2"}, parent_links)
    with pytest.raises(ValueError, match="not 14-day train items"):
        protocol.check_subset_item_links([1, 5], {1: "m.1"}, parent_links)
    with pytest.raises(ValueError, match="another Freebase MID"):
        protocol.check_subset_item_links([1, 2], {1: "m.1", 2: "m.7"}, parent_links)
    with pytest.raises(ValueError, match="another Freebase MID"):
        protocol.check_subset_item_links([9], {9: "m.5"}, parent_links)


def _outputs(tmp_path):
    parent, parent_pairs = tmp_path / "proc" / "lastfm-v02-14d", tmp_path / "raw" / "lastfm-v02-14d" / "pairs.tsv"
    parent.mkdir(parents=True)
    parent_pairs.parent.mkdir(parents=True)
    return parent, parent_pairs


def test_subset_outputs_may_be_new_or_empty_directories(tmp_path):
    parent, parent_pairs = _outputs(tmp_path)
    (tmp_path / "emptyexp").mkdir()
    protocol.check_subset_outputs(tmp_path / "proc" / "sub5", tmp_path / "emptyexp", parent, parent_pairs)


def test_subset_outputs_refuse_the_14_day_directories_even_with_other_paths_changed(tmp_path):
    parent, parent_pairs = _outputs(tmp_path)
    export14 = tmp_path / "export" / "lastfm-v02-14d"
    export14.mkdir(parents=True)
    (export14 / "dataset_meta.json").write_text("{}", encoding="utf-8")
    (parent / "meta.json").write_text("{}", encoding="utf-8")
    new = tmp_path / "proc" / "sub5"
    elsewhere = tmp_path / "e"
    cases = [(parent, elsewhere), (parent / "sub", elsewhere), (tmp_path / "proc", elsewhere),
             (tmp_path / "raw" / "lastfm-v02-14d" / "x", elsewhere),
             (new, export14), (tmp_path / "proc" / "other", export14.parent)]
    for output, export in cases:
        with pytest.raises(ValueError):
            protocol.check_subset_outputs(output, export, parent, parent_pairs)


def test_subset_outputs_reuse_only_a_labelled_subset_directory(tmp_path):
    parent, parent_pairs = _outputs(tmp_path)
    out, exp = tmp_path / "proc" / "sub5", tmp_path / "exp5"
    (out / "kg" / "default").mkdir(parents=True)
    exp.mkdir()
    (out / "train.csv").write_text("x", encoding="utf-8")
    (exp / "train.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="not a labelled"):
        protocol.check_subset_outputs(out, exp, parent, parent_pairs)
    (out / "kg" / "default" / "kg_meta.json").write_text(json.dumps({"inputs": {"pretraining_subset": {"a": 1}}}),
                                                         encoding="utf-8")
    with pytest.raises(ValueError, match="not a labelled"):
        protocol.check_subset_outputs(out, exp, parent, parent_pairs)  # export still unlabelled
    (exp / "dataset_meta.json").write_text(json.dumps({"pretraining_subset": {"a": 1}}), encoding="utf-8")
    protocol.check_subset_outputs(out, exp, parent, parent_pairs)


def test_02b_subset_needs_explicit_output_dirs_and_the_parent_mapping(tmp_path):
    main = runpy.run_path("scripts/02b_build_lastfm_from_raw.py")["main"]
    base = ["--pairs", str(tmp_path / "p.tsv"), "--pretraining-subset-of", str(tmp_path / "parent")]
    for extra in ([], ["--out", str(tmp_path / "o")], ["--export-dir", str(tmp_path / "e")],
                  ["--out", str(tmp_path / "o"), "--export-dir", str(tmp_path / "e"), "--item-links", "other.tsv"]):
        with pytest.raises(SystemExit):
            main(base + extra)
