# 0022 - Amendment 1 of 0021: structural cut of the 14-day KG (rule C)

- Status: **proposed** (2026-11-30, Triet). Not accepted until Phon has approved it in a pull request (0021 section 8, rules 1 and 5).
  Triet reported on 2026-11-30 that Phon agreed to rule C in conversation; that is not an approval and has to be repeated in the pull request.
- Amends 0021 section 3 (items 7 and 10, the KG of the 14-day dataset) and section 7 (compute). It changes nothing else: window, split, 10-core, formula,
  seeds, grids and the rule that test is scored once stay as written in 0021.
- Why it is a separate file: 0021 section 8 rule 5 (a frozen item is changed only by its own pull request with both approvals and a reason).

## 1. Context
1. The real 14-day dataset (`lastfm-v02-14d`, window 2014-03-18 to 2014-04-01, 71,541 train items) has a KG of **14,734,261 triples and
   12,387,586 entities** (`kg/default`, t1 equals t2). One entity, Freebase `m.0kpv11`, is the tail of 10,888,181 triples (73.9% of all triples).
2. Cause (two facts that were not in the text of 0021):
   - The KG is built two-hop from the train items (decision 0018 of the archive tags, kept by the extraction of script 01c).
   - The KG frequency thresholds of the old pull request (entity 10, relation 50) are **disabled** in the 14-day build: `entity_min = relation_min = 1`
     in `kg_meta.json` (`protocol_v2`). Phon confirmed the removal on 2026-11-26 and it is written in `docs/lastfm-v02-data.md`
     ("no extra KG frequency pruning"), but 0021 section 3 does not say it. The removal was a decision of the data pipeline (Phon), not an error in the run.
3. Consequence for compute: the full KG is not expected to fit a KG model on the Kaggle T4 (about 14.5 GiB free) and was not trained. The memory
   estimate for the cut KG below is 8.9 to 14.0 GiB. **These are estimates from the graph size, not measurements on a GPU.**

## 2. Decision
1. **Rule C ("dated-relations").** Keep the relations that have at least 5% dated triples, on the t1 KG of the 14-day dataset (all facts predate the
   cut, so t1 equals t2). Drop every other relation and every entity left without a kept triple. Items are never dropped and keep ids 0..70,540,
   so the split files and the `item` keys stay valid.
2. **Threshold.** 5%. The set of kept relations is the same for any threshold above 0.35% and up to 33.2%: the dated share of the nine relations is
   0.35% (`common.topic.notable_types`), 91.8%, 95.9%, 33.2%, 77.8%, 0.0012%, 0.0006%, 0.0012% and 97.0% (table in section 3). No threshold was tuned.
3. **Selection uses structure only.** The rule reads relation counts and date coverage of the KG. No model score (validation or test) was read.
   The rule fits the model being studied: a relation without dates carries no time signal for Stage 2 and, for the KG baseline, is the
   relation that holds the hub. All KG models (KGAT, T-KGAT Stage 1 and 2, the controls) use the same cut KG.
4. **Models that do not read the KG** (BPR-MF, KGAT-noKG, MostPop) are not affected: `kgat_nokg` builds an empty KG (`no_kg` in
   `src/tkgat/kg/ckg.py`). Their runs on the 14-day dataset (including the Kaggle runs of Triet's account) stay valid. (To be confirmed by Phon in review.)
5. **Tool and provenance.** `scripts/17_filter_kg.py` (branch `feat/kg-cut-rule-c`, commit `0642786`) writes the cut KG to a new directory, reads the source read-only,
   refuses a non-empty output, and stores the rule, its parameters, the counts and the SHA-256 of the source files in `kg_meta.json` (`kg_filter`).
   Every other field of that meta file is copied from the source and describes the source, not the cut KG.
6. **Rule 6 of section 8 still holds**: nothing is deleted. The full KG stays in the dataset as `kg/default`; the cut KG is a separate directory.

## 3. Numbers (script output of 2026-11-30, source read-only)
| | Full KG | Rule C | 10/50 (comparison, one pass) |
|---|---:|---:|---:|
| Triples | 14,734,261 | 2,081,567 | 338,755 |
| Entities (items included) | 12,387,586 | 1,453,963 | 129,654 |
| Dated triples | 1,975,912 | 1,933,142 (97.8% of the dated triples kept) | 269,336 |
| Items with at least one kept triple | not computed here | 41,507 of 71,541 (58.0%) | 12,149 of 71,541 (17.0%) |

- Relations kept by rule C: 1 `music.recording.releases` (686,578 triples), 2 `music.recording.artist` (1,277,705), 3 `music.recording.engineer`
  (32,469), 4 `music.recording.producer` (84,220), 8 `music.recording.featured_artists` (595).
- Relations dropped: 0 `common.topic.notable_types` (dated share 0.35%; the hub is its tail), 5 `canonical_version`, 6 `song`, 7 `single.versions` (about 0.001% dated).
- Of the kept triples, 181,444 have an item as head; the others come from the second hop.
- 10/50 (`--rule freq`, entity 10, relation 50, one pass on the source degrees; run on 2026-11-30 into a scratch directory) is shown only because it was the old default. It keeps 12,149 items (17.0%) with any entity, which is too little coverage for a KG comparison, so it is not proposed.
- The full-KG column comes from `kg_meta.json` of the source dataset and from the script's first log line; the 10/50 column and the rule C column come from the script. Phon is asked to reproduce them in review.

SHA-256 of the source KG (`kg_t1.tsv`, equal to `kg_t2.tsv`): `73549acc26d0b32170a234377a285c06def7ce7be009daad2124038c36cd817e`; source dates
(`kg_t1_dates.tsv`): `070535f2f0431c208873ea207834008b74affb4f6771590e9d7c96a840518aa9`.
Cut KG files: `kg_t1.tsv` `4fa2188ca8fd1732b0002d582f8b8452d7131f0c07b44ceae8907e3477f12e48`; `kg_t1_dates.tsv`
`a57b8c948dd8921fba18e9777e7966da98b096a0bdf3a28f31223ee154a7f953`; `entities.csv` `64cfd68eb68ca1a5c350d9699ff475f45f45c322618e3659d568846346811f79`;
`relations.csv` `09eba7900552dd897df644aea261f223ca9b338c691d6a87b29ad0cd71d90a26`. The same rule on the same source gave the same triple and entity files in each of
three runs on 2026-11-30.

## 4. Pre-training subset (disclosure, no protocol change)
To use the Kaggle quota before the full 14-day dataset could be trained, a shorter window is cut from the first days of the 14-day `pairs.tsv`
(`scripts/01b2_subwindow_from_pairs.py`, `02b_build_lastfm_from_raw.py --pretraining-subset-of`, pull request #53). It reuses the Freebase extraction of the 14-day run and is
labelled "pre-training subset of the 0021 14-day window; NOT decision-0021 data". Its numbers are never official results. The 14-day outputs are protected against overwrite.

## 5. Consequences
1. KG results are reported on the cut KG and say so: "KG cut to the relations with at least 5% dated triples (amendment 0022); full KG 14.7 M triples
   not trained". The limitation goes to the report (0021 section 9): the KG has 5 of 9 relations, and 42% of the items have no kept fact.
2. The "KG coverage" of 0021 section 3 item 10 is reported as two rates for the cut KG: items linked to a MID (unchanged) and items with a kept fact (58.0%).
3. If a KG model still does not fit on the T4 (the benchmark of 3 epochs per KG model decides, `--check-only` first), a tighter rule needs a new amendment; the
   memory estimates above are not a guarantee.
4. The wall-clock estimate of 0021 section 7 item 4 is replaced by the benchmark on the cut KG once it exists. Any cut of seeds or models (section 7 item 5)
   is written in its own commit before a test score is opened. Every run until then uses `--val-only`.

## 6. Open points for Phon
- Approve or reject rule C and the 5% threshold in the pull request.
- Confirm that the disabled 10/50 is correctly described in section 1 item 2.
- Reproduce the counts of section 3 from the source dataset.
- Confirm that KGAT-noKG and BPR-MF results on the 14-day dataset are not affected (section 2 item 4).
