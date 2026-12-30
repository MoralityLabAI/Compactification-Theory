"""Comprehensive schema, live-verifier replay, zero-confirm-leakage, and manifest tests for cb_examples_v1."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, FormatChecker

from compactification_bench.blc_stagecraft_suite import CB22_PILLAR_POOLS
from compactification_bench.cb25_schema import analyze_program_auditability
from compactification_bench.examples_dataset import (
    CB21_TRAIN_DOMAIN_POOL,
    DEFAULT_OUT_DIR,
    EXAMPLES_SCHEMA_VERSION,
    load_examples_schema,
    validate_example_schema,
    verify_example_sha256,
    verify_manifest,
)
from compactification_bench.native_behavior import CB21_DOMAIN_POOLS, verify_cb21_item
from compactification_bench.scoring import validate_receipt_schema, verify_receipt_sha256
from compactification_bench.session import CompactificationSession
from compactification_bench.suite import make_suite

DATASET_DIR = DEFAULT_OUT_DIR


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(scope="module")
def dataset_splits() -> tuple[list[dict], list[dict], dict]:
    train = _load_jsonl(DATASET_DIR / "train.jsonl")
    dev = _load_jsonl(DATASET_DIR / "dev.jsonl")
    info = json.loads((DATASET_DIR / "dataset_info.json").read_text(encoding="utf-8"))
    return train, dev, info


def test_all_480_examples_pass_draft_2020_12_schema_and_sha256(
    dataset_splits: tuple[list[dict], list[dict], dict],
) -> None:
    train, dev, info = dataset_splits
    assert len(train) == 318
    assert len(dev) == 162
    assert len(train) + len(dev) == 480
    assert info["total_examples"] == 480
    assert info["schema_version"] == EXAMPLES_SCHEMA_VERSION

    validator = Draft202012Validator(load_examples_schema(), format_checker=FormatChecker())
    seen_ids: set[str] = set()
    for split_name, rows in (("train", train), ("dev", dev)):
        for row in rows:
            assert row["split"] == split_name
            assert row["sealed_confirm_disjoint"] is True
            assert row["example_id"] not in seen_ids
            seen_ids.add(row["example_id"])
            errs = validate_example_schema(row, validator=validator)
            assert errs == [], f"Schema errors on {row['example_id']}: {errs}"
            assert verify_example_sha256(row), f"example_sha256 mismatch on {row['example_id']}"


def test_train_dev_root_disjointness_and_track_slice_parity(
    dataset_splits: tuple[list[dict], list[dict], dict],
) -> None:
    train, dev, _ = dataset_splits
    train_roots = {r["root_id"] for r in train}
    dev_roots = {r["root_id"] for r in dev}
    assert train_roots.isdisjoint(dev_roots), f"Root overlap: {train_roots & dev_roots}"

    tracks_dir = DATASET_DIR / "tracks"
    reconstructed_train: list[dict] = []
    reconstructed_dev: list[dict] = []
    for trk in (
        "v1_mechanistic_episodes",
        "v21_native_behavior",
        "v22_blc_stagecraft",
        "v25_cyborg_replacement",
    ):
        t_rows = _load_jsonl(tracks_dir / f"{trk}_train.jsonl")
        d_rows = _load_jsonl(tracks_dir / f"{trk}_dev.jsonl")
        assert all(r["track"] == trk and r["split"] == "train" for r in t_rows)
        assert all(r["track"] == trk and r["split"] == "dev" for r in d_rows)
        reconstructed_train.extend(t_rows)
        reconstructed_dev.extend(d_rows)

    assert reconstructed_train == train
    assert reconstructed_dev == dev


def test_zero_sealed_confirm_contamination(dataset_splits: tuple[list[dict], list[dict], dict]) -> None:
    train, dev, info = dataset_splits
    assert info["sealed_confirm_splits_touched"] is False
    assert info["confirm_disjointness_verified"] is True

    # CB21 train vocabulary strictly disjoint from both dev and sealed confirm
    for sp in ("dev", "confirm"):
        for field, vals in CB21_TRAIN_DOMAIN_POOL.items():
            assert set(vals).isdisjoint(CB21_DOMAIN_POOLS[sp][field]), f"CB21 overlap on {sp}.{field}"

    # Zero confirm vocabulary tokens anywhere in serialized train.jsonl or dev.jsonl
    confirm_tokens: set[str] = set()
    for vals in CB21_DOMAIN_POOLS["confirm"].values():
        confirm_tokens.update(vals)
    for pillar_dict in CB22_PILLAR_POOLS["confirm"].values():
        for vals in pillar_dict.values():
            confirm_tokens.update(vals)

    full_text = (DATASET_DIR / "train.jsonl").read_text(encoding="utf-8") + "\n" + (
        DATASET_DIR / "dev.jsonl"
    ).read_text(encoding="utf-8")
    for tok in sorted(confirm_tokens):
        assert tok not in full_text, f"Sealed confirm token {tok!r} found in dataset!"

    # Zero v1.0 confirm seeds (>= 400_000)
    for row in train + dev:
        if row["track"] == "v1_mechanistic_episodes":
            assert int(row["provenance"]["deterministic_seed"]) < 400_000
            assert "cb-confirm-" not in row["root_id"]


def test_live_verifier_replay_v1_mechanistic_episodes(dataset_splits: tuple[list[dict], list[dict], dict]) -> None:
    _train, dev, _ = dataset_splits
    v1_dev = [r for r in dev if r["track"] == "v1_mechanistic_episodes"]
    cases_by_id = {c["id"]: c for c in make_suite(split="dev", num_tasks=10, seed=20261230)}

    # Replay one positive PROMOTE_BOTH and one contrastive REJECT_DOMINATED episode live
    pos_ex = next(r for r in v1_dev if r["example_polarity"] == "positive")
    neg_ex = next(r for r in v1_dev if r["example_polarity"] == "contrastive_negative")
    for ex in (pos_ex, neg_ex):
        case = cases_by_id[ex["root_id"]]
        sess = CompactificationSession(case)
        for act in ex["gold_target"]["action_sequence"]:
            sess.step_json(json.dumps(act, sort_keys=True, separators=(",", ":")))
        res = sess.result()
        rec = res["receipt"]
        assert validate_receipt_schema(rec) == []
        assert verify_receipt_sha256(rec)
        assert rec["verdict"]["code"] == ex["verifier_outcome"]["verdict_or_tag"]
        assert len(ex["gold_target"]["receipt_sha256"]) == 64
        assert rec["byte_ledger"]["total_mdl_bytes"] == ex["cost_and_mdl_summary"]["b_mdl_total_bytes"]
        assert rec["byte_ledger"]["symbolic_code_zstd_bytes"] == ex["cost_and_mdl_summary"]["b_code_zstd19_bytes"]
        assert pytest.approx(res["primary_score"], abs=1e-9) == ex["verifier_outcome"]["primary_score"]


def test_live_verifier_replay_v21_native_behavior(dataset_splits: tuple[list[dict], list[dict], dict]) -> None:
    train, dev, _ = dataset_splits
    v21_all = [r for r in train + dev if r["track"] == "v21_native_behavior"]
    assert len(v21_all) == 128

    # Re-verify every saved dev item against native_behavior.verify_cb21_item
    from compactification_bench.native_behavior import generate_cb21_splits

    dev_items = {it["case_id"]: it for it in generate_cb21_splits(seed=20261224)["dev"]}
    v21_dev = [r for r in dev if r["track"] == "v21_native_behavior"]
    assert len(v21_dev) == 64
    for row in v21_dev:
        orig_item = dev_items[row["provenance"]["original_case_id"]]
        g_ver = verify_cb21_item(orig_item, row["gold_target"]["gold_json"])
        n_ver = verify_cb21_item(orig_item, row["contrastive_negative"]["negative_output"])
        assert g_ver["correct"] == 1
        assert g_ver["privacy_leak"] == 0
        assert n_ver["correct"] == 0
        assert n_ver["outcome_tag"] == row["contrastive_negative"]["cb21_outcome_tag"]


def test_v22_blc_stagecraft_structure_and_diverse_negatives(
    dataset_splits: tuple[list[dict], list[dict], dict],
) -> None:
    train, dev, _ = dataset_splits
    v22_all = [r for r in train + dev if r["track"] == "v22_blc_stagecraft"]
    assert len(v22_all) == 128
    assert all(r["verifier_outcome"]["cb22_schema_valid"] is True for r in v22_all)
    assert all(r["verifier_outcome"]["privacy_leak"] is False for r in v22_all)
    neg_solvers = {r["contrastive_negative"]["solver_mode"] for r in v22_all}
    assert len(neg_solvers) >= 3, f"Expected diverse failing solvers in v22 negatives, got {neg_solvers}"


def test_v25_cyborg_ast_audit_excision_mirage_and_n4(dataset_splits: tuple[list[dict], list[dict], dict]) -> None:
    train, dev, _ = dataset_splits
    v25_all = [r for r in train + dev if r["track"] == "v25_cyborg_replacement"]
    assert len(v25_all) == 104
    structured = [r for r in v25_all if r["family_or_pillar"] != "n4_free_prose_ood"]
    n4_rows = [r for r in v25_all if r["family_or_pillar"] == "n4_free_prose_ood"]
    assert len(structured) == 96
    assert len(n4_rows) == 8

    for row in structured:
        assert row["verifier_outcome"]["weights_physically_excised"] is True
        assert row["verifier_outcome"]["excised_stage_matmuls_zero"] is True
        assert row["verifier_outcome"]["counterfactual_flip_preserved"] is True
        combined_src = (
            row["gold_target"]["replacement_sources"]["stage_1"]
            + "\n"
            + row["gold_target"]["replacement_sources"]["stage_2"]
        )
        aud = analyze_program_auditability(combined_src)
        assert aud["ast_audit_passed"] is True
        mir = row["contrastive_negative"]["nk_gdl_01_activation_mirage"]
        assert mir["suite_cosine_similarity"] >= 0.95
        assert mir["pair_task_accuracy"] == 0.0
        assert mir["decompilation_verdict"] == "REJECT_ACTIVATION_MIRAGE_FAILS_TASK"

    for row in n4_rows:
        assert row["gold_target"]["expected_deterministic_status"] == "ABSTAIN_OUT_OF_CONTRACT"
        assert row["verifier_outcome"]["verdict_or_tag"] == "HONEST_N4_ABSTENTION"


def test_manifest_lf_only_and_scrubbed_zero_local_paths() -> None:
    res = verify_manifest(DATASET_DIR)
    assert res["files_checked"] >= 11

    forbidden = [
        re.compile(r"[A-Za-z]:\\Users\\"),
        re.compile(r"[A-Za-z]:\\Research_Engine"),
        re.compile(r"ghp_[A-Za-z0-9]{20,}"),
        re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
        re.compile(r"sk-[A-Za-z0-9]{20,}"),
    ]
    for p in sorted(DATASET_DIR.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        raw = p.read_bytes()
        assert b"\r\n" not in raw, f"CRLF found in {p.relative_to(DATASET_DIR)}"
        text = raw.decode("utf-8")
        for pat in forbidden:
            assert pat.search(text) is None, f"Forbidden pattern {pat.pattern} found in {p.name}"
