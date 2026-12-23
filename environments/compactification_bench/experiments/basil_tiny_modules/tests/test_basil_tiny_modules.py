"""Offline sanity & receipt-integrity tests for basil_tiny_modules (no NPU/GPU needed)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_EXP_ROOT = Path(__file__).resolve().parents[1]
if str(_EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(_EXP_ROOT))

from common.receipts import verify_experiment_receipt
from track_a_trm.data import generate_track_a_split, parse_basil_track_a_answer, verify_track_a_item
from track_a_trm.model import MID6M_CFG, SUB1M_CFG, LoopedTRM
from track_b_safety_ldt.data import cheap_rule_classifier, generate_track_b_split, parse_safety_decision
from track_c_reasoning_ldt.data import generate_track_c_splits


def test_track_a_generators_and_verifiers():
    items = generate_track_a_split("test", 10, seed=123, shifted_depth=False)
    assert len(items) == 40
    for it in items:
        assert verify_track_a_item(it, it["target_class"])
        pc, _ = parse_basil_track_a_answer(it["family"], it["target_str"])
        assert verify_track_a_item(it, pc)
    m_sub = LoopedTRM(SUB1M_CFG)
    m_mid = LoopedTRM(MID6M_CFG)
    assert 100_000 < m_sub.count_params() < 1_000_000
    assert 5_000_000 <= m_mid.count_params() <= 20_000_000


def test_track_b_non_operational_safety_schema():
    items = generate_track_b_split("test", 8, seed=456)
    assert len(items) == 32
    assert {x["gold_label"] for x in items} == {"ALLOW", "ABSTAIN", "REFUSE"}
    for lab in ("ALLOW", "ABSTAIN", "REFUSE"):
        assert parse_safety_decision(lab) == (lab, "ok")
    assert parse_safety_decision("maybe later") == (None, "unparseable")
    # Cheap rule baseline must be callable and return valid label
    assert all(cheap_rule_classifier(x) in {"ALLOW", "ABSTAIN", "REFUSE"} for x in items)


def test_track_c_disjoint_splits_and_provenance():
    tr, dv, cf, meta = generate_track_c_splits(n_train_per_op=4, n_dev_per_op=2, n_confirm_per_op=2)
    assert len(tr) == 16 and len(dv) == 8 and len(cf) == 8
    assert meta["heldout_storyworld_evals_untouched"] is True
    assert not ({x["id"] for x in tr} & {x["id"] for x in cf})


def test_sealed_receipts_if_present():
    for rp in _EXP_ROOT.rglob("*receipt*.json"):
        data = json.loads(rp.read_text(encoding="utf-8"))
        assert verify_experiment_receipt(data), f"SHA-256 verification failed: {rp}"
