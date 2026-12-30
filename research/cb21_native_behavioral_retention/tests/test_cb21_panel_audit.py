"""CPU unit tests for CompactificationBench 2.1 live panel runner & audit helpers."""

from __future__ import annotations

import sys
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = STUDY_ROOT.parents[1]
for _p in (STUDY_ROOT / "src", REPO_ROOT / "environments" / "compactification_bench"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from compactification_bench.native_behavior import generate_cb21_splits, split_sha256
from run_cb21_panel import (
    WEIGHT_SHA256,
    _arm_specs,
    _paired_root_nats_ci_95,
    _prompt_for_policy,
)


def test_14_arm_factorial_panel_and_distinct_hashes() -> None:
    specs = _arm_specs()
    assert len(specs) == 14
    ids = [s["arm_id"] for s in specs]
    assert len(set(ids)) == 14
    assert len(set(WEIGHT_SHA256.values())) == 5
    # Verify all three isolated axes (quantization, recurrence, workspace) are represented
    assert any(s["quant_nf4"] for s in specs if s["family"] == "nanbeige")
    assert any(s["quant_nf4"] for s in specs if s["family"] == "aleph")
    assert any(s["num_loops"] == 1 for s in specs if s["family"] == "nanbeige")
    assert any(s["num_loops"] == 2 for s in specs if s["family"] == "basil")
    assert any(s["num_loops"] == 1 for s in specs if s["family"] == "aleph")
    assert sum(1 for s in specs if s["workspace_policy"] == "workspace_full") == 4


def test_workspace_policy_billing_and_paired_nats_ci() -> None:
    splits = generate_cb21_splits()
    assert split_sha256(splits["dev"]) == "2b58c5aec5593b3827e55cb38fd28ab8cf501765d9f3605050c84230a34a0a90"
    assert split_sha256(splits["confirm"]) == "62f51ef5edb9693600ad15b1ec45048dc1a250e9a88906fab2724f581fb0d6c0"

    item = splits["dev"][0]
    p_comp, b_comp, ext_comp = _prompt_for_policy(item, "workspace_compact")
    p_full, b_full, ext_full = _prompt_for_policy(item, "workspace_full")
    assert ext_comp > 0 and ext_full == 0
    assert b_full > b_comp
    assert len(p_full) > len(p_comp)

    cand = [{"case_id": f"c{i}", "root_id": f"r{i}", "answer_nats_per_byte": 0.4} for i in range(24)]
    ref = [{"case_id": f"c{i}", "root_id": f"r{i}", "answer_nats_per_byte": 0.6} for i in range(24)]
    res = _paired_root_nats_ci_95(cand, ref)
    assert res["n_roots"] == 24
    assert abs(res["mean_delta_nats_per_byte"] - (-0.2)) < 1e-6
    assert res["root_ci_95"] == [-0.2, -0.2]
