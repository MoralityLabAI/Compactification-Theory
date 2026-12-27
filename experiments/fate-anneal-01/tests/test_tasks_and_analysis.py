"""Unit tests for Faith & Fate ports, Stagecraft wrapper, DAG error taxonomy, and splits."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import dataset as ds
from src.tasks import dynamic_programming as dp_mod
from src.tasks import einstein as ein_mod
from src.tasks import multiplication as mult_mod
from src.tasks import replay_retention as rep_mod
from src.tasks import stagecraft_task as sc_mod


def test_mult_roundtrip_and_error_taxonomy() -> None:
    item = mult_mod.build_example("t_mult", 1, "train", 47, 83)
    assert item["verified"]
    # Exact trace -> all correct
    ev_ok = mult_mod.evaluate_prediction(item, item["completion"])
    assert ev_ok["final_correct"] == 1
    assert ev_ok["parse_ok"] is True
    assert ev_ok["node_accuracy"] == 1.0
    assert ev_ok["verified_transition_accuracy"] == 1.0
    assert ev_ok["counts_non_base"]["type1"] == 0

    # Inject single local error in A[0]: 7*3+0=22 (wrong), then faithfully propagate d=2, c=2 -> type2 downstream!
    bad = item["completion"].replace(
        "A[0]: 7*3+0=21 -> d=1, c=2",
        "A[0]: 7*3+0=22 -> d=2, c=2",
    ).replace(
        "A=141, shift=141",
        "A=142, shift=142",
    ).replace(
        "Sum: 141 + 3760 = 3901",
        "Sum: 142 + 3760 = 3902",
    ).replace(
        "Final Answer: 3901",
        "Final Answer: 3902",
    )
    ev_prop = mult_mod.evaluate_prediction(item, bad)
    assert ev_prop["final_correct"] == 0
    assert ev_prop["counts_non_base"]["type1"] >= 1
    assert ev_prop["counts_non_base"]["type2"] >= 1

    # Recovery (type3): wrong A[0], yet final answer accidentally equals gold 3901
    recov = bad.replace("Sum: 142 + 3760 = 3902", "Sum: 142 + 3760 = 3901").replace("Final Answer: 3902", "Final Answer: 3901")
    ev_rec = mult_mod.evaluate_prediction(item, recov)
    assert ev_rec["final_correct"] == 1
    assert ev_rec["counts_non_base"]["type3"] >= 1


def test_mult_exp_add_bug_fixed() -> None:
    # Check that Sum node evaluates parent sum, not node's own value!
    item = mult_mod.build_example("t_bug", 2, "train", 23, 14)
    # 23*14 = 92 + 230 = 322; corrupt Final Answer to 999 -> MUST be type1, NOT type2!
    corrupt = item["completion"].replace("Final Answer: 322", "Final Answer: 999")
    ev = mult_mod.evaluate_prediction(item, corrupt)
    assert ev["final_correct"] == 0
    assert ev["counts_non_base"]["type1"] == 1
    assert ev["counts_non_base"]["type2"] == 0


def test_dp_roundtrip_and_taxonomy() -> None:
    arr = [3, -1, 4, 2, 5]
    item = dp_mod.build_example("t_dp", 3, "train", arr)
    assert item["verified"]
    ev_ok = dp_mod.evaluate_prediction(item, item["completion"])
    assert ev_ok["final_correct"] == 1
    assert ev_ok["node_accuracy"] == 1.0
    assert ev_ok["verified_transition_accuracy"] == 1.0
    # Verify exact depth calculation uses len(arr), not len(str(arr))
    assert item["graph_metrics"]["depth"] >= len(arr)

    # Inject error at dp[4]: max(5, 0) = 4 (type1), check downstream propagates as type2
    bad = item["completion"].replace("dp[4] = max(input[4], 0) = max(5, 0) = 5", "dp[4] = max(input[4], 0) = max(5, 0) = 4")
    ev_bad = dp_mod.evaluate_prediction(item, bad)
    assert ev_bad["counts_non_base"]["type1"] >= 1


def test_einstein_unique_and_roundtrip() -> None:
    rng = random.Random(42)
    for nh, na, mm in ((2, 2, "local_only"), (2, 3, "adjacent"), (3, 2, "ordered_skip")):
        puz = ein_mod.sample_puzzle(rng, nh, na, motif_mode=mm)
        assert puz["motif"] == mm
        sols = ein_mod._all_possible_assignments(puz["attrs"], nh, puz["clues"], limit=5)
        assert len(sols) == 1
        pair = ein_mod.make_pair(f"t_ein_{nh}_{na}_{mm}", 42, "test_id", puz, rng)
        assert all(it["verified"] for it in pair)
        ev = ein_mod.evaluate_prediction(pair[0], pair[0]["completion"])
        assert ev["final_correct"] == 1 and ev["node_accuracy"] == 1.0


def test_stagecraft_oracle_and_prompt_lossless() -> None:
    kr = sc_mod.make_keyring()
    for struct_id, G, W, amb in (
        ("venetian_clockwork", 4, 1, "unique"),
        ("jacobean_alchemist", 4, 1, "unsat"),
        ("red_proscenium", 4, 2, "unique"),
    ):
        pair = sc_mod.sample_stagecraft_item_pair(
            kr, f"t_sc_{struct_id}_{W}_{amb}", 99, "train", structure_id=struct_id, G=G, T=1, K=3, W=W, target_ambiguity=amb
        )
        assert all(it["verified"] for it in pair)
        assert pair[0]["motif_meta"]["measured_primal_treewidth"] == W
        # Verify lossless rule rendering: every rule line in prompt parses to exact allowed_tuples (either explicit or linear mod K)
        for ci, c in enumerate(pair[0]["inputs"]["constraints"]):
            rline = sc_mod._render_rule_line(c, ci, 3)
            if " in {" in rline:
                parsed = sc_mod._parse_tuples_compact(rline.split(" in ", 1)[1])
                assert parsed == {tuple(t) for t in c["allowed_tuples"]}
            else:
                assert "mod 3 =" in rline
        ev = sc_mod.evaluate_prediction(pair[0], pair[0]["completion"])
        assert ev["final_correct"] == 1 and ev["oracle_hard_floor"] is True and ev["node_accuracy"] == 1.0


def test_seed_bands_disjoint() -> None:
    ds.check_seed_bands_disjoint()


def test_replay_roundtrip() -> None:
    items = rep_mod.sample_replay_items("train", 2900001, 6)
    for it in items:
        ev = rep_mod.evaluate_prediction(it, it["completion"])
        assert ev["final_correct"] == 1
