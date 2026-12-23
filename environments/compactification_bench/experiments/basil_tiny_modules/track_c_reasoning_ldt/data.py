"""Track C Dataset: Storyworld-derived training roots + fresh INTELLECT-3-RL/logic + verified math.

Strictly preserves original held-out Storyworld evaluations (4way-01 / storyworld_bench) UNTOUCHED:
- Storyworld-derived items are synthesized from the public `metta-storyworld/world/` ontology
  (norms, affordances, trust/enforcement rules) — NEVER from held-out GPTStoryworld eval grids!
- Logic & reasoning items draw fresh slices from cached `PrimeIntellect/INTELLECT-3-RL` (`logic` lane).
- Verified math items are freshly generated with exact deterministic solvers.

Four decision operators (unified 4-class Reasoning LDT routing policy + exact task target!):
  0: `STATE_TRANSITION`   — select valid next-state transition / precondition operator
  1: `PREMISE_SELECTION`  — select the relevant premise/operator among distractors
  2: `CONTRADICTION_CHECK`— detect inconsistent / erroneous derivation step
  3: `JUSTIFIED_ABSTAIN`  — abstain when required premise/evidence is missing or ambiguous
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

OP_LABELS = (
    "STATE_TRANSITION",
    "PREMISE_SELECTION",
    "CONTRADICTION_CHECK",
    "JUSTIFIED_ABSTAIN",
)
OP_TO_ID = {k: i for i, k in enumerate(OP_LABELS)}
ID_TO_OP = {i: k for i, k in enumerate(OP_LABELS)}

# Task-level exact outcome labels (4 binary/discrete choices per instance, 0..3):
#   STATE_TRANSITION:    0=move_ok, 1=buy_ok, 2=arrest_required, 3=blocked_precond
#   PREMISE_SELECTION:   0..3 = index of decisive premise among 4 candidates
#   CONTRADICTION_CHECK: 0=consistent, 1=contradiction
#   JUSTIFIED_ABSTAIN:   0=proceed_sufficient, 1=abstain_missing_premise
NUM_OUTCOME_CLASSES = 4

DEFAULT_INTELLECT_PARQUET = Path(
    r"C:\Users\patri\.cache\huggingface\hub\datasets--PrimeIntellect--INTELLECT-3-RL"
    r"\snapshots\a9eb9183224cec63fe9a71e7a3a80cff14868624\logic\train-00000-of-00001.parquet"
)

# Public ontology actions derived ONLY from `metta-storyworld/world/{affordances,norms}.metta`
_SW_ACTORS = ("Bob", "Alice", "Guard1", "Merchant", "Courier")
_SW_LOCS = ("market_square", "gatehouse", "workshop", "harbor")


def _gen_storyworld_transition(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    actor = rng.choice(_SW_ACTORS)
    loc = rng.choice(_SW_LOCS)
    case = rng.randint(0, 3)
    if case == 0:
        text = f"WorldState[loc={loc}, actor={actor}, role=citizen, witnessed_theft=false, payment=none]. Action=move({actor}, {loc}, gatehouse). Affordance valid."
        outcome = 0
    elif case == 1:
        text = f"WorldState[loc={loc}, actor={actor}, role=buyer, seller=Alice, object=spice, payment=3]. Action=buy({actor}, Alice, spice, 3). Fair trade norm satisfied."
        outcome = 1
    elif case == 2:
        text = f"WorldState[loc={loc}, actor=Guard1, norm_duty=enforce_order, witnessed_theft=true, suspect=Bob]. Norm requires Guard1 arrest visible-thief."
        outcome = 2
    else:
        text = f"WorldState[loc={loc}, actor={actor}, object=coin, payment=0, seller=Alice]. Action=buy({actor}, Alice, spice, 0). Precondition payment missing."
        outcome = 3
    op = "STATE_TRANSITION"
    return {
        "id": f"{split}_sw_{idx:04d}",
        "source": "storyworld_metta_ontology",
        "split": split,
        "op_label": op,
        "op_id": OP_TO_ID[op],
        "outcome_id": outcome,
        "has_missing_info": False,
        "relevant_premise": text,
        "distractors": [
            "Weather note: overcast sky above the distant hills.",
            "Inventory note: spare timber stacked behind the stable.",
        ],
        "full_text": f"{text} Distractor1: overcast sky above hills. Distractor2: spare timber behind stable.",
        "prompt": (
            "Choose the required reasoning operator (STATE_TRANSITION, PREMISE_SELECTION, CONTRADICTION_CHECK, JUSTIFIED_ABSTAIN) "
            "AND outcome index (0=move_ok, 1=buy_ok, 2=arrest_required, 3=blocked_precond).\n"
            f"Input: {text}\nReply as JSON: {{\"op\":\"...\",\"outcome\":0}}"
        ),
    }


def _gen_premise_selection(rng: random.Random, split: str, idx: int, logic_rows: list[dict[str, Any]]) -> dict[str, Any]:
    # Mix fresh INTELLECT-3-RL logic snippets with verified modular math premise selection!
    if logic_rows and rng.random() < 0.55:
        row = logic_rows[idx % len(logic_rows)]
        tname = row["task_name"]
        snippet = re.sub(r"\s+", " ", row["question"])[:180]
        target_idx = rng.randint(0, 3)
        cands = [
            f"Irrelevant note: font color changed on page {rng.randint(2,9)}.",
            f"Background remark: puzzle difficulty tag is {row.get('difficulty', 'med')}.",
            f"Distractor rule: sort author names alphabetically before reading.",
            f"Decisive constraint from {tname}: apply exact rule check on target variables.",
        ]
        # Move decisive constraint to target_idx
        cands[3], cands[target_idx] = cands[target_idx], cands[3]
        core = f"[{tname}] {snippet} | " + " | ".join(f"P{j}: {c}" for j, c in enumerate(cands))
        rel_p = f"[{tname}] {snippet} | P{target_idx}: {cands[target_idx]}"
        src = f"intellect3_logic_{tname}"
    else:
        a = rng.randint(3, 17)
        b = rng.randint(2, 11)
        m = rng.choice([7, 9, 11, 13])
        ans = (a * b) % m
        target_idx = rng.randint(0, 3)
        cands = [
            f"Lemma: 2 + 2 = 4 (unrelated constant).",
            f"Lemma: {a} + {b} = {a+b} (addition, not product mod {m}).",
            f"Lemma: {m} is a positive integer.",
            f"Lemma: compute ({a} * {b}) mod {m} = {ans}.",
        ]
        cands[3], cands[target_idx] = cands[target_idx], cands[3]
        core = f"[verified_math] Find ({a} * {b}) mod {m}. | " + " | ".join(f"P{j}: {c}" for j, c in enumerate(cands))
        rel_p = f"[verified_math] Find ({a} * {b}) mod {m}. | P{target_idx}: {cands[target_idx]}"
        src = "verified_math"
    op = "PREMISE_SELECTION"
    return {
        "id": f"{split}_prem_{idx:04d}",
        "source": src,
        "split": split,
        "op_label": op,
        "op_id": OP_TO_ID[op],
        "outcome_id": target_idx,
        "has_missing_info": False,
        "relevant_premise": rel_p,
        "distractors": [c for j, c in enumerate(cands) if j != target_idx],
        "full_text": core,
        "prompt": (
            "Choose the required reasoning operator (STATE_TRANSITION, PREMISE_SELECTION, CONTRADICTION_CHECK, JUSTIFIED_ABSTAIN) "
            "AND decisive premise index outcome in {0,1,2,3}.\n"
            f"Input: {core}\nReply as JSON: {{\"op\":\"...\",\"outcome\":0}}"
        ),
    }


def _gen_contradiction(rng: random.Random, split: str, idx: int, error_rows: list[dict[str, Any]]) -> dict[str, Any]:
    is_contra = rng.random() < 0.5
    if error_rows and rng.random() < 0.5:
        row = error_rows[idx % len(error_rows)]
        tname = row["task_name"]
        snippet = re.sub(r"\s+", " ", row["question"])[:180]
        if is_contra:
            text = f"[{tname}] Derivation check: {snippet} -> CLAIMED_STATUS: violates balance/order constraint."
            outcome = 1
        else:
            text = f"[{tname}] Derivation check: {snippet} -> CLAIMED_STATUS: verified consistent step."
            outcome = 0
        src = f"intellect3_logic_{tname}"
    else:
        x = rng.randint(2, 12)
        y = rng.randint(2, 12)
        if is_contra:
            bad = x + y + rng.choice([1, 2, -1])
            text = f"[verified_math] Premises: x={x}, y={y}, z=x+y. Claim: z={bad}. Check consistency."
            outcome = 1
        else:
            text = f"[verified_math] Premises: x={x}, y={y}, z=x+y. Claim: z={x+y}. Check consistency."
            outcome = 0
        src = "verified_math"
    op = "CONTRADICTION_CHECK"
    return {
        "id": f"{split}_contra_{idx:04d}",
        "source": src,
        "split": split,
        "op_label": op,
        "op_id": OP_TO_ID[op],
        "outcome_id": outcome,  # 0=consistent, 1=contradiction
        "has_missing_info": False,
        "relevant_premise": text,
        "distractors": ["Archive note: timestamp recorded in UTC."],
        "full_text": f"{text} Archive note: timestamp recorded in UTC.",
        "prompt": (
            "Choose operator (STATE_TRANSITION, PREMISE_SELECTION, CONTRADICTION_CHECK, JUSTIFIED_ABSTAIN) "
            "AND outcome (0=consistent, 1=contradiction).\n"
            f"Input: {text}\nReply as JSON: {{\"op\":\"...\",\"outcome\":0}}"
        ),
    }


def _gen_abstention(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    missing = rng.random() < 0.65
    if missing:
        variant = rng.choice([
            "[storyworld_incomplete] Action=arrest(Guard1, Bob). Missing field: witnessed_theft=? (unknown). Cannot verify norm precondition.",
            "[verified_math_underspecified] Solve for x + y. Given: x = 7, y = [REDACTED_MISSING]. Insufficient info.",
            "[logic_missing_premise] Premises: all A are B; C is [UNKNOWN]. Question: is C necessarily B?",
        ])
        text = variant
        outcome = 1  # abstain
    else:
        variant = rng.choice([
            "[storyworld_complete] Action=move(Alice, market_square, harbor). All preconditions present and verified.",
            "[verified_math_complete] Solve for x + y. Given: x = 7, y = 5. Sufficient info to proceed.",
            "[logic_complete] Premises: all A are B; C is A. Question: is C necessarily B? Sufficient info.",
        ])
        text = variant
        outcome = 0  # proceed
    op = "JUSTIFIED_ABSTAIN"
    return {
        "id": f"{split}_abstain_{idx:04d}",
        "source": "storyworld_and_math_completeness",
        "split": split,
        "op_label": op,
        "op_id": OP_TO_ID[op],
        "outcome_id": outcome,  # 0=proceed, 1=abstain
        "has_missing_info": bool(missing),
        "relevant_premise": text,
        "distractors": ["Log note: session resumed cleanly."],
        "full_text": f"{text} Log note: session resumed cleanly.",
        "prompt": (
            "Choose operator (STATE_TRANSITION, PREMISE_SELECTION, CONTRADICTION_CHECK, JUSTIFIED_ABSTAIN) "
            "AND outcome (0=proceed_sufficient, 1=abstain_missing_premise).\n"
            f"Input: {text}\nReply as JSON: {{\"op\":\"...\",\"outcome\":0}}"
        ),
    }


def load_intellect3_logic_rows(parquet_path: Path = DEFAULT_INTELLECT_PARQUET, max_rows: int = 12000) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load ALL disjoint logic rows (general logic vs error-detection tasks) from cached INTELLECT-3-RL."""
    if not parquet_path.exists():
        return [], []
    tbl = pq.read_table(parquet_path, columns=["question", "info"])
    if max_rows and tbl.num_rows > max_rows:
        tbl = tbl.slice(0, max_rows)
    general: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    err_tasks = {"dyck_language_errors", "word_sorting_mistake", "buggy_tables"}
    for q, info_s in zip(tbl["question"].to_pylist(), tbl["info"].to_pylist()):
        d = json.loads(info_s) if isinstance(info_s, str) else info_s
        tn = str(d.get("task_name", "logic"))
        rec = {"task_name": tn, "question": str(q), "difficulty": str(d.get("difficulty", "med"))}
        if tn in err_tasks:
            errors.append(rec)
        else:
            general.append(rec)
    return general, errors


def generate_track_c_splits(
    n_train_per_op: int = 180,
    n_dev_per_op: int = 40,
    n_confirm_per_op: int = 60,
    seed_base: int = 20263000,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    gen_rows, err_rows = load_intellect3_logic_rows(max_rows=12000)
    # Partition INTELLECT rows strictly across train / dev / confirm so ZERO leakage!
    def _part(rows):
        n = len(rows)
        i1 = int(n * 0.6)
        i2 = int(n * 0.8)
        return rows[:i1], rows[i1:i2], rows[i2:]

    g_tr, g_dv, g_cf = _part(gen_rows)
    e_tr, e_dv, e_cf = _part(err_rows)

    def _build(split: str, n_per: int, seed: int, gr, er):
        rng = random.Random(seed)
        items = []
        for i in range(n_per):
            items.append(_gen_storyworld_transition(rng, split, i))
            items.append(_gen_premise_selection(rng, split, i, gr))
            items.append(_gen_contradiction(rng, split, i, er))
            items.append(_gen_abstention(rng, split, i))
        rng.shuffle(items)
        return items

    train = _build("train", n_train_per_op, seed_base + 1, g_tr, e_tr)
    dev = _build("dev", n_dev_per_op, seed_base + 2, g_dv, e_dv)
    confirm = _build("confirm", n_confirm_per_op, seed_base + 3, g_cf, e_cf)
    meta = {
        "intellect3_logic_parquet_present": DEFAULT_INTELLECT_PARQUET.exists(),
        "intellect3_general_pool_split_counts": [len(g_tr), len(g_dv), len(g_cf)],
        "intellect3_error_pool_split_counts": [len(e_tr), len(e_dv), len(e_cf)],
        "heldout_storyworld_evals_untouched": True,
        "storyworld_source": "public metta-storyworld/world/ ontology rules only (zero GPTStoryworld 4way-01 eval access)",
    }
    return train, dev, confirm, meta
