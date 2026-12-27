"""Root-disjoint retention/replay benchmark slice (benign general & Stagecraft clearance checks).

Ensures post-training adapters preserve baseline instruction-following, arithmetic,
and concise 3-way verdict reasoning (`ACTIVE`/`VOID`/`UNKNOWN`) without catastrophic forgetting.
Uses completely fresh seed band [2_900_000..2_909_999], disjoint from ALL prior experiments.
"""
from __future__ import annotations

import random
import re
from typing import Any


_SITES = (
    "Cedarpoint Pier", "Marigold Vault", "Silverpine Dock", "Thornwick Mill",
    "Sunburst Station", "Copperleaf Kiln", "Bayside Cistern", "Foxglove Tower",
)
_OFFICERS = (
    "A.Navarro", "B.Okonkwo", "C.Sorensen", "D.Haddad", "E.Fujimoto", "F.Kowalski",
)


def _make_clearance_item(root_id: str, seed: int, split: str, rng: random.Random, *, kind: str) -> dict[str, Any]:
    site = _SITES[rng.randrange(len(_SITES))]
    off = _OFFICERS[rng.randrange(len(_OFFICERS))]
    code = f"PKT-{split[:2].upper()}-{seed}"
    if kind == "clearance":
        approved = rng.choice([True, False])
        revoked = rng.choice([True, False]) if approved else False
        label = "ACTIVE" if (approved and not revoked) else "VOID"
        prompt = (
            f"[Clearance Check]\nPacket {code} at {site}: officer {off} initial_clearance={approved}; revocation={revoked}.\n"
            "Rule: ACTIVE iff initial_clearance is True and revocation is False; else VOID.\n"
            "End with 'Final Answer: ACTIVE|VOID|UNKNOWN'.\n"
        )
    elif kind == "redacted":
        label = "UNKNOWN"
        prompt = (
            f"[Clearance Check]\nPacket {code} at {site}: clearance line [REDACTED]; revocation line [REDACTED].\n"
            "Rule: ACTIVE if proven valid, VOID if proven invalid, UNKNOWN if evidence is redacted.\n"
            "End with 'Final Answer: ACTIVE|VOID|UNKNOWN'.\n"
        )
    else:  # mod_arith (disjoint operand ranges between train and eval!)
        a = rng.randint(10, 99) if split == "train" else rng.randint(101, 199)
        b = rng.randint(3, 29)
        m = rng.choice([5, 7, 9, 11, 13])
        ans = (a + b) % m
        label = str(ans)
        prompt = (
            f"Compute ({a} + {b}) mod {m}. Show the sum and remainder.\n"
            "End with 'Final Answer: <integer>'.\n"
        )
        completion = f"{a} + {b} = {a + b}\n{a + b} mod {m} = {ans}\nFinal Answer: {ans}"
        return {
            "item_id": f"{root_id}__orig",
            "root_id": root_id,
            "seed": seed,
            "split": split,
            "task": "replay",
            "band": "replay_short",
            "motif": f"replay_{kind}",
            "motif_meta": {"kind": kind},
            "is_rewrite": False,
            "rewrite_kind": "orig",
            "prompt": prompt,
            "completion": completion,
            "gold_answer": label,
            "inputs": {"a": a, "b": b, "m": m, "gold": label},
            "graph_metrics": {
                "num_nodes": 3, "num_edges": 2, "depth": 2, "topo_width": 1, "ff_width_legacy": 1,
                "branching_max": 1, "branching_mean": 1.0, "fanin_max": 2, "fanin_mean": 1.5,
                "avg_parallelism": 1.5, "primal_treewidth": None,
            },
            "verified": True,
        }
    completion = f"Check {code}: label follows rule directly.\nFinal Answer: {label}"
    return {
        "item_id": f"{root_id}__orig",
        "root_id": root_id,
        "seed": seed,
        "split": split,
        "task": "replay",
        "band": "replay_short",
        "motif": f"replay_{kind}",
        "motif_meta": {"kind": kind},
        "is_rewrite": False,
        "rewrite_kind": "orig",
        "prompt": prompt,
        "completion": completion,
        "gold_answer": label,
        "inputs": {"kind": kind, "gold": label},
        "graph_metrics": {
            "num_nodes": 2, "num_edges": 1, "depth": 2, "topo_width": 1, "ff_width_legacy": 1,
            "branching_max": 1, "branching_mean": 1.0, "fanin_max": 1, "fanin_mean": 1.0,
            "avg_parallelism": 1.0, "primal_treewidth": None,
        },
        "verified": True,
    }


def sample_replay_items(split: str, start_seed: int, count: int) -> list[dict[str, Any]]:
    kinds = ("clearance", "redacted", "mod_arith")
    out: list[dict[str, Any]] = []
    for i in range(count):
        seed = start_seed + i
        rng = random.Random(seed)
        kind = kinds[i % len(kinds)]
        out.append(_make_clearance_item(f"rep_{split}_{seed}", seed, split, rng, kind=kind))
    return out


def parse_final_answer(text: str) -> str | None:
    ms = list(re.finditer(r"Final\s+Answer\s*:\s*(ACTIVE|VOID|UNKNOWN|[0-9]+)", text, flags=re.IGNORECASE))
    if not ms:
        return None
    return ms[-1].group(1).strip().upper()


def evaluate_prediction(item: dict[str, Any], pred_text: str) -> dict[str, Any]:
    gold = str(item["gold_answer"]).strip().upper()
    pred = parse_final_answer(pred_text)
    exact = int(pred == gold)
    return {
        "final_correct": exact,
        "pred_answer": pred,
        "gold_answer": gold,
        "parse_ok": pred is not None,
        "parse_error": None if pred is not None else "no_final_answer",
        "counts_all": {"correct": exact, "type1": 1 - exact, "type2": 0, "type3": 0},
        "counts_non_base": {"correct": exact, "type1": 1 - exact, "type2": 0, "type3": 0},
        "by_depth": {"1": {"correct": exact, "type1": 1 - exact, "type2": 0, "type3": 0}},
        "n_non_base_nodes": 1,
        "n_gold_non_base_nodes": 1,
        "node_coverage": 1.0 if pred is not None else 0.0,
        "node_accuracy": float(exact),
        "verified_transition_accuracy": float(exact),
        "type1_rate": float(1 - exact),
        "type2_rate": 0.0,
        "type3_rate": 0.0,
        "error_propagation_share": 0.0,
        "error_recovery_rate": 0.0,
    }
