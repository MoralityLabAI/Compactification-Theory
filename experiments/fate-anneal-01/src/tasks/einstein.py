"""Faithful port of Faith & Fate @1e90edb5 Einstein / Logic-Grid Puzzles.

Implements all 9 upstream clue types from nouhadziri/faith-and-fate@1e90edb5/logic_puzzle/clues.py:
  - local_only:   found_at, not_at, same_house
  - adjacent:     consecutive, beside
  - ordered_skip: left_of, right_of, one_between, two_between

Replaces pycosat/z3 with a fast pure-Python exact permutation-assignment CSP solver
(zero external SAT dependencies) that:
  1. Certifies exact unique solvability (solution_count == 1).
  2. Extracts a minimal clue set and emits a deterministic minimal-clue reasoning-path
     scratchpad (`Step k: Using [C_i], derive ...`) mirroring logic_puzzle/graph/reasoning_path.py.
  3. Builds the exact step-deduction DAG and classifies predicted traces into Faith & Fate's
     {correct, type1, type2, type3} taxonomy:
       - correct: all prior steps correct AND step assignment matches gold table
       - type1:   step violates its cited clue(s) or current consistency (local reasoning error)
       - type2:   some prior step wrong AND step != gold, YET step IS consistent with cited clue(s)
                  and the model's own prior partial table (faithfully propagated mistake)
       - type3:   some prior step wrong, YET step matches gold table (recovery/lucky hit)
"""
from __future__ import annotations

import itertools
import random
import re
from typing import Any

import networkx as nx

from ..graph_metrics import classify_dag_errors, compute_graph_metrics, make_empty_error_report


ATTR_VOCAB: dict[str, list[str]] = {
    "Color": ["red", "blue", "green", "ivory", "amber"],
    "Drink": ["tea", "milk", "coffee", "juice", "water"],
    "Pet": ["cat", "dog", "bird", "fish", "fox"],
    "Hobby": ["chess", "music", "dance", "paint", "rowing"],
    "Name": ["ada", "ben", "cora", "dan", "eva"],
}
ATTR_ORDER_CANON = ("Name", "Color", "Drink", "Pet", "Hobby")

LOCAL_CLUES = {"found_at", "not_at", "same_house"}
ADJ_CLUES = {"consecutive", "beside"}
SKIP_CLUES = {"left_of", "right_of", "one_between", "two_between"}


def _clue_to_text(clue: dict[str, Any]) -> str:
    k = clue["kind"]
    if k == "found_at":
        return f"{clue['a']} is in house {clue['h']}."
    if k == "not_at":
        return f"{clue['a']} is not in house {clue['h']}."
    if k == "same_house":
        return f"{clue['a']} is in the same house as {clue['b']}."
    if k == "consecutive":
        return f"{clue['a']} is directly left of {clue['b']}."
    if k == "beside":
        return f"{clue['a']} is beside {clue['b']}."
    if k == "left_of":
        return f"{clue['a']} is somewhere left of {clue['b']}."
    if k == "right_of":
        return f"{clue['a']} is somewhere right of {clue['b']}."
    if k == "one_between":
        return f"There is one house between {clue['a']} and {clue['b']}."
    if k == "two_between":
        return f"There are two houses between {clue['a']} and {clue['b']}."
    raise ValueError(f"Unknown clue kind: {k}")


def _clue_satisfied_by_pos(clue: dict[str, Any], pos: dict[str, int]) -> bool:
    """Evaluate a clue against a partial/complete value->house dict (returns True if still consistent)."""
    k = clue["kind"]
    if k == "found_at":
        pa = pos.get(clue["a"])
        return pa is None or pa == clue["h"]
    if k == "not_at":
        pa = pos.get(clue["a"])
        return pa is None or pa != clue["h"]
    pa = pos.get(clue["a"])
    pb = pos.get(clue["b"])
    if pa is None or pb is None:
        return True
    if k == "same_house":
        return pa == pb
    if k == "consecutive":
        return pb - pa == 1
    if k == "beside":
        return abs(pa - pb) == 1
    if k == "left_of":
        return pa < pb
    if k == "right_of":
        return pa > pb
    if k == "one_between":
        return abs(pa - pb) == 2
    if k == "two_between":
        return abs(pa - pb) == 3
    raise ValueError(f"Unknown clue kind: {k}")


def _all_possible_assignments(
    attrs: dict[str, list[str]],
    n_houses: int,
    clues: list[dict[str, Any]],
    *,
    limit: int = 200,
) -> list[dict[str, int]]:
    """Exact permutation-based backtracking solver returning value->house dicts."""
    attr_names = list(attrs.keys())
    all_perms = [list(itertools.permutations(range(1, n_houses + 1))) for _ in attr_names]
    sols: list[dict[str, int]] = []
    # Pre-index clues by latest attribute index they touch for fast pruning
    val_to_attr_idx: dict[str, int] = {}
    for ai, an in enumerate(attr_names):
        for v in attrs[an]:
            val_to_attr_idx[v] = ai
    clues_at_depth: list[list[dict[str, Any]]] = [[] for _ in attr_names]
    for cl in clues:
        d = val_to_attr_idx[cl["a"]]
        if "b" in cl:
            d = max(d, val_to_attr_idx[cl["b"]])
        clues_at_depth[d].append(cl)

    pos: dict[str, int] = {}

    def _bt(depth: int) -> None:
        if len(sols) >= limit:
            return
        if depth == len(attr_names):
            sols.append(dict(pos))
            return
        an = attr_names[depth]
        vals = attrs[an]
        active = clues_at_depth[depth]
        for perm in all_perms[depth]:
            for v, h in zip(vals, perm):
                pos[v] = h
            ok = True
            for cl in active:
                if not _clue_satisfied_by_pos(cl, pos):
                    ok = False
                    break
            if ok:
                _bt(depth + 1)
                if len(sols) >= limit:
                    break
        for v in vals:
            del pos[v]

    _bt(0)
    return sols


def _entailed_cells(sols: list[dict[str, int]], attrs: dict[str, list[str]]) -> dict[tuple[int, str], str]:
    """Return all (house, attr_name) -> value pairs that hold identically across every valid solution."""
    if not sols:
        return {}
    out: dict[tuple[int, str], str] = {}
    for an, vals in attrs.items():
        for v in vals:
            hs = {s[v] for s in sols}
            if len(hs) == 1:
                h = next(iter(hs))
                out[(h, an)] = v
    return out


def _generate_candidate_clues(
    attrs: dict[str, list[str]],
    n_houses: int,
    sol: dict[str, int],
    allowed_kinds: set[str],
    rng: random.Random,
) -> list[dict[str, Any]]:
    by_house: dict[int, list[str]] = {h: [] for h in range(1, n_houses + 1)}
    for an, vals in attrs.items():
        for v in vals:
            by_house[sol[v]].append(v)

    clues: list[dict[str, Any]] = []
    all_vals = [v for vals in attrs.values() for v in vals]
    if "found_at" in allowed_kinds:
        for v in all_vals:
            clues.append({"kind": "found_at", "a": v, "h": sol[v]})
    if "not_at" in allowed_kinds:
        for v in all_vals:
            for h in range(1, n_houses + 1):
                if h != sol[v]:
                    clues.append({"kind": "not_at", "a": v, "h": h})
    if "same_house" in allowed_kinds:
        for h in range(1, n_houses + 1):
            items = by_house[h]
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    clues.append({"kind": "same_house", "a": items[i], "b": items[j]})
    if "consecutive" in allowed_kinds or "beside" in allowed_kinds:
        for h in range(1, n_houses):
            for va in by_house[h]:
                for vb in by_house[h + 1]:
                    if "consecutive" in allowed_kinds and ("beside" not in allowed_kinds or rng.random() < 0.5):
                        clues.append({"kind": "consecutive", "a": va, "b": vb})
                    elif "beside" in allowed_kinds:
                        clues.append({"kind": "beside", "a": va, "b": vb})
    if "left_of" in allowed_kinds or "right_of" in allowed_kinds:
        for h1 in range(1, n_houses):
            for h2 in range(h1 + 1, n_houses + 1):
                for va in by_house[h1]:
                    for vb in by_house[h2]:
                        if "left_of" in allowed_kinds and ("right_of" not in allowed_kinds or rng.random() < 0.5):
                            clues.append({"kind": "left_of", "a": va, "b": vb})
                        elif "right_of" in allowed_kinds:
                            clues.append({"kind": "right_of", "a": vb, "b": va})
    if "one_between" in allowed_kinds:
        for h in range(1, n_houses - 1):
            for va in by_house[h]:
                for vb in by_house[h + 2]:
                    clues.append({"kind": "one_between", "a": va, "b": vb})
    if "two_between" in allowed_kinds:
        for h in range(1, n_houses - 2):
            for va in by_house[h]:
                for vb in by_house[h + 3]:
                    clues.append({"kind": "two_between", "a": va, "b": vb})
    return clues


def _classify_clue_motif(clues: list[dict[str, Any]]) -> str:
    kinds = {c["kind"] for c in clues}
    if kinds & SKIP_CLUES:
        return "ordered_skip"
    if kinds & ADJ_CLUES:
        return "adjacent"
    return "local_only"


def sample_puzzle(
    rng: random.Random,
    n_houses: int,
    n_attrs: int,
    *,
    motif_mode: str = "adjacent",
    max_tries: int = 80,
) -> dict[str, Any]:
    """Generate a uniquely solvable Einstein puzzle for (n_houses x n_attrs) and motif_mode."""
    if motif_mode == "local_only":
        allowed = set(LOCAL_CLUES)
        must_have_any: set[str] = set()
    elif motif_mode == "adjacent":
        allowed = set(LOCAL_CLUES | ADJ_CLUES)
        must_have_any = set(ADJ_CLUES)
    elif motif_mode == "ordered_skip":
        allowed = set(LOCAL_CLUES | ADJ_CLUES | SKIP_CLUES)
        must_have_any = set(SKIP_CLUES)
    else:
        raise ValueError(f"Unknown Einstein motif_mode: {motif_mode}")

    # Filter impossible skip clues for small n_houses
    if n_houses < 4:
        allowed.discard("two_between")
    if n_houses < 3:
        allowed.discard("one_between")

    attr_names = list(ATTR_ORDER_CANON[:n_attrs])
    for _ in range(max_tries):
        attrs = {an: list(ATTR_VOCAB[an][:n_houses]) for an in attr_names}
        sol: dict[str, int] = {}
        for an, vals in attrs.items():
            perm = list(range(1, n_houses + 1))
            rng.shuffle(perm)
            for v, h in zip(vals, perm):
                sol[v] = h

        cands = _generate_candidate_clues(attrs, n_houses, sol, allowed, rng)
        rng.shuffle(cands)
        # Prefer starting with a compact subset including target motif clues, then reduce to minimal!
        motif_cands = [c for c in cands if c["kind"] in must_have_any]
        other_cands = [c for c in cands if c["kind"] not in must_have_any]
        selected: list[dict[str, Any]] = []
        if motif_cands:
            selected.append(motif_cands[0])
            if len(motif_cands) > 1 and n_houses >= 3:
                selected.append(motif_cands[1])
        # Add clues until unique
        pool = motif_cands[2:] + other_cands if len(motif_cands) > 1 and n_houses >= 3 else motif_cands[1:] + other_cands
        rng.shuffle(pool)
        # Bias slightly toward relational clues rather than trivial found_at dumps
        pool.sort(key=lambda c: (0 if c["kind"] in SKIP_CLUES else (1 if c["kind"] in ADJ_CLUES else (2 if c["kind"] == "same_house" else 3))) + rng.random() * 1.5)

        if len(_all_possible_assignments(attrs, n_houses, selected, limit=2)) > 1:
            for cl in pool:
                selected.append(cl)
                sols = _all_possible_assignments(attrs, n_houses, selected, limit=2)
                if len(sols) == 1:
                    break
        if len(_all_possible_assignments(attrs, n_houses, selected, limit=2)) != 1:
            continue

        # Minimal reduction (never dropping the last required motif clue)
        rng.shuffle(selected)
        minimal: list[dict[str, Any]] = list(selected)
        for idx in range(len(minimal) - 1, -1, -1):
            trial = minimal[:idx] + minimal[idx + 1:]
            if must_have_any and not any(c["kind"] in must_have_any for c in trial):
                continue
            if len(_all_possible_assignments(attrs, n_houses, trial, limit=2)) == 1:
                minimal = trial

        # Verify motif matches exact target!
        actual_motif = _classify_clue_motif(minimal)
        if actual_motif != motif_mode:
            continue

        # Check uniqueness and exact solution match
        sols_final = _all_possible_assignments(attrs, n_houses, minimal, limit=2)
        if len(sols_final) != 1 or sols_final[0] != sol:
            continue

        table = {
            f"House {h}": {an: next(v for v in attrs[an] if sol[v] == h) for an in attr_names}
            for h in range(1, n_houses + 1)
        }
        return {
            "n_houses": n_houses,
            "n_attrs": n_attrs,
            "attrs": attrs,
            "clues": minimal,
            "solution_pos": sol,
            "gold_table": table,
            "motif": actual_motif,
        }
    raise RuntimeError(f"Could not generate unique Einstein {n_houses}x{n_attrs} motif={motif_mode}")


def _compute_reasoning_path_and_graph(
    puz: dict[str, Any],
) -> tuple[list[dict[str, Any]], nx.DiGraph, set[str]]:
    """Mirror Faith & Fate logic_puzzle/graph/reasoning_path.py using exact pure-Python CSP entailment."""
    attrs = puz["attrs"]
    n_houses = puz["n_houses"]
    clues = puz["clues"]
    g = nx.DiGraph()
    base_nodes: set[str] = set()
    for ci, cl in enumerate(clues):
        nm = f"C{ci + 1}"
        g.add_node(nm, kind="clue", value=_clue_to_text(cl))
        base_nodes.add(nm)

    used: list[int] = []
    running_clues: list[dict[str, Any]] = []
    known: dict[tuple[int, str], str] = {}
    cell_producer: dict[tuple[int, str], str] = {}
    steps: list[dict[str, Any]] = []
    total_cells = n_houses * puz["n_attrs"]

    step_idx = 0
    while len(known) < total_cells and len(used) < len(clues):
        step_idx += 1
        remaining = [ci for ci in range(len(clues)) if ci not in used]
        chosen_combo: list[int] | None = None
        chosen_new: list[tuple[tuple[int, str], str]] = []
        # Try single clue first (greedy max new cells), else pairs, else triples, else all remaining
        best_single: tuple[int, int, list[tuple[tuple[int, str], str]]] | None = None
        for ci in remaining:
            sols = _all_possible_assignments(attrs, n_houses, running_clues + [clues[ci]], limit=200)
            ent = _entailed_cells(sols, attrs)
            new_items = sorted([(k, v) for k, v in ent.items() if k not in known])
            if new_items and (best_single is None or len(new_items) > best_single[0]):
                best_single = (len(new_items), ci, new_items)
        if best_single is not None:
            chosen_combo = [best_single[1]]
            chosen_new = best_single[2]
        else:
            for r in range(2, min(4, len(remaining)) + 1):
                found = False
                for comb in itertools.combinations(remaining, r):
                    trial = running_clues + [clues[ci] for ci in comb]
                    sols = _all_possible_assignments(attrs, n_houses, trial, limit=200)
                    ent = _entailed_cells(sols, attrs)
                    new_items = sorted([(k, v) for k, v in ent.items() if k not in known])
                    if new_items:
                        chosen_combo = list(comb)
                        chosen_new = new_items
                        found = True
                        break
                if found:
                    break
        if chosen_combo is None:
            chosen_combo = remaining
            sols = _all_possible_assignments(attrs, n_houses, clues, limit=10)
            ent = _entailed_cells(sols, attrs)
            chosen_new = sorted([(k, v) for k, v in ent.items() if k not in known])

        for ci in chosen_combo:
            used.append(ci)
            running_clues.append(clues[ci])

        # Add step node AND derived cell nodes
        step_nm = f"step_{step_idx}"
        derived_dict = {f"H{h}.{an}": v for (h, an), v in chosen_new}
        # Track parent clues + previously derived cells that are touched by these clues (or prev step if multi-hop)
        step_parents: list[str] = [f"C{ci + 1}" for ci in chosen_combo]
        touched_vals = set()
        for ci in chosen_combo:
            touched_vals.add(clues[ci]["a"])
            if "b" in clues[ci]:
                touched_vals.add(clues[ci]["b"])
        for (kh, kan), kv in known.items():
            if kv in touched_vals and (kh, kan) in cell_producer:
                src = cell_producer[(kh, kan)]
                if src not in step_parents:
                    step_parents.append(src)
        # If no direct touched known cell and previous step exists, link clue-combination context
        if steps and len(step_parents) == len(chosen_combo):
            # Keep causal dependency honest: only add if remaining cells were constrained by prior assignments
            pass

        g.add_node(
            step_nm,
            kind="step",
            value=tuple(sorted(derived_dict.items())),
            clue_indices=list(chosen_combo),
            derived=derived_dict,
        )
        for p in step_parents:
            g.add_edge(p, step_nm, operation="deduce_step")

        for (h, an), v in chosen_new:
            known[(h, an)] = v
            cell_producer[(h, an)] = step_nm

        steps.append({
            "step": step_idx,
            "clue_ids": [f"C{ci + 1}" for ci in chosen_combo],
            "clue_indices": list(chosen_combo),
            "derived": derived_dict,
        })

    # Final table node
    table_tuple = tuple(
        (h, an, puz["gold_table"][f"House {h}"][an])
        for h in range(1, n_houses + 1)
        for an in attrs.keys()
    )
    g.add_node("final_table", kind="table", value=table_tuple)
    for st in steps:
        g.add_edge(f"step_{st['step']}", "final_table", operation="assemble_table")
    return steps, g, base_nodes


def render_scratchpad(puz: dict[str, Any], steps: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for st in steps:
        cids = ", ".join(st["clue_ids"])
        assigns = "; ".join(f"{k}={v}" for k, v in sorted(st["derived"].items()))
        lines.append(f"Step {st['step']}: [{cids}] => {assigns}")
    lines.append("Table:")
    attr_names = list(puz["attrs"].keys())
    for h in range(1, puz["n_houses"] + 1):
        row = " | ".join(f"{an}: {puz['gold_table'][f'House {h}'][an]}" for an in attr_names)
        lines.append(f"$ House {h}: {row}")
    return "\n".join(lines)


def format_prompt(puz: dict[str, Any], *, rewrite: bool = False, clue_perm: list[int] | None = None, attr_perm: list[str] | None = None) -> str:
    n_h = puz["n_houses"]
    attrs = puz["attrs"]
    an_order = attr_perm if attr_perm is not None else list(attrs.keys())
    attr_desc = "; ".join(f"{an}: {', '.join(attrs[an])}" for an in an_order)
    c_order = clue_perm if clue_perm is not None else list(range(len(puz["clues"])))
    clue_lines = [f"[C{ci + 1}] {_clue_to_text(puz['clues'][ci])}" for ci in c_order]
    if not rewrite:
        header = (
            f"Solve this {n_h}-house Einstein logic-grid puzzle uniquely (houses 1..{n_h}, left to right; each value appears once).\n"
            f"Attributes: {attr_desc}.\n"
            "Show minimal deduction steps as 'Step k: [C...] => H1.Attr=val; ...', then output lines '$ House h: Attr: val | ...'.\n"
            "Clues:\n"
        )
    else:
        header = (
            f"Assign every attribute value uniquely across {n_h} houses numbered 1 through {n_h} from left to right.\n"
            f"Domains — {attr_desc}.\n"
            "Trace each logical inference as 'Step k: [C...] => Hh.Attr=val; ...', ending with the '$ House h: ...' table.\n"
            "Given constraints:\n"
        )
    return header + "\n".join(clue_lines) + "\n"


def _canonical_table_from_gold(gold_table: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
    return {h: dict(row) for h, row in sorted(gold_table.items())}


def parse_table(text: str) -> dict[str, dict[str, str]]:
    tbl: dict[str, dict[str, str]] = {}
    for line in text.splitlines():
        m = re.match(r"^\s*\$\s*House\s+(\d+)\s*:\s*(.+)$", line.strip(), flags=re.IGNORECASE)
        if not m:
            continue
        hk = f"House {int(m.group(1))}"
        row: dict[str, str] = {}
        for part in m.group(2).split("|"):
            if ":" in part:
                k, v = part.split(":", 1)
                row[k.strip()] = v.strip().lower()
        if row:
            tbl[hk] = row
    return tbl


def parse_step_lines(text: str) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for line in text.splitlines():
        m = re.match(r"^\s*Step\s+(\d+)\s*:\s*\[([^\]]+)\]\s*=>\s*(.+)$", line.strip(), flags=re.IGNORECASE)
        if not m:
            continue
        snum = int(m.group(1))
        cids = [x.strip().upper() for x in m.group(2).split(",") if re.match(r"^C\d+$", x.strip().upper())]
        derived: dict[str, str] = {}
        for part in re.split(r"[;,]", m.group(3)):
            am = re.match(r"^\s*H(\d+)\.([A-Za-z]+)\s*=\s*([A-Za-z]+)\s*$", part.strip())
            if am:
                derived[f"H{int(am.group(1))}.{am.group(2).capitalize()}"] = am.group(3).lower()
        steps.append({"step": snum, "clue_ids": cids, "derived": derived})
    return steps


def _check_clues_consistent(clues: list[dict[str, Any]], clue_ids: list[str], assigned: dict[str, int]) -> bool:
    for cid in clue_ids:
        idx = int(cid[1:]) - 1
        if 0 <= idx < len(clues):
            if not _clue_satisfied_by_pos(clues[idx], assigned):
                return False
    return True


def evaluate_prediction(item: dict[str, Any], pred_text: str) -> dict[str, Any]:
    puz = item["inputs"]
    gold_tbl = _canonical_table_from_gold(puz["gold_table"])
    pred_tbl = parse_table(pred_text)
    # Normalize gold attr keys for comparison
    gold_norm = {h: {k: v.lower() for k, v in row.items()} for h, row in gold_tbl.items()}
    exact = int(pred_tbl == gold_norm)

    gold_steps, gold_g, base_nodes = _compute_reasoning_path_and_graph(puz)
    gold_non_base = len(set(gold_g.nodes) - base_nodes)

    pred_steps = parse_step_lines(pred_text)
    if not pred_steps:
        rep = make_empty_error_report(gold_non_base, "no_step_lines_parsed")
        return {"final_correct": exact, "pred_answer": str(pred_tbl) if pred_tbl else None, "gold_answer": str(gold_norm), **rep}

    # Build predicted deduction graph and classify step nodes faithfully
    clues = puz["clues"]
    g = nx.DiGraph()
    for ci, cl in enumerate(clues):
        g.add_node(f"C{ci + 1}", kind="clue", value=_clue_to_text(cl))
    prior_cells_pos: dict[str, int] = {}
    prior_producer: dict[str, str] = {}
    labels: dict[str, str] = {}
    counts = {"correct": 0, "type1": 0, "type2": 0, "type3": 0}
    by_depth: dict[str, dict[str, int]] = {}

    for st in pred_steps:
        snm = f"step_{st['step']}"
        step_pos = dict(prior_cells_pos)
        conflict_dup = False
        all_cells_match_gold = len(st["derived"]) > 0
        for key, val in st["derived"].items():
            hm, an = key.split(".")
            h = int(hm[1:])
            if val in step_pos and step_pos[val] != h:
                conflict_dup = True
            step_pos[val] = h
            hk = f"House {h}"
            if gold_norm.get(hk, {}).get(an) != val:
                all_cells_match_gold = False

        # Determine upstream dependency labels
        cited = [cid for cid in st["clue_ids"] if cid in g.nodes]
        parents = list(cited)
        for val, prod in prior_producer.items():
            if prod not in parents:
                # Only treat as parent if step cites a clue mentioning val or shares the house/attr chain
                for cid in cited:
                    idx = int(cid[1:]) - 1
                    cl = clues[idx]
                    if cl["a"] == val or cl.get("b") == val:
                        parents.append(prod)
                        break
        # If no direct clue link, check previous step for sequential context
        if not parents and labels:
            parents = [list(labels.keys())[-1]]

        ancestors_correct = all(labels.get(p, "correct") == "correct" for p in parents if p.startswith("step_"))
        local_consistent = (not conflict_dup) and _check_clues_consistent(clues, cited, step_pos) and len(st["derived"]) > 0
        # Also verify against ALL clues in case a step contradicted an uncited clue? No, Faith & Fate checks local cited rule validity!
        if ancestors_correct and all_cells_match_gold:
            lbl = "correct"
        elif (not ancestors_correct) and all_cells_match_gold:
            lbl = "type3"
        elif local_consistent:
            lbl = "type2"
        else:
            lbl = "type1"

        labels[snm] = lbl
        counts[lbl] += 1
        dkey = str(st["step"])
        by_depth.setdefault(dkey, {"correct": 0, "type1": 0, "type2": 0, "type3": 0})[lbl] += 1
        g.add_node(snm, kind="step", value=st["derived"])
        for val, _ in st["derived"].items():
            pass
        for key, val in st["derived"].items():
            h = int(key.split(".")[0][1:])
            prior_cells_pos[val] = h
            prior_producer[val] = snm

    # Evaluate final table node
    table_ok = (pred_tbl == gold_norm)
    step_ancestors_ok = all(v == "correct" for v in labels.values())
    # Check if final table faithfully matches union of predicted steps
    step_union: dict[str, dict[str, str]] = {}
    for st in pred_steps:
        for key, val in st["derived"].items():
            hm, an = key.split(".")
            step_union.setdefault(f"House {int(hm[1:])}", {})[an] = val
    if step_ancestors_ok and table_ok:
        tlbl = "correct"
    elif (not step_ancestors_ok) and table_ok:
        tlbl = "type3"
    elif pred_tbl and pred_tbl == step_union:
        tlbl = "type2"
    else:
        tlbl = "type1"
    counts[tlbl] += 1
    dkey = str(len(pred_steps) + 1)
    by_depth.setdefault(dkey, {"correct": 0, "type1": 0, "type2": 0, "type3": 0})[tlbl] += 1

    n_eval = sum(counts.values())
    n_prop = counts["type2"] + counts["type3"]
    n_err = counts["type1"] + counts["type2"] + counts["type3"]
    return {
        "final_correct": exact,
        "pred_answer": str(pred_tbl) if pred_tbl else None,
        "gold_answer": str(gold_norm),
        "parse_ok": True,
        "parse_error": None,
        "counts_all": counts,
        "counts_non_base": counts,
        "by_depth": by_depth,
        "n_non_base_nodes": n_eval,
        "n_gold_non_base_nodes": gold_non_base,
        "node_coverage": round(min(1.0, len(pred_steps) / max(1, len(gold_steps))), 4),
        "node_accuracy": round(counts["correct"] / max(1, n_eval), 4),
        "verified_transition_accuracy": round((counts["correct"] + counts["type2"]) / max(1, n_eval), 4),
        "type1_rate": round(counts["type1"] / max(1, n_eval), 4),
        "type2_rate": round(counts["type2"] / max(1, n_eval), 4),
        "type3_rate": round(counts["type3"] / max(1, n_eval), 4),
        "error_propagation_share": round(counts["type2"] / max(1, n_err), 4) if n_err else 0.0,
        "error_recovery_rate": round(counts["type3"] / max(1, n_prop), 4) if n_prop else 0.0,
    }


def build_example(
    root_id: str,
    seed: int,
    split: str,
    puz: dict[str, Any],
    *,
    is_rewrite: bool = False,
    rewrite_kind: str = "orig",
    clue_perm: list[int] | None = None,
    attr_perm: list[str] | None = None,
) -> dict[str, Any]:
    steps, gold_g, base_nodes = _compute_reasoning_path_and_graph(puz)
    scratch = render_scratchpad(puz, steps)
    metrics = compute_graph_metrics(gold_g, base_nodes)
    prompt = format_prompt(puz, rewrite=is_rewrite, clue_perm=clue_perm, attr_perm=attr_perm)
    item = {
        "item_id": f"{root_id}__{rewrite_kind}",
        "root_id": root_id,
        "seed": seed,
        "split": split,
        "task": "einstein",
        "band": f"{puz['n_houses']}x{puz['n_attrs']}",
        "motif": puz["motif"],
        "motif_meta": {
            "n_houses": puz["n_houses"],
            "n_attrs": puz["n_attrs"],
            "n_clues": len(puz["clues"]),
            "clue_kinds": sorted({c["kind"] for c in puz["clues"]}),
            "n_reasoning_steps": len(steps),
        },
        "is_rewrite": is_rewrite,
        "rewrite_kind": rewrite_kind,
        "prompt": prompt,
        "completion": scratch,
        "gold_answer": str({h: {k: v.lower() for k, v in row.items()} for h, row in sorted(puz["gold_table"].items())}),
        "inputs": {
            "n_houses": puz["n_houses"],
            "n_attrs": puz["n_attrs"],
            "attrs": puz["attrs"],
            "clues": puz["clues"],
            "gold_table": puz["gold_table"],
        },
        "graph_metrics": metrics,
    }
    ev = evaluate_prediction(item, scratch)
    item["verified"] = bool(ev["final_correct"] == 1 and ev["node_accuracy"] == 1.0)
    return item


def make_pair(root_id: str, seed: int, split: str, puz: dict[str, Any], rng: random.Random) -> list[dict[str, Any]]:
    orig = build_example(root_id, seed, split, puz, is_rewrite=False, rewrite_kind="orig")
    c_perm = list(range(len(puz["clues"])))
    if len(c_perm) > 1:
        rng.shuffle(c_perm)
        if c_perm == list(range(len(puz["clues"]))):
            c_perm = c_perm[1:] + c_perm[:1]
    a_perm = list(puz["attrs"].keys())
    if len(a_perm) > 1:
        a_perm = a_perm[1:] + a_perm[:1]
    rw = build_example(
        root_id, seed, split, puz, is_rewrite=True, rewrite_kind="rewrite_perm", clue_perm=c_perm, attr_perm=a_perm
    )
    return [orig, rw]
