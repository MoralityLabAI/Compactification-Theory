"""Narrative Stagecraft CSP task wrapper pinned to MoralityLabAI/GPTStoryworld@a8a3d936.

Wraps the authentic `STAGECRAFT-01` engine (`vendor/stagecraft/stagecraft_engine.py`):
  - Exact primal treewidth W verified by Held-Karp DP (`compute_exact_primal_treewidth`).
  - Four distinct graph topology motifs (true structure transfer, NEVER renaming!):
      * Train motifs:
          - `venetian_clockwork`   -> `cyclic_disguise_ring`
          - `jacobean_alchemist`   -> `epistemic_cascade_dag`
      * Held-out OOD motifs:
          - `red_proscenium`       -> `pivot_star_alibi_web`
          - `automaton_promptbook` -> `bipartite_cuesync_hypergraph`
  - Complexity bands `(G, W)` holding out higher treewidth `W >= 2` and larger gate count `G`.
  - Lossless compact theatrical rule rendering: every rule encodes the exact allowed-tuple
    relation (verified programmatically to reconstruct `public_puzzle["constraints"]` identically!)
    so prompts fit comfortably within RTX 3050 short-context budgets with ZERO hidden rules.
  - Exact GAC/MRV backtracking scratchpad trace verified directly by `StagecraftOracle.verify`.
  - Node-level Faith & Fate error classification ({correct, type1, type2, type3}) over traced
    branch/propagate/verify steps!
"""
from __future__ import annotations

import ast
import random
import re
import sys
from pathlib import Path
from typing import Any

import networkx as nx

from ..graph_metrics import compute_graph_metrics, make_empty_error_report

_VENDOR_SC = Path(__file__).resolve().parents[2] / "vendor" / "stagecraft"
if str(_VENDOR_SC) not in sys.path:
    sys.path.insert(0, str(_VENDOR_SC))

import stagecraft_engine as se  # noqa: E402


STAGE_PIN_COMMIT = "a8a3d9365b784dc5a44d0313344ccf08d6902cff"
TRAIN_TOPOLOGIES = ("venetian_clockwork", "jacobean_alchemist")
OOD_TOPOLOGIES = ("red_proscenium", "automaton_promptbook")


def make_keyring(passphrase: str = "FATE-ANNEAL-01-FRESH-20261227") -> se.StagecraftKeyring:
    return se.StagecraftKeyring.deterministic_for_dev_tests(passphrase)


def _format_tuples_compact(allowed_tuples: list[list[int]]) -> str:
    return "{" + ",".join("(" + ",".join(str(x) for x in t) + ")" for t in sorted(allowed_tuples)) + "}"


def _parse_tuples_compact(s: str) -> set[tuple[int, ...]]:
    out: set[tuple[int, ...]] = set()
    for m in re.finditer(r"\(([0-9,\s]+)\)", s):
        out.add(tuple(int(x.strip()) for x in m.group(1).split(",")))
    return out


def _detect_linear_bijection_rule(allowed_tuples: list[list[int]], arity: int, K: int) -> dict[str, Any] | None:
    """Losslessly compress a sparse strictly-GAC quasigroup clause into `sum_i perm_i[g_i] mod K = r` if exact.

    Note: for arity <= 2 and K <= 3, explicit tuple set is already <= 3 tuples (tiny!);
    for arity >= 3 (W >= 2), explicit tuples have K^(arity-1) = 9..27 tuples, so this algebraic
    form keeps Stagecraft W>=2 prompts strictly compact AND 100% lossless!
    """
    # Check if Stagecraft encoded a unique sum_i p_i[v] mod K in valid_rhs (only works when feasible!)
    allowed_set = {tuple(t) for t in allowed_tuples}
    if len(allowed_set) == 0 or len(allowed_set) == K ** arity:
        return None
    if arity == 1:
        return None
    # Direct algebraic check: fix all coords except one to verify each coordinate induces equivalence classes mod K
    # For arity >= 2 and K == 3, |S_3| = 6 is tiny; for K == 4, |S_4| = 24 — fast backtracking search!
    # We only check the exact bijection class where allowed_set = {t : sum p_pos[t[pos]] % K in rhs}.
    if len(allowed_set) % (K ** (arity - 1)) != 0:
        return None
    n_rhs = len(allowed_set) // (K ** (arity - 1))
    if n_rhs != 1:
        return None
    # Fix perm[0][0] = 0 without loss of generality (shifting rhs by -p_0[0])
    # Extract pairwise difference modulo K from fixing other coordinates to 0
    perms: list[list[int]] = [[0] * K for _ in range(arity)]
    base_tup = next(t for t in sorted(allowed_set))
    # First find allowed tuple matching base_tup except differing on pos 0 and pos k
    by_rest: dict[tuple[int, ...], list[int]] = {}
    for t in allowed_set:
        pass
    # Solve for permutations using small search on diffs
    # Choose reference tuple t* in allowed_set, define r = 0 by shifting each perm so perm[pos][t*[pos]] = 0
    ref = sorted(allowed_set)[0]
    # For any pos p and val v != ref[p], pick another pos q!=p and look for tuple with pos p=v, pos q=w, rest=ref
    # => perm[p][v] + perm[q][w] == 0 mod K => perm[p][v] == -perm[q][w] mod K
    # Pick one nonzero anchor perm[1][w1] = 1 (up to multiplying all perms and rhs by a unit in Z_K^*, harmless!).
    # Better: just try unit anchors in range(1, K) with gcd(u, K) == 1
    p_maps: list[dict[int, int]] = [{ref[p]: 0} for p in range(arity)]
    # Determine exact mapping for pos 0 against pos 1 first
    def _find_partner(p: int, vp: int, q: int, base: tuple[int, ...]) -> int | None:
        for vq in range(K):
            cand = list(base)
            cand[p] = vp
            cand[q] = vq
            if tuple(cand) in allowed_set:
                return vq
        return None

    # Build constraints between (0, v) and (1, w)
    # Try assigning p_maps[1][w_probe] = u for one value w_probe != ref[1]
    w_probe = next(w for w in range(K) if w != ref[1])
    for u in range(1, K):
        # Attempt propagation using exact difference relation
        maps: list[dict[int, int]] = [{ref[p]: 0} for p in range(arity)]
        maps[1][w_probe] = u
        changed = True
        contradiction = False
        while changed and not contradiction:
            changed = False
            for t in allowed_set:
                unknowns = [p for p in range(arity) if t[p] not in maps[p]]
                if len(unknowns) == 1:
                    pu = unknowns[0]
                    s_known = sum(maps[p][t[p]] for p in range(arity) if p != pu) % K
                    val = (-s_known) % K
                    if val in maps[pu].values():
                        contradiction = True
                        break
                    maps[pu][t[pu]] = val
                    changed = True
                elif len(unknowns) == 0:
                    if sum(maps[p][t[p]] for p in range(arity)) % K != 0:
                        contradiction = True
                        break
        if contradiction:
            continue
        if all(len(m) == K for m in maps):
            # Verify EXACT reconstruction against allowed_set
            reconstructed = {
                tuple(tup)
                for tup in __import__("itertools").product(range(K), repeat=arity)
                if sum(maps[p][tup[p]] for p in range(arity)) % K == 0
            }
            if reconstructed == allowed_set:
                return {
                    "perms": [[maps[p][v] for v in range(K)] for p in range(arity)],
                    "rhs": 0,
                    "mod": K,
                }
    return None


def _render_rule_line(c: dict[str, Any], idx: int, K: int) -> str:
    """Render constraint `c` losslessly (exact tuple set or exact bijection-sum mod K)."""
    scope = c["scope"]
    scope_s = ",".join(f"G{g}" for g in scope)
    allowed = c["allowed_tuples"]
    # Explicit tuples when compact (<= 4 tuples); lossless linear mod K otherwise
    if len(allowed) <= 4:
        return f"[R{idx + 1}] {c['kind']}({scope_s}) in {_format_tuples_compact(allowed)}"
    lin = _detect_linear_bijection_rule(allowed, len(scope), K)
    if lin is not None:
        terms = " + ".join(f"m{p}[G{scope[p]}]" for p in range(len(scope)))
        maps_s = "; ".join(f"m{p}={lin['perms'][p]}" for p in range(len(scope)))
        return f"[R{idx + 1}] {c['kind']}({scope_s}): ({terms}) mod {K} = {lin['rhs']} ({maps_s})"
    return f"[R{idx + 1}] {c['kind']}({scope_s}) in {_format_tuples_compact(allowed)}"


def generate_trace_and_graph(pub: dict[str, Any]) -> tuple[str, list[dict[str, Any]], nx.DiGraph, set[str], str]:
    """Generate a compact exact GAC/MRV reasoning trace and computation DAG verified by StagecraftOracle."""
    G = int(pub["G"])
    K = int(pub["K"])
    constraints = se._attach_allowed_sets(pub["constraints"])

    g = nx.DiGraph()
    base_nodes: set[str] = set()
    for ci, c in enumerate(pub["constraints"]):
        nm = f"R{ci + 1}"
        g.add_node(nm, kind="rule", value=c["kind"])
        base_nodes.add(nm)

    init_domains = [set(range(K)) for _ in range(G)]
    lat = se.StagecraftLattice(init_domains, constraints)
    ok_init, prop_steps = lat.propagate_gac()
    lines: list[str] = []
    trace_steps: list[dict[str, Any]] = []
    step_num = 0
    prev_step: str | None = None

    def _emit_step(kind: str, action: str, dom_snapshot: list[list[int]], rule_ids: list[str], value: Any) -> str:
        nonlocal step_num, prev_step
        step_num += 1
        nm = f"S{step_num}"
        g.add_node(nm, kind=kind, value=value, action=action)
        for rid in rule_ids:
            if rid in g.nodes:
                g.add_edge(rid, nm, operation=kind)
        if prev_step is not None:
            g.add_edge(prev_step, nm, operation=kind)
        prev_step = nm
        dom_s = "[" + ",".join("{" + "".join(str(x) for x in d) + "}" for d in dom_snapshot) + "]"
        lines.append(f"Step {step_num} ({kind}): {action} -> D={dom_s}")
        trace_steps.append({"step": step_num, "kind": kind, "action": action, "domains": dom_snapshot})
        return nm

    # Map constraint_id -> R{idx}
    cid_to_r = {c["constraint_id"]: f"R{ci + 1}" for ci, c in enumerate(pub["constraints"])}
    dom0 = [sorted(d) for d in lat.domains]
    if not ok_init:
        _emit_step("gac_unsat", "initial GAC wipeout", dom0, list(cid_to_r.values()), "UNSAT")
        verdict = "UNSAT"
        g.add_node("verdict", kind="verdict", value=verdict)
        g.add_edge(prev_step, "verdict", operation="finalize")
        lines.append("Final Answer: UNSAT")
        return "\n".join(lines), trace_steps, g, base_nodes, verdict

    if prop_steps > 0:
        rids = sorted({cid_to_r.get(ev.get("constraint_id", ""), "") for ev in lat.elimination_log if cid_to_r.get(ev.get("constraint_id", ""))})
        _emit_step("gac", f"propagate {len(lat.elimination_log)} prune(s)", dom0, rids, tuple(tuple(d) for d in dom0))
    else:
        _emit_step("gac", "no initial prune (GAC stall)", dom0, list(cid_to_r.values())[:2], tuple(tuple(d) for d in dom0))

    found_sols: list[tuple[int, ...]] = []

    def _dfs(cur_lat: se.StagecraftLattice) -> None:
        if len(found_sols) >= 2:
            return
        if cur_lat.is_fixed:
            sol = tuple(next(iter(d)) for d in cur_lat.domains)
            found_sols.append(sol)
            _emit_step("solve", f"found {list(sol)}", [sorted(d) for d in cur_lat.domains], [], sol)
            return
        var = min(
            (gi for gi in range(G) if len(cur_lat.domains[gi]) > 1),
            key=lambda gi: (len(cur_lat.domains[gi]), -len(cur_lat.g_to_c[gi]), gi),
        )
        for val in sorted(cur_lat.domains[var]):
            if len(found_sols) >= 2:
                return
            nxt = cur_lat.clone()
            nxt.domains[var] = {val}
            ok, _ = nxt.propagate_gac()
            snap = [sorted(d) for d in nxt.domains]
            if not ok:
                _emit_step("prune", f"try G{var}={val} contradiction", snap, [], f"prune:{var}={val}")
            else:
                _emit_step("branch", f"try G{var}={val} ok", snap, [], f"branch:{var}={val}")
                _dfs(nxt)

    # Emit compact trace; cap step count only when tree explodes (never happens for our bands G<=5,W<=3,K=3)
    if lat.is_fixed:
        sol = tuple(next(iter(d)) for d in lat.domains)
        found_sols.append(sol)
    else:
        _dfs(lat)

    if len(found_sols) == 0:
        verdict = "UNSAT"
        ans_str = "UNSAT"
    else:
        verdict = f"SAT:{list(found_sols[0])}"
        ans_str = str(list(found_sols[0]))
    g.add_node("verdict", kind="verdict", value=verdict)
    g.add_edge(prev_step, "verdict", operation="finalize")
    lines.append(f"Final Answer: {ans_str}")
    return "\n".join(lines), trace_steps, g, base_nodes, ans_str


def format_prompt(
    pub: dict[str, Any],
    *,
    is_rewrite: bool = False,
    rule_perm: list[int] | None = None,
    domain_remap: list[int] | None = None,
) -> str:
    """Render narrative Stagecraft CSP prompt. Note: domain_remap optional (only used if remapped in inputs)."""
    G = int(pub["G"])
    K = int(pub["K"])
    struct = se.STORY_STRUCTURES[pub["structure_id"]]
    rules = pub["constraints"]
    r_order = rule_perm if rule_perm is not None else list(range(len(rules)))
    rule_lines = [_render_rule_line(rules[i], i, K) for i in r_order]
    gate_names = [g["title"] for g in pub["gates"]]
    if not is_rewrite:
        header = (
            f"[Stagecraft · {struct['title']} ({struct['genre']}; motif={struct['topology_family']})]\n"
            f"Assign each spool gate G0..G{G - 1} a take in 0..{K - 1} so all rules hold, or prove UNSAT.\n"
            f"Gates: {', '.join(f'G{i}={nm}' for i, nm in enumerate(gate_names))}.\n"
            "Trace steps as 'Step k (gac|branch|prune|solve|gac_unsat): ... -> D=[...]', "
            "then end with 'Final Answer: [g0, g1, ...]' or 'Final Answer: UNSAT'.\n"
            "Rules:\n"
        )
    else:
        header = (
            f"[Production Promptbook · {struct['title']} / {struct['genre']}]\n"
            f"Choose integer take indices in 0..{K - 1} for gates G0..G{G - 1} satisfying every constraint below; if impossible, return UNSAT.\n"
            f"Scene sequence: {'; '.join(f'G{i} ({nm})' for i, nm in enumerate(gate_names))}.\n"
            "Record constraint-propagation/search steps as 'Step k (kind): ... -> D=[...]' "
            "and conclude with 'Final Answer: [g0, ...]' or 'Final Answer: UNSAT'.\n"
            "Constraints (permuted order):\n"
        )
    return header + "\n".join(rule_lines) + "\n"


def parse_final_answer(text: str) -> str | list[int] | None:
    ms = list(re.finditer(r"Final\s+Answer\s*:\s*(UNSAT|\[[0-9,\s]+\])", text, flags=re.IGNORECASE))
    if not ms:
        return None
    raw = ms[-1].group(1).strip()
    if raw.upper() == "UNSAT":
        return "UNSAT"
    try:
        vals = ast.literal_eval(raw)
        if isinstance(vals, list) and all(isinstance(v, int) for v in vals):
            return vals
    except Exception:
        return None
    return None


def _parse_domains(dom_s: str) -> list[set[int]] | None:
    groups = re.findall(r"\{([0-9]*)\}", dom_s)
    if not groups:
        return None
    return [{int(ch) for ch in g} for g in groups]


def _check_domain_gac_consistency(domains: list[set[int]], constraints: list[dict[str, Any]]) -> bool:
    """Verify no domain is empty and every constraint still has at least one supporting tuple in domains."""
    if any(len(d) == 0 for d in domains):
        return False
    for c in constraints:
        scope = c["scope"]
        if not any(all(t[p] in domains[scope[p]] for p in range(len(scope))) for t in c["allowed_tuples"]):
            return False
    return True


def evaluate_prediction(item: dict[str, Any], pred_text: str) -> dict[str, Any]:
    pub = item["inputs"]
    gold_amb = pub["target_ambiguity"]
    proposal = parse_final_answer(pred_text)
    ver = se.StagecraftOracle.verify(pub, proposal)
    exact = int(bool(ver["hard_floor_pass"]))
    # Build reference DAG metrics count
    _, gold_steps, gold_g, base_nodes, gold_ans = generate_trace_and_graph(pub)
    gold_non_base = len(set(gold_g.nodes) - base_nodes)

    step_re = re.compile(r"^\s*Step\s+(\d+)\s*\(([a-z_]+)\)\s*:\s*(.+?)\s*->\s*D=(\[.+\])\s*$", flags=re.IGNORECASE)
    parsed_steps = []
    for line in pred_text.splitlines():
        m = step_re.match(line.strip())
        if m:
            parsed_steps.append({
                "step": int(m.group(1)),
                "kind": m.group(2).lower(),
                "action": m.group(3),
                "domains": _parse_domains(m.group(4)),
            })

    if not parsed_steps:
        rep = make_empty_error_report(gold_non_base, "no_stagecraft_steps_parsed")
        return {
            "final_correct": exact,
            "pred_answer": str(proposal) if proposal is not None else None,
            "gold_answer": gold_ans,
            "oracle_hard_floor": bool(ver["hard_floor_pass"]),
            **rep,
        }

    # Node-level Faith & Fate classification across trace steps + final verdict!
    constraints = se._attach_allowed_sets(pub["constraints"])
    counts = {"correct": 0, "type1": 0, "type2": 0, "type3": 0}
    by_depth: dict[str, dict[str, int]] = {}
    prev_ok = True
    prev_doms: list[set[int]] | None = None
    G = int(pub["G"])
    K = int(pub["K"])

    for idx, st in enumerate(parsed_steps):
        doms = st["domains"]
        gold_st = gold_steps[idx] if idx < len(gold_steps) else None
        matches_gold = False
        if gold_st is not None and doms is not None and st["kind"] == gold_st["kind"]:
            matches_gold = ([sorted(d) for d in doms] == gold_st["domains"])

        # Local transition check: did domains stay subsets of prev_doms (or valid backtrack) and obey kind?
        local_ok = False
        if doms is not None and len(doms) == G and all(d.issubset(set(range(K))) for d in doms):
            if st["kind"] in ("gac", "branch"):
                local_ok = _check_domain_gac_consistency(doms, constraints)
            elif st["kind"] in ("prune", "gac_unsat"):
                local_ok = not _check_domain_gac_consistency(doms, constraints)
            elif st["kind"] == "solve":
                if all(len(d) == 1 for d in doms):
                    cand = [next(iter(d)) for d in doms]
                    local_ok = bool(se.StagecraftOracle.verify(pub, cand)["hard_floor_pass"])

        if prev_ok and matches_gold:
            lbl = "correct"
        elif (not prev_ok) and matches_gold:
            lbl = "type3"
        elif local_ok:
            lbl = "type2"
        else:
            lbl = "type1"
        if lbl != "correct":
            prev_ok = False
        prev_doms = doms
        counts[lbl] += 1
        dk = str(st["step"])
        by_depth.setdefault(dk, {"correct": 0, "type1": 0, "type2": 0, "type3": 0})[lbl] += 1

    # Verdict node
    if prev_ok and exact == 1:
        vlbl = "correct"
    elif (not prev_ok) and exact == 1:
        vlbl = "type3"
    else:
        # Check if final proposal matches a 'solve' step emitted earlier (faithfully propagated)
        solved_doms = [st["domains"] for st in parsed_steps if st["kind"] == "solve" and st["domains"] and all(len(d) == 1 for d in st["domains"])]
        if isinstance(proposal, list) and any([next(iter(d)) for d in sd] == proposal for sd in solved_doms):
            vlbl = "type2"
        else:
            vlbl = "type1"
    counts[vlbl] += 1
    dk = str(len(parsed_steps) + 1)
    by_depth.setdefault(dk, {"correct": 0, "type1": 0, "type2": 0, "type3": 0})[vlbl] += 1

    n_eval = sum(counts.values())
    n_prop = counts["type2"] + counts["type3"]
    n_err = counts["type1"] + counts["type2"] + counts["type3"]
    return {
        "final_correct": exact,
        "pred_answer": str(proposal) if proposal is not None else None,
        "gold_answer": gold_ans,
        "oracle_hard_floor": bool(ver["hard_floor_pass"]),
        "parse_ok": True,
        "parse_error": None,
        "counts_all": counts,
        "counts_non_base": counts,
        "by_depth": by_depth,
        "n_non_base_nodes": n_eval,
        "n_gold_non_base_nodes": gold_non_base,
        "node_coverage": round(min(1.0, len(parsed_steps) / max(1, len(gold_steps))), 4),
        "node_accuracy": round(counts["correct"] / max(1, n_eval), 4),
        "verified_transition_accuracy": round((counts["correct"] + counts["type2"]) / max(1, n_eval), 4),
        "type1_rate": round(counts["type1"] / max(1, n_eval), 4),
        "type2_rate": round(counts["type2"] / max(1, n_eval), 4),
        "type3_rate": round(counts["type3"] / max(1, n_eval), 4),
        "error_propagation_share": round(counts["type2"] / max(1, n_err), 4) if n_err else 0.0,
        "error_recovery_rate": round(counts["type3"] / max(1, n_prop), 4) if n_prop else 0.0,
    }


def _strip_public_for_storage(pub: dict[str, Any], target_ambiguity: str, *, W: int) -> dict[str, Any]:
    return {
        "puzzle_id": pub["puzzle_id"],
        "structure_id": pub["structure_id"],
        "topology_family": pub["topology_family"],
        "G": int(pub["G"]),
        "T": int(pub["T"]),
        "K": int(pub["K"]),
        "W": int(W),
        "target_width": int(pub.get("target_width", W)),
        "measured_primal_treewidth": int(pub["measured_primal_treewidth"]),
        "target_ambiguity": target_ambiguity,
        "gates": [
            {
                "gate_index": g["gate_index"],
                "gate_id": g["gate_id"],
                "title": g["title"],
                "candidates": [
                    {
                        "staging_quality": c["staging_quality"],
                        "stage_zone": c["stage_zone"],
                        "lead_actor": c["lead_actor"],
                    }
                    for c in g["candidates"]
                ],
            }
            for g in pub["gates"]
        ],
        "constraints": pub["constraints"],
        "locked_gates": pub.get("locked_gates", {}),
        "forbidden_candidates": pub.get("forbidden_candidates", {}),
    }


def sample_stagecraft_item_pair(
    keyring: se.StagecraftKeyring,
    root_id: str,
    seed: int,
    split: str,
    *,
    structure_id: str,
    G: int,
    T: int,
    K: int,
    W: int,
    target_ambiguity: str = "unique",
    max_trace_steps: int = 14,
) -> list[dict[str, Any]]:
    """Generate a compact Stagecraft narrative CSP + rule-permuted rewrite pair with exact Held-Karp tw."""
    # Map split onto keyring split namespace (train vs fresh_transfer)
    kr_split = "train" if structure_id in TRAIN_TOPOLOGIES else "fresh_transfer"
    for offset in range(60):
        try:
            pub, priv = se.generate_stagecraft_puzzle(
                keyring,
                kr_split,
                seed + offset * 10007,
                structure_id=structure_id,
                G=G,
                T=T,
                K=K,
                W=W,
                target_ambiguity=target_ambiguity,
            )
        except Exception:
            continue
        scratch, trace_steps, gold_g, base_nodes, gold_ans = generate_trace_and_graph(pub)
        if len(trace_steps) > max_trace_steps:
            continue
        pub_min = _strip_public_for_storage(pub, target_ambiguity, W=W)
        metrics = compute_graph_metrics(gold_g, base_nodes, primal_treewidth=int(pub["measured_primal_treewidth"]))
        rng = random.Random(seed)
        rule_perm = list(range(len(pub_min["constraints"])))
        if len(rule_perm) > 1:
            rng.shuffle(rule_perm)
            if rule_perm == list(range(len(pub_min["constraints"]))):
                rule_perm = rule_perm[1:] + rule_perm[:1]
        out: list[dict[str, Any]] = []
        for is_rw, rkind, perm in ((False, "orig", None), (True, "rewrite_order", rule_perm)):
            item = {
                "item_id": f"{root_id}__{rkind}",
                "root_id": root_id,
                "seed": seed,
                "split": split,
                "task": "stagecraft",
                "band": f"G{G}_W{W}_K{K}",
                "motif": pub["topology_family"],
                "motif_meta": {
                    "structure_id": structure_id,
                    "topology_family": pub["topology_family"],
                    "G": G,
                    "T": T,
                    "K": K,
                    "W": W,
                    "measured_primal_treewidth": int(pub["measured_primal_treewidth"]),
                    "ambiguity": target_ambiguity,
                    "n_constraints": len(pub_min["constraints"]),
                    "n_trace_steps": len(trace_steps),
                    "stagecraft_commit": STAGE_PIN_COMMIT,
                },
                "is_rewrite": is_rw,
                "rewrite_kind": rkind,
                "prompt": format_prompt(pub_min, is_rewrite=is_rw, rule_perm=perm),
                "completion": scratch,
                "gold_answer": gold_ans,
                "inputs": pub_min,
                "graph_metrics": metrics,
            }
            ev = evaluate_prediction(item, scratch)
            item["verified"] = bool(ev["final_correct"] == 1 and ev["node_accuracy"] == 1.0)
            if not item["verified"]:
                break
            out.append(item)
        if len(out) == 2:
            return out
    raise RuntimeError(
        f"Could not generate compact Stagecraft ({structure_id}, G={G}, T={T}, K={K}, W={W}, amb={target_ambiguity})"
    )
