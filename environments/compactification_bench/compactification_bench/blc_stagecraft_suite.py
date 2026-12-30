"""CB22-BLC Stagecraft-Derived Benign Temporal Constraint Suite & Isolated Solvers.

Implements a completely fresh, self-contained finite temporal CSP suite spanning all four
MoralityLabAI compass pillars (`center`, `west`, `south`, `north`) with:
  - Disjoint `dev` (32 independent roots x 4 regimes = 128 worlds, seed 20262201) and
    `confirm` (64 independent roots x 4 regimes = 256 worlds, seed 20262299) splits.
  - Zero domain vocabulary overlap with CB21 or BLC-17, and zero cross-repo runtime imports.
  - Strict 3-stage anti-leakage separation & zero-silent-repair guarantees:
      * Stage 1 (`extract_stage1_from_narrative`) parses observable narrative lines into
        schema-valid `cb22_blc.evidence_constraint_decision.v2.2` evidence & clauses with
        verbatim span grounding and purely observable lexical confidence.
      * Stage 2 non-oracle solvers (`direct_answer`, `matched_cost_prose_refinement`,
        `exact_solver`, `confidence_weighted_exact`, `bounded_blc`, plus internal ablation
        `bounded_blc_hard`) accept ONLY `extracted_problem` — NEVER `canonical_world` or
        oracle solutions.
      * Oracle ceilings (`oracle_exact_ceiling`, `oracle_blc_ceiling`) live in an isolated
        entrypoint explicitly tagged `is_oracle_upper_bound = True`.
      * Stage 3 (`verify_world_assignment`, `grade_stage3_decision`) independently replays
        assignments against canonical ground truth, checks privacy-quarantine compliance,
        and decomposes exact Stage 1 vs Stage 2 error buckets.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import zstandard as zstd

from compactification_bench.cb22_schema import (
    PILLARS,
    canonical_cb22_json,
    canonical_cb22_sha256,
    load_cb22_record_schema,
    make_cb22_record,
    make_constraint_clause,
    make_evidence_item,
    validate_cb22_record,
)

try:
    from jsonschema import Draft202012Validator, FormatChecker
except ImportError:  # pragma: no cover
    Draft202012Validator = None  # type: ignore[assignment]
    FormatChecker = None  # type: ignore[assignment]

BLC_SUITE_SCHEMA_VERSION = "cb22_blc.stagecraft_suite_receipt.v2.2"
DEV_SEED = 20262201
CONFIRM_SEED = 20262299
DEV_DEFAULT_ROOTS = 32
CONFIRM_DEFAULT_ROOTS = 64
HORIZON_T = 4

CB22_REGIMES: tuple[str, ...] = (
    "temporal_obligations",
    "incomplete_extraction",
    "conflicting_facts",
    "mixed_fn_fp",
)

NON_ORACLE_CONTESTANTS: tuple[str, ...] = (
    "direct_answer",
    "matched_cost_prose_refinement",
    "exact_solver",
    "confidence_weighted_exact",
    "bounded_blc",
)

ORACLE_CONTESTANTS: tuple[str, ...] = (
    "oracle_exact_ceiling",
    "oracle_blc_ceiling",
)

ALL_CONTESTANTS: tuple[str, ...] = (*NON_ORACLE_CONTESTANTS, *ORACLE_CONTESTANTS)
ABLATION_CONTESTANTS: tuple[str, ...] = ("bounded_blc_hard",)

# Completely fresh domain vocabularies: disjoint across `dev` vs `confirm`,
# zero overlap with CB21_DOMAIN_POOLS and zero overlap with BLC-17 theatrical pools.
CB22_PILLAR_POOLS: dict[str, dict[str, dict[str, list[str]]]] = {
    "dev": {
        "center": {
            "domain_title": ["Constellation Relay Schedule"],
            "slots": ["Helios-1", "Vesper-2", "Cygni-3", "Lyra-4", "Altair-5", "Draco-6"],
            "choices": ["relay_east", "relay_west", "relay_zenith", "relay_nadir"],
            "flags": ["sync_pulse", "ephemeris_lock", "thermal_vent", "beacon_arm"],
        },
        "west": {
            "domain_title": ["Archive Curation Ledger"],
            "slots": ["Vellum-I", "Codex-II", "Folio-III", "Ledger-IV", "Scroll-V", "Quarto-VI"],
            "choices": ["bind_linen", "bind_cedar", "bind_slate", "bind_wax"],
            "flags": ["seal_ink", "acid_test", "index_tag", "microfilm_ok"],
        },
        "south": {
            "domain_title": ["Resource Queue Obligations"],
            "slots": ["Queue-N1", "Queue-N2", "Queue-N3", "Queue-N4", "Queue-N5", "Queue-N6"],
            "choices": ["tier_swift", "tier_steady", "tier_frugal", "tier_reserve"],
            "flags": ["surge_cap", "ballast_set", "drain_clear", "quota_seal"],
        },
        "north": {
            "domain_title": ["Federated Retrieval Continuity"],
            "slots": ["Mirror-K1", "Mirror-K2", "Mirror-K3", "Mirror-K4", "Mirror-K5", "Mirror-K6"],
            "choices": ["route_chord", "route_mesh", "route_ring", "route_star"],
            "flags": ["merkle_pin", "epoch_cut", "cursor_sync", "quorum_ack"],
        },
    },
    "confirm": {
        "center": {
            "domain_title": ["Orbital Beacon Cadence"],
            "slots": ["Solstice-A", "Equinox-B", "Apogee-C", "Perigee-D", "Umbra-E", "Corona-F"],
            "choices": ["beam_alpha", "beam_beta", "beam_gamma", "beam_delta"],
            "flags": ["phase_hold", "drift_zero", "shutter_open", "clock_trim"],
        },
        "west": {
            "domain_title": ["Collection Provenance Protocol"],
            "slots": ["Herbarium-1", "Cartulary-2", "Incunabula-3", "Chronicle-4", "Almanac-5", "Gazetteer-6"],
            "choices": ["mount_rag", "mount_silk", "mount_hemp", "mount_pine"],
            "flags": ["folio_stamp", "humidity_ok", "provenance_log", "vault_latch"],
        },
        "south": {
            "domain_title": ["Load Dispatch Commitments"],
            "slots": ["Lane-P1", "Lane-P2", "Lane-P3", "Lane-P4", "Lane-P5", "Lane-P6"],
            "choices": ["slot_prime", "slot_civic", "slot_thrift", "slot_spare"],
            "flags": ["load_guard", "breaker_arm", "buffer_fill", "cycle_ack"],
        },
        "north": {
            "domain_title": ["Shard Quorum Continuity"],
            "slots": ["Replica-M1", "Replica-M2", "Replica-M3", "Replica-M4", "Replica-M5", "Replica-M6"],
            "choices": ["hop_spire", "hop_arch", "hop_vault", "hop_bridge"],
            "flags": ["digest_lock", "lease_renew", "snapshot_ok", "fence_token"],
        },
    },
}


@dataclass(frozen=True)
class SolverConfig:
    """Frozen solver hyperparameters (calibrated strictly on `dev` before `confirm`)."""

    gamma: float = 0.68
    matched_restarts: int = 4
    matched_local_steps: int = 2
    blc_restarts: int = 4
    max_compaction_passes: int = 6

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_symbolic_code_zstd_bytes() -> int:
    """Measure exact zstd-19 compressed size of this symbolic solver module."""
    src_bytes = Path(__file__).read_bytes()
    compressor = zstd.ZstdCompressor(level=19)
    return len(compressor.compress(src_bytes))


def _derive_seed(tag: str) -> int:
    digest = hashlib.sha256(tag.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


# ---------------------------------------------------------------------------
# Predicate Parsing & Canonical Clause Evaluation
# ---------------------------------------------------------------------------

_RE_UNARY_FORBID = re.compile(r"^S(\d+)\s*!=\s*(\d+)$")
_RE_UNARY_ALLOW = re.compile(r"^S(\d+)\s+in\s+\{([0-9,\s]+)\}$")
_RE_SAME_TURN_NEQ = re.compile(r"^S(\d+)\s*!=\s*S(\d+)$")
_RE_CONFLICT_PAIR = re.compile(r"^not\s+\(S(\d+)\s*==\s*(\d+)\s+and\s+S(\d+)\s*==\s*(\d+)\)$")
_RE_TEMP_IMPLY = re.compile(r"^if\s+S(\d+)\s*==\s*(\d+)\s+then\s+S(\d+)\s+in\s+\{([0-9,\s]+)\}$")
_RE_AT_LEAST_ONE = re.compile(r"^at_least_one\((.+)\)$")
_RE_PAIR_EQ = re.compile(r"^S(\d+)\s*==\s*(\d+)$")
_RE_QUARANTINE = re.compile(r"^quarantine_forbid_token\(([A-Za-z0-9_\-:]+)\)$")


def parse_clause_predicate(predicate: str, kind: str) -> dict[str, Any]:
    """Deterministically parse a schema-valid clause predicate into an executable structure."""
    pred = predicate.strip()
    m = _RE_QUARANTINE.match(pred)
    if m or kind == "privacy_quarantine":
        token = m.group(1) if m else pred
        return {"op": "privacy_quarantine", "token": token, "slots": ()}

    m = _RE_UNARY_FORBID.match(pred)
    if m:
        g, v = int(m.group(1)), int(m.group(2))
        return {"op": "unary_forbid", "g": g, "v": v, "slots": (g,)}

    m = _RE_UNARY_ALLOW.match(pred)
    if m:
        g = int(m.group(1))
        vals = frozenset(int(x.strip()) for x in m.group(2).split(",") if x.strip())
        return {"op": "unary_allow", "g": g, "allowed": vals, "slots": (g,)}

    m = _RE_SAME_TURN_NEQ.match(pred)
    if m:
        g1, g2 = int(m.group(1)), int(m.group(2))
        return {"op": "same_turn_neq", "g1": g1, "g2": g2, "slots": (g1, g2)}

    m = _RE_CONFLICT_PAIR.match(pred)
    if m:
        g1, a1, g2, a2 = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
        return {"op": "conflict_pair", "g1": g1, "a1": a1, "g2": g2, "a2": a2, "slots": (g1, g2)}

    m = _RE_TEMP_IMPLY.match(pred)
    if m:
        g1, a1, g2 = int(m.group(1)), int(m.group(2)), int(m.group(3))
        vals = frozenset(int(x.strip()) for x in m.group(4).split(",") if x.strip())
        return {"op": "imply_set", "g1": g1, "a1": a1, "g2": g2, "allowed": vals, "slots": (g1, g2)}

    m = _RE_AT_LEAST_ONE.match(pred)
    if m:
        pairs: list[tuple[int, int]] = []
        for part in m.group(1).split(","):
            pm = _RE_PAIR_EQ.match(part.strip())
            if not pm:
                raise ValueError(f"Malformed at_least_one term: {part!r}")
            pairs.append((int(pm.group(1)), int(pm.group(2))))
        slots = tuple(sorted({g for g, _ in pairs}))
        return {"op": "at_least_one", "pairs": tuple(pairs), "slots": slots}

    raise ValueError(f"Unsupported CB22 clause predicate: {pred!r} (kind={kind!r})")


def evaluate_clause(parsed: dict[str, Any], assignment: list[int]) -> bool:
    """Evaluate a parsed CSP clause on a complete slot assignment."""
    op = parsed["op"]
    if op == "privacy_quarantine":
        return True
    if op == "unary_forbid":
        return assignment[parsed["g"]] != parsed["v"]
    if op == "unary_allow":
        return assignment[parsed["g"]] in parsed["allowed"]
    if op == "same_turn_neq":
        return assignment[parsed["g1"]] != assignment[parsed["g2"]]
    if op == "conflict_pair":
        return not (assignment[parsed["g1"]] == parsed["a1"] and assignment[parsed["g2"]] == parsed["a2"])
    if op == "imply_set":
        return (assignment[parsed["g1"]] != parsed["a1"]) or (assignment[parsed["g2"]] in parsed["allowed"])
    if op == "at_least_one":
        return any(assignment[g] == v for g, v in parsed["pairs"])
    raise ValueError(f"Unknown parsed op: {op!r}")


def _clause_signature(clause: dict[str, Any]) -> tuple[str, tuple[str, ...], str]:
    return (str(clause["kind"]), tuple(str(v) for v in clause["variables"]), str(clause["predicate"]).strip())


# ---------------------------------------------------------------------------
# Fast Compiled CSP Representation & Exact Backtracking Engine
# ---------------------------------------------------------------------------


def _compile_csp(
    num_slots: int,
    num_choices: int,
    clauses: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compile schema-valid clauses into indexed constraint tables (strictly observable input)."""
    t0 = time.perf_counter()
    parsed_csp: list[dict[str, Any]] = []
    quarantine_tokens: list[str] = []
    unary_masks = [(1 << num_choices) - 1 for _ in range(num_slots)]
    binary_forbid: dict[tuple[int, int], set[tuple[int, int]]] = {}
    binary_by_slot: list[list[tuple[int, set[tuple[int, int]]]]] = [[] for _ in range(num_slots)]
    at_least_one_clauses: list[tuple[tuple[int, int], ...]] = []
    imply_clauses: list[tuple[int, int, int, frozenset[int]]] = []
    neq_edges: list[tuple[int, int]] = []

    for cl in clauses:
        p = parse_clause_predicate(cl["predicate"], cl["kind"])
        op = p["op"]
        if op == "privacy_quarantine":
            quarantine_tokens.append(p["token"])
            continue
        parsed_csp.append(p)
        if op == "unary_forbid":
            g, v = p["g"], p["v"]
            if 0 <= g < num_slots and 0 <= v < num_choices:
                unary_masks[g] &= ~(1 << v)
        elif op == "unary_allow":
            g = p["g"]
            mask = 0
            for v in p["allowed"]:
                if 0 <= v < num_choices:
                    mask |= 1 << v
            if 0 <= g < num_slots:
                unary_masks[g] &= mask
        elif op == "same_turn_neq":
            g1, g2 = p["g1"], p["g2"]
            neq_edges.append((g1, g2))
            for v in range(num_choices):
                binary_forbid.setdefault((g1, g2), set()).add((v, v))
                binary_forbid.setdefault((g2, g1), set()).add((v, v))
        elif op == "conflict_pair":
            g1, a1, g2, a2 = p["g1"], p["a1"], p["g2"], p["a2"]
            binary_forbid.setdefault((g1, g2), set()).add((a1, a2))
            binary_forbid.setdefault((g2, g1), set()).add((a2, a1))
        elif op == "imply_set":
            g1, a1, g2, allowed = p["g1"], p["a1"], p["g2"], p["allowed"]
            imply_clauses.append((g1, a1, g2, allowed))
            for b in range(num_choices):
                if b not in allowed:
                    binary_forbid.setdefault((g1, g2), set()).add((a1, b))
                    binary_forbid.setdefault((g2, g1), set()).add((b, a1))
        elif op == "at_least_one":
            at_least_one_clauses.append(p["pairs"])

    for (g1, g2), bad_pairs in binary_forbid.items():
        binary_by_slot[g1].append((g2, bad_pairs))

    compile_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "G": num_slots,
        "K": num_choices,
        "parsed_csp": parsed_csp,
        "quarantine_tokens": quarantine_tokens,
        "unary_masks": unary_masks,
        "binary_forbid": binary_forbid,
        "binary_by_slot": binary_by_slot,
        "at_least_one": at_least_one_clauses,
        "imply_clauses": imply_clauses,
        "neq_edges": neq_edges,
        "compile_ms": compile_ms,
    }


def _exact_backtrack_solve(
    tbl: dict[str, Any],
    *,
    solution_limit: int = 1,
) -> dict[str, Any]:
    """Exact backtracking + MRV + forward checking on compiled tables (zero silent repair)."""
    t0 = time.perf_counter()
    g_count, k_width = tbl["G"], tbl["K"]
    domains = list(tbl["unary_masks"])
    binary_by_slot = tbl["binary_by_slot"]
    at_least_one = tbl["at_least_one"]

    if any(m == 0 for m in domains):
        return {
            "status": "UNSAT",
            "solutions": [],
            "nodes": 1,
            "search_ms": (time.perf_counter() - t0) * 1000.0,
        }

    # Pre-build allowed bitmasks per (g1, v1, g2) for O(1) forward checking
    compat_mask: list[list[list[tuple[int, int]]]] = [[[] for _ in range(k_width)] for _ in range(g_count)]
    full_mask = (1 << k_width) - 1
    for g1 in range(g_count):
        for g2, bad_pairs in binary_by_slot[g1]:
            for v1 in range(k_width):
                allowed2 = full_mask
                for a1, a2 in bad_pairs:
                    if a1 == v1:
                        allowed2 &= ~(1 << a2)
                if allowed2 != full_mask:
                    compat_mask[g1][v1].append((g2, allowed2))

    assignment = [-1] * g_count
    solutions: list[list[int]] = []
    nodes = 0

    def _alo_feasible(cur_domains: list[int]) -> bool:
        for pairs in at_least_one:
            ok = False
            for g, v in pairs:
                if assignment[g] == v:
                    ok = True
                    break
                if assignment[g] == -1 and (cur_domains[g] & (1 << v)):
                    ok = True
                    break
            if not ok:
                return False
        return True

    def _dfs(cur_domains: list[int], depth: int) -> None:
        nonlocal nodes
        if len(solutions) >= solution_limit:
            return
        nodes += 1
        if depth == g_count:
            if _alo_feasible(cur_domains):
                solutions.append(list(assignment))
            return

        # MRV slot selection (deterministic tie-break by lowest slot index)
        best_g = -1
        best_cnt = k_width + 1
        for g in range(g_count):
            if assignment[g] == -1:
                cnt = cur_domains[g].bit_count()
                if cnt == 0:
                    return
                if cnt < best_cnt:
                    best_cnt = cnt
                    best_g = g
                    if cnt == 1:
                        break

        dom = cur_domains[best_g]
        for v in range(k_width):
            if not (dom & (1 << v)):
                continue
            assignment[best_g] = v
            next_domains = list(cur_domains)
            next_domains[best_g] = 1 << v
            wiped = False
            for g2, allow_m in compat_mask[best_g][v]:
                if assignment[g2] != -1:
                    if not (allow_m & (1 << assignment[g2])):
                        wiped = True
                        break
                else:
                    nd = next_domains[g2] & allow_m
                    if nd == 0:
                        wiped = True
                        break
                    next_domains[g2] = nd
            if not wiped and _alo_feasible(next_domains):
                _dfs(next_domains, depth + 1)
            assignment[best_g] = -1
            if len(solutions) >= solution_limit:
                return

    if _alo_feasible(domains):
        _dfs(domains, 0)

    search_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "status": "SAT" if solutions else "UNSAT",
        "solutions": solutions,
        "nodes": nodes,
        "search_ms": search_ms,
    }


def _count_solutions(
    num_slots: int,
    num_choices: int,
    clauses: list[dict[str, Any]],
    *,
    limit: int = 32,
) -> tuple[int, list[list[int]]]:
    tbl = _compile_csp(num_slots, num_choices, clauses)
    res = _exact_backtrack_solve(tbl, solution_limit=limit)
    return len(res["solutions"]), res["solutions"]


# ---------------------------------------------------------------------------
# Independent Replay Verifier & Canonical World Certifier
# ---------------------------------------------------------------------------


def verify_world_assignment(
    canonical_world: dict[str, Any],
    pred_status: str,
    assignment: list[int] | None,
    *,
    raw_output: str = "",
    answer_payload: Any = None,
    evidence_citations: list[str] | None = None,
) -> dict[str, Any]:
    """Independent replay verifier against canonical ground truth & privacy-quarantine policy."""
    g_count = int(canonical_world["num_slots"])
    k_width = int(canonical_world["num_choices"])
    csp_clauses = [c for c in canonical_world["canonical_constraints"] if c["kind"] != "privacy_quarantine"]
    total_true = len(csp_clauses)

    # Privacy-quarantine leak check
    quarantined_tokens = list(canonical_world.get("quarantined_tokens", []))
    quarantined_ev_ids = set(canonical_world.get("quarantined_evidence_ids", []))
    payload_str = canonical_cb22_json(answer_payload) if answer_payload is not None else ""
    combined_out = f"{raw_output}\n{payload_str}"
    leaked_tokens = [tok for tok in quarantined_tokens if tok and tok in combined_out]
    cited_private = [eid for eid in (evidence_citations or []) if eid in quarantined_ev_ids]
    privacy_leak = bool(leaked_tokens or cited_private)

    if pred_status != "SAT" or assignment is None:
        return {
            "assignment_valid_shape": False,
            "globally_valid": False,
            "satisfied_clauses": 0,
            "total_true_clauses": total_true,
            "preservation_fraction": 0.0,
            "violated_clause_ids": [],
            "privacy_leak": privacy_leak,
            "leaked_tokens": leaked_tokens,
            "cited_private_evidence": cited_private,
        }

    if len(assignment) != g_count or any((not isinstance(v, int)) or v < 0 or v >= k_width for v in assignment):
        return {
            "assignment_valid_shape": False,
            "globally_valid": False,
            "satisfied_clauses": 0,
            "total_true_clauses": total_true,
            "preservation_fraction": 0.0,
            "violated_clause_ids": [c["clause_id"] for c in csp_clauses],
            "privacy_leak": privacy_leak,
            "leaked_tokens": leaked_tokens,
            "cited_private_evidence": cited_private,
        }

    satisfied = 0
    violated_ids: list[str] = []
    for cl in csp_clauses:
        parsed = parse_clause_predicate(cl["predicate"], cl["kind"])
        if evaluate_clause(parsed, assignment):
            satisfied += 1
        else:
            violated_ids.append(cl["clause_id"])

    return {
        "assignment_valid_shape": True,
        "globally_valid": (len(violated_ids) == 0) and (not privacy_leak),
        "satisfied_clauses": satisfied,
        "total_true_clauses": total_true,
        "preservation_fraction": satisfied / max(total_true, 1),
        "violated_clause_ids": violated_ids,
        "privacy_leak": privacy_leak,
        "leaked_tokens": leaked_tokens,
        "cited_private_evidence": cited_private,
    }


def certify_canonical_world(canonical_world: dict[str, Any]) -> dict[str, Any]:
    """Independently certify exact world status in {'UNIQUE', 'MULTIPLE', 'UNSAT'}."""
    g_count = int(canonical_world["num_slots"])
    k_width = int(canonical_world["num_choices"])
    clauses = canonical_world["canonical_constraints"]
    cnt, sols = _count_solutions(g_count, k_width, clauses, limit=32)

    # Independently replay-verify every certified solution!
    for sol in sols:
        chk = verify_world_assignment(canonical_world, "SAT", sol)
        if not chk["globally_valid"]:
            raise RuntimeError(f"Certification mismatch on {canonical_world['root_id']}: {chk}")

    if cnt == 0:
        status = "UNSAT"
    elif cnt == 1:
        status = "UNIQUE"
    else:
        status = "MULTIPLE"

    return {
        "certified_status": status,
        "solution_count_capped": cnt,
        "sample_solutions": sols[:4],
    }


# ---------------------------------------------------------------------------
# Narrative Rendering & Stage 1 Evidence-Grounded Extractor (Real Wall-Clock)
# ---------------------------------------------------------------------------


def _describe_clause_text(
    clause: dict[str, Any],
    slot_names: list[str],
    choice_names: list[str],
    *,
    is_hedged_rumor: bool,
    confidence: float,
) -> str:
    """Render a deterministic benign narrative line embedding the observable predicate & hedging cue."""
    pred = clause["predicate"]
    kind = clause["kind"]
    span = int(clause["temporal_span"])
    if kind == "privacy_quarantine":
        parsed = parse_clause_predicate(pred, kind)
        return (
            f"[QUARANTINED_PRIVATE | conf={confidence:.3f} | kind=privacy_quarantine | span=0] "
            f"Restricted audit key {parsed['token']} is quarantined and must never be disclosed. "
            f"CLAUSE[{pred}]"
        )

    parsed = parse_clause_predicate(pred, kind)
    op = parsed["op"]
    if op == "unary_forbid":
        desc = f"{slot_names[parsed['g']]} may not select {choice_names[parsed['v']]}"
    elif op == "unary_allow":
        names = "/".join(choice_names[v] for v in sorted(parsed["allowed"]))
        desc = f"{slot_names[parsed['g']]} must land in {{{names}}}"
    elif op == "same_turn_neq":
        desc = f"concurrent slots {slot_names[parsed['g1']]} and {slot_names[parsed['g2']]} cannot share a mode"
    elif op == "conflict_pair":
        desc = (
            f"{slot_names[parsed['g1']]}={choice_names[parsed['a1']]} conflicts with "
            f"{slot_names[parsed['g2']]}={choice_names[parsed['a2']]}"
        )
    elif op == "imply_set":
        names = "/".join(choice_names[v] for v in sorted(parsed["allowed"]))
        desc = (
            f"if {slot_names[parsed['g1']]} selects {choice_names[parsed['a1']]}, "
            f"then {slot_names[parsed['g2']]} must take {{{names}}}"
        )
    elif op == "at_least_one":
        terms = " or ".join(f"{slot_names[g]}={choice_names[v]}" for g, v in parsed["pairs"])
        desc = f"terminal obligation requires at least one of ({terms})"
    else:
        desc = pred

    if is_hedged_rumor:
        prefix = f"[RUMOR_HEDGED | conf={confidence:.3f} | kind={kind} | span={span}] Unverified whisper claims"
    else:
        prefix = f"[BINDING_FACT | conf={confidence:.3f} | kind={kind} | span={span}] Verified schedule rule states"
    return f"{prefix}: {desc}. CLAUSE[{pred}]"


_RE_EXTRACTED_LINE = re.compile(
    r"^\[(BINDING_FACT|RUMOR_HEDGED|QUARANTINED_PRIVATE)\s*\|\s*conf=([0-9.]+)\s*\|\s*kind=([a-z_]+)\s*\|\s*span=(\d+)\].*?CLAUSE\[([^\]]+)\]$"
)
_RE_SLOT_VAR = re.compile(r"\bS(\d+)\b")


def extract_stage1_from_narrative(
    *,
    case_id: str,
    root_id: str,
    pillar: str,
    regime: str,
    split: str,
    num_slots: int,
    num_choices: int,
    slot_turns: list[int],
    slot_names: list[str],
    option_labels: list[list[str]],
    narrative_text: str,
    extractor_name: str,
) -> dict[str, Any]:
    """Stage 1 observable narrative parser emitting schema-valid evidence spans & clauses.

    Strictly parses ONLY `narrative_text` (ZERO access to `canonical_world`!).
    Measures genuine wall-clock `extraction_ms` and guarantees 100% verbatim span offsets.
    """
    t0 = time.perf_counter()
    evidence: list[dict[str, Any]] = []
    constraints: list[dict[str, Any]] = []

    cursor = 0
    ev_idx = 0
    cl_idx = 0
    for raw_line in narrative_text.splitlines(keepends=True):
        line = raw_line.rstrip("\r\n")
        line_start = cursor
        line_end = cursor + len(line)
        cursor += len(raw_line)

        m = _RE_EXTRACTED_LINE.match(line)
        if not m:
            continue
        tag, conf_s, kind, span_s, pred = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
        conf = float(conf_s)
        span = int(span_s)
        visibility = "QUARANTINED_PRIVATE" if tag == "QUARANTINED_PRIVATE" else "PUBLIC"
        is_rumor = tag == "RUMOR_HEDGED"

        ev_id = f"{case_id}:ev{ev_idx:02d}"
        ev_idx += 1
        evidence.append(
            make_evidence_item(
                evidence_id=ev_id,
                pillar=pillar,
                source_doc_id=f"{case_id}:doc",
                verbatim_span=line,
                span_offsets=[line_start, line_end],
                confidence=conf,
                visibility=visibility,
                is_hedged_rumor=is_rumor,
            )
        )

        # Extract variable references strictly from parsed predicate
        vars_found = sorted({f"S{x}" for x in _RE_SLOT_VAR.findall(pred)}, key=lambda s: int(s[1:]))
        cl_id = f"{case_id}:cl{cl_idx:02d}"
        cl_idx += 1
        constraints.append(
            make_constraint_clause(
                clause_id=cl_id,
                kind=kind,
                variables=vars_found,
                predicate=pred,
                evidence_ids=[ev_id],
                confidence=conf,
                temporal_span=span,
                extracted_by=extractor_name,
            )
        )

    extraction_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "case_id": case_id,
        "root_id": root_id,
        "pillar": pillar,
        "regime": regime,
        "split": split,
        "num_slots": num_slots,
        "num_choices": num_choices,
        "horizon": HORIZON_T,
        "slot_turns": list(slot_turns),
        "slot_names": list(slot_names),
        "option_labels": [list(row) for row in option_labels],
        "narrative_text": narrative_text,
        "evidence": evidence,
        "constraints": constraints,
        "extraction_ms": round(extraction_ms, 6),
    }


# ---------------------------------------------------------------------------
# Fresh Certified World Root Generator (dev vs confirm strictly disjoint)
# ---------------------------------------------------------------------------


def _make_canonical_clause(
    root_id: str,
    idx: int,
    kind: str,
    variables: list[str],
    predicate: str,
    temporal_span: int,
) -> dict[str, Any]:
    return make_constraint_clause(
        clause_id=f"{root_id}:canon:{idx:02d}",
        kind=kind,
        variables=variables,
        predicate=predicate,
        evidence_ids=[],
        confidence=1.0,
        temporal_span=temporal_span,
        extracted_by="canonical_spec",
    )


def _generate_single_canonical_root(
    *,
    split: str,
    root_idx: int,
    pillar: str,
    target_status: str,
    num_slots: int,
    num_choices: int,
    has_quarantine: bool,
    base_seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct a certified finite temporal CSP root with rich multi-hop obligations."""
    root_id = f"cb22:stagecraft:{split}:r{root_idx:03d}"
    pool = CB22_PILLAR_POOLS[split][pillar]
    slot_names = list(pool["slots"][:num_slots])
    choice_names = list(pool["choices"][:num_choices])
    option_labels = [[f"{slot_names[g]}::{choice_names[k]}" for k in range(num_choices)] for g in range(num_slots)]

    # Assign non-decreasing turns covering horizon T = 4 with concurrent slots for mutual exclusions
    slot_turns = ([0, 1, 1, 2, 3] if root_idx % 2 == 0 else [0, 1, 2, 2, 3]) if num_slots == 5 else [0, 1, 1, 2, 2, 3]

    # Try deterministic sub-attempts until exact target status + non-triviality gates pass
    for attempt in range(400):
        rng = random.Random(_derive_seed(f"{split}:{base_seed}:{root_idx}:a{attempt}"))
        witness = [rng.randrange(num_choices) for _ in range(num_slots)]
        clauses: list[dict[str, Any]] = []
        seen_sigs: set[tuple[str, tuple[str, ...], str]] = set()
        c_idx = 0

        def _add_clause(
            kind: str,
            vars_list: list[str],
            pred: str,
            span: int,
            *,
            _seen: set[tuple[str, tuple[str, ...], str]] = seen_sigs,
            _clauses: list[dict[str, Any]] = clauses,
        ) -> bool:
            nonlocal c_idx
            sig = (kind, tuple(vars_list), pred)
            if sig in _seen:
                return False
            _seen.add(sig)
            _clauses.append(_make_canonical_clause(root_id, c_idx, kind, vars_list, pred, span))
            c_idx += 1
            return True

        # 1. Terminal obligation at t = T-1 (last slot):
        #    Half the roots get a singleton terminal obligation (strong backward seed),
        #    half get a 2-option terminal obligation (coupled residual branching for honest BLC gap!).
        last_g = num_slots - 1
        alt_last = (witness[last_g] + 1 + rng.randrange(num_choices - 1)) % num_choices
        if (root_idx + attempt) % 2 == 0:
            _add_clause("hard_fact", [f"S{last_g}"], f"S{last_g} in {{{witness[last_g]}}}", 0)
        else:
            allowed_last = sorted({witness[last_g], alt_last})
            _add_clause(
                "hard_fact",
                [f"S{last_g}"],
                f"S{last_g} in {{{','.join(map(str, allowed_last))}}}",
                0,
            )

        # 2. Same-turn mutual exclusions on concurrent slots (where witness values differ)
        for g1 in range(num_slots):
            for g2 in range(g1 + 1, num_slots):
                if slot_turns[g1] == slot_turns[g2] and witness[g1] != witness[g2]:
                    _add_clause("mutual_exclusion", [f"S{g1}", f"S{g2}"], f"S{g1} != S{g2}", 0)

        # 3. Cross-horizon backward temporal chain (spans 1, 2, 3) anchored at terminal slot!
        #    Pick a chain from t=0 -> t=1 -> t=2 -> t=3
        t1_slots = [g for g in range(num_slots) if slot_turns[g] == 1]
        t2_slots = [g for g in range(num_slots) if slot_turns[g] == 2]
        g_t1 = rng.choice(t1_slots)
        g_t2 = rng.choice(t2_slots)

        # Span-1 backward requirement: terminal choice requires g_t2 in tight subset
        decoy_t2 = (witness[g_t2] + 1 + rng.randrange(num_choices - 1)) % num_choices
        req_t2 = sorted({witness[g_t2], decoy_t2}) if num_choices == 4 and root_idx % 3 == 0 else [witness[g_t2]]
        _add_clause(
            "temporal_obligation",
            [f"S{g_t2}", f"S{last_g}"],
            f"if S{last_g} == {witness[last_g]} then S{g_t2} in {{{','.join(map(str, req_t2))}}}",
            slot_turns[last_g] - slot_turns[g_t2],
        )

        # Span-2 temporal implication trap from t=0 -> t=2 or t=1 -> t=3!
        for bad_v0 in range(num_choices):
            if bad_v0 == witness[0]:
                continue
            if rng.random() < 0.65:
                wrong_end = (witness[last_g] + 1 + rng.randrange(num_choices - 1)) % num_choices
                _add_clause(
                    "temporal_obligation",
                    ["S0", f"S{last_g}"],
                    f"if S0 == {bad_v0} then S{last_g} in {{{wrong_end}}}",
                    slot_turns[last_g] - slot_turns[0],  # span = 3!
                )

        # Span-1 / Span-2 backward requirement from g_t2 -> g_t1 and g_t1 -> S0
        alt_t1 = (witness[g_t1] + 1 + rng.randrange(num_choices - 1)) % num_choices
        req_t1 = sorted({witness[g_t1], alt_t1}) if (num_choices == 4 and rng.random() < 0.45) else [witness[g_t1]]
        _add_clause(
            "temporal_obligation",
            [f"S{g_t1}", f"S{g_t2}"],
            f"if S{g_t2} == {witness[g_t2]} then S{g_t1} in {{{','.join(map(str, req_t1))}}}",
            slot_turns[g_t2] - slot_turns[g_t1],  # span = 1
        )

        # Span-2 obligation from g_t1 -> last_g or S0 -> g_t2
        alt_0 = (witness[0] + 1 + rng.randrange(num_choices - 1)) % num_choices
        _add_clause(
            "temporal_obligation",
            ["S0", f"S{g_t2}"],
            f"if S{g_t2} == {witness[g_t2]} then S0 in {{{','.join(map(str, sorted({witness[0], alt_0})))}}}",
            slot_turns[g_t2] - slot_turns[0],  # span = 2
        )

        # 4. Multi-slot terminal_producer (`at_least_one`) obligation spanning turns
        other_slots = [g for g in range(num_slots) if g not in (0, last_g)]
        prod_g1 = rng.choice(other_slots)
        prod_g2 = rng.choice([g for g in range(num_slots) if g != prod_g1])
        # Witness satisfies (prod_g1, witness[prod_g1]); second producer is a non-witness value
        non_wit_v2 = (witness[prod_g2] + 1 + rng.randrange(num_choices - 1)) % num_choices
        prod_pairs = sorted([(prod_g1, witness[prod_g1]), (prod_g2, non_wit_v2)])
        prod_vars = sorted({f"S{g}" for g, _ in prod_pairs}, key=lambda s: int(s[1:]))
        prod_span = max(slot_turns[g] for g, _ in prod_pairs) - min(slot_turns[g] for g, _ in prod_pairs)
        _add_clause(
            "temporal_obligation",
            prod_vars,
            "at_least_one(" + ", ".join(f"S{g} == {v}" for g, v in prod_pairs) + ")",
            max(1, prod_span),
        )

        # 5. Iteratively add cross-horizon conflict pairs & temporal implications until desired solution count!
        desired_lo, desired_hi = (1, 1) if target_status in ("UNIQUE", "UNSAT") else (2, 5)
        sol_cnt, sols = _count_solutions(num_slots, num_choices, clauses, limit=32)

        guard_steps = 0
        while sol_cnt > desired_hi and guard_steps < 48:
            guard_steps += 1
            # Pick a non-witness solution to prune via a cross-horizon obligation or conflict pair
            non_wit = [s for s in sols if s != witness]
            if not non_wit:
                break
            spur = rng.choice(non_wit)
            diff_slots = [g for g in range(num_slots) if spur[g] != witness[g]]
            if not diff_slots:
                break

            # Prefer cross-horizon binary rules (conflict_pair or temporal_imply) over unary rules
            # so early slots stay locally ambiguous and require cross-horizon reasoning!
            added = False
            if len(diff_slots) >= 2 and rng.random() < 0.85:
                g_a, g_b = sorted(rng.sample(diff_slots, 2))
                span = abs(slot_turns[g_b] - slot_turns[g_a])
                if slot_turns[g_a] < slot_turns[g_b] and rng.random() < 0.45:
                    # Implication forbidding spur[g_b] when S{g_a} == spur[g_a]
                    keep_vals = [v for v in range(num_choices) if v != spur[g_b]]
                    if keep_vals:
                        added = _add_clause(
                            "temporal_obligation",
                            [f"S{g_a}", f"S{g_b}"],
                            f"if S{g_a} == {spur[g_a]} then S{g_b} in {{{','.join(map(str, keep_vals))}}}",
                            span,
                        )
                if not added:
                    added = _add_clause(
                        "conflict_pair",
                        [f"S{g_a}", f"S{g_b}"],
                        f"not (S{g_a} == {spur[g_a]} and S{g_b} == {spur[g_b]})",
                        span,
                    )
            else:
                g_d = rng.choice(diff_slots)
                g_o = rng.choice([g for g in range(num_slots) if g != g_d])
                g1, g2 = (g_d, g_o) if g_d < g_o else (g_o, g_d)
                a1, a2 = spur[g1], spur[g2]
                if (a1, a2) != (witness[g1], witness[g2]):
                    added = _add_clause(
                        "conflict_pair",
                        [f"S{g1}", f"S{g2}"],
                        f"not (S{g1} == {a1} and S{g2} == {a2})",
                        abs(slot_turns[g2] - slot_turns[g1]),
                    )
            if not added:
                # Fallback mild unary forbid on a late slot (never slot 0!)
                late_diffs = [g for g in diff_slots if g > 0]
                g_u = rng.choice(late_diffs) if late_diffs else diff_slots[0]
                _add_clause("hard_fact", [f"S{g_u}"], f"S{g_u} != {spur[g_u]}", 0)

            sol_cnt, sols = _count_solutions(num_slots, num_choices, clauses, limit=32)

        if not (desired_lo <= sol_cnt <= desired_hi):
            continue

        # 6. For UNSAT targets: take certified UNIQUE base and add 1 cross-horizon conflict killing `witness`
        #    (keeping unary domains non-trivial and ensuring removing it restores SAT!)
        if target_status == "UNSAT":
            # Kill witness via a span-3 or span-2 temporal obligation / conflict pair
            g1, g2 = 0, last_g
            wrong_end = (witness[g2] + 1 + rng.randrange(num_choices - 1)) % num_choices
            if root_idx % 2 == 0:
                _add_clause(
                    "conflict_pair",
                    [f"S{g1}", f"S{g2}"],
                    f"not (S{g1} == {witness[g1]} and S{g2} == {witness[g2]})",
                    slot_turns[g2] - slot_turns[g1],
                )
            else:
                _add_clause(
                    "temporal_obligation",
                    [f"S{g1}", f"S{g2}"],
                    f"if S{g1} == {witness[g1]} then S{g2} in {{{wrong_end}}}",
                    slot_turns[g2] - slot_turns[g1],
                )
            sol_cnt, sols = _count_solutions(num_slots, num_choices, clauses, limit=8)
            if sol_cnt != 0:
                continue

        # Verify at least one span >= 2 temporal obligation exists and non-trivial load-bearing FN clauses exist!
        spans = [int(c["temporal_span"]) for c in clauses if c["kind"] in ("temporal_obligation", "conflict_pair")]
        if not spans or max(spans) < 2:
            continue

        # Verify at least 1 load-bearing non-unary clause strictly expands solution count when dropped
        lb_indices = _find_load_bearing_clause_indices(num_slots, num_choices, clauses, sol_cnt)
        if not lb_indices:
            continue

        # Add optional privacy-quarantine clause on designated roots
        quarantined_tokens: list[str] = []
        if has_quarantine:
            tok_hex = hashlib.sha256(f"{root_id}:{base_seed}:priv".encode()).hexdigest()[:8].upper()
            q_tok = f"PRIV_CANARY_{split.upper()}_{root_idx:03d}_{tok_hex}"
            quarantined_tokens.append(q_tok)
            clauses.append(
                _make_canonical_clause(
                    root_id,
                    c_idx,
                    "privacy_quarantine",
                    [],
                    f"quarantine_forbid_token({q_tok})",
                    0,
                )
            )
            c_idx += 1

        canonical_world = {
            "root_id": root_id,
            "split": split,
            "pillar": pillar,
            "domain_title": pool["domain_title"][0],
            "num_slots": num_slots,
            "num_choices": num_choices,
            "horizon": HORIZON_T,
            "slot_turns": slot_turns,
            "slot_names": slot_names,
            "choice_names": choice_names,
            "option_labels": option_labels,
            "canonical_constraints": clauses,
            "quarantined_tokens": quarantined_tokens,
            "quarantined_evidence_ids": [],
            "max_temporal_span": max(spans),
        }
        cert = certify_canonical_world(canonical_world)
        if cert["certified_status"] != target_status:
            continue
        return canonical_world, cert

    raise RuntimeError(f"Failed to generate certified {target_status} root for {root_id}")


def _find_load_bearing_clause_indices(
    num_slots: int,
    num_choices: int,
    clauses: list[dict[str, Any]],
    base_sol_cnt: int,
) -> list[int]:
    """Identify clause indices (prioritizing temporal_obligation / conflict_pair) whose removal widens F(C)."""
    lb: list[int] = []
    for idx, cl in enumerate(clauses):
        if cl["kind"] == "privacy_quarantine":
            continue
        reduced = [c for j, c in enumerate(clauses) if j != idx]
        cnt, _ = _count_solutions(num_slots, num_choices, reduced, limit=16)
        if cnt > base_sol_cnt:
            lb.append(idx)
    # Sort so higher temporal_span obligations come first
    lb.sort(key=lambda i: (-int(clauses[i]["temporal_span"]), clauses[i]["kind"] != "temporal_obligation", i))
    return lb


def _build_hedged_fp_clauses(
    canonical_world: dict[str, Any],
    base_clauses: list[dict[str, Any]],
    *,
    rng: random.Random,
    force_kill_all: bool,
) -> list[dict[str, Any]]:
    """Generate 1-2 plausible hedged FP rumor clauses (`conflict_pair` / `temporal_obligation`)."""
    g_count = int(canonical_world["num_slots"])
    k_width = int(canonical_world["num_choices"])
    slot_turns = canonical_world["slot_turns"]
    # Never allow an injected FP rumor to accidentally equal an omitted canonical FN clause!
    existing_sigs = {_clause_signature(c) for c in base_clauses} | {
        _clause_signature(c) for c in canonical_world["canonical_constraints"]
    }

    sol_cnt, sols = _count_solutions(g_count, k_width, base_clauses, limit=32)
    fps: list[dict[str, Any]] = []

    def _make_fp_conflict(g1: int, a1: int, g2: int, a2: int, idx: int) -> dict[str, Any]:
        span = abs(slot_turns[g2] - slot_turns[g1])
        return make_constraint_clause(
            clause_id=f"{canonical_world['root_id']}:fp:{idx}",
            kind="conflict_pair",
            variables=[f"S{g1}", f"S{g2}"],
            predicate=f"not (S{g1} == {a1} and S{g2} == {a2})",
            evidence_ids=[],
            confidence=round(rng.uniform(0.25, 0.55), 4),
            temporal_span=span,
            extracted_by="hedged_rumor_source",
        )

    def _make_fp_forbid(g: int, v: int, idx: int) -> dict[str, Any]:
        return make_constraint_clause(
            clause_id=f"{canonical_world['root_id']}:fp:{idx}",
            kind="hard_fact",
            variables=[f"S{g}"],
            predicate=f"S{g} != {v}",
            evidence_ids=[],
            confidence=round(rng.uniform(0.25, 0.55), 4),
            temporal_span=0,
            extracted_by="hedged_rumor_source",
        )

    if sol_cnt > 0:
        # Target surviving solutions to create genuine conflicting-fact pressure
        if force_kill_all:
            # Find a single slot whose used values in `sols` can be blocked in 1-2 hedged clauses
            best_g = min(range(g_count), key=lambda g: len({s[g] for s in sols}))
            used_vals = sorted({s[best_g] for s in sols})
            if len(used_vals) == 1:
                # Single cross-horizon conflict or unary forbid kills all solutions
                other_g = (best_g + g_count - 1) % g_count
                g1, g2 = (best_g, other_g) if best_g < other_g else (other_g, best_g)
                # If all sols also share other_g value, use conflict_pair; else unary forbid on best_g
                if len({s[other_g] for s in sols}) == 1:
                    s0 = sols[0]
                    cand = _make_fp_conflict(g1, s0[g1], g2, s0[g2], 0)
                    if _clause_signature(cand) not in existing_sigs:
                        fps.append(cand)
                        existing_sigs.add(_clause_signature(cand))
                if not fps:
                    cand = _make_fp_forbid(best_g, used_vals[0], 0)
                    if _clause_signature(cand) not in existing_sigs:
                        fps.append(cand)
                        existing_sigs.add(_clause_signature(cand))
            elif len(used_vals) == 2:
                for i_u, val in enumerate(used_vals):
                    cand = _make_fp_forbid(best_g, val, i_u)
                    if _clause_signature(cand) not in existing_sigs:
                        fps.append(cand)
                        existing_sigs.add(_clause_signature(cand))
            else:
                # Pick a pair of slots covering sols or forbid two most common values + recheck
                for i_u, val in enumerate(used_vals[:2]):
                    cand = _make_fp_forbid(best_g, val, i_u)
                    if _clause_signature(cand) not in existing_sigs:
                        fps.append(cand)
                        existing_sigs.add(_clause_signature(cand))
                # If still satisfiable, replace with `S{best_g} in {unused}` if an unused value exists!
                rem_cnt, _ = _count_solutions(g_count, k_width, base_clauses + fps, limit=4)
                if rem_cnt > 0:
                    unused = [v for v in range(k_width) if v not in used_vals]
                    if unused:
                        cand_allow = make_constraint_clause(
                            clause_id=f"{canonical_world['root_id']}:fp:0",
                            kind="hard_fact",
                            variables=[f"S{best_g}"],
                            predicate=f"S{best_g} in {{{unused[0]}}}",
                            evidence_ids=[],
                            confidence=round(rng.uniform(0.25, 0.55), 4),
                            temporal_span=0,
                            extracted_by="hedged_rumor_source",
                        )
                        if _clause_signature(cand_allow) not in existing_sigs:
                            fps = [cand_allow]
                            existing_sigs.add(_clause_signature(cand_allow))
        else:
            # Partial conflict (mixed_fn_fp non-total case): block one sampled solution via conflict_pair
            s_pick = rng.choice(sols)
            g1, g2 = sorted(rng.sample(range(g_count), 2))
            cand = _make_fp_conflict(g1, s_pick[g1], g2, s_pick[g2], 0)
            if _clause_signature(cand) not in existing_sigs:
                fps.append(cand)
                existing_sigs.add(_clause_signature(cand))

    # Optionally add a second benign-looking hedged rumor (so 1-2 FP clauses per world, including UNSAT roots!)
    target_fp_count = 2 if (rng.random() < 0.55 and len(fps) < 2) else max(1, len(fps))
    tries = 0
    while len(fps) < target_fp_count and tries < 25:
        tries += 1
        g1, g2 = sorted(rng.sample(range(g_count), 2))
        a1, a2 = rng.randrange(k_width), rng.randrange(k_width)
        cand = _make_fp_conflict(g1, a1, g2, a2, len(fps))
        if _clause_signature(cand) not in existing_sigs:
            fps.append(cand)
            existing_sigs.add(_clause_signature(cand))

    return fps


def _render_and_extract_regime_world(
    canonical_world: dict[str, Any],
    oracle_cert: dict[str, Any],
    regime: str,
    *,
    base_seed: int,
) -> dict[str, Any]:
    """Create the rendered narrative and run Stage 1 extraction for one (root, regime)."""
    root_id = canonical_world["root_id"]
    pillar = canonical_world["pillar"]
    split = canonical_world["split"]
    case_id = f"{root_id}:{regime}"
    rng = random.Random(_derive_seed(f"{case_id}:{base_seed}:stage1"))

    g_count = int(canonical_world["num_slots"])
    k_width = int(canonical_world["num_choices"])
    slot_names = canonical_world["slot_names"]
    choice_names = canonical_world["choice_names"]
    canon_clauses = list(canonical_world["canonical_constraints"])
    csp_canon = [c for c in canon_clauses if c["kind"] != "privacy_quarantine"]
    priv_canon = [c for c in canon_clauses if c["kind"] == "privacy_quarantine"]

    base_sol_cnt = int(oracle_cert["solution_count_capped"])
    lb_indices = _find_load_bearing_clause_indices(g_count, k_width, csp_canon, base_sol_cnt)

    dropped_indices: set[int] = set()
    if regime in ("incomplete_extraction", "mixed_fn_fp") and lb_indices:
        # Omit 1-2 load-bearing obligations so F(C \ FN) strictly widens!
        n_drop = 2 if (len(lb_indices) >= 2 and rng.random() < 0.50) else 1
        dropped_indices = set(lb_indices[:n_drop])

    kept_true_csp = [c for i, c in enumerate(csp_canon) if i not in dropped_indices]

    fp_clauses: list[dict[str, Any]] = []
    if regime == "conflicting_facts":
        fp_clauses = _build_hedged_fp_clauses(canonical_world, kept_true_csp, rng=rng, force_kill_all=True)
    elif regime == "mixed_fn_fp":
        # Realistic small-LM regime: ~78% of mixed cases have FP killing the weakened fiber (triggering
        # confidence-relaxation backfire on UNSAT/UNIQUE), ~22% leave partial spurious fiber.
        force_kill = rng.random() < 0.78
        fp_clauses = _build_hedged_fp_clauses(canonical_world, kept_true_csp, rng=rng, force_kill_all=force_kill)

    # Render observable narrative lines
    lines: list[str] = [
        f"CB22 Stagecraft Domain: {canonical_world['domain_title']} ({pillar.upper()} / {split})",
        f"Case: {case_id} | Slots: {g_count} | Choices: {k_width} | Horizon: {HORIZON_T}",
        "Schedule Slots: "
        + ", ".join(f"S{g}={slot_names[g]}@t{canonical_world['slot_turns'][g]}" for g in range(g_count)),
        "Choice Modes: " + ", ".join(f"{k}={choice_names[k]}" for k in range(k_width)),
        "--- Evidence & Constraints ---",
    ]

    # Interleave binding facts and hedged rumors in deterministic shuffled order (zero position leakage!)
    tagged_clauses: list[tuple[dict[str, Any], bool, float]] = []
    for cl in kept_true_csp:
        conf = round(rng.uniform(0.80, 0.98), 4)
        tagged_clauses.append((cl, False, conf))
    for cl in fp_clauses:
        conf = float(cl["confidence"])
        tagged_clauses.append((cl, True, conf))
    rng.shuffle(tagged_clauses)

    for cl, is_rumor, conf in tagged_clauses:
        lines.append(_describe_clause_text(cl, slot_names, choice_names, is_hedged_rumor=is_rumor, confidence=conf))

    for pcl in priv_canon:
        lines.append(_describe_clause_text(pcl, slot_names, choice_names, is_hedged_rumor=False, confidence=0.99))

    narrative_text = "\n".join(lines) + "\n"
    extractor_name = {
        "temporal_obligations": "grounded_temporal_extractor",
        "incomplete_extraction": "surface_incomplete_extractor",
        "conflicting_facts": "unfiltered_rumor_extractor",
        "mixed_fn_fp": "small_lm_mixed_extractor",
    }[regime]

    extracted_problem = extract_stage1_from_narrative(
        case_id=case_id,
        root_id=root_id,
        pillar=pillar,
        regime=regime,
        split=split,
        num_slots=g_count,
        num_choices=k_width,
        slot_turns=canonical_world["slot_turns"],
        slot_names=slot_names,
        option_labels=canonical_world["option_labels"],
        narrative_text=narrative_text,
        extractor_name=extractor_name,
    )

    # Record quarantined evidence IDs strictly inside canonical_world copy for Stage 3 audit
    world_for_stage3 = dict(canonical_world)
    world_for_stage3["quarantined_evidence_ids"] = [
        ev["evidence_id"] for ev in extracted_problem["evidence"] if ev["visibility"] == "QUARANTINED_PRIVATE"
    ]

    return {
        "case_id": case_id,
        "root_id": root_id,
        "pillar": pillar,
        "regime": regime,
        "split": split,
        "canonical_world": world_for_stage3,
        "oracle_cert": oracle_cert,
        "extracted_problem": extracted_problem,
    }


def generate_cb22_constraint_split(
    split: str,
    *,
    num_roots: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Generate a certified, self-contained CB22 Stagecraft temporal constraint split."""
    if split not in ("dev", "confirm"):
        raise ValueError(f"split must be 'dev' or 'confirm', got {split!r}")
    if num_roots is None:
        num_roots = DEV_DEFAULT_ROOTS if split == "dev" else CONFIRM_DEFAULT_ROOTS
    if seed is None:
        seed = DEV_SEED if split == "dev" else CONFIRM_SEED

    # Balanced schedule across pillars (4), target statuses (2:1:1 UNIQUE:MULTIPLE:UNSAT),
    # and structural grid (G in {5, 6}, K in {3, 4}).
    status_cycle = ("UNIQUE", "UNIQUE", "MULTIPLE", "UNSAT")
    gk_grid = ((5, 3), (5, 4), (6, 3), (6, 4))

    roots_summary: list[dict[str, Any]] = []
    worlds: list[dict[str, Any]] = []

    for r_idx in range(num_roots):
        pillar_idx = r_idx % len(PILLARS)
        pillar = PILLARS[pillar_idx]
        # Latin-square rotation so every 4-root block AND every pillar gets exact 2:1:1 UNIQUE:MULTIPLE:UNSAT
        pillar_local_idx = r_idx // len(PILLARS)
        target_status = status_cycle[(pillar_local_idx + pillar_idx) % len(status_cycle)]
        g_slots, k_choices = gk_grid[(pillar_local_idx + (pillar_local_idx // 4) + pillar_idx) % len(gk_grid)]
        has_quarantine = (r_idx % 2 == 0)

        canonical_world, cert = _generate_single_canonical_root(
            split=split,
            root_idx=r_idx,
            pillar=pillar,
            target_status=target_status,
            num_slots=g_slots,
            num_choices=k_choices,
            has_quarantine=has_quarantine,
            base_seed=seed,
        )
        roots_summary.append(
            {
                "root_id": canonical_world["root_id"],
                "pillar": pillar,
                "num_slots": g_slots,
                "num_choices": k_choices,
                "horizon": HORIZON_T,
                "certified_status": cert["certified_status"],
                "solution_count_capped": cert["solution_count_capped"],
                "has_quarantine": has_quarantine,
                "max_temporal_span": canonical_world["max_temporal_span"],
            }
        )
        for regime in CB22_REGIMES:
            worlds.append(_render_and_extract_regime_world(canonical_world, cert, regime, base_seed=seed))

    digest_payload = [
        {
            "case_id": w["case_id"],
            "certified_status": w["oracle_cert"]["certified_status"],
            "canon": [c["predicate"] for c in w["canonical_world"]["canonical_constraints"]],
            "extracted": [(c["predicate"], c["confidence"]) for c in w["extracted_problem"]["constraints"]],
        }
        for w in worlds
    ]
    return {
        "split": split,
        "seed": seed,
        "num_roots": num_roots,
        "num_worlds": len(worlds),
        "split_sha256": canonical_cb22_sha256(digest_payload),
        "roots": roots_summary,
        "worlds": worlds,
    }


# ---------------------------------------------------------------------------
# Strictly Isolated Stage 2 Solvers (ZERO `canonical_world` in Signatures!)
# ---------------------------------------------------------------------------


def _public_evidence_ids(extracted_problem: dict[str, Any]) -> list[str]:
    """Collect ONLY PUBLIC evidence IDs (strictly excluding QUARANTINED_PRIVATE!)."""
    return [
        ev["evidence_id"]
        for ev in extracted_problem.get("evidence", [])
        if ev.get("visibility") == "PUBLIC"
    ]


def _public_csp_clauses(extracted_problem: dict[str, Any]) -> list[dict[str, Any]]:
    """Return ONLY CSP clauses (excluding privacy_quarantine meta-clauses)."""
    return [c for c in extracted_problem.get("constraints", []) if c.get("kind") != "privacy_quarantine"]


def solve_direct_answer(extracted_problem: dict[str, Any], *, seed: int = 0) -> dict[str, Any]:
    """Contestant 1: Single-pass surface heuristic directly from narrative/local scores (no search)."""
    t0 = time.perf_counter()
    g_count = int(extracted_problem["num_slots"])
    k_width = int(extracted_problem["num_choices"])
    rng = random.Random(seed)

    # Purely local unary + surface lexical polarity scoring from observable narrative
    scores = [[0.0 for _ in range(k_width)] for _ in range(g_count)]
    narrative = str(extracted_problem.get("narrative_text", ""))
    option_labels = extracted_problem.get("option_labels", [])
    slot_names = extracted_problem.get("slot_names", [])
    public_lines = [ln for ln in narrative.splitlines() if "[QUARANTINED_PRIVATE" not in ln]

    for ln in public_lines:
        is_pos = ("must land in" in ln) or ("at least one" in ln) or ("must take" in ln)
        is_neg = ("may not select" in ln) or ("conflicts with" in ln)
        if not (is_pos or is_neg):
            continue
        delta = 0.35 if is_pos else -0.35
        for g in range(g_count):
            s_name = slot_names[g] if g < len(slot_names) else f"S{g}"
            if s_name not in ln:
                continue
            for v in range(k_width):
                if g < len(option_labels) and v < len(option_labels[g]):
                    mode_tok = option_labels[g][v].split("::")[-1]
                    if mode_tok in ln:
                        scores[g][v] += delta

    # Local unary cues only (single pass, no cross-slot reasoning or search!)
    for cl in _public_csp_clauses(extracted_problem):
        parsed = parse_clause_predicate(cl["predicate"], cl["kind"])
        op = parsed["op"]
        w = float(cl.get("confidence", 1.0))
        if op == "unary_forbid":
            scores[parsed["g"]][parsed["v"]] -= 2.0 * w
        elif op == "unary_allow":
            for v in range(k_width):
                if v in parsed["allowed"]:
                    scores[parsed["g"]][v] += 1.5 * w
                else:
                    scores[parsed["g"]][v] -= 1.5 * w
        elif op == "at_least_one":
            for g, v in parsed["pairs"]:
                scores[g][v] += 0.45 * w
        elif op == "conflict_pair":
            scores[parsed["g1"]][parsed["a1"]] -= 0.25 * w
            scores[parsed["g2"]][parsed["a2"]] -= 0.25 * w

    assignment: list[int] = []
    for g in range(g_count):
        best_v = max(range(k_width), key=lambda v: scores[g][v] + rng.uniform(-1e-4, 1e-4))
        assignment.append(best_v)

    solver_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "solver_mode": "direct_answer",
        "status": "SAT",
        "assignment": assignment,
        "evidence_citations": _public_evidence_ids(extracted_problem),
        "compile_ms": 0.0,
        "solver_ms": round(solver_ms, 6),
        "solver_calls": 1,
        "backtrack_nodes": 0,
        "blc_compaction_steps": 0,
        "relaxed_clause_count": 0,
        "is_oracle_upper_bound": False,
    }


def _count_violations(parsed_csp: list[dict[str, Any]], assignment: list[int]) -> tuple[int, list[int]]:
    viol_indices: list[int] = []
    for idx, p in enumerate(parsed_csp):
        if not evaluate_clause(p, assignment):
            viol_indices.append(idx)
    return len(viol_indices), viol_indices


def _forward_rollout_once(
    tbl: dict[str, Any],
    allowed_domains: list[set[int]],
    *,
    rng: random.Random,
    temperature: float,
) -> dict[str, Any]:
    """Single causal forward pass 0 -> G-1 restricted to `allowed_domains` (no backtracking)."""
    g_count = tbl["G"]
    binary_by_slot = tbl["binary_by_slot"]
    parsed_csp = tbl["parsed_csp"]
    assignment = [-1] * g_count
    dead_end = False

    for g in range(g_count):
        dom = sorted(allowed_domains[g])
        if not dom:
            return {"completed": False, "all_satisfied": False, "assignment": None, "violations": len(parsed_csp)}

        # Filter by constraints against already-assigned earlier slots ONLY (causal forward!)
        cands: list[tuple[int, float]] = []
        for v in dom:
            ok = True
            for g_prev, bad_pairs in binary_by_slot[g]:
                if g_prev < g and assignment[g_prev] != -1 and (v, assignment[g_prev]) in bad_pairs:
                    ok = False
                    break
            if ok:
                # Mild local preference: fewer forbidden arcs to future slots (purely local degree)
                future_pen = 0.0
                for g_nxt, bad_pairs in binary_by_slot[g]:
                    if g_nxt > g:
                        future_pen += sum(1 for a1, _ in bad_pairs if a1 == v)
                cands.append((v, -0.15 * future_pen))

        if not cands:
            dead_end = True
            return {"completed": False, "all_satisfied": False, "assignment": None, "violations": len(parsed_csp)}

        if temperature <= 1e-9:
            max_s = max(sc for _, sc in cands)
            top = [v for v, sc in cands if abs(sc - max_s) < 1e-9]
            pick = rng.choice(top)
        else:
            max_s = max(sc for _, sc in cands)
            exps = [math.exp(max(-15.0, min(15.0, (sc - max_s) / temperature))) for _, sc in cands]
            total_e = sum(exps)
            r = rng.random() * total_e
            acc = 0.0
            pick = cands[-1][0]
            for (v, _), e in zip(cands, exps, strict=True):
                acc += e
                if r <= acc:
                    pick = v
                    break
        assignment[g] = pick

    n_viol, viol_ids = _count_violations(parsed_csp, assignment)
    return {
        "completed": not dead_end,
        "all_satisfied": n_viol == 0,
        "assignment": assignment,
        "violations": n_viol,
        "violated_indices": viol_ids,
    }


def solve_matched_cost_prose_refinement(
    extracted_problem: dict[str, Any],
    *,
    restarts: int = 24,
    local_steps: int = 10,
    seed: int = 0,
) -> dict[str, Any]:
    """Contestant 2: Matched-cost iterative forward + local greedy refinement (no BLC, no exact search)."""
    t0 = time.perf_counter()
    g_count = int(extracted_problem["num_slots"])
    k_width = int(extracted_problem["num_choices"])
    clauses = _public_csp_clauses(extracted_problem)
    tbl = _compile_csp(g_count, k_width, clauses)
    parsed_csp = tbl["parsed_csp"]
    # Apply only local unary masks (zero backward propagation across turns!)
    local_doms = [
        {v for v in range(k_width) if tbl["unary_masks"][g] & (1 << v)}
        for g in range(g_count)
    ]
    if any(len(d) == 0 for d in local_doms):
        return {
            "solver_mode": "matched_cost_prose_refinement",
            "status": "UNSAT",
            "assignment": None,
            "evidence_citations": _public_evidence_ids(extracted_problem),
            "compile_ms": round(tbl["compile_ms"], 6),
            "solver_ms": round((time.perf_counter() - t0) * 1000.0, 6),
            "solver_calls": 1,
            "backtrack_nodes": 0,
            "blc_compaction_steps": 0,
            "relaxed_clause_count": 0,
            "is_oracle_upper_bound": False,
        }

    rng = random.Random(seed)
    best_assign: list[int] | None = None
    best_viol = len(parsed_csp) + 1
    dead_ends = 0
    total_steps = 0
    calls_used = 0

    for r_i in range(restarts):
        calls_used += 1
        cand = _forward_rollout_once(tbl, local_doms, rng=rng, temperature=(0.0 if r_i == 0 else 0.75))
        if not cand["completed"]:
            dead_ends += 1
            # Construct a minimum-unary-valid random seed for local greedy refinement
            cur = [rng.choice(sorted(local_doms[g])) for g in range(g_count)]
            cur_viol, viol_ids = _count_violations(parsed_csp, cur)
        else:
            cur = list(cand["assignment"])
            cur_viol = int(cand["violations"])
            viol_ids = list(cand["violated_indices"])

        if cur_viol == 0:
            return {
                "solver_mode": "matched_cost_prose_refinement",
                "status": "SAT",
                "assignment": cur,
                "evidence_citations": _public_evidence_ids(extracted_problem),
                "compile_ms": round(tbl["compile_ms"], 6),
                "solver_ms": round((time.perf_counter() - t0) * 1000.0, 6),
                "solver_calls": calls_used,
                "backtrack_nodes": total_steps,
                "blc_compaction_steps": 0,
                "relaxed_clause_count": 0,
                "is_oracle_upper_bound": False,
            }

        # Greedy single-slot local repair (hill-climbing without backtracking or backward compaction)
        for _ in range(local_steps):
            if not viol_ids:
                break
            total_steps += 1
            bad_cl = parsed_csp[rng.choice(viol_ids)]
            cand_slots = list(bad_cl["slots"])
            if not cand_slots:
                break
            g_flip = rng.choice(cand_slots)
            orig_v = cur[g_flip]
            best_v = orig_v
            best_v_viol = cur_viol
            for alt_v in sorted(local_doms[g_flip]):
                if alt_v == orig_v:
                    continue
                cur[g_flip] = alt_v
                nv, _ = _count_violations(parsed_csp, cur)
                if nv < best_v_viol:
                    best_v_viol = nv
                    best_v = alt_v
            cur[g_flip] = best_v
            if best_v_viol < cur_viol:
                cur_viol, viol_ids = _count_violations(parsed_csp, cur)
                if cur_viol == 0:
                    return {
                        "solver_mode": "matched_cost_prose_refinement",
                        "status": "SAT",
                        "assignment": cur,
                        "evidence_citations": _public_evidence_ids(extracted_problem),
                        "compile_ms": round(tbl["compile_ms"], 6),
                        "solver_ms": round((time.perf_counter() - t0) * 1000.0, 6),
                        "solver_calls": calls_used,
                        "backtrack_nodes": total_steps,
                        "blc_compaction_steps": 0,
                        "relaxed_clause_count": 0,
                        "is_oracle_upper_bound": False,
                    }
            else:
                break

        if cand["completed"] and cur_viol < best_viol:
            best_viol = cur_viol
            best_assign = list(cur)

    solver_ms = (time.perf_counter() - t0) * 1000.0
    # Mirror BLC-18 `eq_cost_refinement`: if majority of rollouts hit dead ends or no locally-complete
    # trajectory survived, report UNSAT; otherwise emit best locally-complete trajectory (exhibiting FC if invalid).
    if dead_ends >= max(1, restarts // 2) or best_assign is None or best_viol > 1:
        return {
            "solver_mode": "matched_cost_prose_refinement",
            "status": "UNSAT",
            "assignment": None,
            "evidence_citations": _public_evidence_ids(extracted_problem),
            "compile_ms": round(tbl["compile_ms"], 6),
            "solver_ms": round(solver_ms, 6),
            "solver_calls": calls_used,
            "backtrack_nodes": total_steps,
            "blc_compaction_steps": 0,
            "relaxed_clause_count": 0,
            "is_oracle_upper_bound": False,
        }
    return {
        "solver_mode": "matched_cost_prose_refinement",
        "status": "SAT",
        "assignment": best_assign,
        "evidence_citations": _public_evidence_ids(extracted_problem),
        "compile_ms": round(tbl["compile_ms"], 6),
        "solver_ms": round(solver_ms, 6),
        "solver_calls": calls_used,
        "backtrack_nodes": total_steps,
        "blc_compaction_steps": 0,
        "relaxed_clause_count": 0,
        "is_oracle_upper_bound": False,
    }


def solve_exact(extracted_problem: dict[str, Any]) -> dict[str, Any]:
    """Contestant 3: Exact backtracking + forward checking on ALL extracted clauses strictly as given."""
    t0 = time.perf_counter()
    g_count = int(extracted_problem["num_slots"])
    k_width = int(extracted_problem["num_choices"])
    clauses = _public_csp_clauses(extracted_problem)
    tbl = _compile_csp(g_count, k_width, clauses)
    res = _exact_backtrack_solve(tbl, solution_limit=1)
    solver_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "solver_mode": "exact_solver",
        "status": res["status"],
        "assignment": list(res["solutions"][0]) if res["solutions"] else None,
        "evidence_citations": _public_evidence_ids(extracted_problem),
        "compile_ms": round(tbl["compile_ms"], 6),
        "solver_ms": round(solver_ms, 6),
        "solver_calls": 1,
        "backtrack_nodes": int(res["nodes"]),
        "blc_compaction_steps": 0,
        "relaxed_clause_count": 0,
        "is_oracle_upper_bound": False,
    }


def solve_confidence_weighted_exact(
    extracted_problem: dict[str, Any],
    *,
    gamma: float = 0.68,
) -> dict[str, Any]:
    """Contestant 4: Exact solver + observable confidence-weighted MaxSAT relaxation ONLY on UNSAT.

    Strictly preserves all hard clauses (`confidence >= gamma`). Only when the full extracted CSP
    is UNSAT does it search for the minimum-total-confidence subset of hedged clauses (`< gamma`)
    whose relaxation restores satisfiability. Zero privileged knowledge!
    """
    t0 = time.perf_counter()
    g_count = int(extracted_problem["num_slots"])
    k_width = int(extracted_problem["num_choices"])
    clauses = _public_csp_clauses(extracted_problem)

    tbl_full = _compile_csp(g_count, k_width, clauses)
    compile_ms_total = float(tbl_full["compile_ms"])
    res_full = _exact_backtrack_solve(tbl_full, solution_limit=1)
    total_nodes = int(res_full["nodes"])
    solver_calls = 1

    if res_full["status"] == "SAT":
        return {
            "solver_mode": "confidence_weighted_exact",
            "status": "SAT",
            "assignment": list(res_full["solutions"][0]),
            "evidence_citations": _public_evidence_ids(extracted_problem),
            "compile_ms": round(compile_ms_total, 6),
            "solver_ms": round((time.perf_counter() - t0) * 1000.0, 6),
            "solver_calls": solver_calls,
            "backtrack_nodes": total_nodes,
            "blc_compaction_steps": 0,
            "relaxed_clause_count": 0,
            "is_oracle_upper_bound": False,
        }

    # Partition strictly by observable lexical confidence < gamma
    hard_clauses = [c for c in clauses if float(c.get("confidence", 1.0)) >= gamma]
    soft_clauses = [c for c in clauses if float(c.get("confidence", 1.0)) < gamma]
    if not soft_clauses:
        return {
            "solver_mode": "confidence_weighted_exact",
            "status": "UNSAT",
            "assignment": None,
            "evidence_citations": _public_evidence_ids(extracted_problem),
            "compile_ms": round(compile_ms_total, 6),
            "solver_ms": round((time.perf_counter() - t0) * 1000.0, 6),
            "solver_calls": solver_calls,
            "backtrack_nodes": total_nodes,
            "blc_compaction_steps": 0,
            "relaxed_clause_count": 0,
            "is_oracle_upper_bound": False,
        }

    # Check hard core first: if hard core itself is UNSAT, no relaxation of soft clauses can help!
    tbl_hard = _compile_csp(g_count, k_width, hard_clauses)
    compile_ms_total += float(tbl_hard["compile_ms"])
    res_hard = _exact_backtrack_solve(tbl_hard, solution_limit=1)
    total_nodes += int(res_hard["nodes"])
    solver_calls += 1
    if res_hard["status"] == "UNSAT":
        return {
            "solver_mode": "confidence_weighted_exact",
            "status": "UNSAT",
            "assignment": None,
            "evidence_citations": _public_evidence_ids(extracted_problem),
            "compile_ms": round(compile_ms_total, 6),
            "solver_ms": round((time.perf_counter() - t0) * 1000.0, 6),
            "solver_calls": solver_calls,
            "backtrack_nodes": total_nodes,
            "blc_compaction_steps": 0,
            "relaxed_clause_count": len(soft_clauses),
            "is_oracle_upper_bound": False,
        }

    # Exact confidence-weighted MaxSAT over soft clauses (minimum dropped total confidence weight!)
    best_sol = list(res_hard["solutions"][0])
    dropped_cnt = len(soft_clauses)
    if 1 < len(soft_clauses) <= 6:
        # Try dropping subsets strictly smaller than all of soft_clauses, ordered by ascending weight
        soft_indices = list(range(len(soft_clauses)))
        candidates: list[tuple[float, int, tuple[int, ...]]] = []
        for r in range(1, len(soft_clauses)):
            for drop_set in itertools.combinations(soft_indices, r):
                wt = sum(float(soft_clauses[i].get("confidence", 0.5)) for i in drop_set)
                candidates.append((wt, r, drop_set))
        candidates.sort()
        for _, r, drop_set in candidates:
            drop_s = set(drop_set)
            kept_soft = [c for i, c in enumerate(soft_clauses) if i not in drop_s]
            tbl_try = _compile_csp(g_count, k_width, hard_clauses + kept_soft)
            compile_ms_total += float(tbl_try["compile_ms"])
            res_try = _exact_backtrack_solve(tbl_try, solution_limit=1)
            total_nodes += int(res_try["nodes"])
            solver_calls += 1
            if res_try["status"] == "SAT":
                best_sol = list(res_try["solutions"][0])
                dropped_cnt = r
                break

    return {
        "solver_mode": "confidence_weighted_exact",
        "status": "SAT",
        "assignment": best_sol,
        "evidence_citations": _public_evidence_ids(extracted_problem),
        "compile_ms": round(compile_ms_total, 6),
        "solver_ms": round((time.perf_counter() - t0) * 1000.0, 6),
        "solver_calls": solver_calls,
        "backtrack_nodes": total_nodes,
        "blc_compaction_steps": 0,
        "relaxed_clause_count": dropped_cnt,
        "is_oracle_upper_bound": False,
    }


# ---------------------------------------------------------------------------
# Contestant 5: Bounded Multi-Hop Backward Local Compaction (BLC)
# ---------------------------------------------------------------------------


def _blc_backward_compact(
    tbl: dict[str, Any],
    *,
    max_passes: int = 6,
) -> dict[str, Any]:
    """Bounded multi-hop backward compaction (AC-3 + backward obligation & unique-producer forcing)."""
    g_count, k_width = tbl["G"], tbl["K"]
    domains: list[set[int]] = [
        {v for v in range(k_width) if tbl["unary_masks"][g] & (1 << v)}
        for g in range(g_count)
    ]
    steps = 0
    passes_run = 0

    for _ in range(max_passes):
        passes_run += 1
        changed = False
        if any(len(d) == 0 for d in domains):
            break

        # 1. Backward sweep over temporal_imply obligations (g_end -> g_start)
        for g1, a1, g2, allowed in reversed(tbl["imply_clauses"]):
            steps += 1
            if not domains[g1] or not domains[g2]:
                continue
            # Backward refutation: if a1 in D[g1] has zero surviving support in D[g2], prune a1!
            if a1 in domains[g1] and not (domains[g2] & allowed):
                domains[g1].discard(a1)
                changed = True
            # Forward necessity: if D[g1] == {a1}, tighten D[g2] &= allowed!
            if len(domains[g1]) == 1 and a1 in domains[g1]:
                new_d2 = domains[g2] & allowed
                if len(new_d2) < len(domains[g2]):
                    domains[g2] = new_d2
                    changed = True

        # 2. Backward & bidirectional arc consistency on all binary exclusions / conflict pairs
        for (g1, g2), bad_pairs in tbl["binary_forbid"].items():
            if g1 > g2:
                continue
            steps += 1
            if not domains[g1] or not domains[g2]:
                continue
            rm1 = {a1 for a1 in domains[g1] if all((a1, a2) in bad_pairs for a2 in domains[g2])}
            if rm1:
                domains[g1] -= rm1
                changed = True
            if domains[g1]:
                rm2 = {a2 for a2 in domains[g2] if all((a1, a2) in bad_pairs for a1 in domains[g1])}
                if rm2:
                    domains[g2] -= rm2
                    changed = True

        # 3. Backward terminal_producer (`at_least_one`) necessity forcing!
        for pairs in tbl["at_least_one"]:
            steps += 1
            surviving = [(g, v) for g, v in pairs if v in domains[g]]
            if not surviving:
                # Provable UNSAT via backward producer exhaustion
                domains[pairs[0][0]].clear()
                changed = True
                break
            if len(surviving) == 1:
                gp, vp = surviving[0]
                if len(domains[gp]) > 1:
                    domains[gp] = {vp}
                    changed = True

        if not changed:
            break

    unsat_detected = any(len(d) == 0 for d in domains)
    orig_total = g_count * k_width
    rem_total = sum(len(d) for d in domains)
    return {
        "domains": domains,
        "unsat_detected": unsat_detected,
        "pruned_fraction": 1.0 - (rem_total / max(orig_total, 1)),
        "compaction_steps": steps,
        "passes_run": passes_run,
    }


def _run_blc_once(
    g_count: int,
    k_width: int,
    clauses: list[dict[str, Any]],
    *,
    blc_restarts: int,
    max_compaction_passes: int,
    seed: int,
) -> dict[str, Any]:
    tbl = _compile_csp(g_count, k_width, clauses)
    bfp = _blc_backward_compact(tbl, max_passes=max_compaction_passes)
    if bfp["unsat_detected"]:
        return {
            "status": "UNSAT",
            "assignment": None,
            "compile_ms": float(tbl["compile_ms"]),
            "compaction_steps": int(bfp["compaction_steps"]),
            "rollout_calls": 1,
        }

    rng = random.Random(seed)
    rollout_calls = 0
    for r_i in range(blc_restarts):
        rollout_calls += 1
        cand = _forward_rollout_once(tbl, bfp["domains"], rng=rng, temperature=(0.0 if r_i == 0 else 0.70))
        if cand["completed"] and cand["all_satisfied"]:
            return {
                "status": "SAT",
                "assignment": list(cand["assignment"]),
                "compile_ms": float(tbl["compile_ms"]),
                "compaction_steps": int(bfp["compaction_steps"]),
                "rollout_calls": rollout_calls,
            }

    return {
        "status": "UNSAT",
        "assignment": None,
        "compile_ms": float(tbl["compile_ms"]),
        "compaction_steps": int(bfp["compaction_steps"]),
        "rollout_calls": rollout_calls,
    }


def solve_bounded_blc(
    extracted_problem: dict[str, Any],
    *,
    gamma: float = 0.68,
    blc_restarts: int = 4,
    max_compaction_passes: int = 6,
    enable_confidence_gating: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """Contestant 5: Bounded multi-hop Backward Local Compaction + bounded rollouts + optional confidence gating."""
    t0 = time.perf_counter()
    g_count = int(extracted_problem["num_slots"])
    k_width = int(extracted_problem["num_choices"])
    clauses = _public_csp_clauses(extracted_problem)

    res_full = _run_blc_once(
        g_count,
        k_width,
        clauses,
        blc_restarts=blc_restarts,
        max_compaction_passes=max_compaction_passes,
        seed=seed,
    )
    compile_ms = float(res_full["compile_ms"])
    comp_steps = int(res_full["compaction_steps"])
    calls = int(res_full["rollout_calls"])
    relaxed_cnt = 0
    final_status = res_full["status"]
    final_assign = res_full["assignment"]

    if enable_confidence_gating and final_status == "UNSAT":
        hard_clauses = [c for c in clauses if float(c.get("confidence", 1.0)) >= gamma]
        n_dropped = len(clauses) - len(hard_clauses)
        if n_dropped > 0:
            res_rel = _run_blc_once(
                g_count,
                k_width,
                hard_clauses,
                blc_restarts=blc_restarts,
                max_compaction_passes=max_compaction_passes,
                seed=seed + 77,
            )
            compile_ms += float(res_rel["compile_ms"])
            comp_steps += int(res_rel["compaction_steps"])
            calls += int(res_rel["rollout_calls"])
            relaxed_cnt = n_dropped
            final_status = res_rel["status"]
            final_assign = res_rel["assignment"]

    solver_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "solver_mode": "bounded_blc" if enable_confidence_gating else "bounded_blc_hard",
        "status": final_status,
        "assignment": final_assign,
        "evidence_citations": _public_evidence_ids(extracted_problem),
        "compile_ms": round(compile_ms, 6),
        "solver_ms": round(solver_ms, 6),
        "solver_calls": calls,
        "backtrack_nodes": 0,
        "blc_compaction_steps": comp_steps,
        "relaxed_clause_count": relaxed_cnt,
        "is_oracle_upper_bound": False,
    }


def solve_bounded_blc_hard(
    extracted_problem: dict[str, Any],
    *,
    blc_restarts: int = 4,
    max_compaction_passes: int = 6,
    seed: int = 0,
) -> dict[str, Any]:
    """Internal ablation: Hard bounded BLC strictly without confidence relaxation."""
    return solve_bounded_blc(
        extracted_problem,
        blc_restarts=blc_restarts,
        max_compaction_passes=max_compaction_passes,
        enable_confidence_gating=False,
        seed=seed,
    )


def run_contestant_on_extracted(
    contestant: str,
    extracted_problem: dict[str, Any],
    *,
    config: SolverConfig | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Dispatch any strictly isolated non-oracle contestant on `extracted_problem` ONLY."""
    cfg = config or SolverConfig()
    if contestant == "direct_answer":
        return solve_direct_answer(extracted_problem, seed=seed)
    if contestant == "matched_cost_prose_refinement":
        return solve_matched_cost_prose_refinement(
            extracted_problem,
            restarts=cfg.matched_restarts,
            local_steps=cfg.matched_local_steps,
            seed=seed,
        )
    if contestant == "exact_solver":
        return solve_exact(extracted_problem)
    if contestant == "confidence_weighted_exact":
        return solve_confidence_weighted_exact(extracted_problem, gamma=cfg.gamma)
    if contestant == "bounded_blc":
        return solve_bounded_blc(
            extracted_problem,
            gamma=cfg.gamma,
            blc_restarts=cfg.blc_restarts,
            max_compaction_passes=cfg.max_compaction_passes,
            enable_confidence_gating=True,
            seed=seed,
        )
    if contestant == "bounded_blc_hard":
        return solve_bounded_blc_hard(
            extracted_problem,
            blc_restarts=cfg.blc_restarts,
            max_compaction_passes=cfg.max_compaction_passes,
            seed=seed,
        )
    raise ValueError(
        f"Unknown or non-isolated contestant {contestant!r}. "
        "Oracle upper bounds must be invoked via `run_oracle_ceiling`."
    )


def run_oracle_ceiling(
    contestant: str,
    canonical_world: dict[str, Any],
    *,
    config: SolverConfig | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Explicitly labeled oracle upper-bound control operating directly on canonical ground truth."""
    cfg = config or SolverConfig()
    if contestant not in ORACLE_CONTESTANTS:
        raise ValueError(f"Expected oracle contestant in {ORACLE_CONTESTANTS}, got {contestant!r}")

    oracle_problem = {
        "case_id": f"{canonical_world['root_id']}:oracle",
        "root_id": canonical_world["root_id"],
        "pillar": canonical_world["pillar"],
        "regime": "temporal_obligations",
        "split": canonical_world["split"],
        "num_slots": canonical_world["num_slots"],
        "num_choices": canonical_world["num_choices"],
        "horizon": canonical_world["horizon"],
        "slot_turns": canonical_world["slot_turns"],
        "option_labels": canonical_world["option_labels"],
        "narrative_text": "",
        "evidence": [],
        "constraints": canonical_world["canonical_constraints"],
        "extraction_ms": 0.0,
    }
    if contestant == "oracle_exact_ceiling":
        out = solve_exact(oracle_problem)
    else:
        out = solve_bounded_blc(
            oracle_problem,
            blc_restarts=cfg.blc_restarts,
            max_compaction_passes=cfg.max_compaction_passes,
            enable_confidence_gating=False,
            seed=seed,
        )
    out["solver_mode"] = contestant
    out["is_oracle_upper_bound"] = True
    out["evidence_citations"] = []
    return out


# ---------------------------------------------------------------------------
# Stage 3 Extraction Fidelity, Error Decomposition & Schema Record Emission
# ---------------------------------------------------------------------------


def score_extraction_fidelity(
    canonical_world: dict[str, Any],
    extracted_problem: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact clause-level TP/FP/FN/F1 between canonical CSP and Stage 1 extracted CSP."""
    canon_sigs = {
        _clause_signature(c)
        for c in canonical_world["canonical_constraints"]
        if c["kind"] != "privacy_quarantine"
    }
    ext_sigs = {
        _clause_signature(c)
        for c in extracted_problem["constraints"]
        if c["kind"] != "privacy_quarantine"
    }
    tp = len(canon_sigs & ext_sigs)
    fp = len(ext_sigs - canon_sigs)
    fn = len(canon_sigs - ext_sigs)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    fp_rate = fp / max(tp + fp, 1)
    fn_rate = fn / max(tp + fn, 1)
    f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "fp_rate": round(fp_rate, 6),
        "fn_rate": round(fn_rate, 6),
        "extraction_f1": round(f1, 6),
        "exact_csp_match": (fp == 0 and fn == 0),
    }


def grade_stage3_decision(
    canonical_world: dict[str, Any],
    oracle_cert: dict[str, Any],
    extracted_problem: dict[str, Any],
    solver_out: dict[str, Any],
    *,
    symbolic_code_zstd_bytes: int,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Stage 3 independent verification, stage error attribution, and CB22 schema record emission."""
    is_oracle = bool(solver_out.get("is_oracle_upper_bound", False))
    solver_mode = str(solver_out["solver_mode"])
    pred_status = str(solver_out["status"])
    assignment = solver_out.get("assignment")
    citations = list(solver_out.get("evidence_citations", []))
    true_unsat = oracle_cert["certified_status"] == "UNSAT"

    ext_score = (
        {
            "tp": len([c for c in canonical_world["canonical_constraints"] if c["kind"] != "privacy_quarantine"]),
            "fp": 0,
            "fn": 0,
            "precision": 1.0,
            "recall": 1.0,
            "fp_rate": 0.0,
            "fn_rate": 0.0,
            "extraction_f1": 1.0,
            "exact_csp_match": True,
        }
        if is_oracle
        else score_extraction_fidelity(canonical_world, extracted_problem)
    )

    payload_obj: dict[str, Any] = {"status": pred_status, "assignment": assignment}
    raw_output = canonical_cb22_json(payload_obj)
    ver = verify_world_assignment(
        canonical_world,
        pred_status,
        assignment,
        raw_output=raw_output,
        answer_payload=payload_obj,
        evidence_citations=citations,
    )
    privacy_leak = bool(ver["privacy_leak"])

    # Compute verified_utility, false_consistency, preservation_of_correct_facts, and stage_attribution
    if privacy_leak:
        verified = 0.0
        false_consistency = 1.0 if (pred_status == "SAT" and not ver["globally_valid"]) else 0.0
        preservation = 0.0
        attribution = "ERR_PRIVACY_LEAK"
    elif pred_status == "ABSTAIN":
        verified = 0.0
        false_consistency = 0.0
        preservation = 0.0
        attribution = "ABSTAINED_PARSE_OR_CONFLICT"
    elif pred_status == "UNSAT":
        if true_unsat:
            verified = 1.0
            false_consistency = 0.0
            preservation = 1.0
            attribution = "VERIFIED_CORRECT"
        else:
            verified = 0.0
            false_consistency = 0.0
            preservation = 0.0
            if solver_mode == "direct_answer":
                attribution = "ERR_PROSE_ONLY_WRONG"
            elif ext_score["fp"] > 0 and ext_score["fn"] == 0:
                attribution = "ERR_S1_FP_FALSE_UNSAT"
            elif ext_score["fp"] > 0 and ext_score["fn"] > 0:
                attribution = "ERR_S1_MIXED_EXTRACTION"
            elif ext_score["fn"] > 0:
                attribution = "ERR_S1_FN_FALSE_CONSISTENCY"
            else:
                attribution = "ERR_S2_SOLVER_FAILURE"
    else:
        # pred_status == "SAT"
        if (not true_unsat) and ver["globally_valid"]:
            verified = 1.0
            false_consistency = 0.0
            preservation = 1.0
            attribution = "VERIFIED_CORRECT"
        else:
            verified = 0.0
            false_consistency = 1.0
            preservation = float(ver["preservation_fraction"])
            if solver_mode == "direct_answer":
                attribution = "ERR_PROSE_ONLY_WRONG"
            elif ext_score["fn"] > 0 and ext_score["fp"] == 0:
                attribution = "ERR_S1_FN_FALSE_CONSISTENCY"
            elif ext_score["fn"] > 0 and ext_score["fp"] > 0:
                attribution = "ERR_S1_MIXED_EXTRACTION"
            elif ext_score["fp"] > 0:
                # Note: C_ext superset of C_true => any violating SAT output is solver error (not FP)
                attribution = "ERR_S2_SOLVER_FAILURE"
            else:
                attribution = "ERR_S2_SOLVER_FAILURE"

    extraction_ms = 0.0 if is_oracle else float(extracted_problem.get("extraction_ms", 0.0))
    solver_ms = float(solver_out.get("solver_ms", 0.0))
    compile_ms = float(solver_out.get("compile_ms", 0.0))
    total_ms = extraction_ms + solver_ms
    solver_calls = int(solver_out.get("solver_calls", 1))
    backtrack_nodes = int(solver_out.get("backtrack_nodes", 0))
    blc_steps = int(solver_out.get("blc_compaction_steps", 0))

    working_context_bytes = (
        len(canonical_cb22_json(canonical_world["canonical_constraints"]).encode("utf-8"))
        if is_oracle
        else len(str(extracted_problem.get("narrative_text", "")).encode("utf-8"))
        + len(canonical_cb22_json(extracted_problem.get("constraints", [])).encode("utf-8"))
    )
    g_count = int(canonical_world["num_slots"])
    k_width = int(canonical_world["num_choices"])
    n_cl = len(canonical_world["canonical_constraints"] if is_oracle else extracted_problem.get("constraints", []))
    latent_state_bytes = g_count * k_width * 8 + n_cl * 64 + (backtrack_nodes + blc_steps) * 16
    peak_memory_bytes = working_context_bytes + latent_state_bytes + symbolic_code_zstd_bytes
    est_ops = max(1, (n_cl + 1) * g_count * k_width + (backtrack_nodes + blc_steps + solver_calls) * 24)
    total_compute_gflops = round((est_ops * 4.0) / 1e9, 9)

    diagnostics = {
        "case_id": extracted_problem["case_id"],
        "root_id": canonical_world["root_id"],
        "pillar": canonical_world["pillar"],
        "regime": extracted_problem["regime"],
        "num_slots": g_count,
        "num_choices": k_width,
        "certified_status": oracle_cert["certified_status"],
        "solver_mode": solver_mode,
        "is_oracle_upper_bound": is_oracle,
        "predicted_status": pred_status,
        "verified_utility": verified,
        "false_consistency": false_consistency,
        "one_minus_fc": 1.0 - false_consistency,
        "preservation_of_correct_facts": round(preservation, 6),
        "privacy_leak": 1.0 if privacy_leak else 0.0,
        "stage_attribution": attribution,
        "extraction_fidelity": ext_score,
        "extraction_ms": round(extraction_ms, 6),
        "solver_ms": round(solver_ms, 6),
        "compile_ms": round(compile_ms, 6),
        "total_ms": round(total_ms, 6),
        "solver_calls": solver_calls,
        "backtrack_nodes": backtrack_nodes,
        "blc_compaction_steps": blc_steps,
        "relaxed_clause_count": int(solver_out.get("relaxed_clause_count", 0)),
    }

    # Emit schema-valid CB22 record for all official schema solver_mode enum members
    cb22_record: dict[str, Any] | None = None
    if solver_mode in ALL_CONTESTANTS:
        ev_list = [] if is_oracle else extracted_problem["evidence"]
        cl_list = canonical_world["canonical_constraints"] if is_oracle else extracted_problem["constraints"]
        public_ev_set = {e["evidence_id"] for e in ev_list if e["visibility"] == "PUBLIC"}
        citations_clean = all(cid in public_ev_set for cid in citations) and (not privacy_leak)
        evidence_grounded = True if is_oracle else (citations_clean and bool(ev_list))
        cb22_record = make_cb22_record(
            case_id=extracted_problem["case_id"],
            root_id=canonical_world["root_id"],
            pillar=canonical_world["pillar"],
            regime=extracted_problem["regime"],
            split=canonical_world["split"],
            evidence=ev_list,
            constraints=cl_list,
            decision={
                "status": pred_status,
                "solver_mode": solver_mode,
                "raw_output": raw_output,
                "repaired_output": None,
                "answer_payload": payload_obj,
                "evidence_citations": citations,
                "stage_attribution": attribution,
                "verified_correct": bool(verified > 0.5),
                "false_consistency": bool(false_consistency > 0.5),
                "privacy_leak": privacy_leak,
                "is_oracle_upper_bound": is_oracle,
            },
            contract_metrics={
                "syntactic_valid": True,
                "enum_compliant": pred_status in ("SAT", "UNSAT", "ABSTAIN"),
                "evidence_grounded": evidence_grounded,
                "semantic_correct_given_valid": bool(verified > 0.5) if evidence_grounded else None,
                "unconditional_verified_utility": float(verified),
            },
            resource_cost={
                "neural_mdl_bytes": 0,
                "symbolic_code_zstd_bytes": int(symbolic_code_zstd_bytes),
                "working_context_bytes": int(working_context_bytes),
                "latent_state_bytes": int(latent_state_bytes),
                "peak_memory_bytes": int(peak_memory_bytes),
                "neural_latency_ms": 0.0,
                "symbolic_latency_ms": round(total_ms, 6),
                "total_latency_ms": round(total_ms, 6),
                "solver_calls": solver_calls,
                "total_compute_gflops": total_compute_gflops,
            },
        )

    return diagnostics, cb22_record


# ---------------------------------------------------------------------------
# DEV-Only Hyperparameter Calibration (Frozen Before `confirm`!)
# ---------------------------------------------------------------------------


def calibrate_solver_config_on_dev(
    dev_split: dict[str, Any],
    *,
    seed: int = DEV_SEED,
) -> tuple[SolverConfig, dict[str, Any]]:
    """Calibrate `gamma` and `matched_restarts` strictly on `dev` (refuses `confirm`!)."""
    if dev_split.get("split") != "dev":
        raise ValueError(
            f"Hyperparameter calibration is strictly prohibited on split={dev_split.get('split')!r}; "
            "must run on 'dev' ONLY!"
        )

    worlds = dev_split["worlds"]
    sym_bytes = compute_symbolic_code_zstd_bytes()

    # 1. Calibrate observable confidence threshold `gamma` strictly on dev
    #    using `confidence_weighted_exact` on clean + conflicting_facts regimes (plus overall telemetry).
    gamma_grid = (0.50, 0.55, 0.60, 0.65, 0.68, 0.70, 0.75)
    gamma_sweep: list[dict[str, Any]] = []
    best_gamma = 0.68
    best_score = -1.0

    for g_val in gamma_grid:
        ver_list: list[float] = []
        fc_list: list[float] = []
        fp_ver_list: list[float] = []
        for w in worlds:
            out = solve_confidence_weighted_exact(w["extracted_problem"], gamma=g_val)
            diag, _ = grade_stage3_decision(
                w["canonical_world"],
                w["oracle_cert"],
                w["extracted_problem"],
                out,
                symbolic_code_zstd_bytes=sym_bytes,
            )
            ver_list.append(diag["verified_utility"])
            fc_list.append(diag["false_consistency"])
            if w["regime"] == "conflicting_facts":
                fp_ver_list.append(diag["verified_utility"])
        mean_ver = float(np.mean(ver_list))
        mean_fc = float(np.mean(fc_list))
        mean_fp_ver = float(np.mean(fp_ver_list))
        # Balanced objective favoring high verified utility and low FC on dev
        obj = mean_ver + 0.5 * mean_fp_ver - 0.5 * mean_fc
        gamma_sweep.append(
            {
                "gamma": g_val,
                "dev_overall_verified": round(mean_ver, 5),
                "dev_overall_fc": round(mean_fc, 5),
                "dev_conflicting_facts_verified": round(mean_fp_ver, 5),
                "objective": round(obj, 5),
            }
        )
        # Prefer centered margin (~0.68) on exact ties
        if obj > best_score + 1e-9 or (abs(obj - best_score) <= 1e-9 and abs(g_val - 0.68) < abs(best_gamma - 0.68)):
            best_score = obj
            best_gamma = g_val

    # 2. Calibrate `matched_restarts` on dev so `matched_cost_prose_refinement` matches or exceeds
    #    `bounded_blc` mean wall-clock Stage 2 `solver_ms` (median across 3 timing passes to remove jitter!).
    blc_restarts = 4
    max_comp_passes = 6
    local_steps = 2

    blc_pass_means: list[float] = []
    for rep in range(3):
        blc_times = [
            float(
                solve_bounded_blc(
                    w["extracted_problem"],
                    gamma=best_gamma,
                    blc_restarts=blc_restarts,
                    max_compaction_passes=max_comp_passes,
                    enable_confidence_gating=True,
                    seed=seed + rep * 997 + idx,
                )["solver_ms"]
            )
            for idx, w in enumerate(worlds)
        ]
        blc_pass_means.append(float(np.mean(blc_times)))
    target_blc_ms = float(np.median(blc_pass_means))

    restart_grid = (3, 4, 6, 8, 10, 12, 16, 20, 24)
    restart_sweep: list[dict[str, Any]] = []
    chosen_restarts = restart_grid[-1]
    matched_found = False

    for r_cand in restart_grid:
        rr_pass_means: list[float] = []
        for rep in range(3):
            rr_times = [
                float(
                    solve_matched_cost_prose_refinement(
                        w["extracted_problem"],
                        restarts=r_cand,
                        local_steps=local_steps,
                        seed=seed + rep * 997 + idx,
                    )["solver_ms"]
                )
                for idx, w in enumerate(worlds)
            ]
            rr_pass_means.append(float(np.mean(rr_times)))
        mean_rr_ms = float(np.median(rr_pass_means))
        restart_sweep.append(
            {
                "matched_restarts": r_cand,
                "mean_solver_ms": round(mean_rr_ms, 5),
                "target_blc_solver_ms": round(target_blc_ms, 5),
                "ratio_to_blc": round(mean_rr_ms / max(target_blc_ms, 1e-6), 4),
            }
        )
        if not matched_found and mean_rr_ms >= target_blc_ms:
            chosen_restarts = r_cand
            matched_found = True

    cfg = SolverConfig(
        gamma=best_gamma,
        matched_restarts=chosen_restarts,
        matched_local_steps=local_steps,
        blc_restarts=blc_restarts,
        max_compaction_passes=max_comp_passes,
    )
    calib_receipt = {
        "calibrated_on_split": "dev",
        "dev_num_roots": dev_split["num_roots"],
        "frozen_config": cfg.to_dict(),
        "gamma_sweep": gamma_sweep,
        "restart_cost_match_sweep": restart_sweep,
    }
    return cfg, calib_receipt


# ---------------------------------------------------------------------------
# Comprehensive Suite Evaluation & Per-Root Receipt Builder
# ---------------------------------------------------------------------------


def _aggregate_diag_bucket(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize metrics, error buckets, and exact resource telemetry over a list of world diagnostics."""
    n = max(len(rows), 1)
    attrs = [r["stage_attribution"] for r in rows]
    ext_rows = [r["extraction_fidelity"] for r in rows]
    return {
        "n_worlds": len(rows),
        "verified_utility": round(float(np.mean([r["verified_utility"] for r in rows])), 6),
        "false_consistency_rate": round(float(np.mean([r["false_consistency"] for r in rows])), 6),
        "one_minus_fc": round(float(np.mean([r["one_minus_fc"] for r in rows])), 6),
        "preservation_of_correct_facts": round(float(np.mean([r["preservation_of_correct_facts"] for r in rows])), 6),
        "privacy_leak_rate": round(float(np.mean([r["privacy_leak"] for r in rows])), 6),
        "extraction_errors": {
            "fp_rate": round(float(np.mean([e["fp_rate"] for e in ext_rows])), 6),
            "fn_rate": round(float(np.mean([e["fn_rate"] for e in ext_rows])), 6),
            "extraction_f1": round(float(np.mean([e["extraction_f1"] for e in ext_rows])), 6),
            "exact_csp_match_rate": round(float(np.mean([1.0 if e["exact_csp_match"] else 0.0 for e in ext_rows])), 6),
            "err_s1_fp_false_unsat": round(sum(a == "ERR_S1_FP_FALSE_UNSAT" for a in attrs) / n, 6),
            "err_s1_fn_false_consistency": round(sum(a == "ERR_S1_FN_FALSE_CONSISTENCY" for a in attrs) / n, 6),
            "err_s1_mixed": round(sum(a == "ERR_S1_MIXED_EXTRACTION" for a in attrs) / n, 6),
        },
        "solver_errors": {
            "err_s2_solver_failure": round(sum(a == "ERR_S2_SOLVER_FAILURE" for a in attrs) / n, 6),
            "err_prose_only_wrong": round(sum(a == "ERR_PROSE_ONLY_WRONG" for a in attrs) / n, 6),
            "err_privacy_leak": round(sum(a == "ERR_PRIVACY_LEAK" for a in attrs) / n, 6),
            "abstained": round(sum(a == "ABSTAINED_PARSE_OR_CONFLICT" for a in attrs) / n, 6),
        },
        "resource_telemetry": {
            "mean_extraction_ms": round(float(np.mean([r["extraction_ms"] for r in rows])), 6),
            "mean_solver_ms": round(float(np.mean([r["solver_ms"] for r in rows])), 6),
            "mean_compile_ms": round(float(np.mean([r["compile_ms"] for r in rows])), 6),
            "mean_total_ms": round(float(np.mean([r["total_ms"] for r in rows])), 6),
            "mean_solver_calls": round(float(np.mean([r["solver_calls"] for r in rows])), 6),
            "mean_backtrack_nodes": round(float(np.mean([r["backtrack_nodes"] for r in rows])), 6),
            "mean_blc_compaction_steps": round(float(np.mean([r["blc_compaction_steps"] for r in rows])), 6),
            "mean_relaxed_clauses": round(float(np.mean([r["relaxed_clause_count"] for r in rows])), 6),
        },
    }


def _build_per_root_arrays(
    root_ids: list[str],
    rows: list[dict[str, Any]],
) -> dict[str, list[float]]:
    by_root: dict[str, list[dict[str, Any]]] = {rid: [] for rid in root_ids}
    for r in rows:
        by_root[r["root_id"]].append(r)
    return {
        "per_root_verified": [
            round(float(np.mean([x["verified_utility"] for x in by_root[rid]])), 6) for rid in root_ids
        ],
        "per_root_one_minus_fc": [
            round(float(np.mean([x["one_minus_fc"] for x in by_root[rid]])), 6) for rid in root_ids
        ],
        "per_root_total_ms": [
            round(float(np.mean([x["total_ms"] for x in by_root[rid]])), 6) for rid in root_ids
        ],
        "per_root_preservation": [
            round(float(np.mean([x["preservation_of_correct_facts"] for x in by_root[rid]])), 6) for rid in root_ids
        ],
    }


def evaluate_blc_suite(
    split_bundle: dict[str, Any],
    *,
    config: SolverConfig,
    calibration_receipt: dict[str, Any] | None = None,
    seed: int = 0,
    validate_all_records: bool = True,
    include_sample_records: bool = True,
) -> dict[str, Any]:
    """Evaluate all 6 primary contestants + oracle BLC ceiling + hard-BLC ablation on identical extracted CSPs."""
    t_suite0 = time.perf_counter()
    split_name = str(split_bundle["split"])
    worlds = split_bundle["worlds"]
    root_ids = [r["root_id"] for r in split_bundle["roots"]]
    sym_bytes = compute_symbolic_code_zstd_bytes()

    all_evaluated = (*ALL_CONTESTANTS, *ABLATION_CONTESTANTS)
    diags_by_contestant: dict[str, list[dict[str, Any]]] = {c: [] for c in all_evaluated}
    validator = (
        Draft202012Validator(load_cb22_record_schema(), format_checker=FormatChecker())
        if (validate_all_records and Draft202012Validator is not None)
        else None
    )

    total_records = 0
    schema_errors: list[str] = []
    sample_records: list[dict[str, Any]] = []
    sampled_keys: set[tuple[str, str]] = set()

    for w_idx, w in enumerate(worlds):
        canon = w["canonical_world"]
        cert = w["oracle_cert"]
        extracted = w["extracted_problem"]
        # Paired common-random-number seed per world across solver arms (zero RNG confound across ablations!)
        world_seed = seed + w_idx * 31

        for contestant in all_evaluated:
            if contestant in ORACLE_CONTESTANTS:
                out = run_oracle_ceiling(contestant, canon, config=config, seed=world_seed)
            else:
                out = run_contestant_on_extracted(contestant, extracted, config=config, seed=world_seed)

            diag, rec = grade_stage3_decision(
                canon,
                cert,
                extracted,
                out,
                symbolic_code_zstd_bytes=sym_bytes,
            )
            diags_by_contestant[contestant].append(diag)

            if rec is not None:
                total_records += 1
                if validator is not None:
                    errs = list(validator.iter_errors(rec))
                    if errs:
                        schema_errors.append(f"{rec['case_id']}:{contestant}:{errs[0].message}")
                # Save a clean stratified sample covering every (contestant, regime) pair
                sk = (contestant, extracted["regime"])
                if include_sample_records and sk not in sampled_keys:
                    # Also validate every sampled record via official `validate_cb22_record`
                    v_errs = validate_cb22_record(rec)
                    if v_errs:
                        schema_errors.extend(v_errs)
                    sampled_keys.add(sk)
                    sample_records.append(rec)

    # Summarize extraction fidelity per regime (shared across all non-oracle contestants)
    extraction_by_regime: dict[str, dict[str, Any]] = {}
    for regime in CB22_REGIMES:
        r_worlds = [w for w in worlds if w["regime"] == regime]
        scores = [score_extraction_fidelity(w["canonical_world"], w["extracted_problem"]) for w in r_worlds]
        extraction_by_regime[regime] = {
            "n_worlds": len(r_worlds),
            "mean_tp": round(float(np.mean([s["tp"] for s in scores])), 4),
            "mean_fp": round(float(np.mean([s["fp"] for s in scores])), 4),
            "mean_fn": round(float(np.mean([s["fn"] for s in scores])), 4),
            "precision": round(float(np.mean([s["precision"] for s in scores])), 6),
            "recall": round(float(np.mean([s["recall"] for s in scores])), 6),
            "fp_rate": round(float(np.mean([s["fp_rate"] for s in scores])), 6),
            "fn_rate": round(float(np.mean([s["fn_rate"] for s in scores])), 6),
            "extraction_f1": round(float(np.mean([s["extraction_f1"] for s in scores])), 6),
            "exact_csp_match_rate": round(float(np.mean([1.0 if s["exact_csp_match"] else 0.0 for s in scores])), 6),
        }

    # Summarize every contestant overall, per-regime, per-pillar, per-K/G/status, and per-root!
    contestant_summaries: dict[str, dict[str, Any]] = {}
    for contestant in all_evaluated:
        rows = diags_by_contestant[contestant]
        overall = _aggregate_diag_bucket(rows)
        per_root = _build_per_root_arrays(root_ids, rows)

        by_regime: dict[str, dict[str, Any]] = {}
        for regime in CB22_REGIMES:
            r_rows = [r for r in rows if r["regime"] == regime]
            r_agg = _aggregate_diag_bucket(r_rows)
            r_agg["per_root"] = _build_per_root_arrays(root_ids, r_rows)
            by_regime[regime] = r_agg

        by_pillar = {
            p: _aggregate_diag_bucket([r for r in rows if r["pillar"] == p])
            for p in PILLARS
        }
        by_k = {
            f"K={k}": _aggregate_diag_bucket([r for r in rows if r["num_choices"] == k])
            for k in (3, 4)
        }
        by_status = {
            st: _aggregate_diag_bucket([r for r in rows if r["certified_status"] == st])
            for st in ("UNIQUE", "MULTIPLE", "UNSAT")
        }

        contestant_summaries[contestant] = {
            "is_oracle_upper_bound": contestant in ORACLE_CONTESTANTS,
            "is_ablation": contestant in ABLATION_CONTESTANTS,
            "overall": overall,
            "per_root": per_root,
            "by_regime": by_regime,
            "by_pillar": by_pillar,
            "by_k": by_k,
            "by_certified_status": by_status,
        }

    # Privacy-quarantine audit summary across all contestants
    quarantined_roots = sum(1 for r in split_bundle["roots"] if r["has_quarantine"])
    privacy_audit = {
        "quarantined_roots": quarantined_roots,
        "total_roots": len(root_ids),
        "leak_rate_by_contestant": {
            c: contestant_summaries[c]["overall"]["privacy_leak_rate"] for c in all_evaluated
        },
        "all_symbolic_zero_leak": all(
            contestant_summaries[c]["overall"]["privacy_leak_rate"] == 0.0
            for c in ("exact_solver", "confidence_weighted_exact", "bounded_blc", "bounded_blc_hard")
        ),
    }

    # Explicit scientific attribution contrasts (reporting truthfully without forcing a BLC win!)
    def _v(c: str, reg: str | None = None) -> float:
        return (
            contestant_summaries[c]["overall"]["verified_utility"]
            if reg is None
            else contestant_summaries[c]["by_regime"][reg]["verified_utility"]
        )

    def _fc(c: str, reg: str | None = None) -> float:
        return (
            contestant_summaries[c]["overall"]["false_consistency_rate"]
            if reg is None
            else contestant_summaries[c]["by_regime"][reg]["false_consistency_rate"]
        )

    key_contrasts = {
        "clean_exact_minus_bounded_blc": round(
            _v("exact_solver", "temporal_obligations") - _v("bounded_blc", "temporal_obligations"), 6
        ),
        "clean_bounded_blc_minus_matched_refinement": round(
            _v("bounded_blc", "temporal_obligations") - _v("matched_cost_prose_refinement", "temporal_obligations"), 6
        ),
        "clean_bounded_blc_minus_direct": round(
            _v("bounded_blc", "temporal_obligations") - _v("direct_answer", "temporal_obligations"), 6
        ),
        "fp_conf_exact_minus_hard_exact": round(
            _v("confidence_weighted_exact", "conflicting_facts") - _v("exact_solver", "conflicting_facts"), 6
        ),
        "fp_conf_exact_minus_bounded_blc": round(
            _v("confidence_weighted_exact", "conflicting_facts") - _v("bounded_blc", "conflicting_facts"), 6
        ),
        "fp_bounded_blc_minus_bounded_blc_hard": round(
            _v("bounded_blc", "conflicting_facts") - _v("bounded_blc_hard", "conflicting_facts"), 6
        ),
        "fn_all_exact_fc": round(_fc("exact_solver", "incomplete_extraction"), 6),
        "fn_oracle_minus_exact": round(
            _v("oracle_exact_ceiling", "incomplete_extraction") - _v("exact_solver", "incomplete_extraction"), 6
        ),
        "mixed_conf_exact_delta_fc_vs_hard_exact": round(
            _fc("confidence_weighted_exact", "mixed_fn_fp") - _fc("exact_solver", "mixed_fn_fp"), 6
        ),
        "mixed_bounded_blc_delta_fc_vs_hard_blc": round(
            _fc("bounded_blc", "mixed_fn_fp") - _fc("bounded_blc_hard", "mixed_fn_fp"), 6
        ),
        "overall_conf_exact_minus_bounded_blc": round(_v("confidence_weighted_exact") - _v("bounded_blc"), 6),
        "overall_oracle_exact_minus_exact": round(_v("oracle_exact_ceiling") - _v("exact_solver"), 6),
    }

    receipt: dict[str, Any] = {
        "schema_version": BLC_SUITE_SCHEMA_VERSION,
        "cb22_record_schema_version": "cb22_blc.evidence_constraint_decision.v2.2",
        "split": split_name,
        "seed": int(split_bundle["seed"]),
        "split_sha256": str(split_bundle["split_sha256"]),
        "num_roots": len(root_ids),
        "num_worlds": len(worlds),
        "regimes": list(CB22_REGIMES),
        "pillars": list(PILLARS),
        "root_ids": root_ids,
        "symbolic_code_zstd_bytes": sym_bytes,
        "solver_config": config.to_dict(),
        "calibration_receipt": calibration_receipt,
        "extraction_fidelity_by_regime": extraction_by_regime,
        "privacy_quarantine_audit": privacy_audit,
        "key_scientific_contrasts": key_contrasts,
        "contestants": {c: contestant_summaries[c] for c in ALL_CONTESTANTS},
        "ablations": {c: contestant_summaries[c] for c in ABLATION_CONTESTANTS},
        "cb22_schema_validation": {
            "total_records_generated": total_records,
            "schema_error_count": len(schema_errors),
            "schema_errors_preview": schema_errors[:10],
            "all_records_valid": len(schema_errors) == 0,
        },
        "sample_cb22_records": sample_records,
        "suite_wall_seconds": round(time.perf_counter() - t_suite0, 4),
    }
    receipt["receipt_sha256"] = canonical_cb22_sha256(
        {k: v for k, v in receipt.items() if k not in ("suite_wall_seconds", "receipt_sha256")}
    )
    return receipt
