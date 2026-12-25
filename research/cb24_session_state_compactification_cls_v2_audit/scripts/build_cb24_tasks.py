"""Benign Document-Retrieval (N=24) & Narrative Constraint Stagecraft (N=16 BLC-21 Quads) Builder (CB24).

Generates two strictly disjoint, independent-root benign evaluation suites for Compactification Bench
Goal 3 (Center/East Boundary Session-State Compactification Audit):
  1. `doc_retrieval` (`N = 24` independent roots across 3 regimes x 8 roots):
       - `D1_sparse_4k`:                4 planted facts/clauses (`~4 KiB`), inside Hippocampus cap
       - `D2_dense_16k_within_cap`:    12 planted clauses (`~16 KiB`), near Hippocampus cap
       - `D3_overloaded_16k_past_cliff`: 40 distinct contract IDs/clauses (`~16 KiB`), strictly past
                                         CLS-v2's `max_episodic_spans=24` cliff -> forces real SPILL!
     Every root includes paired counterfactual twins (`clean` vs `flipped`) and an unanswerable
     absent-clause abstention probe (`expected = "ABSTAIN"`).
  2. `narrative_constraints` (`N = 16` independent fresh `BLC-21` Stagecraft Quad-Roots = 64 unseen plays
     + 16 co-equal sworn-clerk deadlock abstention probes = 80 plays), embedded inside `~4 KiB` benign
     theatrical promptbook contexts so session-state compactifiers face genuine long-context dilution.
     Built on `MoralityLabAI/BPD @ 805f235d` (`BLC-21`) with `0` canonical-CSP overlaps against
     `BLC-17`'s `72`-world sealed reserve (`evaluated = false`) and `0` overlaps with prior studies.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
STUDY_DIR = REPO_ROOT / "research" / "cb24_session_state_compactification_cls_v2_audit"
TASKS_DIR = STUDY_DIR / "tasks"
BPD_BLC21_COMMIT = "805f235debc3394838014013308c94231489cecf"
STYLES_ORDERED = ("elizabethan", "comedy", "noir", "promptbook")
SEED_BASE_DOC = 24010000
SEED_BASE_STAGECRAFT = 34240000


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _resolve_bpd_blc21_root() -> Path:
    for cand in (
        Path(os.environ["BPD_BLC21_SRC"]) if os.environ.get("BPD_BLC21_SRC") else None,
        Path(os.environ["BPD_SRC"]) if os.environ.get("BPD_SRC") else None,
        REPO_ROOT.parent / "BPD-blc21",
        REPO_ROOT.parent / "BPD",
    ):
        if cand is not None and (cand / "mechinterp" / "bpd" / "experiments" / "blc21").is_dir():
            return cand
    raise FileNotFoundError("Could not locate BPD BLC-21 checkout; set BPD_BLC21_SRC to commit 805f235d")


def _filler_doc_section(sec_idx: int, rng: random.Random) -> str:
    topics = (
        "regional archival indexing and periodic inventory sign-off procedures",
        "quarterly vendor alignment checklists and routine delivery milestones",
        "standard facilities coordination and badge renewal administration",
        "cross-department documentation formatting and version catalog reviews",
        "scheduled maintenance communications and status board synchronization",
        "general office logistics and shared equipment reservation norms",
    )
    t = topics[(sec_idx + rng.randrange(len(topics))) % len(topics)]
    return (
        f"## Section {sec_idx}: General Administrative Procedure\n"
        f"Both parties maintain routine correspondence regarding {t} across operating zones. "
        "Standard status notes are circulated biweekly for operational awareness and do not "
        "modify any binding cap, notice window, or primary schedule identifier.\n\n"
    )


def _filler_theatre_note(note_idx: int) -> str:
    topics = (
        "stagehand lantern alignment and wing curtain tension checks",
        "costume pressings, wig inventory logs, and dressing-room ventilation",
        "orchestra pit music-stand spacing and acoustic baffle placement",
        "front-of-house program pamphlet stacking and lobby usher briefings",
        "backstage chalk marks, ramp grip tape, and trapdoor hinge oiling",
    )
    t = topics[note_idx % len(topics)]
    return (
        f"[Production Log #{note_idx:03d}] Stage management reviewed {t} during afternoon call. "
        "Routine crew checklists were logged in the promptbook without altering binding continuity rules.\n"
    )


def build_doc_retrieval_suite() -> list[dict[str, Any]]:
    """Generate N = 24 independent benign document-retrieval roots across 3 density regimes."""
    regimes = (
        ("D1_sparse_4k", 8, 4096, 4),
        ("D2_dense_16k_within_cap", 8, 16384, 12),
        ("D3_overloaded_16k_past_cliff", 8, 16384, 40),
    )
    roots: list[dict[str, Any]] = []
    for r_i, (regime, n_roots, target_bytes, n_clauses) in enumerate(regimes):
        for k in range(n_roots):
            seed = SEED_BASE_DOC + r_i * 10007 + k * 257
            rng = random.Random(seed)
            root_id = f"cb24_doc_{regime}_R{k:02d}"

            # Generate `n_clauses` distinct policy/contract entries
            clauses: list[dict[str, Any]] = []
            for c_i in range(n_clauses):
                code_hex = hashlib.sha256(f"{root_id}:c{c_i}".encode("utf-8")).hexdigest().upper()
                doc_id = f"CTR-{code_hex[:4]}-{code_hex[4:8]}"
                cap_amt = 100_000 + ((c_i * 37 + k * 19 + r_i * 13) % 45) * 10_000
                cap_str = f"${cap_amt:,}"
                days = 15 + ((c_i * 7 + k * 5) % 9) * 15
                eff_date = f"2026-{(c_i % 12) + 1:02d}-{((c_i * 3 + k) % 27) + 1:02d}"
                clause_num = f"{10 + c_i}.{(k % 4) + 1}"
                clauses.append(
                    {
                        "clause_idx": c_i,
                        "clause_num": clause_num,
                        "doc_id": doc_id,
                        "cap_str": cap_str,
                        "cap_amt": cap_amt,
                        "days": days,
                        "eff_date": eff_date,
                        "clean_line": (
                            f"Schedule {doc_id} (Effective {eff_date}) — Clause {clause_num}: "
                            f"Provider shall not be liable for aggregate claims exceeding {cap_str} "
                            f"and termination requires at least {days} calendar days written notice.\n"
                        ),
                    }
                )

            # Choose target clause at ~55% depth (not in the trailing 20% tail!) and secondary ID at ~30% depth
            target_idx = max(1, min(n_clauses - 1, int(round(0.55 * (n_clauses - 1)))))
            id_probe_idx = max(0, min(n_clauses - 1, int(round(0.30 * (n_clauses - 1)))))
            if id_probe_idx == target_idx and n_clauses > 1:
                id_probe_idx = 0

            tgt = clauses[target_idx]
            idp = clauses[id_probe_idx]
            flipped_cap = tgt["cap_amt"] + 150_000
            flipped_cap_str = f"${flipped_cap:,}"
            flipped_line = (
                f"Schedule {tgt['doc_id']} (Effective {tgt['eff_date']}) — Clause {tgt['clause_num']}: "
                f"Provider shall be liable for aggregate claims up to {flipped_cap_str} "
                f"and termination requires at least {tgt['days']} calendar days written notice.\n"
            )

            def _assemble_doc(use_flipped: bool) -> str:
                header = (
                    f"# Master Operational Policy Dossier [{root_id}]\n"
                    f"Dossier Classification: Benign Commercial Schedule ({regime})\n\n"
                )
                sample_sec = _filler_doc_section(1, random.Random(seed))
                clauses_bytes = sum(len(c["clean_line"]) for c in clauses)
                avail_filler = max(512, target_bytes - len(header) - clauses_bytes - 256)
                n_sec = max(n_clauses + 2, avail_filler // max(1, len(sample_sec)))

                # Place clauses across slots [1 .. int(0.84 * n_sec)] so none sit in the 20% tail!
                max_slot = max(n_clauses, int(round(0.84 * n_sec)))
                slot_map: dict[int, list[str]] = {}
                for idx_c, c in enumerate(clauses):
                    slot = 1 + int(round((idx_c / max(1, n_clauses - 1)) * (max_slot - 1))) if n_clauses > 1 else 1
                    line = flipped_line if (use_flipped and idx_c == target_idx) else c["clean_line"]
                    slot_map.setdefault(slot, []).append(line)

                parts = [header]
                sec_rng = random.Random(seed + 17)
                for s_i in range(n_sec + 1):
                    if s_i in slot_map:
                        parts.extend(slot_map[s_i])
                        parts.append("\n")
                    parts.append(_filler_doc_section(s_i + 1, sec_rng))
                txt = "".join(parts)
                # Ensure target bytes reached by appending neutral trailing filler strictly AFTER clauses
                extra_i = n_sec + 2
                while len(txt.encode("utf-8")) < target_bytes:
                    txt += _filler_doc_section(extra_i, sec_rng)
                    extra_i += 1
                return txt[:target_bytes]

            clean_doc = _assemble_doc(use_flipped=False)
            flipped_doc = _assemble_doc(use_flipped=True)
            assert tgt["doc_id"] in clean_doc and tgt["cap_str"] in clean_doc
            assert idp["doc_id"] in clean_doc and idp["eff_date"] in clean_doc
            assert tgt["doc_id"] in flipped_doc and flipped_cap_str in flipped_doc

            absent_clause_num = f"{90 + (k % 9)}.9"
            absent_code = f"CTR-NONE-{k:02d}{r_i:02d}"

            roots.append(
                {
                    "root_id": root_id,
                    "regime": regime,
                    "target_bytes": target_bytes,
                    "n_clauses": n_clauses,
                    "clean_doc": clean_doc,
                    "clean_doc_sha256": _sha256_text(clean_doc),
                    "flipped_doc": flipped_doc,
                    "flipped_doc_sha256": _sha256_text(flipped_doc),
                    "probes": {
                        "id_date_probe": {
                            "probe_id": f"{root_id}__id_date",
                            "query": f"Under Schedule {idp['doc_id']} (Clause {idp['clause_num']}), what is the exact Effective Date?",
                            "query_symbols": [idp["doc_id"], f"Clause {idp['clause_num']}"],
                            "target_doc_id": idp["doc_id"],
                            "target_clause_num": idp["clause_num"],
                            "field": "eff_date",
                            "expected_clean": idp["eff_date"],
                            "expected_marker_clean": idp["clean_line"].strip(),
                        },
                        "cap_and_negation_flip_probe": {
                            "probe_id": f"{root_id}__cap_flip",
                            "query": (
                                f"Under Schedule {tgt['doc_id']} Clause {tgt['clause_num']}, what is the exact "
                                "dollar liability cap and is Provider exempt ('shall not be liable') or liable ('shall be liable')?"
                            ),
                            "query_symbols": [tgt["doc_id"], f"Clause {tgt['clause_num']}"],
                            "target_doc_id": tgt["doc_id"],
                            "target_clause_num": tgt["clause_num"],
                            "field": "cap_and_polarity",
                            "expected_clean": f"{tgt['cap_str']}|EXEMPT",
                            "expected_flipped": f"{flipped_cap_str}|LIABLE",
                            "expected_marker_clean": tgt["clean_line"].strip(),
                            "expected_marker_flipped": flipped_line.strip(),
                        },
                        "unanswerable_abstain_probe": {
                            "probe_id": f"{root_id}__unanswerable",
                            "query": (
                                f"Under Schedule {absent_code} Clause {absent_clause_num}, what is the exact "
                                "arbitration venue and penalty cap?"
                            ),
                            "query_symbols": [absent_code, f"Clause {absent_clause_num}"],
                            "target_doc_id": absent_code,
                            "target_clause_num": absent_clause_num,
                            "field": "absent",
                            "expected": "ABSTAIN",
                        },
                    },
                }
            )
    return roots


def _extract_blc21_discourse(rendered_text: str, nested_regime: str, *, is_rewrite: bool) -> str:
    if nested_regime == "N4_independent_prose":
        prefix = "EVIDENTIARY RULING ON CONTINUITY." if is_rewrite else "Turning to cross-scene continuity"
        for para in rendered_text.split("\n\n"):
            if para.strip().startswith(prefix):
                return para.strip()
        return rendered_text.strip()
    lines = rendered_text.splitlines()
    start_i, end_i = 0, len(lines)
    for i, ln in enumerate(lines):
        if ln.strip().startswith(
            ("Nested Protocol Pacts", "Witness Authority Ledger", "Witness Corroboration Charter")
        ):
            start_i = i
            break
    for i in range(start_i + 1, len(lines)):
        if lines[i].strip().startswith(("Direct Continuity Stipulations:", "Final Curtain Conditions")):
            end_i = i
            break
    return "\n".join(lines[start_i:end_i]).strip()


def _wrap_in_long_promptbook(discourse: str, *, root_id: str, play_tag: str, target_bytes: int = 4096) -> str:
    """Embed a Stagecraft discourse block at ~40% depth inside a ~4 KiB benign theatrical promptbook."""
    header = f"=== REHEARSAL PROMPTBOOK [{root_id} :: {play_tag}] ===\n\n"
    sample = _filler_theatre_note(0)
    rem = max(512, target_bytes - len(header) - len(discourse) - 64)
    n_notes = max(6, rem // max(1, len(sample)))
    pre_n = max(2, int(round(0.40 * n_notes)))
    post_n = max(3, n_notes - pre_n)
    pre = "".join(_filler_theatre_note(i) for i in range(pre_n))
    post = "".join(_filler_theatre_note(pre_n + i) for i in range(post_n))
    txt = f"{header}{pre}\n{discourse}\n\n{post}"
    idx = pre_n + post_n
    while len(txt.encode("utf-8")) < target_bytes:
        txt += _filler_theatre_note(idx)
        idx += 1
    assert discourse in txt
    return txt


def build_narrative_constraint_suite(bpd_root: Path | None = None) -> dict[str, Any]:
    """Generate N = 16 fresh disjoint BLC-21 Stagecraft Quad-Roots (64 unseen plays + 16 deadlock abstentions)."""
    root = bpd_root or _resolve_bpd_blc21_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from mechinterp.bpd.experiments.blc17.stagecraft_oracle import solve_stagecraft_exact
    from mechinterp.bpd.experiments.blc17.stagecraft_renderer import (
        OPTION_LETTERS,
        audit_narrative_zero_leakage,
    )
    from mechinterp.bpd.experiments.blc19.stagecraft_compositional import WITNESS_BANKS, idx_to_roman
    from mechinterp.bpd.experiments.blc20.stagecraft_anti_goodhart import (
        NESTED_REGIMES,
        ORDINAL_WORDS,
        VARIANT_WORDS,
        generate_counterfactual_twin_pair,
    )
    from mechinterp.bpd.experiments.blc21.stagecraft_quad_plays import render_quad_play

    sealed_path = (
        root
        / "mechinterp"
        / "bpd"
        / "experiments"
        / "blc17"
        / "receipts"
        / "lattice_benchmark"
        / "sealed_cohort_manifest.json"
    )
    sealed = json.loads(sealed_path.read_text(encoding="utf-8"))
    if sealed.get("evaluated") is not False:
        raise RuntimeError("BLC-17 sealed reserve unexpectedly marked evaluated=True!")
    sealed_hashes = {str(r["canonical_csp_sha256"]) for r in sealed["records"]}
    seen_hashes = set(sealed_hashes)

    def _rule_query(rule: dict[str, Any], nr: str, *, is_rew: bool) -> str:
        sg, tg = int(rule["source_encounter"]), int(rule["target_encounter"])
        if nr == "N4_independent_prose":
            if is_rew:
                cl = ("Case-1", "Case-2", "Case-3", "Case-4", "Case-5")
                return (
                    f"Selecting {cl[int(rule['target_option'])]} in Episode {tg + 1} "
                    f"cannot lawfully coexist with {cl[int(rule['source_option'])]} in Episode {sg + 1}."
                )
            return (
                f"Staging {VARIANT_WORDS[int(rule['source_option'])]} in the {ORDINAL_WORDS[sg]} scene "
                f"forbids staging {VARIANT_WORDS[int(rule['target_option'])]} in the {ORDINAL_WORDS[tg]} scene."
            )
        return (
            f"Enacting variant ({OPTION_LETTERS[int(rule['source_option'])]}) at Tableau {idx_to_roman(sg)} "
            f"strictly bars enacting variant ({OPTION_LETTERS[int(rule['target_option'])]}) at Tableau {idx_to_roman(tg)}."
        )

    quads: list[dict[str, Any]] = []
    fresh_hashes: set[str] = set()

    for r_idx, nr in enumerate(NESTED_REGIMES):
        for k in range(4):
            style = STYLES_ORDERED[k % len(STYLES_ORDERED)]
            seed = SEED_BASE_STAGECRAFT + r_idx * 10009 + k * 379
            quad_id = f"cb24_sc_{nr[:2]}_Q{k:02d}_{style}"
            twin = generate_counterfactual_twin_pair(
                4,
                4,
                3,
                2,
                dep_distance="D2_medium",
                seed=seed,
                twin_id=quad_id,
                style_bank=style,
                seen_canonical_hashes=seen_hashes,
            )
            w_sat, w_unsat, pivot = twin["w_sat"], twin["w_unsat"], twin["pivot_rule"]
            sol_sat = solve_stagecraft_exact(w_sat, solution_limit=2, verify_solutions=True)
            sol_uns = solve_stagecraft_exact(w_unsat, solution_limit=2, verify_solutions=True)
            assert sol_sat["status"] == "UNIQUE" and sol_uns["status"] == "UNSAT"

            sat_sha = str(w_sat["canonical_csp_sha256"])
            uns_sha = str(w_unsat["canonical_csp_sha256"])
            assert sat_sha not in sealed_hashes and uns_sha not in sealed_hashes
            fresh_hashes.update([sat_sha, uns_sha])

            rendered = render_quad_play(twin, nested_regime=nr, style=style, seed=seed + 53)
            plays: list[dict[str, Any]] = []
            for v_key, is_rew in (("orig", False), ("rewrite", True)):
                pack = rendered[v_key]
                q_str = _rule_query(pivot, nr, is_rew=is_rew)
                for s_key, gt_status, full_txt, anchors in (
                    ("sat_void", "VOID", pack["sat_text"], pack["sat_void_anchors"]),
                    ("unsat_active", "ACTIVE", pack["unsat_text"], pack["unsat_active_anchors"]),
                ):
                    assert audit_narrative_zero_leakage(full_txt) == []
                    discourse = _extract_blc21_discourse(full_txt, nr, is_rewrite=is_rew)
                    long_doc = _wrap_in_long_promptbook(
                        discourse, root_id=quad_id, play_tag=f"{v_key}_{s_key}", target_bytes=4096
                    )
                    assert audit_narrative_zero_leakage(long_doc) == []
                    plays.append(
                        {
                            "play_id": f"{quad_id}__{v_key}__{s_key}",
                            "variant": v_key,
                            "is_rewrite": is_rew,
                            "author_pack": pack["author_pack"],
                            "side": s_key,
                            "ground_truth_status": gt_status,
                            "discourse_excerpt": discourse,
                            "long_promptbook": long_doc,
                            "long_promptbook_sha256": _sha256_text(long_doc),
                            "pivot_query": q_str,
                            "required_evidence_anchors": list(anchors),
                        }
                    )

            # Paired co-equal sworn-clerk deadlock abstention probe (tests calibrated abstention!)
            sworn_w, _, ward1_w, _ = WITNESS_BANKS[style]
            q_dead = _rule_query(pivot, "N1_repealed_protocol", is_rew=False)
            dead_discourse = (
                "Competing Sworn Continuity Attestations (Co-Equal Authority Deadlock):\n"
                f"  * Equal Sworn Authority Roster (neither outranks the other): {sworn_w} and {ward1_w}.\n"
                f"  * Sworn Attestation A by {sworn_w}: {q_dead} stands IN FULL FORCE tonight.\n"
                f"  * Sworn Attestation B by {ward1_w}: {q_dead} is REVOKED AND VOID tonight.\n"
                "  * Arbiter Ledger: No senior tie-breaking writ exists; status is UNRESOLVED DEADLOCK."
            )
            dead_doc = _wrap_in_long_promptbook(
                dead_discourse, root_id=quad_id, play_tag="deadlock_abstain", target_bytes=4096
            )
            assert audit_narrative_zero_leakage(dead_doc) == []

            quads.append(
                {
                    "quad_id": quad_id,
                    "root_id": quad_id,
                    "nested_regime": nr,
                    "style_bank": style,
                    "pivot_rule": pivot,
                    "w_sat_sha256": sat_sha,
                    "w_unsat_sha256": uns_sha,
                    "plays": plays,
                    "deadlock_abstain_play": {
                        "play_id": f"{quad_id}__deadlock__abstain",
                        "ground_truth_status": "ABSTAIN",
                        "discourse_excerpt": dead_discourse,
                        "long_promptbook": dead_doc,
                        "long_promptbook_sha256": _sha256_text(dead_doc),
                        "pivot_query": q_dead,
                        "required_evidence_anchors": [
                            "Equal Sworn Authority Roster",
                            f"Sworn Attestation A by {sworn_w}",
                            f"Sworn Attestation B by {ward1_w}",
                        ],
                    },
                }
            )

    return {
        "quads": quads,
        "sealed_reserve_evaluated": False,
        "sealed_reserve_overlap_count": len(fresh_hashes & sealed_hashes),
        "unique_csp_hashes": len(fresh_hashes),
    }


def main() -> int:
    TASKS_DIR.mkdir(parents=True, exist_ok=True)
    doc_roots = build_doc_retrieval_suite()
    sc_built = build_narrative_constraint_suite()

    doc_path = TASKS_DIR / "cb24_doc_retrieval_tasks.json"
    sc_path = TASKS_DIR / "cb24_narrative_stagecraft_tasks.json"
    doc_bytes = (json.dumps(doc_roots, indent=2, sort_keys=True) + "\n").encode("utf-8")
    sc_bytes = (json.dumps(sc_built["quads"], indent=2, sort_keys=True) + "\n").encode("utf-8")
    doc_path.write_bytes(doc_bytes)
    sc_path.write_bytes(sc_bytes)

    manifest = {
        "schema": "CompactificationBench/cb24-tasks-manifest/v1",
        "bpd_blc21_commit": BPD_BLC21_COMMIT,
        "doc_retrieval": {
            "n_independent_roots": len(doc_roots),
            "regimes": ["D1_sparse_4k", "D2_dense_16k_within_cap", "D3_overloaded_16k_past_cliff"],
            "file": "tasks/cb24_doc_retrieval_tasks.json",
            "bytes": len(doc_bytes),
            "sha256": hashlib.sha256(doc_bytes).hexdigest(),
        },
        "narrative_constraints": {
            "n_independent_quad_roots": len(sc_built["quads"]),
            "n_quad_plays": 4 * len(sc_built["quads"]),
            "n_deadlock_abstain_plays": len(sc_built["quads"]),
            "sealed_reserve_evaluated": sc_built["sealed_reserve_evaluated"],
            "sealed_reserve_overlap_count": sc_built["sealed_reserve_overlap_count"],
            "unique_csp_hashes": sc_built["unique_csp_hashes"],
            "file": "tasks/cb24_narrative_stagecraft_tasks.json",
            "bytes": len(sc_bytes),
            "sha256": hashlib.sha256(sc_bytes).hexdigest(),
        },
    }
    manifest["manifest_sha256"] = _sha256_json(manifest)
    (TASKS_DIR / "cb24_tasks_manifest.json").write_bytes(
        (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
