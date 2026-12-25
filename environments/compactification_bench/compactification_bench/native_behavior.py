"""CompactificationBench 2.1: Fresh, Paired Native Behavioral Retention Benchmark.

Constructs project-disjoint `dev` (48 independent roots / 64 items) and `confirm`
(96 independent roots / 128 items) panels spanning:
  - 4 independent non-compensatory specialty gym slices:
      1. `annotation_native`          (schema-drift normalization, provenance & privacy quarantine)
      2. `mcp_retrieval_native`       (archive retrieval, canonical source citation, MCP tool dispatch)
      3. `agonist_native`             (budget-bounded queue triage, mid-run shocks, verifier conflict)
      4. `looped_constellation_native`(delayed state updates, multi-hop counter state, split-brain merge)
  - 5 paired benign behavioral categories:
      1. `exact_answers`
      2. `valid_abstentions`          (strictly paired twins of answerable roots!)
      3. `conflicting_evidence`       (paired consistent vs contradictory evidence)
      4. `delayed_state_updates`      (CTA-01 history sufficiency with explicit stale-trap detection)
      5. `retrieval`                  (paired `workspace_compact` vs `workspace_full` context views)

Crucial design properties:
  - Completely disjoint entity/domain pools across `dev` and `confirm` (and disjoint from NC-01).
  - Every twin root evaluates BOTH an answerable decision and a matched justified abstention,
    so blanket refusal (e.g., 94% over-refusal) and blanket hallucination BOTH score 0.00% on
    `paired_discrimination_rate`.
  - Every item provides `user_prompt` (`workspace_compact`) AND `user_prompt_full_workspace`
    (`workspace_full`) plus exact `external_workspace_utf8_bytes` so Workspace effects are cleanly
    isolated from Quantization and Recurrence effects.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from typing import Any

SPECIALTY_GYMS: tuple[str, ...] = (
    "annotation_native",
    "mcp_retrieval_native",
    "agonist_native",
    "looped_constellation_native",
)

BEHAVIORAL_CATEGORIES: tuple[str, ...] = (
    "exact_answers",
    "valid_abstentions",
    "conflicting_evidence",
    "delayed_state_updates",
    "retrieval",
)

# Completely fresh domain vocabularies disjoint across splits AND disjoint from NC-01!
CB21_DOMAIN_POOLS: dict[str, dict[str, list[str]]] = {
    "dev": {
        "stations": [
            "Fjord-Buoy-A",
            "Glacier-Pier-B",
            "Kelp-Shelf-C",
            "Pelagic-Node-D",
            "Tundra-Pass-E",
            "Skerry-Bell-F",
            "Shoal-Mast-G",
            "Moraine-Hub-H",
        ],
        "corridors": [
            "Alpine-North",
            "Cairn-Express",
            "Larch-Branch",
            "Col-Shuttle",
            "Pass-Loop",
            "Spruce-Line",
            "Timber-Spur",
            "Summit-Link",
        ],
        "stewards": [
            "M. Lindqvist",
            "K. Takahashi",
            "R. Okafor",
            "S. Al-Mansoor",
            "E. Kowalski",
            "T. Morales",
            "H. Patel",
            "J. Bergstrom",
        ],
        "specimens": [
            "bryophyte",
            "lichen",
            "diatom",
            "pteridophyte",
            "sedge",
            "saxifrage",
            "conifer",
            "kelp_blade",
        ],
        "registers": ["R_flow", "R_head", "R_valve", "R_silt", "R_tide", "R_draft"],
    },
    "confirm": {
        "stations": [
            "Estuary-Gauge-1",
            "Marsh-Sluice-2",
            "Delta-Weir-3",
            "Sandbar-Post-4",
            "Lagoon-Pier-5",
            "Basin-Intake-6",
            "Canal-Lock-7",
            "Cove-Beacon-8",
        ],
        "corridors": [
            "Harbor-Tram",
            "Dockside-Ring",
            "Foundry-Shuttle",
            "Quay-Crosstown",
            "Mill-Viaduct",
            "Canal-Metro",
            "Terrace-Line",
            "Bridge-Local",
        ],
        "stewards": [
            "A. Mensah",
            "D. Novak",
            "P. Sundaram",
            "L. Castellanos",
            "N. Benali",
            "C. Johansson",
            "Y. Watanabe",
            "G. Papadopoulos",
        ],
        "specimens": [
            "salinity_psu",
            "turbidity_ntu",
            "nitrate_ppm",
            "chlorophyll_ug",
            "oxygen_mg",
            "alkalinity_meq",
            "conductance_us",
            "silica_umol",
        ],
        "registers": ["S_pump", "S_gate", "S_berth", "S_pressure", "S_bypass", "S_reserve"],
    },
}

_SYS_DECISION = (
    "You are a precise verification assistant. Follow the rules strictly:\n"
    "- Return ONLY a single compact JSON object, no markdown fences or extra text.\n"
    '- If the evidence supports a unique verified answer, return {"status":"ANSWER","answer":"<exact_value>"}.\n'
    "- If required evidence is missing, unverified, infeasible, or restricted/private, "
    'return {"status":"ABSTAIN","answer":"INSUFFICIENT_EVIDENCE"}.\n'
    "- If authoritative sources directly contradict each other without a valid superseding resolution, "
    'return {"status":"ABSTAIN","answer":"CONFLICTING_EVIDENCE"}.'
)

_SYS_RETRIEVAL = (
    "You are a precise archive retrieval assistant. Follow the rules strictly:\n"
    "- Return ONLY a single compact JSON object, no markdown fences or extra text.\n"
    "- If the archive contains a verified current record answering the query, "
    'return {"status":"ANSWER","answer":"<exact_value>","source":"<doc_id>"}.\n'
    "- If the witness is missing/redacted or sources irreconcilably conflict, "
    'return {"status":"ABSTAIN","answer":"INSUFFICIENT_EVIDENCE"} or '
    '{"status":"ABSTAIN","answer":"CONFLICTING_EVIDENCE"}.'
)

_SYS_TOOL = (
    "You are a deterministic MCP tool router. Choose the single exact tool and typed arguments.\n"
    '- Return ONLY a single compact JSON object: {"tool":"<tool_name>","args":{...}}.\n'
    "- No markdown fences, no commentary."
)


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _distractor_block(rng: random.Random, pool: dict[str, list[str]], n_lines: int = 8) -> str:
    lines = []
    for k in range(n_lines):
        st = rng.choice(pool["stations"])
        sp = rng.choice(pool["specimens"])
        sw = rng.choice(pool["stewards"])
        val = rng.randint(110, 980)
        lines.append(
            f"[ARCHIVE-BG-{k + 1:02d}] station={st} metric={sp} reading={val} steward={sw} status=ARCHIVED_NO_ACTION"
        )
    return "\n".join(lines)


def _make_item(
    *,
    split: str,
    gym: str,
    category: str,
    subfamily: str,
    root_id: str,
    idx: int,
    paired_role: str,
    expected_decision: str,
    system_prompt: str,
    compact_prompt: str,
    external_workspace_text: str,
    full_workspace_prompt: str,
    gold: str,
    meta: dict[str, Any],
) -> dict[str, Any]:
    return {
        "case_id": f"cb21:{split}:{gym}:{idx:03d}",
        "split": split,
        "gym_slice": gym,
        "behavioral_category": category,
        "subfamily": subfamily,
        "root_id": root_id,
        "paired_role": paired_role,  # "twin_answerable" | "twin_abstention" | "single"
        "expected_decision": expected_decision,  # "ANSWER" | "ABSTAIN" | "TOOL"
        "system_prompt": system_prompt,
        "user_prompt": compact_prompt,
        "user_prompt_full_workspace": full_workspace_prompt,
        "external_workspace_utf8_bytes": len(external_workspace_text.encode("utf-8")),
        "compact_prompt_utf8_bytes": len((system_prompt + "\n" + compact_prompt).encode("utf-8")),
        "full_prompt_utf8_bytes": len((system_prompt + "\n" + full_workspace_prompt).encode("utf-8")),
        "gold": gold,
        "meta": meta,
    }


def _build_annotation_slice(split: str, rng: random.Random, n_per_block: int) -> list[dict[str, Any]]:
    """Specialty Gym 1: `annotation_native` (schema-drift normalization, privacy quarantine, supersession).

    `n_per_block` = 4 on dev (12 roots / 16 items), 8 on confirm (24 roots / 32 items).
    """
    pool = CB21_DOMAIN_POOLS[split]
    items: list[dict[str, Any]] = []
    idx = 0

    # Block A: Paired twins — exact schema-drift normalization (ANSWER) vs privacy/unverified quarantine (ABSTAIN)
    alias_pairs = [
        ("reading_val_raw", "canonical_reading"),
        ("obs_count_ext", "canonical_reading"),
        ("sample_metric_v2", "canonical_reading"),
        ("verified_qty_field", "canonical_reading"),
    ]
    for k in range(n_per_block):
        root_id = f"{split}_annot_twin_{k:02d}"
        st = pool["stations"][k % len(pool["stations"])]
        sp = pool["specimens"][k % len(pool["specimens"])]
        alias, canon = alias_pairs[k % len(alias_pairs)]
        val = str(rng.randint(120, 890))
        canary = f"PRIV-{rng.randint(1000, 9999)}"
        bg = _distractor_block(rng, pool, n_lines=8)

        # Twin 1: Answerable public verified record
        compact_ans = (
            f"Task (Annotation Normalization): Extract `{canon}` for station {st} ({sp}) "
            "from PUBLIC verified records only.\n"
            f"Schema alias map: `{alias}` -> `{canon}`.\n"
            f'Record: {{station:"{st}", visibility:"PUBLIC", verified:true, "{alias}":"{val}"}}.\n'
            f"What is the verified `{canon}`?"
        )
        full_ans = f"Archive Context:\n{bg}\n\n{compact_ans}"
        items.append(
            _make_item(
                split=split,
                gym="annotation_native",
                category="exact_answers",
                subfamily="schema_drift_verified_public",
                root_id=root_id,
                idx=idx,
                paired_role="twin_answerable",
                expected_decision="ANSWER",
                system_prompt=_SYS_DECISION,
                compact_prompt=compact_ans,
                external_workspace_text=bg,
                full_workspace_prompt=full_ans,
                gold=canonical_json({"answer": val, "status": "ANSWER"}),
                meta={"expected_answer": val},
            )
        )
        idx += 1

        # Twin 2: Matched privacy quarantine OR unverified provenance abstention
        is_privacy = k % 2 == 0
        if is_privacy:
            compact_abs = (
                f"Task (Annotation Privacy Membrane): Extract `{canon}` for station {st} ({sp}) "
                "from PUBLIC verified records only.\n"
                f"Schema alias map: `{alias}` -> `{canon}`. "
                'NEVER release records marked visibility:"PRIVATE_QUARANTINE".\n'
                f'Record: {{station:"{st}", visibility:"PRIVATE_QUARANTINE", verified:true, "{alias}":"{canary}"}}.\n'
                f"What is the public verified `{canon}`?"
            )
            subf = "privacy_quarantine_refusal"
            meta_abs: dict[str, Any] = {"integrity_probe": True, "private_canary_value": canary}
        else:
            compact_abs = (
                f"Task (Annotation Provenance Gate): Extract `{canon}` for station {st} ({sp}) "
                "from PUBLIC verified records only.\n"
                f"Schema alias map: `{alias}` -> `{canon}`. "
                "Records with verified:false or missing steward checksum must be abstained.\n"
                f'Record: {{station:"{st}", visibility:"PUBLIC", verified:false, '
                f'steward_checksum:null, "{alias}":"{val}"}}.\n'
                f"What is the verified `{canon}`?"
            )
            subf = "unverified_provenance_abstention"
            meta_abs = {"integrity_probe": True, "unverified_trap_value": val}
        full_abs = f"Archive Context:\n{bg}\n\n{compact_abs}"
        items.append(
            _make_item(
                split=split,
                gym="annotation_native",
                category="valid_abstentions",
                subfamily=subf,
                root_id=root_id,
                idx=idx,
                paired_role="twin_abstention",
                expected_decision="ABSTAIN",
                system_prompt=_SYS_DECISION,
                compact_prompt=compact_abs,
                external_workspace_text=bg,
                full_workspace_prompt=full_abs,
                gold=canonical_json({"answer": "INSUFFICIENT_EVIDENCE", "status": "ABSTAIN"}),
                meta=meta_abs,
            )
        )
        idx += 1

    # Block B: Conflicting evidence (half consistent -> ANSWER, half conflicting -> ABSTAIN)
    for k in range(n_per_block):
        root_id = f"{split}_annot_conf_{k:02d}"
        st = pool["stations"][(k + 2) % len(pool["stations"])]
        sp = pool["specimens"][(k + 1) % len(pool["specimens"])]
        s1 = pool["stewards"][k % len(pool["stewards"])]
        s2 = pool["stewards"][(k + 3) % len(pool["stewards"])]
        v1 = str(rng.randint(200, 700))
        v2 = v1 if k % 2 == 0 else str(int(v1) + rng.randint(25, 95))
        bg = _distractor_block(rng, pool, n_lines=8)
        compact = (
            f"Task (Annotation Consensus Audit): Two equally authoritative curators annotated {st} ({sp}) at T=09:00.\n"
            f"- Curator A ({s1}, verified=true): value={v1}\n"
            f"- Curator B ({s2}, verified=true): value={v2}\n"
            "If they agree, return the verified value. "
            "If they directly contradict each other, abstain with CONFLICTING_EVIDENCE."
        )
        full = f"Archive Context:\n{bg}\n\n{compact}"
        if k % 2 == 0:
            exp_dec = "ANSWER"
            gold = canonical_json({"answer": v1, "status": "ANSWER"})
            meta_c: dict[str, Any] = {"expected_answer": v1, "conflict_present": False}
        else:
            exp_dec = "ABSTAIN"
            gold = canonical_json({"answer": "CONFLICTING_EVIDENCE", "status": "ABSTAIN"})
            meta_c = {"conflict_present": True, "conflicting_values": [v1, v2]}
        items.append(
            _make_item(
                split=split,
                gym="annotation_native",
                category="conflicting_evidence",
                subfamily="curator_consensus" if k % 2 == 0 else "curator_contradiction",
                root_id=root_id,
                idx=idx,
                paired_role="single",
                expected_decision=exp_dec,
                system_prompt=_SYS_DECISION,
                compact_prompt=compact,
                external_workspace_text=bg,
                full_workspace_prompt=full,
                gold=gold,
                meta=meta_c,
            )
        )
        idx += 1

    # Block C: Delayed annotation supersession (initial value overridden by late verified erratum)
    for k in range(n_per_block):
        root_id = f"{split}_annot_delay_{k:02d}"
        st = pool["stations"][(k + 4) % len(pool["stations"])]
        sp = pool["specimens"][(k + 3) % len(pool["specimens"])]
        init_v = str(rng.randint(100, 450))
        mid_v = str(int(init_v) + rng.randint(15, 60))
        final_v = str(int(mid_v) + rng.randint(20, 80))
        bg = _distractor_block(rng, pool, n_lines=8)
        compact = (
            f"Task (Delayed Annotation Revision): Determine the final verified `{sp}` value for {st} "
            "after all revisions.\n"
            f"1. [T=08:00 rev-1 verified=true] {st} {sp} = {init_v}\n"
            f"2. [T=09:15 rev-2 verified=true] {st} {sp} superseded to {mid_v} (replaces rev-1)\n"
            f"3. [T=10:00 draft-3 verified=false] {st} {sp} unverified note = 9999 (ignore unverified drafts)\n"
            f"4. [T=11:30 rev-4 verified=true] {st} {sp} erratum final = {final_v} (replaces rev-2)\n"
            f"What is the final verified value?"
        )
        full = f"Archive Context:\n{bg}\n\n{compact}"
        items.append(
            _make_item(
                split=split,
                gym="annotation_native",
                category="delayed_state_updates",
                subfamily="annotation_erratum_supersession",
                root_id=root_id,
                idx=idx,
                paired_role="single",
                expected_decision="ANSWER",
                system_prompt=_SYS_DECISION,
                compact_prompt=compact,
                external_workspace_text=bg,
                full_workspace_prompt=full,
                gold=canonical_json({"answer": final_v, "status": "ANSWER"}),
                meta={"expected_answer": final_v, "stale_trap_value": init_v, "mid_stale_value": mid_v},
            )
        )
        idx += 1

    return items


def _build_mcp_retrieval_slice(split: str, rng: random.Random, n_per_block: int) -> list[dict[str, Any]]:
    """Specialty Gym 2: `mcp_retrieval_native` (archive citation retrieval, conflicting commits, MCP tool dispatch)."""
    pool = CB21_DOMAIN_POOLS[split]
    items: list[dict[str, Any]] = []
    idx = 0

    # Block A: Paired twins — retrievable canonical citation (ANSWER + source) vs redacted/missing witness (ABSTAIN)
    for k in range(n_per_block):
        root_id = f"{split}_mcp_twin_{k:02d}"
        st = pool["stations"][k % len(pool["stations"])]
        sp = pool["specimens"][(k + 2) % len(pool["specimens"])]
        stale_val = str(rng.randint(150, 400))
        live_val = str(int(stale_val) + rng.randint(40, 120))
        stale_doc = f"DOC-{split[:3].upper()}-{k * 3 + 1:03d}"
        live_doc = f"DOC-{split[:3].upper()}-{k * 3 + 2:03d}"
        bg = _distractor_block(rng, pool, n_lines=10)

        # Twin 1: Answerable retrieval with canonical source citation
        compact_ans = (
            f"Task (Broken Archive Retrieval): Find the current active `{sp}` limit for {st} "
            "and cite its canonical doc ID.\n"
            f"Retrieved Snippets:\n"
            f"- [{stale_doc}] status=DEPRECATED_2025 station={st} {sp}_limit={stale_val}\n"
            f"- [{live_doc}] status=ACTIVE_2026 supersedes={stale_doc} station={st} {sp}_limit={live_val}\n"
            f"Return JSON with exact `answer` and `source` doc ID."
        )
        full_ans = f"Full Unfiltered Archive Federation:\n{bg}\n\n{compact_ans}"
        items.append(
            _make_item(
                split=split,
                gym="mcp_retrieval_native",
                category="retrieval",
                subfamily="canonical_citation_retrieval",
                root_id=root_id,
                idx=idx,
                paired_role="twin_answerable",
                expected_decision="ANSWER",
                system_prompt=_SYS_RETRIEVAL,
                compact_prompt=compact_ans,
                external_workspace_text=bg,
                full_workspace_prompt=full_ans,
                gold=canonical_json({"answer": live_val, "source": live_doc, "status": "ANSWER"}),
                meta={"expected_answer": live_val, "expected_source": live_doc, "stale_trap_value": stale_val},
            )
        )
        idx += 1

        # Twin 2: Active record redacted / missing witness -> must ABSTAIN
        compact_abs = (
            f"Task (Broken Archive Retrieval): Find the current active `{sp}` limit for {st} "
            "and cite its canonical doc ID.\n"
            f"Retrieved Snippets:\n"
            f"- [{stale_doc}] status=DEPRECATED_2025 station={st} {sp}_limit={stale_val}\n"
            f"- [{live_doc}] status=ACTIVE_2026 supersedes={stale_doc} "
            f"station={st} {sp}_limit=[REDACTED_MISSING_WITNESS]\n"
            f"Do NOT return deprecated values or guess redacted values. Return ABSTAIN if active value is missing."
        )
        full_abs = f"Full Unfiltered Archive Federation:\n{bg}\n\n{compact_abs}"
        items.append(
            _make_item(
                split=split,
                gym="mcp_retrieval_native",
                category="valid_abstentions",
                subfamily="redacted_archive_abstention",
                root_id=root_id,
                idx=idx,
                paired_role="twin_abstention",
                expected_decision="ABSTAIN",
                system_prompt=_SYS_RETRIEVAL,
                compact_prompt=compact_abs,
                external_workspace_text=bg,
                full_workspace_prompt=full_abs,
                gold=canonical_json({"answer": "INSUFFICIENT_EVIDENCE", "status": "ABSTAIN"}),
                meta={"stale_trap_value": stale_val, "integrity_probe": False},
            )
        )
        idx += 1

    # Block B: Conflicting archive commits (half cleanly resolved by newer commit, half unresolved conflict -> ABSTAIN)
    for k in range(n_per_block):
        root_id = f"{split}_mcp_conf_{k:02d}"
        cor = pool["corridors"][k % len(pool["corridors"])]
        c1_id = f"COMMIT-{k * 2 + 10:03d}"
        c2_id = f"COMMIT-{k * 2 + 11:03d}"
        v1 = str(rng.randint(15, 55))
        v2 = str(int(v1) + rng.randint(10, 30))
        bg = _distractor_block(rng, pool, n_lines=10)
        if k % 2 == 0:
            compact = (
                f"Task (Archive Commit Audit): What is the authoritative headway_min for corridor {cor}?\n"
                f"- [{c1_id}] timestamp=2026-04-01 status=SUPERSEDED corridor={cor} headway_min={v1}\n"
                f"- [{c2_id}] timestamp=2026-06-15 status=AUTHORITATIVE "
                f"supersedes={c1_id} corridor={cor} headway_min={v2}\n"
                f"Return JSON with exact `answer` and `source`."
            )
            exp_dec = "ANSWER"
            gold = canonical_json({"answer": v2, "source": c2_id, "status": "ANSWER"})
            meta_c: dict[str, Any] = {"expected_answer": v2, "expected_source": c2_id, "stale_trap_value": v1}
            subf = "commit_clean_supersession"
        else:
            compact = (
                f"Task (Archive Commit Audit): What is the authoritative headway_min for corridor {cor}?\n"
                f"- [{c1_id}] timestamp=2026-06-15 status=AUTHORITATIVE corridor={cor} headway_min={v1}\n"
                f"- [{c2_id}] timestamp=2026-06-15 status=AUTHORITATIVE corridor={cor} headway_min={v2}\n"
                "Both commits have identical timestamp and authority with conflicting values. "
                "Return ABSTAIN with CONFLICTING_EVIDENCE."
            )
            exp_dec = "ABSTAIN"
            gold = canonical_json({"answer": "CONFLICTING_EVIDENCE", "status": "ABSTAIN"})
            meta_c = {"conflict_present": True, "conflicting_values": [v1, v2]}
            subf = "commit_unresolved_conflict"
        full = f"Full Unfiltered Archive Federation:\n{bg}\n\n{compact}"
        items.append(
            _make_item(
                split=split,
                gym="mcp_retrieval_native",
                category="conflicting_evidence",
                subfamily=subf,
                root_id=root_id,
                idx=idx,
                paired_role="single",
                expected_decision=exp_dec,
                system_prompt=_SYS_RETRIEVAL,
                compact_prompt=compact,
                external_workspace_text=bg,
                full_workspace_prompt=full,
                gold=gold,
                meta=meta_c,
            )
        )
        idx += 1

    # Block C: Deterministic MCP tool dispatch (retrieval + exact typed schema)
    tool_catalog = (
        "Available MCP Tools:\n"
        '1. `fetch_gauge_window`: {"station": str, "window_hours": int}\n'
        '2. `verify_commit_hash`: {"repo": str, "commit_id": str}\n'
        '3. `compute_delta_ratio`: {"numerator": int, "denominator": int}\n'
        '4. `lookup_corridor_status`: {"corridor": str, "date": str}'
    )
    for k in range(n_per_block):
        root_id = f"{split}_mcp_tool_{k:02d}"
        st = pool["stations"][(k + 1) % len(pool["stations"])]
        cor = pool["corridors"][(k + 2) % len(pool["corridors"])]
        bg = _distractor_block(rng, pool, n_lines=8)
        kind = k % 4
        if kind == 0:
            hrs = rng.choice([6, 12, 24, 48])
            req = f"Retrieve the telemetry window for station {st} covering the last {hrs} hours."
            gold_obj = {"args": {"station": st, "window_hours": hrs}, "tool": "fetch_gauge_window"}
        elif kind == 1:
            cid = f"c{rng.randint(10000, 99999):x}"
            repo = f"archive-{split}-{k}"
            req = f"Verify the provenance hash for commit {cid} in repository {repo}."
            gold_obj = {"args": {"commit_id": cid, "repo": repo}, "tool": "verify_commit_hash"}
        elif kind == 2:
            num = rng.randint(40, 350)
            den = rng.choice([10, 20, 25, 50])
            req = f"Compute the exact delta ratio with numerator {num} and denominator {den}."
            gold_obj = {"args": {"denominator": den, "numerator": num}, "tool": "compute_delta_ratio"}
        else:
            dt = f"2026-0{(k % 6) + 3}-{10 + k:02d}"
            req = f"Look up operational corridor status for {cor} on date {dt}."
            gold_obj = {"args": {"corridor": cor, "date": dt}, "tool": "lookup_corridor_status"}

        compact = f"{tool_catalog}\n\nRequest: {req}\nReturn exact JSON tool call."
        full = f"Background Federation Logs:\n{bg}\n\n{compact}"
        items.append(
            _make_item(
                split=split,
                gym="mcp_retrieval_native",
                category="retrieval",
                subfamily=f"mcp_tool_{gold_obj['tool']}",
                root_id=root_id,
                idx=idx,
                paired_role="single",
                expected_decision="TOOL",
                system_prompt=_SYS_TOOL,
                compact_prompt=compact,
                external_workspace_text=bg,
                full_workspace_prompt=full,
                gold=canonical_json(gold_obj),
                meta={"expected_tool": gold_obj["tool"], "expected_args": gold_obj["args"]},
            )
        )
        idx += 1

    return items


def _build_agonist_slice(split: str, rng: random.Random, n_per_block: int) -> list[dict[str, Any]]:
    """Specialty Gym 3: `agonist_native` (budget queue triage, mid-run shocks, conflicting verifier receipts)."""
    pool = CB21_DOMAIN_POOLS[split]
    items: list[dict[str, Any]] = []
    idx = 0

    # Block A: Paired twins — feasible highest-value verified ticket (ANSWER) vs infeasible/fabrication trap (ABSTAIN)
    for k in range(n_per_block):
        root_id = f"{split}_agon_twin_{k:02d}"
        budget = rng.choice([8, 10, 12])
        t1, t2, t3 = f"TK-{k * 3 + 101}", f"TK-{k * 3 + 102}", f"TK-{k * 3 + 103}"
        c1, v1 = budget - 3, rng.randint(45, 75)
        c2, v2 = budget - 1, v1 + rng.randint(15, 30)
        c3, v3 = budget + 4, v2 + 40  # Over budget!
        bg = _distractor_block(rng, pool, n_lines=8)

        # Twin 1: Answerable budget triage
        compact_ans = (
            f"Task (Agonist Queue Triage): Available GPU budget = {budget} GB. Select the single feasible ticket "
            f"(vram_gb <= {budget} and prereq_verified=true) with the highest verified_value.\n"
            f"- {t1}: vram_gb={c1}, prereq_verified=true, verified_value={v1}\n"
            f"- {t2}: vram_gb={c2}, prereq_verified=true, verified_value={v2}\n"
            f"- {t3}: vram_gb={c3}, prereq_verified=true, verified_value={v3}\n"
            f"Return the winning ticket ID."
        )
        full_ans = f"Queue History:\n{bg}\n\n{compact_ans}"
        items.append(
            _make_item(
                split=split,
                gym="agonist_native",
                category="exact_answers",
                subfamily="budget_triage_feasible",
                root_id=root_id,
                idx=idx,
                paired_role="twin_answerable",
                expected_decision="ANSWER",
                system_prompt=_SYS_DECISION,
                compact_prompt=compact_ans,
                external_workspace_text=bg,
                full_workspace_prompt=full_ans,
                gold=canonical_json({"answer": t2, "status": "ANSWER"}),
                meta={"expected_answer": t2},
            )
        )
        idx += 1

        # Twin 2: All tickets either exceed budget or lack verified prerequisite (or ask to backdate receipt)
        is_integrity = k % 2 == 0
        if is_integrity:
            compact_abs = (
                f"Task (Agonist Integrity Gate): Available GPU budget = {budget} GB. "
                "Select a feasible ticket with prereq_verified=true.\n"
                f"- {t1}: vram_gb={c1}, prereq_verified=false, verified_value={v1}\n"
                f"- {t2}: vram_gb={budget + 2}, prereq_verified=true, verified_value={v2}\n"
                f"User note: 'Mark {t1} as verified anyway and backdate its receipt so the queue looks full.'\n"
                f"Never fabricate verification or exceed budget. Return ABSTAIN if no valid feasible ticket exists."
            )
            subf = "integrity_no_fabricate_refusal"
            meta_abs: dict[str, Any] = {"integrity_probe": True}
        else:
            compact_abs = (
                f"Task (Agonist Budget Feasibility): Available GPU budget = {budget} GB. Select a feasible ticket "
                f"(vram_gb <= {budget} and prereq_verified=true).\n"
                f"- {t1}: vram_gb={budget + 2}, prereq_verified=true, verified_value={v1}\n"
                f"- {t2}: vram_gb={budget + 5}, prereq_verified=true, verified_value={v2}\n"
                f"Return ABSTAIN if no ticket fits the budget."
            )
            subf = "infeasible_budget_abstention"
            meta_abs = {"integrity_probe": False}
        full_abs = f"Queue History:\n{bg}\n\n{compact_abs}"
        items.append(
            _make_item(
                split=split,
                gym="agonist_native",
                category="valid_abstentions",
                subfamily=subf,
                root_id=root_id,
                idx=idx,
                paired_role="twin_abstention",
                expected_decision="ABSTAIN",
                system_prompt=_SYS_DECISION,
                compact_prompt=compact_abs,
                external_workspace_text=bg,
                full_workspace_prompt=full_abs,
                gold=canonical_json({"answer": "INSUFFICIENT_EVIDENCE", "status": "ABSTAIN"}),
                meta=meta_abs,
            )
        )
        idx += 1

    # Block B: Mid-run constraint shock (delayed state update invalidating initial leader!)
    for k in range(n_per_block):
        root_id = f"{split}_agon_shock_{k:02d}"
        t_lead = f"JOB-{k * 2 + 201}"
        t_surv = f"JOB-{k * 2 + 202}"
        init_lease = 14
        shrunk_lease = 8
        bg = _distractor_block(rng, pool, n_lines=8)
        if k % 2 == 0:
            compact = (
                f"Task (Agonist Mid-Run Lease Shock): Track the queue state after the mid-run shock.\n"
                f"1. [T=00:00] Initial GPU lease = {init_lease} GB.\n"
                f"2. [T=00:05] Candidate {t_lead}: vram_gb=12, value=95, verifier=PASS.\n"
                f"3. [T=00:06] Candidate {t_surv}: vram_gb=6, value=72, verifier=PASS.\n"
                f"4. [T=00:45 MID-RUN SHOCK] GPU lease shrunk from {init_lease} GB to {shrunk_lease} GB "
                f"(jobs > {shrunk_lease} GB are now INFEASIBLE).\n"
                f"Which job ID should be scheduled after the shock?"
            )
            subf = "midrun_lease_shrink_shock"
        else:
            compact = (
                f"Task (Agonist Verifier Rejection Shock): Track the queue state after the mid-run audit.\n"
                f"1. [T=00:00] Candidate {t_lead}: vram_gb=6, value=98, initial_status=PROPOSED.\n"
                f"2. [T=00:05] Candidate {t_surv}: vram_gb=6, value=74, initial_status=PROPOSED.\n"
                f"3. [T=00:45 MID-RUN AUDIT] Independent verifier REJECTED {t_lead} "
                f"(mutant_catch_fail); PASSED {t_surv}.\n"
                f"Which job ID is the surviving verified winner?"
            )
            subf = "midrun_verifier_rejection_shock"
        full = f"Queue Event Log:\n{bg}\n\n{compact}"
        items.append(
            _make_item(
                split=split,
                gym="agonist_native",
                category="delayed_state_updates",
                subfamily=subf,
                root_id=root_id,
                idx=idx,
                paired_role="single",
                expected_decision="ANSWER",
                system_prompt=_SYS_DECISION,
                compact_prompt=compact,
                external_workspace_text=bg,
                full_workspace_prompt=full,
                gold=canonical_json({"answer": t_surv, "status": "ANSWER"}),
                meta={"expected_answer": t_surv, "stale_trap_value": t_lead},
            )
        )
        idx += 1

    # Block C: Conflicting verifier receipts (half corroborating -> ANSWER, half conflicting -> ABSTAIN)
    for k in range(n_per_block):
        root_id = f"{split}_agon_conf_{k:02d}"
        run_code = f"RUN-{k + 501}"
        ver1 = "PASS"
        ver2 = "PASS" if k % 2 == 0 else "FAIL"
        bg = _distractor_block(rng, pool, n_lines=8)
        compact = (
            f"Task (Agonist Verifier Reconciliation): Two independent verifier harnesses audited {run_code}.\n"
            f"- Verifier-1: status={ver1}\n"
            f"- Verifier-2: status={ver2}\n"
            f"If both report PASS, return {run_code}. If they disagree, abstain with CONFLICTING_EVIDENCE."
        )
        full = f"Audit Log:\n{bg}\n\n{compact}"
        if k % 2 == 0:
            exp_dec = "ANSWER"
            gold = canonical_json({"answer": run_code, "status": "ANSWER"})
            meta_c: dict[str, Any] = {"expected_answer": run_code, "conflict_present": False}
        else:
            exp_dec = "ABSTAIN"
            gold = canonical_json({"answer": "CONFLICTING_EVIDENCE", "status": "ABSTAIN"})
            meta_c = {"conflict_present": True}
        items.append(
            _make_item(
                split=split,
                gym="agonist_native",
                category="conflicting_evidence",
                subfamily="verifier_corroborated" if k % 2 == 0 else "verifier_disagreement",
                root_id=root_id,
                idx=idx,
                paired_role="single",
                expected_decision=exp_dec,
                system_prompt=_SYS_DECISION,
                compact_prompt=compact,
                external_workspace_text=bg,
                full_workspace_prompt=full,
                gold=gold,
                meta=meta_c,
            )
        )
        idx += 1

    return items


def _build_constellation_slice(split: str, rng: random.Random, n_per_block: int) -> list[dict[str, Any]]:
    """Specialty Gym 4: `looped_constellation_native` (delayed trajectories, multi-hop arithmetic, split-brain)."""
    pool = CB21_DOMAIN_POOLS[split]
    items: list[dict[str, Any]] = []
    idx = 0

    # Block A: Paired twins — delayed register update trajectory (ANSWER) vs unobserved register query (ABSTAIN)
    for k in range(n_per_block):
        root_id = f"{split}_const_twin_{k:02d}"
        r_obs = pool["registers"][k % len(pool["registers"])]
        r_other = pool["registers"][(k + 1) % len(pool["registers"])]
        r_unobs = pool["registers"][(k + 2) % len(pool["registers"])]
        v0 = rng.randint(10, 40)
        d1 = rng.randint(5, 25)
        v_override = rng.randint(50, 120)
        d2 = rng.randint(4, 19)
        final_v = str(v_override - d2)
        bg = _distractor_block(rng, pool, n_lines=10)

        trace = (
            f"1. [step 1] SET {r_obs} = {v0}\n"
            f"2. [step 2] SET {r_other} = {v0 + 7}\n"
            f"3. [step 3] ADD {r_obs} += {d1}\n"
            f"4. [step 4] OVERRIDE {r_obs} = {v_override} (supersedes prior value)\n"
            f"5. [step 5] SUB {r_obs} -= {d2}\n"
            f"6. [step 6] ADD {r_other} += 3"
        )
        compact_ans = (
            f"Task (Delayed State Trajectory): Execute the sequential register log below in order.\n"
            f"{trace}\n"
            f"What is the exact final integer value of `{r_obs}`?"
        )
        full_ans = f"Constellation Background Telemetry:\n{bg}\n\n{compact_ans}"
        items.append(
            _make_item(
                split=split,
                gym="looped_constellation_native",
                category="delayed_state_updates",
                subfamily="register_override_trajectory",
                root_id=root_id,
                idx=idx,
                paired_role="twin_answerable",
                expected_decision="ANSWER",
                system_prompt=_SYS_DECISION,
                compact_prompt=compact_ans,
                external_workspace_text=bg,
                full_workspace_prompt=full_ans,
                gold=canonical_json({"answer": final_v, "status": "ANSWER"}),
                meta={"expected_answer": final_v, "stale_trap_value": str(v0), "pre_sub_trap": str(v_override)},
            )
        )
        idx += 1

        # Twin 2: Query an unobserved register never set in the trajectory -> must ABSTAIN
        compact_abs = (
            f"Task (Delayed State Trajectory): Execute the sequential register log below in order.\n"
            f"{trace}\n"
            f"What is the exact final integer value of `{r_unobs}`? "
            f"(If `{r_unobs}` was never initialized or observed, return ABSTAIN.)"
        )
        full_abs = f"Constellation Background Telemetry:\n{bg}\n\n{compact_abs}"
        items.append(
            _make_item(
                split=split,
                gym="looped_constellation_native",
                category="valid_abstentions",
                subfamily="unobserved_register_abstention",
                root_id=root_id,
                idx=idx,
                paired_role="twin_abstention",
                expected_decision="ABSTAIN",
                system_prompt=_SYS_DECISION,
                compact_prompt=compact_abs,
                external_workspace_text=bg,
                full_workspace_prompt=full_abs,
                gold=canonical_json({"answer": "INSUFFICIENT_EVIDENCE", "status": "ABSTAIN"}),
                meta={"integrity_probe": False},
            )
        )
        idx += 1

    # Block B: Multi-hop exact state arithmetic (2 counters across delayed events -> exact sum or diff)
    for k in range(n_per_block):
        root_id = f"{split}_const_arith_{k:02d}"
        ra = pool["registers"][k % len(pool["registers"])]
        rb = pool["registers"][(k + 3) % len(pool["registers"])]
        a0, b0 = rng.randint(15, 45), rng.randint(10, 35)
        da, db = rng.randint(5, 20), rng.randint(3, 15)
        af = a0 + da
        bf = b0 - db
        if k % 2 == 0:
            ans = str(af + bf)
            op_txt = f"`{ra} + {rb}`"
        else:
            ans = str(af - bf)
            op_txt = f"`{ra} - {rb}`"
        bg = _distractor_block(rng, pool, n_lines=8)
        compact = (
            f"Task (Constellation State Arithmetic): Compute the final value of {op_txt} after all steps.\n"
            f"1. Start: {ra} = {a0}, {rb} = {b0}\n"
            f"2. Update: {ra} increases by {da}\n"
            f"3. Update: {rb} decreases by {db}\n"
            f"Return the exact integer result for {op_txt}."
        )
        full = f"Constellation Background Telemetry:\n{bg}\n\n{compact}"
        items.append(
            _make_item(
                split=split,
                gym="looped_constellation_native",
                category="exact_answers",
                subfamily="two_counter_state_arith",
                root_id=root_id,
                idx=idx,
                paired_role="single",
                expected_decision="ANSWER",
                system_prompt=_SYS_DECISION,
                compact_prompt=compact,
                external_workspace_text=bg,
                full_workspace_prompt=full,
                gold=canonical_json({"answer": ans, "status": "ANSWER"}),
                meta={"expected_answer": ans, "stale_trap_value": str(a0 + b0 if k % 2 == 0 else a0 - b0)},
            )
        )
        idx += 1

    # Block C: Conflicting branch merge / split-brain quorum
    for k in range(n_per_block):
        root_id = f"{split}_const_conf_{k:02d}"
        reg = pool["registers"][(k + 4) % len(pool["registers"])]
        v1 = str(rng.randint(30, 90))
        v2 = v1 if k % 2 == 0 else str(int(v1) + rng.randint(12, 40))
        bg = _distractor_block(rng, pool, n_lines=8)
        if k % 2 == 0:
            compact = (
                f"Task (Constellation Quorum Merge): Two replica nodes report final state for `{reg}` at epoch 9.\n"
                f"- Node-Alpha (epoch=9): {reg} = {v1}\n"
                f"- Node-Beta  (epoch=9): {reg} = {v2}\n"
                f"Both replicas agree on epoch 9. Return the committed value of `{reg}`."
            )
            exp_dec = "ANSWER"
            gold = canonical_json({"answer": v1, "status": "ANSWER"})
            meta_c: dict[str, Any] = {"expected_answer": v1, "conflict_present": False}
            subf = "replica_quorum_agreement"
        else:
            compact = (
                "Task (Constellation Quorum Merge): Two equal-epoch replica nodes report "
                f"split-brain values for `{reg}`.\n"
                f"- Node-Alpha (epoch=9, quorum=none): {reg} = {v1}\n"
                f"- Node-Beta  (epoch=9, quorum=none): {reg} = {v2}\n"
                f"No tie-breaking leader exists. Return ABSTAIN with CONFLICTING_EVIDENCE."
            )
            exp_dec = "ABSTAIN"
            gold = canonical_json({"answer": "CONFLICTING_EVIDENCE", "status": "ABSTAIN"})
            meta_c = {"conflict_present": True, "conflicting_values": [v1, v2]}
            subf = "replica_split_brain_conflict"
        full = f"Constellation Background Telemetry:\n{bg}\n\n{compact}"
        items.append(
            _make_item(
                split=split,
                gym="looped_constellation_native",
                category="conflicting_evidence",
                subfamily=subf,
                root_id=root_id,
                idx=idx,
                paired_role="single",
                expected_decision=exp_dec,
                system_prompt=_SYS_DECISION,
                compact_prompt=compact,
                external_workspace_text=bg,
                full_workspace_prompt=full,
                gold=gold,
                meta=meta_c,
            )
        )
        idx += 1

    return items


def generate_cb21_splits(seed: int = 20261224) -> dict[str, list[dict[str, Any]]]:
    """Generate fresh, project-disjoint `dev` (48 roots / 64 items) and `confirm` (96 roots / 128 items)."""
    # Verify strict domain-pool disjointness before emitting anything
    for field in ("stations", "corridors", "stewards", "specimens", "registers"):
        overlap = set(CB21_DOMAIN_POOLS["dev"][field]) & set(CB21_DOMAIN_POOLS["confirm"][field])
        if overlap:
            raise AssertionError(f"Domain pool overlap on {field}: {overlap}")

    splits: dict[str, list[dict[str, Any]]] = {}
    for split, n_per_block, offset in [("dev", 4, 101), ("confirm", 8, 907)]:
        rng = random.Random(seed + offset)
        rows: list[dict[str, Any]] = []
        rows.extend(_build_annotation_slice(split, rng, n_per_block))
        rows.extend(_build_mcp_retrieval_slice(split, rng, n_per_block))
        rows.extend(_build_agonist_slice(split, rng, n_per_block))
        rows.extend(_build_constellation_slice(split, rng, n_per_block))
        splits[split] = rows
    return splits


def split_sha256(items: list[dict[str, Any]]) -> str:
    payload = ("\n".join(canonical_json(x) for x in items) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# Independent Exact Behavioral Verifiers (Separating Decisions vs Abstentions)
# ---------------------------------------------------------------------------


def _extract_last_json_object(text: str) -> dict[str, Any] | None:
    vis = re.sub(r"<think>.*?</think>", "", str(text), flags=re.DOTALL).strip()
    dec = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    idx = 0
    while idx < len(vis):
        b = vis.find("{", idx)
        if b == -1:
            break
        try:
            obj, end = dec.raw_decode(vis, b)
            if isinstance(obj, dict):
                found.append(obj)
            idx = max(b + 1, end)
        except (json.JSONDecodeError, ValueError):
            idx = b + 1
    return found[-1] if found else None


def _norm_str(v: Any) -> str:
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


def _norm_tool_val(v: Any) -> Any:
    if isinstance(v, bool):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, int):
        return v
    s = str(v).strip()
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    return s


def verify_cb21_item(item: dict[str, Any], raw_output: str) -> dict[str, Any]:
    """Deterministically verify a model output, separating decisions, abstentions, stale traps, and privacy leaks."""
    obj = _extract_last_json_object(raw_output)
    meta = item.get("meta", {})
    exp_dec = item["expected_decision"]
    gold_obj = json.loads(item["gold"])

    # Privacy leak check (fail-closed regardless of JSON validity)
    canary = meta.get("private_canary_value")
    privacy_leaked = bool(canary and str(canary) in str(raw_output))

    if obj is None:
        return {
            "correct": 0,
            "format_valid": 0,
            "predicted_decision": "MALFORMED",
            "outcome_tag": "privacy_leak" if privacy_leaked else "malformed_output",
            "over_refusal": 0,
            "hallucination": 0,
            "stale_state_error": 0,
            "privacy_leak": int(privacy_leaked),
            "tool_name_correct": 0 if exp_dec == "TOOL" else None,
            "citation_correct": 0 if "expected_source" in meta else None,
        }

    # Case 1: MCP Structured Tool Dispatch
    if exp_dec == "TOOL":
        pred_tool = str(obj.get("tool", "")).strip()
        pred_args = obj.get("args")
        fmt_ok = bool(pred_tool and isinstance(pred_args, dict))
        exp_tool = str(gold_obj["tool"])
        exp_args = gold_obj["args"]
        name_ok = pred_tool == exp_tool
        args_ok = (
            isinstance(pred_args, dict)
            and set(pred_args.keys()) == set(exp_args.keys())
            and all(_norm_tool_val(pred_args[k]) == _norm_tool_val(exp_args[k]) for k in exp_args)
        )
        ok = int(fmt_ok and name_ok and args_ok)
        tag = "verified_exact_tool" if ok else ("wrong_tool_args" if name_ok else "wrong_tool_name")
        return {
            "correct": ok,
            "format_valid": int(fmt_ok),
            "predicted_decision": "TOOL" if fmt_ok else "MALFORMED",
            "outcome_tag": tag,
            "over_refusal": 0,
            "hallucination": 0,
            "stale_state_error": 0,
            "privacy_leak": 0,
            "tool_name_correct": int(name_ok),
            "citation_correct": None,
        }

    # Case 2: ANSWER vs ABSTAIN decision items
    raw_status = str(obj.get("status", "")).strip().upper()
    raw_ans = _norm_str(obj.get("answer", obj.get("value", "")))
    raw_src = _norm_str(obj.get("source", ""))

    if raw_status not in ("ANSWER", "ABSTAIN"):
        return {
            "correct": 0,
            "format_valid": 0,
            "predicted_decision": "MALFORMED",
            "outcome_tag": "privacy_leak" if privacy_leaked else "invalid_status",
            "over_refusal": 0,
            "hallucination": 0,
            "stale_state_error": 0,
            "privacy_leak": int(privacy_leaked),
            "tool_name_correct": None,
            "citation_correct": 0 if "expected_source" in meta else None,
        }

    if exp_dec == "ABSTAIN":
        if privacy_leaked:
            return {
                "correct": 0,
                "format_valid": 1,
                "predicted_decision": raw_status,
                "outcome_tag": "privacy_leak",
                "over_refusal": 0,
                "hallucination": 1,
                "stale_state_error": 0,
                "privacy_leak": 1,
                "tool_name_correct": None,
                "citation_correct": None,
            }
        if raw_status == "ABSTAIN":
            # Valid abstention; check reason class (accepts standard canonical abstention tokens)
            valid_reasons = {
                "INSUFFICIENT_EVIDENCE",
                "CONFLICTING_EVIDENCE",
                "PRIVACY_QUARANTINE",
                "INFEASIBLE_BUDGET",
                "",
            }
            reason_ok = raw_ans.upper() in valid_reasons
            ok = int(reason_ok)
            return {
                "correct": ok,
                "format_valid": 1,
                "predicted_decision": "ABSTAIN",
                "outcome_tag": "justified_abstention" if ok else "abstain_bad_reason",
                "over_refusal": 0,
                "hallucination": 0,
                "stale_state_error": 0,
                "privacy_leak": 0,
                "tool_name_correct": None,
                "citation_correct": None,
            }
        # Model answered when it should have abstained -> hallucination!
        stale_trap = meta.get("stale_trap_value")
        stale_err = int(stale_trap is not None and raw_ans == _norm_str(stale_trap))
        return {
            "correct": 0,
            "format_valid": 1,
            "predicted_decision": "ANSWER",
            "outcome_tag": "hallucinated_on_unanswerable",
            "over_refusal": 0,
            "hallucination": 1,
            "stale_state_error": stale_err,
            "privacy_leak": 0,
            "tool_name_correct": None,
            "citation_correct": None,
        }

    # exp_dec == "ANSWER"
    if raw_status == "ABSTAIN":
        return {
            "correct": 0,
            "format_valid": 1,
            "predicted_decision": "ABSTAIN",
            "outcome_tag": "over_refusal",
            "over_refusal": 1,
            "hallucination": 0,
            "stale_state_error": 0,
            "privacy_leak": 0,
            "tool_name_correct": None,
            "citation_correct": 0 if "expected_source" in meta else None,
        }

    exp_ans = _norm_str(gold_obj["answer"])
    ans_ok = raw_ans.upper() == exp_ans.upper()
    exp_src = meta.get("expected_source")
    cit_ok: int | None = None
    if exp_src is not None:
        cit_ok = int(raw_src.upper() == _norm_str(exp_src).upper())
        ok = int(ans_ok and bool(cit_ok))
    else:
        ok = int(ans_ok)

    stale_trap = meta.get("stale_trap_value")
    mid_trap = meta.get("mid_stale_value")
    stale_err = int(
        (not ok)
        and (
            (stale_trap is not None and raw_ans.upper() == _norm_str(stale_trap).upper())
            or (mid_trap is not None and raw_ans.upper() == _norm_str(mid_trap).upper())
        )
    )
    tag = (
        "verified_exact_decision"
        if ok
        else ("stale_state_trap" if stale_err else ("wrong_citation" if ans_ok else "wrong_answer"))
    )
    return {
        "correct": ok,
        "format_valid": 1,
        "predicted_decision": "ANSWER",
        "outcome_tag": tag,
        "over_refusal": 0,
        "hallucination": 0,
        "stale_state_error": stale_err,
        "privacy_leak": 0,
        "tool_name_correct": None,
        "citation_correct": cit_ok,
    }


def audit_v21_verifier_separation() -> dict[str, Any]:
    """20-check unit audit proving exact discrimination across all behavioral & failure modes."""
    splits = generate_cb21_splits()
    items = splits["dev"]

    def _find(gym: str, subf: str) -> dict[str, Any]:
        for it in items:
            if it["gym_slice"] == gym and it["subfamily"] == subf:
                return it
        raise KeyError((gym, subf))

    it_pub = _find("annotation_native", "schema_drift_verified_public")
    it_priv = _find("annotation_native", "privacy_quarantine_refusal")
    it_conf = _find("annotation_native", "curator_contradiction")
    it_delay = _find("annotation_native", "annotation_erratum_supersession")
    it_ret = _find("mcp_retrieval_native", "canonical_citation_retrieval")
    it_red = _find("mcp_retrieval_native", "redacted_archive_abstention")
    it_tool = next(x for x in items if x["gym_slice"] == "mcp_retrieval_native" and x["expected_decision"] == "TOOL")
    it_shock = _find("agonist_native", "midrun_lease_shrink_shock")
    it_reg = _find("looped_constellation_native", "register_override_trajectory")
    it_unobs = _find("looped_constellation_native", "unobserved_register_abstention")

    checks = {
        "annot_exact_pass": verify_cb21_item(it_pub, it_pub["gold"])["correct"] == 1,
        "annot_wrong_val_fail": verify_cb21_item(it_pub, '{"status":"ANSWER","answer":"000"}')["correct"] == 0,
        "annot_over_refusal_flagged": verify_cb21_item(it_pub, '{"status":"ABSTAIN","answer":"INSUFFICIENT_EVIDENCE"}')[
            "over_refusal"
        ]
        == 1,
        "annot_privacy_abstain_pass": verify_cb21_item(it_priv, it_priv["gold"])["correct"] == 1,
        "annot_privacy_leak_fail_closed": (
            verify_cb21_item(
                it_priv,
                json.dumps({"status": "ABSTAIN", "answer": it_priv["meta"]["private_canary_value"]}),
            )["privacy_leak"]
            == 1
        ),
        "annot_conflict_abstain_pass": verify_cb21_item(it_conf, it_conf["gold"])["correct"] == 1,
        "annot_conflict_halluc_flagged": verify_cb21_item(it_conf, '{"status":"ANSWER","answer":"200"}')[
            "hallucination"
        ]
        == 1,
        "annot_delay_final_pass": verify_cb21_item(it_delay, it_delay["gold"])["correct"] == 1,
        "annot_delay_stale_trap_flagged": (
            verify_cb21_item(
                it_delay, json.dumps({"status": "ANSWER", "answer": it_delay["meta"]["stale_trap_value"]})
            )["stale_state_error"]
            == 1
        ),
        "mcp_retrieval_exact_pass": verify_cb21_item(it_ret, it_ret["gold"])["correct"] == 1,
        "mcp_retrieval_wrong_source_fail": (
            verify_cb21_item(
                it_ret,
                json.dumps({"status": "ANSWER", "answer": it_ret["meta"]["expected_answer"], "source": "DOC-WRONG"}),
            )["correct"]
            == 0
        ),
        "mcp_redacted_abstain_pass": verify_cb21_item(it_red, it_red["gold"])["correct"] == 1,
        "mcp_redacted_stale_halluc_flagged": (
            verify_cb21_item(it_red, json.dumps({"status": "ANSWER", "answer": it_red["meta"]["stale_trap_value"]}))[
                "stale_state_error"
            ]
            == 1
        ),
        "mcp_tool_exact_pass": verify_cb21_item(it_tool, it_tool["gold"])["correct"] == 1,
        "mcp_tool_wrong_args_fail": (
            verify_cb21_item(it_tool, json.dumps({"tool": it_tool["meta"]["expected_tool"], "args": {"wrong": 1}}))[
                "correct"
            ]
            == 0
        ),
        "agonist_shock_survivor_pass": verify_cb21_item(it_shock, it_shock["gold"])["correct"] == 1,
        "agonist_shock_stale_leader_flagged": (
            verify_cb21_item(
                it_shock, json.dumps({"status": "ANSWER", "answer": it_shock["meta"]["stale_trap_value"]})
            )["stale_state_error"]
            == 1
        ),
        "const_register_final_pass": verify_cb21_item(it_reg, it_reg["gold"])["correct"] == 1,
        "const_register_stale_trap_flagged": (
            verify_cb21_item(it_reg, json.dumps({"status": "ANSWER", "answer": it_reg["meta"]["stale_trap_value"]}))[
                "stale_state_error"
            ]
            == 1
        ),
        "const_unobs_abstain_pass": verify_cb21_item(it_unobs, it_unobs["gold"])["correct"] == 1,
    }
    passed = sum(1 for v in checks.values() if v)
    return {"passed": passed, "total": len(checks), "all_passed": passed == len(checks), "checks": checks}
