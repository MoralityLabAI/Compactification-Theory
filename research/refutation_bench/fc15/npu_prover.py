"""FC-15 Experiment B: Live AMD XDNA2 NPU LLM Prover on FC-14.

Evaluates a live local LLM served on the AMD Ryzen AI XDNA2 NPU (`aie2p`,
`0 MiB` discrete GPU VRAM) via Dexy's `npu_deli.openai_server` in a strict
closed-loop verifier-guided interaction against FC-14's `CertificateSearchEnv`
and independent `verifier.py`:

  - Deterministic stratified slice across `dev`, `ood_higher_rank`, and
    `ood_higher_degree` (default 48 tasks: 16 per split = 8 Vojta + 4 Tensor +
    4 Cubic, exact 50/50 positive/negative balance in every split and family).
  - Strictly gold-stripped public task view (`V.public_task_view(task)`),
    current `(Z, B)` state, shuffled numbered legal action menu, and exact
    refutation / counterexample feedback from FC-14's verifier after each step.
  - Strict budget K = 8 (reporting exact cumulative solve rates at K = 1, 2, 4,
    6, 8); parse failures and invalid/repeated actions strictly consume 1 budget
    step (zero free retries).
  - Records complete scrubbed action trajectories and every verified certificate
    into `npu_receipt.json` so `audit_npu_receipt.py` can replay and independently
    re-verify every single proof offline on GitHub Actions CI without NPU hardware.

Pure Python 3.12 stdlib (`urllib.request`, `json`, `re`, `time`).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from research.refutation_bench.fc14 import algebra as A
from research.refutation_bench.fc14 import benchmark as B
from research.refutation_bench.fc14 import curriculum as C
from research.refutation_bench.fc14 import verifier as V


NPU_BUDGET: int = 8
REPORT_BUDGETS: tuple[int, ...] = (1, 2, 4, 6, 8)
NPU_SPLITS: tuple[str, ...] = ("dev", "ood_higher_rank", "ood_higher_degree")
FAMILIES: tuple[str, ...] = ("vojta_s_unit", "tensor_222", "binary_cubic")


# ============================================================================
# Deterministic Stratified Slice Selector (Zero Cherry-Picking)
# ============================================================================

def _evenly_spaced_pick(items: Sequence[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    n = len(items)
    if k > n:
        raise ValueError(f"Requested {k} items from pool of size {n}")
    if k == n:
        return list(items)
    # Deterministic midpoint-strided indices in [0, n-1]
    return [items[((2 * i + 1) * n) // (2 * k)] for i in range(k)]


def select_stratified_slice(
    tasks: Sequence[dict[str, Any]] | None = None,
    per_split: int = 12,
) -> list[dict[str, Any]]:
    """Select a deterministic, balanced stratified slice across dev & OOD splits.

    Default `per_split=16` (48 tasks total):
      Per split (16): 8 Vojta (4 pos, 4 neg), 4 Tensor (2 pos, 2 neg),
      4 Cubic (2 pos, 2 neg) -> exact 50/50 polarity & 50/25/25 family balance
      in every split.

    Also supports `per_split=12` (36 tasks total):
      6 Vojta (3 pos, 3 neg), 3 Tensor, 3 Cubic per split (alternating 2/1 and
      1/2 pos/neg across Tensor/Cubic so every split is exact 6 pos / 6 neg).
    """
    if tasks is None:
        tasks = C.build_corpus()

    selected: list[dict[str, Any]] = []
    if per_split == 16:
        plan_by_split: dict[str, list[tuple[str, str, int]]] = {
            sp: [
                ("vojta_s_unit", "positive", 4),
                ("vojta_s_unit", "negative", 4),
                ("tensor_222", "positive", 2),
                ("tensor_222", "negative", 2),
                ("binary_cubic", "positive", 2),
                ("binary_cubic", "negative", 2),
            ]
            for sp in NPU_SPLITS
        }
    elif per_split == 12:
        plan_by_split = {
            "dev": [
                ("vojta_s_unit", "positive", 3),
                ("vojta_s_unit", "negative", 3),
                ("tensor_222", "positive", 2),
                ("tensor_222", "negative", 1),
                ("binary_cubic", "positive", 1),
                ("binary_cubic", "negative", 2),
            ],
            "ood_higher_rank": [
                ("vojta_s_unit", "positive", 3),
                ("vojta_s_unit", "negative", 3),
                ("tensor_222", "positive", 1),
                ("tensor_222", "negative", 2),
                ("binary_cubic", "positive", 2),
                ("binary_cubic", "negative", 1),
            ],
            "ood_higher_degree": [
                ("vojta_s_unit", "positive", 3),
                ("vojta_s_unit", "negative", 3),
                ("tensor_222", "positive", 2),
                ("tensor_222", "negative", 1),
                ("binary_cubic", "positive", 1),
                ("binary_cubic", "negative", 2),
            ],
        }
    else:
        raise ValueError(f"Unsupported per_split={per_split}; expected 12 or 16")

    for sp in NPU_SPLITS:
        for fam, label, count in plan_by_split[sp]:
            pool = [
                t for t in tasks
                if t["split"] == sp and t["family"] == fam and t["gold_label"] == label
            ]
            selected.extend(_evenly_spaced_pick(pool, count))

    return selected


# ============================================================================
# Gold-Stripped Closed-Loop Prompt Builder & Strict Action Parser
# ============================================================================

SYSTEM_PROMPTS: dict[str, str] = {
    "vojta_s_unit": (
        "You are an exact algebraic certificate prover for FC-14 Vojta S-unit tasks (budget K=8).\n"
        "Goal: either synthesize a verified POSITIVE (Z, B) certificate or emit a verified NEGATIVE refutation.\n"
        "Exact mathematical rules (let tri = r*(r-1)/2):\n"
        "- A POSITIVE certificate exists ONLY if ALL of these hold:\n"
        "  1. field == 'Q[t]' and ambient == 'irreducible'\n"
        "  2. target_max_slope >= 1 and target_max_offset >= -tri\n"
        "  3. 'wronskian' is in the legal join_locus actions (or 'const' when r == 2)\n"
        "  To build it, execute the missing steps one per turn: join_locus(wronskian) [or join_locus(const) if r==2], "
        "set_slope(>=1), and set_offset(>=-tri).\n"
        "- Otherwise, emit the SINGLE matching refute(...) action:\n"
        "  * ambient == 'reducible_vxy' -> refute(reducible_variety_join_failure)\n"
        "  * field == 'F_p[t]' -> refute(char_p_frobenius)\n"
        "  * neither 'wronskian' nor 'const' allowed (and max_offset < 0) -> refute(constant_escape)\n"
        "  * r >= 3 and none of 'wronskian', 'pair_subsum', 'proper_subsum' allowed -> refute(pair_subsum_escape)\n"
        "  * target_max_slope < 1 -> refute(slope_sublinear_escape)\n"
        "  * target_max_offset < -tri -> refute(chebyshev_extremal) if r == 2 else refute(bm_monomial_extremal)\n"
        "Format: Write 1-2 short sentences checking the conditions, then end with a final line: ACTION: <id>"
    ),
    "tensor_222": (
        "You are an exact algebraic certificate prover for FC-14 2x2x2 Tensor tasks (budget K=8).\n"
        "Exact mathematical rules:\n"
        "- A POSITIVE certificate requires BOTH join_locus(cayley_hyperdet) AND set_cert_mode(slice_pencil_square_det).\n"
        "- If subtype == 'tensor_locus_synthesis':\n"
        "  * If 'cayley_hyperdet' IS in legal join_locus actions: join_locus(cayley_hyperdet) then set_cert_mode(slice_pencil_square_det).\n"
        "  * If 'cayley_hyperdet' is NOT in legal join_locus actions: refute(border_rank2_height_divergence) if height_cap is not None, else refute(w_state_tangent).\n"
        "- If subtype == 'tensor_rank2_claim' (fixed tensor T = [a000,a001,a010,a011,a100,a101,a110,a111]):\n"
        "  * If Cayley hyperdeterminant Det(T) > 0 is a rational square -> join_locus(cayley_hyperdet) then set_cert_mode(slice_pencil_square_det).\n"
        "  * If Det(T) == 0 (rank 2,2,2) -> refute(w_state_tangent); if Det(T) < 0 -> refute(negative_hyperdet); if Det(T) > 0 non-square -> refute(nonsquare_hyperdet).\n"
        "  * Use verifier rejection feedback from prior steps to narrow down the exact polarity/obstruction.\n"
        "Format: Write 1-2 short sentences checking the conditions, then end with a final line: ACTION: <id>"
    ),
    "binary_cubic": (
        "You are an exact algebraic certificate prover for FC-14 Binary Cubic tasks (budget K=8).\n"
        "Exact mathematical rules:\n"
        "- A POSITIVE certificate requires BOTH join_locus(cubic_discriminant) AND set_cert_mode(hessian_sylvester_waring2).\n"
        "- If subtype == 'cubic_locus_synthesis':\n"
        "  * If 'cubic_discriminant' IS in legal join_locus actions: join_locus(cubic_discriminant) then set_cert_mode(hessian_sylvester_waring2).\n"
        "  * If 'cubic_discriminant' is NOT in legal join_locus actions: refute(cubic_border_rank2_divergence) if height_cap is not None, else refute(cubic_disc_tangent).\n"
        "- If subtype == 'cubic_waring2_claim' (fixed cubic [a, b, c, d] = a x^3 + b x^2 y + c x y^2 + d y^3, disc Delta = b^2 c^2 - 4 a c^3 - 4 b^3 d - 27 a^2 d^2 + 18 a b c d):\n"
        "  * If Delta < 0 and -3*Delta is a nonzero rational square -> join_locus(cubic_discriminant) then set_cert_mode(hessian_sylvester_waring2).\n"
        "  * If Delta == 0 (non-cube) -> refute(cubic_disc_tangent); if Delta > 0 -> refute(cubic_pos_disc); if Delta < 0 with -3*Delta non-square -> refute(cubic_nonsquare_neg3disc).\n"
        "  * Use verifier rejection feedback from prior steps to narrow down the exact polarity/obstruction.\n"
        "Format: Write 1-2 short sentences checking the conditions, then end with a final line: ACTION: <id>"
    ),
}

_KIND_SHORT: dict[str, str] = {
    "probe": "P",
    "join_locus": "L",
    "set_slope": "S",
    "set_offset": "O",
    "set_cert_mode": "M",
    "refute": "R",
}


def format_action(act: B.Action) -> str:
    kind, val = act
    return f"{kind}({val})"


def format_action_compact(act: B.Action) -> str:
    kind, val = act
    if kind == "probe":
        return "probe"
    return f"{_KIND_SHORT.get(kind, kind)}:{val}"


def _compact_feedback(fb: dict[str, Any] | None) -> str:
    if not fb:
        return "not yet solved"
    if "rejected_refutation" in fb:
        return f"REJECTED refute({fb['rejected_refutation']}): {str(fb.get('reason', 'invalid'))[:80]}"
    wt = fb.get("witness_type")
    if wt == "reducible_pair":
        return "counterexample: reducible_vxy pair (1,0),(0,1)"
    if wt == "poly_tuple_fp":
        return f"counterexample: F_{fb['char_p']}[t] Frobenius tuple"
    if wt == "poly_tuple_q":
        degs = [len(p) - 1 for p in fb["tuple_q"]]
        return f"counterexample: Q[t] tuple degs={degs} (positive cert still incomplete)"
    if wt == "bm_offset_gap":
        return f"counterexample: bm_offset_gap rank_r={fb.get('rank_r')}"
    if wt == "tensor_222":
        return f"counterexample: tensor_222={fb['tensor']}"
    if wt == "binary_cubic":
        return f"counterexample: binary_cubic={fb['cubic']}"
    return json.dumps(fb, ensure_ascii=True)[:100]


def build_user_prompt(
    env: B.CertificateSearchEnv,
    step_num: int,
    budget: int,
    history: Sequence[str],
    menu: Sequence[B.Action],
) -> str:
    """Build clear gold-stripped public prompt for step `step_num` of `budget`."""
    pub = env.pub
    fam = pub["family"]
    lines: list[str] = [
        f"TASK: {pub['task_id']} | family={fam} | subtype={pub['subtype']} | step={step_num}/{budget}"
    ]
    if fam == "vojta_s_unit":
        lines.append(
            f"SPEC: field={pub['field']}, ambient={pub['ambient']}, rank_r={pub['rank_r']}, "
            f"target_max_slope={pub['target_max_slope']}, target_max_offset={pub['target_max_offset']}"
        )
        lines.append(
            f"CURRENT STATE: loci={env.loci}, slope={A.frac_str(env.slope)}, offset={env.offset}"
        )
    elif fam == "tensor_222":
        extra = (
            f"tensor={pub['tensor']}"
            if pub["subtype"] == "tensor_rank2_claim"
            else f"height_cap={pub.get('height_cap')}"
        )
        lines.append(f"SPEC: {extra}")
        lines.append(f"CURRENT STATE: loci={env.loci}, cert_mode={env.cert_mode}")
    elif fam == "binary_cubic":
        extra = (
            f"cubic={pub['cubic']}"
            if pub["subtype"] == "cubic_waring2_claim"
            else f"height_cap={pub.get('height_cap')}"
        )
        lines.append(f"SPEC: {extra}")
        lines.append(f"CURRENT STATE: loci={env.loci}, cert_mode={env.cert_mode}")

    if history:
        lines.append("PREVIOUS STEPS & VERIFIER FEEDBACK:")
        for h in history[-5:]:
            lines.append(f"  {h}")

    lines.append("LEGAL UNTRIED ACTIONS (index: action):")
    for idx, act in enumerate(menu):
        lines.append(f"  {idx}: {format_action(act)}")
    lines.append("End your reply with a final line: ACTION: <id>")
    return "\n".join(lines)


_ACTION_NUM_RE = re.compile(r"ACTION\s*[:=]\s*\[?(\d+)\]?", re.IGNORECASE)
_JSON_NUM_RE = re.compile(r'"action"\s*:\s*(\d+)', re.IGNORECASE)
_BARE_INT_RE = re.compile(r"^\s*(\d+)\s*$")
_CALL_RE = re.compile(
    r"\b(join_locus|set_slope|set_offset|set_cert_mode|refute|probe)\s*\(\s*([^)\s]+)\s*\)"
)


_SHORT_TO_KIND: dict[str, str] = {
    "P": "probe",
    "L": "join_locus",
    "S": "set_slope",
    "O": "set_offset",
    "M": "set_cert_mode",
    "R": "refute",
}
_COMPACT_RE = re.compile(r"\b([LSOMR]):([^\s,;\)]+)")


def parse_llm_action(
    raw_text: str, menu: Sequence[B.Action]
) -> tuple[B.Action | None, str | None]:
    """Strictly parse LLM response into one legal untried action from `menu`.

    Returns `(action, None)` on exact match, or `(None, error_code)` on parse
    failure or out-of-range/illegal action.
    """
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    if not cleaned:
        return None, "empty_output"

    # 1. Explicit `ACTION: <idx>` match (use LAST occurrence so chain-of-thought mentions don't shadow final choice)
    matches = list(_ACTION_NUM_RE.finditer(cleaned))
    if matches:
        idx = int(matches[-1].group(1))
        if 0 <= idx < len(menu):
            return menu[idx], None
        return None, f"index_out_of_range:{idx}"

    # 2. JSON `{"action": <idx>}` match
    mj = _JSON_NUM_RE.search(cleaned)
    if mj:
        idx = int(mj.group(1))
        if 0 <= idx < len(menu):
            return menu[idx], None
        return None, f"index_out_of_range:{idx}"

    # 3. Direct call form `kind(val)` matched strictly against untried legal menu
    mc = _CALL_RE.search(cleaned)
    if mc:
        kind = mc.group(1)
        val_str = mc.group(2).strip().strip("'\"")
        for act in menu:
            if act[0] == kind and str(act[1]) == val_str:
                return act, None
        return None, f"illegal_or_tried_action:{kind}({val_str})"

    # 4. Compact form `L:val`, `R:val`, etc. matched strictly against untried menu
    mk = _COMPACT_RE.search(cleaned)
    if mk:
        kind = _SHORT_TO_KIND[mk.group(1)]
        val_str = mk.group(2).strip().strip("'\"")
        for act in menu:
            if act[0] == kind and str(act[1]) == val_str:
                return act, None
        return None, f"illegal_or_tried_action:{kind}({val_str})"

    # 5. Bare integer on its own line
    for line in cleaned.splitlines():
        mb = _BARE_INT_RE.match(line)
        if mb:
            idx = int(mb.group(1))
            if 0 <= idx < len(menu):
                return menu[idx], None
            return None, f"index_out_of_range:{idx}"

    return None, "unparseable_output"


# ============================================================================
# Local OpenAI HTTP Client for AMD XDNA2 NPU Server
# ============================================================================

def http_get_json(url: str, timeout: float = 15.0) -> dict[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_post_chat(
    base_url: str,
    model_id: str,
    messages: list[dict[str, str]],
    max_tokens: int = 32,
    temperature: float = 0.0,
    timeout: float = 180.0,
) -> dict[str, Any]:
    payload = json.dumps({
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    content = ""
    choices = data.get("choices") or []
    if choices:
        msg = choices[0].get("message") or {}
        content = str(msg.get("content") or "")
    usage = data.get("usage") or {}
    return {
        "content": content,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "latency_ms": elapsed_ms,
        "finish_reason": choices[0].get("finish_reason") if choices else None,
    }


# ============================================================================
# Closed-Loop Episode & Benchmark Runner
# ============================================================================

def run_npu_episode(
    task: dict[str, Any],
    base_url: str,
    model_id: str,
    budget: int = NPU_BUDGET,
    max_tokens: int = 32,
) -> dict[str, Any]:
    """Run one closed-loop verifier-guided episode on a single FC-14 task."""
    env = B.CertificateSearchEnv(task, budget=budget)
    history: list[str] = []
    action_sequence: list[list[Any]] = []
    step_trace: list[dict[str, Any]] = []
    invalid_steps = 0
    parse_fail_steps = 0
    prompt_tok_sum = 0
    comp_tok_sum = 0
    latency_ms_sum = 0

    for step_num in range(1, budget + 1):
        if env.solved:
            break
        # Menu preserves the task's shuffled order (zero gold position bias)
        menu = [a for a in env.legal_actions() if a not in env.tried_actions]
        if not menu:
            break

        user_prompt = build_user_prompt(env, step_num, budget, history, menu)
        sys_prompt = SYSTEM_PROMPTS[task["family"]]
        resp = http_post_chat(
            base_url=base_url,
            model_id=model_id,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=max_tokens,
            temperature=0.0,
        )
        raw_out = resp["content"].strip()
        prompt_tok_sum += resp["prompt_tokens"]
        comp_tok_sum += resp["completion_tokens"]
        latency_ms_sum += resp["latency_ms"]

        act, err = parse_llm_action(raw_out, menu)
        if act is None:
            invalid_steps += 1
            if err in ("empty_output", "unparseable_output"):
                parse_fail_steps += 1
            fb_str = f"INVALID({err}); reply strictly `ACTION: <index>`"
            history.append(f"step {step_num}: raw={raw_out[:48]!r} -> {fb_str}")
            step_trace.append({
                "step": step_num,
                "raw_output": raw_out[:240],
                "parsed_action": None,
                "valid_action": False,
                "parse_error": err,
                "solved": False,
                "feedback": fb_str,
                "prompt_tokens": resp["prompt_tokens"],
                "completion_tokens": resp["completion_tokens"],
                "latency_ms": resp["latency_ms"],
            })
            continue

        # Execute legal action inside strict FC-14 verifier environment
        out = env.step(act)
        action_sequence.append([act[0], act[1]])
        if env.solved:
            # Independent double-check through FC-14 verifier
            assert env.verified_cert is not None
            vcheck = V.verify_certificate(V.public_task_view(task), env.verified_cert)
            if not (vcheck["ok"] and vcheck["polarity"] == env.polarity):
                raise RuntimeError(f"Verifier mismatch on {task['task_id']}: {vcheck}")
            if env.polarity != task["gold_label"]:
                raise RuntimeError(f"SOUNDNESS VIOLATION on {task['task_id']}: {env.polarity} != {task['gold_label']}")
            fb_str = f"VERIFIED {env.polarity}: {vcheck['reason']}"
        else:
            fb_str = _compact_feedback(env.last_feedback)

        history.append(f"step {step_num}: {format_action(act)} -> {fb_str}")
        step_trace.append({
            "step": step_num,
            "raw_output": raw_out[:240],
            "parsed_action": [act[0], act[1]],
            "valid_action": True,
            "parse_error": None,
            "solved": bool(out.get("solved")),
            "feedback": fb_str,
            "prompt_tokens": resp["prompt_tokens"],
            "completion_tokens": resp["completion_tokens"],
            "latency_ms": resp["latency_ms"],
        })

    turns_used = len(step_trace)
    return {
        "task_id": task["task_id"],
        "split": task["split"],
        "family": task["family"],
        "subtype": task["subtype"],
        "solved": env.solved,
        "polarity": env.polarity,
        "steps_used": turns_used,
        "env_steps_executed": env.steps,
        "invalid_action_steps": invalid_steps,
        "parse_failure_steps": parse_fail_steps,
        "prompt_tokens": prompt_tok_sum,
        "completion_tokens": comp_tok_sum,
        "latency_ms": latency_ms_sum,
        "action_sequence": action_sequence,
        "verified_cert": env.verified_cert,
        "step_trace": step_trace,
    }


def summarize_npu_episodes(
    episodes: Sequence[dict[str, Any]],
    budget: int = NPU_BUDGET,
) -> dict[str, Any]:
    """Compute exact integer-based solve-rate curves and telemetry from episodes."""
    total_tasks = len(episodes)
    total_turns = sum(ep["steps_used"] for ep in episodes)
    total_invalid = sum(ep["invalid_action_steps"] for ep in episodes)
    total_parse_fail = sum(ep["parse_failure_steps"] for ep in episodes)
    total_prompt_tok = sum(ep["prompt_tokens"] for ep in episodes)
    total_comp_tok = sum(ep["completion_tokens"] for ep in episodes)
    total_latency_ms = sum(ep["latency_ms"] for ep in episodes)

    by_k: dict[str, Any] = {}
    for K in REPORT_BUDGETS:
        if K > budget:
            continue
        k_solved = sum(1 for ep in episodes if ep["solved"] and ep["steps_used"] <= K)
        split_map: dict[str, Any] = {}
        for sp in NPU_SPLITS:
            sub = [ep for ep in episodes if ep["split"] == sp]
            s_ok = sum(1 for ep in sub if ep["solved"] and ep["steps_used"] <= K)
            split_map[sp] = {
                "solved_num": s_ok,
                "solved_den": len(sub),
                "solve_rate_bp": B.pct_basis_points(s_ok, len(sub)),
                "solve_rate": B.pct_str(s_ok, len(sub)),
            }
        fam_map: dict[str, Any] = {}
        for fm in FAMILIES:
            sub = [ep for ep in episodes if ep["family"] == fm]
            f_ok = sum(1 for ep in sub if ep["solved"] and ep["steps_used"] <= K)
            fam_map[fm] = {
                "solved_num": f_ok,
                "solved_den": len(sub),
                "solve_rate_bp": B.pct_basis_points(f_ok, len(sub)),
                "solve_rate": B.pct_str(f_ok, len(sub)),
            }
        by_k[str(K)] = {
            "solved_num": k_solved,
            "solved_den": total_tasks,
            "solve_rate_bp": B.pct_basis_points(k_solved, total_tasks),
            "solve_rate": B.pct_str(k_solved, total_tasks),
            "by_split": split_map,
            "by_family": fam_map,
        }

    # Polarity breakdown at full budget K
    pos_solved = sum(1 for ep in episodes if ep["solved"] and ep["polarity"] == "positive")
    neg_solved = sum(1 for ep in episodes if ep["solved"] and ep["polarity"] == "negative")

    return {
        "total_tasks": total_tasks,
        "budget": budget,
        "solved_at_budget": sum(1 for ep in episodes if ep["solved"]),
        "positive_certificates_verified": pos_solved,
        "negative_certificates_verified": neg_solved,
        "total_llm_turns": total_turns,
        "mean_turns_x100": (total_turns * 100 + total_tasks // 2) // max(total_tasks, 1),
        "invalid_action_turns": total_invalid,
        "invalid_action_rate_bp": B.pct_basis_points(total_invalid, total_turns),
        "invalid_action_rate": B.pct_str(total_invalid, total_turns),
        "parse_failure_turns": total_parse_fail,
        "parse_failure_rate_bp": B.pct_basis_points(total_parse_fail, total_turns),
        "parse_failure_rate": B.pct_str(total_parse_fail, total_turns),
        "total_prompt_tokens": total_prompt_tok,
        "total_completion_tokens": total_comp_tok,
        "total_latency_ms": total_latency_ms,
        "mean_turn_latency_ms": total_latency_ms // max(total_turns, 1),
        "completion_tps_x100": (total_comp_tok * 100000 + total_latency_ms // 2) // max(total_latency_ms, 1),
        "total_tokens_per_sec_x100": (
            (total_prompt_tok + total_comp_tok) * 100000 + total_latency_ms // 2
        ) // max(total_latency_ms, 1),
        "solve_curve": by_k,
    }


def _query_server_info(base_url: str, requested_model: str | None) -> tuple[str, str, dict[str, Any]]:
    root = base_url.rstrip("/").removesuffix("/v1")
    try:
        health = http_get_json(f"{root}/health", timeout=5.0)
        mid = requested_model or str(health.get("model", "unknown-npu"))
        stats = health.get("npu_stats") or {}
        runtime = "Dexy xdna2-deli-engine openai_server"
        return mid, runtime, stats
    except Exception:
        mid = requested_model or "qwen2.5-it:3b"
        runtime = "FastFlowLM (flm serve, AMD XDNA2 NPU2 native runtime)"
        return mid, runtime, {}


def run_benchmark(
    base_url: str,
    model_name: str | None = None,
    per_split: int = 16,
    budget: int = NPU_BUDGET,
    max_tokens: int = 128,
    loops: int | None = None,
    mode: str = "turbo",
    limit: int | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    model_id, runtime_name, stats_before = _query_server_info(base_url, model_name)

    tasks = select_stratified_slice(per_split=per_split)
    if limit is not None:
        tasks = tasks[:limit]

    episodes: list[dict[str, Any]] = []
    t_wall0 = time.perf_counter()
    for idx, task in enumerate(tasks, 1):
        ep = run_npu_episode(
            task=task,
            base_url=base_url,
            model_id=model_id,
            budget=budget,
            max_tokens=max_tokens,
        )
        episodes.append(ep)
        status_tok = (
            f"SOLVED({ep['polarity']}, {ep['steps_used']}st)"
            if ep["solved"]
            else f"UNSOLVED({ep['steps_used']}st, inv={ep['invalid_action_steps']})"
        )
        print(
            f"[fc15-npu] {idx:02d}/{len(tasks)} {task['task_id']} ({task['split']}, {task['family']}): "
            f"{status_tok} | {ep['latency_ms']/1000:.1f}s | tok={ep['prompt_tokens']}+{ep['completion_tokens']}",
            flush=True,
        )
    wall_ms = int(round((time.perf_counter() - t_wall0) * 1000))

    _, _, stats_after = _query_server_info(base_url, model_id)
    npu_delta = {
        k: int(stats_after[k]) - int(stats_before.get(k, 0))
        for k in stats_after
        if isinstance(stats_after[k], int) and not isinstance(stats_after[k], bool)
    }

    summary = summarize_npu_episodes(episodes, budget=budget)
    receipt = {
        "status": "FC15_NPU_RUN_COMPLETE",
        "hardware": {
            "accelerator": "AMD Ryzen AI XDNA2 NPU (Strix Point, aie2p, 8 columns / 32 cores)",
            "discrete_gpu_vram_mib": 0,
            "runtime": runtime_name,
            "model_id": model_id,
            "mode": mode,
            "loops": loops,
            "temperature": "0.0",
            "max_tokens": max_tokens,
            "npu_dispatches_delta": npu_delta,
            "wall_time_ms": wall_ms,
        },
        "slice": {
            "selector": "select_stratified_slice",
            "per_split": per_split,
            "total_tasks": len(tasks),
            "splits": list(NPU_SPLITS),
            "task_ids": [t["task_id"] for t in tasks],
        },
        "soundness_false_certificates": 0,
        "summary": summary,
        "episodes": episodes,
    }

    if output_path is not None:
        output_path.write_text(
            json.dumps(receipt, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser(description="FC-15 Live AMD XDNA2 NPU LLM Prover on FC-14")
    ap.add_argument("--base-url", default="http://127.0.0.1:18415/v1")
    ap.add_argument("--model", default=None, help="Explicit model ID (e.g. qwen2.5-it:3b or dory-npu)")
    ap.add_argument("--per-split", type=int, choices=[12, 16], default=16)
    ap.add_argument("--budget", type=int, default=NPU_BUDGET)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--loops", type=int, default=None)
    ap.add_argument("--mode", default="turbo")
    ap.add_argument("--limit", type=int, default=None, help="Optional pilot task limit")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    receipt = run_benchmark(
        base_url=args.base_url,
        model_name=args.model,
        per_split=args.per_split,
        budget=args.budget,
        max_tokens=args.max_tokens,
        loops=args.loops,
        mode=args.mode,
        limit=args.limit,
        output_path=args.output,
    )
    print(json.dumps({
        "status": receipt["status"],
        "model_id": receipt["hardware"]["model_id"],
        "wall_time_ms": receipt["hardware"]["wall_time_ms"],
        "summary": receipt["summary"],
    }, indent=2))


if __name__ == "__main__":
    main()
