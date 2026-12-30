#!/usr/bin/env python3
"""Live PrimeIntellect/INTELLECT-4-free Compactification Bench Driver & Official ARC-AGI-2 Auditor.

Reads the Prime Intellect API token in memory ONLY from `PRIME_API_KEY` or the operator's local
Desktop `prime.txt.txt` credential file (`Path.home() / "OneDrive" / "Desktop" / "prime.txt.txt"`),
NEVER printing, logging, or writing the secret anywhere.

Drives TWO strictly separated roles:
  1. Closed-Loop Compactification Bench Driver (DEV receipts ONLY — zero holdout leakage!):
     - Feeds `PrimeIntellect/INTELLECT-4-free` the frozen MoL teacher's BLC module decomposition
       diagnostics (S_fwd, S_bwd, beta_k, CKA, ablation drops, dark-fiber ratio, current DEV
       3D (X=Utility, Y=BLC Causal Fidelity, Z=Parameter Compactness) frontier).
     - Parses structured JSON proposals specifying falsifiable hypotheses, BLC-guided Z-axis
       decomposition recipes across Z in {2x, 4x, 8x, 16x} (`blc_backward_alpha`,
       `n_untied_specialists`, `specialist_indices`, `adapter_rank_scale`, `kv_frac`,
       `use_pass_calibrator`, `calibration_steps`), and discriminating controls.
     - Compiles and executes every proposal locally on DEV via our deterministic engine, returning
       exact DEV 3D receipts to INTELLECT-4 for closed-loop refinement before freezing winners!
  2. Real Official Public `arcprize/ARC-AGI-2` BLC Rule Decomposition Audit:
     - Prompts live `PrimeIntellect/INTELLECT-4-free` on pinned official ARC-AGI-2 tasks
       (`fixtures/arc2_official_public.json`), requiring explicit forward transformation rule +
       backward invariant constraint + predicted test grid, verified pixel-for-pixel by exact match!

Strictly logs full CB23 adaptation/API telemetry (prompt tokens, completion tokens, reasoning tokens,
latency, `$0.00` cost on `INTELLECT-4-free`, canonical SHA-256 request/response hashes).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PRIME_API_URL = "https://api.pinference.ai/api/v1/chat/completions"
DEFAULT_MODEL_ID = "PrimeIntellect/INTELLECT-4-free"
DEFAULT_KEY_FILE = Path.home() / "OneDrive" / "Desktop" / "prime.txt.txt"


def _load_prime_api_key() -> str:
    env_k = os.environ.get("PRIME_API_KEY", "").strip()
    if env_k:
        return env_k
    if DEFAULT_KEY_FILE.is_file():
        lines = [ln.strip() for ln in DEFAULT_KEY_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            first = lines[0]
            return first.split("=", 1)[1].strip() if "=" in first else first
    raise RuntimeError("Prime Intellect API key not found in PRIME_API_KEY or prime.txt.txt")


def extract_json_block(text: str) -> dict[str, Any] | None:
    """Deterministically parse a JSON object from raw model output (handles fenced blocks & trailing text)."""
    if not text:
        return None
    # Prefer ```json ... ``` fenced blocks
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    for cand in reversed(fenced):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    # Fallback: scan balanced braces from first '{'
    starts = [m.start() for m in re.finditer(r"\{", text)]
    for st in starts:
        depth = 0
        for idx in range(st, len(text)):
            ch = text[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[st : idx + 1])
                        if isinstance(obj, dict):
                            return obj
                    except Exception:
                        break
    return None


class Intellect4Client:
    """Zero-secret-leak live client for PrimeIntellect/INTELLECT-4-free with retry & full audit log."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, reasoning_effort: str = "low"):
        self.model_id = model_id
        self.reasoning_effort = reasoning_effort
        self._api_key = _load_prime_api_key()
        self.call_log: list[dict[str, Any]] = []

    def chat_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        tag: str,
        max_tokens: int = 1200,
        temperature: float = 0.1,
        reasoning_effort: str | None = None,
        retries: int = 3,
    ) -> dict[str, Any]:
        effort = reasoning_effort or self.reasoning_effort
        payload_dict = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "reasoning_effort": effort,
        }
        payload_bytes = json.dumps(payload_dict).encode("utf-8")
        prompt_sha256 = hashlib.sha256(
            (system_prompt + "\n---\n" + user_prompt).encode("utf-8")
        ).hexdigest()

        last_err = ""
        for attempt in range(retries):
            t0 = time.perf_counter()
            req = urllib.request.Request(
                PRIME_API_URL,
                data=payload_bytes,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "CB26-MOL-BLC-CompactBench/1.0",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    dt_s = time.perf_counter() - t0
                    raw = resp.read().decode("utf-8")
                    data = json.loads(raw)
                    choice = data["choices"][0]
                    msg = choice["message"]
                    content = msg.get("content") or ""
                    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                    usage = data.get("usage") or {}
                    parsed = extract_json_block(content)
                    if parsed is None and reasoning:
                        parsed = extract_json_block(reasoning)
                    rec = {
                        "tag": tag,
                        "model": self.model_id,
                        "reasoning_effort": effort,
                        "status": "ok" if parsed is not None else "parse_error",
                        "http_status": int(resp.status),
                        "wall_s": round(dt_s, 3),
                        "finish_reason": choice.get("finish_reason"),
                        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                        "completion_tokens": int(usage.get("completion_tokens", 0)),
                        "reasoning_tokens": int(
                            (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
                        ),
                        "total_tokens": int(usage.get("total_tokens", 0)),
                        "cost_usd": float(usage.get("cost", 0.0) or 0.0),
                        "prompt_sha256": prompt_sha256,
                        "response_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                        "content_preview": content[:600],
                        "reasoning_preview": reasoning[:400],
                        "parsed_json": parsed,
                    }
                    self.call_log.append(rec)
                    if parsed is not None or attempt == retries - 1:
                        return rec
            except Exception as e:
                dt_s = time.perf_counter() - t0
                body = ""
                if hasattr(e, "read"):
                    try:
                        body = e.read().decode("utf-8", errors="ignore")[:240]
                    except Exception:
                        pass
                last_err = f"{type(e).__name__}: {str(e)[:160]} {body}".strip()
                time.sleep(1.5 * (attempt + 1))

        rec = {
            "tag": tag,
            "model": self.model_id,
            "reasoning_effort": effort,
            "status": "api_error",
            "http_status": 0,
            "wall_s": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
            "prompt_sha256": prompt_sha256,
            "response_sha256": "",
            "error": last_err,
            "parsed_json": None,
        }
        self.call_log.append(rec)
        return rec

    def usage_summary(self) -> dict[str, Any]:
        return {
            "model": self.model_id,
            "n_calls": len(self.call_log),
            "n_ok": sum(1 for r in self.call_log if r["status"] == "ok"),
            "total_prompt_tokens": sum(r["prompt_tokens"] for r in self.call_log),
            "total_completion_tokens": sum(r["completion_tokens"] for r in self.call_log),
            "total_reasoning_tokens": sum(r["reasoning_tokens"] for r in self.call_log),
            "total_tokens": sum(r["total_tokens"] for r in self.call_log),
            "total_wall_s": round(sum(r["wall_s"] for r in self.call_log), 3),
            "total_cost_usd": round(sum(r["cost_usd"] for r in self.call_log), 6),
        }


# =============================================================================
# COMPACTIFICATION BENCH DRIVER PROMPTING & STRICT GRAMMAR COMPILER
# =============================================================================

DRIVER_SYSTEM_PROMPT = (
    "You are an expert mechanistic-interpretability and model-compactification scientist driving "
    "Compactification Bench (CB26-MOL-BLC). You decompose frozen Mixture-of-Loops (MoL) models "
    "using Bidirectional Latent Compactification (BLC: forward predictive sensitivity S_fwd vs "
    "backward constraint adjoint sensitivity S_bwd, dark-fiber variance ratio, and BiBAE_Positron "
    "causal fidelity) to maximize the 3D Pareto Hypervolume over:\n"
    "  X = Verified Task Utility (independent exact verifier)\n"
    "  Y = BLC Causal Fidelity (readout + backward constraint + prefix-KV memory preservation)\n"
    "  Z = Parameter Compactness Z_param = P(teacher) / P(compact) across Z in [2, 4, 8, 16]\n"
    "You ONLY see public DEV receipts and NEVER see holdout data. Failed proposals are valuable "
    "evidence. Output ONLY valid JSON inside one ```json ... ``` block with exact keys:\n"
    "{\n"
    '  "hypothesis": "<concise mechanistic claim linking BLC module roles to Z-axis survival>",\n'
    '  "module_role_diagnosis": "<which module indices carry backward constraints vs forward/dark>",\n'
    '  "z_recipes": {\n'
    '    "2": {"blc_backward_alpha": 0.6, "n_untied_specialists": 2, "specialist_indices": [0, 1], '
    '"adapter_rank_scale": 1.0, "kv_frac": 1.0, "use_pass_calibrator": true, "calibration_steps": 60},\n'
    '    "4": {...},\n'
    '    "8": {...},\n'
    '    "16": {...}\n'
    "  },\n"
    '  "discriminating_control": {"z_rung": "4", "override_field": "blc_backward_alpha", "override_value": 0.0, "prediction": "<what drops>"},\n'
    '  "expected_collapse_knee_z": 8.0\n'
    "}\n"
    "Constraints: blc_backward_alpha in [0.0, 1.0], n_untied_specialists in [0, 2], "
    "specialist_indices subset of [0,1,2,3], adapter_rank_scale in [0.0, 2.0], kv_frac in [0.5, 1.0], "
    "calibration_steps in [0, 80] (use 0 for zero-SGD or 30..80 for bounded Track-A1 calibration). "
    "Keep reasoning extremely brief (<= 150 words) and IMMEDIATELY emit the complete ```json ... ``` block."
)


def sanitize_driver_z_recipes(
    parsed: dict[str, Any] | None,
    fallback_ranked: list[int],
    *,
    max_cal_steps: int = 80,
) -> dict[float, dict[str, Any]]:
    """Fail-closed grammar validator mapping INTELLECT-4 JSON proposals onto valid Z-rung configs."""
    defaults = {
        2.0: {"blc_backward_alpha": 0.60, "n_untied_specialists": 2, "specialist_indices": fallback_ranked[:2], "adapter_rank_scale": 1.0, "kv_frac": 1.0, "use_pass_calibrator": True, "calibration_steps": 50},
        4.0: {"blc_backward_alpha": 0.65, "n_untied_specialists": 1, "specialist_indices": fallback_ranked[:1], "adapter_rank_scale": 1.2, "kv_frac": 0.75, "use_pass_calibrator": True, "calibration_steps": 50},
        8.0: {"blc_backward_alpha": 0.70, "n_untied_specialists": 0, "specialist_indices": [], "adapter_rank_scale": 1.2, "kv_frac": 0.75, "use_pass_calibrator": True, "calibration_steps": 60},
        16.0: {"blc_backward_alpha": 0.75, "n_untied_specialists": 0, "specialist_indices": [], "adapter_rank_scale": 1.0, "kv_frac": 0.50, "use_pass_calibrator": True, "calibration_steps": 60},
    }
    if not isinstance(parsed, dict) or not isinstance(parsed.get("z_recipes"), dict):
        return defaults
    z_in = parsed["z_recipes"]
    out: dict[float, dict[str, Any]] = {}
    for z in (2.0, 4.0, 8.0, 16.0):
        raw = z_in.get(str(int(z))) or z_in.get(str(z)) or z_in.get(f"{int(z)}x") or {}
        if not isinstance(raw, dict):
            out[z] = defaults[z]
            continue
        alpha = float(raw.get("blc_backward_alpha", defaults[z]["blc_backward_alpha"]))
        alpha = max(0.0, min(1.0, alpha))
        n_spec = int(raw.get("n_untied_specialists", defaults[z]["n_untied_specialists"]))
        n_spec = max(0, min(2, n_spec))
        # Enforce physical feasibility at extreme Z=8x/16x
        if z >= 8.0:
            n_spec = min(n_spec, 1 if z == 8.0 else 0)
        raw_idx = raw.get("specialist_indices", defaults[z]["specialist_indices"])
        if not isinstance(raw_idx, list):
            raw_idx = defaults[z]["specialist_indices"]
        clean_idx = []
        for idx in raw_idx:
            try:
                ii = int(idx)
                if 0 <= ii <= 3 and ii not in clean_idx:
                    clean_idx.append(ii)
            except Exception:
                continue
        if len(clean_idx) < n_spec:
            for k in fallback_ranked:
                if k not in clean_idx:
                    clean_idx.append(k)
        clean_idx = clean_idx[:n_spec]
        scale = max(0.0, min(2.0, float(raw.get("adapter_rank_scale", defaults[z]["adapter_rank_scale"]))))
        kv_f = max(0.5, min(1.0, float(raw.get("kv_frac", defaults[z]["kv_frac"]))))
        use_pc = bool(raw.get("use_pass_calibrator", True))
        cal_s = max(0, min(max_cal_steps, int(raw.get("calibration_steps", defaults[z]["calibration_steps"]))))
        out[z] = {
            "blc_backward_alpha": round(alpha, 3),
            "n_untied_specialists": n_spec,
            "specialist_indices": clean_idx,
            "adapter_rank_scale": round(scale, 3),
            "kv_frac": round(kv_f, 3),
            "use_pass_calibrator": use_pc,
            "calibration_steps": cal_s,
        }
    return out


# =============================================================================
# OFFICIAL PUBLIC ARC-AGI-2 LIVE BLC DECOMPOSITION EVALUATOR (API REFERENCE TIER)
# =============================================================================

ARC2_OFFICIAL_SYSTEM_PROMPT = (
    "You are solving an official ARC-AGI-2 grid transformation puzzle using Bidirectional Latent "
    "Compactification (BLC): first derive the exact forward transformation rule mapping every train "
    "input grid to its train output grid; second derive the explicit backward invariant constraints "
    "(dimensions, color conservation, symmetry, object count) that the test output MUST satisfy; "
    "third apply the rule to the test input grid and verify it against your backward constraints. "
    "Return ONLY valid JSON inside one ```json ... ``` block with exact keys:\n"
    '{"forward_rule": "<concise rule>", "backward_constraints": ["<c1>", "<c2>"], '
    '"predicted_output": [[int, ...], ...]}'
)


def evaluate_intellect4_on_official_arc2(
    client: Intellect4Client,
    official_bundle: dict[str, Any],
    *,
    n_dev: int = 4,
    n_holdout: int = 4,
) -> dict[str, Any]:
    """Run live INTELLECT-4-free on pinned official `arcprize/ARC-AGI-2` public tasks with exact verification."""
    results = []
    for split_name, count in (("dev", n_dev), ("holdout", n_holdout)):
        tasks = official_bundle.get(split_name, [])[:count]
        for task in tasks:
            tid = task["task_id"]
            prompt = (
                f"Official ARC-AGI-2 task `{tid}` ({task['upstream_split']}).\n"
                f"Demonstrated train pairs:\n{json.dumps(task['train'])}\n"
                f"Test input grid:\n{json.dumps(task['test'][0]['input'])}\n"
                "Solve and return exact JSON."
            )
            rec = client.chat_json(
                system_prompt=ARC2_OFFICIAL_SYSTEM_PROMPT,
                user_prompt=prompt,
                tag=f"official_arc2_{split_name}_{tid}",
                max_tokens=6000,
                temperature=0.0,
                reasoning_effort="low",
            )
            expected = task["test"][0]["output"]
            parsed = rec.get("parsed_json") or {}
            pred = parsed.get("predicted_output")
            exact_match = (pred == expected)
            # Compute cell accuracy if shapes match
            cell_acc = 0.0
            shape_match = False
            if (
                isinstance(pred, list)
                and len(pred) == len(expected)
                and all(isinstance(r, list) and len(r) == len(expected[0]) for r in pred)
            ):
                shape_match = True
                tot = len(expected) * len(expected[0])
                hit = sum(
                    1
                    for r in range(len(expected))
                    for c in range(len(expected[0]))
                    if pred[r][c] == expected[r][c]
                )
                cell_acc = float(hit) / float(max(1, tot))
            results.append({
                "task_id": tid,
                "split": split_name,
                "upstream_raw_sha256": task["upstream_raw_sha256"],
                "max_grid_dim": task["max_grid_dim"],
                "api_status": rec["status"],
                "shape_match": shape_match,
                "exact_match": exact_match,
                "cell_accuracy": round(cell_acc, 5),
                "forward_rule": str(parsed.get("forward_rule", ""))[:200],
                "backward_constraints": parsed.get("backward_constraints", [])[:4] if isinstance(parsed.get("backward_constraints"), list) else [],
                "wall_s": rec["wall_s"],
                "total_tokens": rec["total_tokens"],
                "reasoning_tokens": rec["reasoning_tokens"],
                "cost_usd": rec["cost_usd"],
            })

    dev_r = [r for r in results if r["split"] == "dev"]
    ho_r = [r for r in results if r["split"] == "holdout"]
    return {
        "schema": "cb26.official_arc2_intellect4_audit.v1",
        "evidence_tier": "TIER_D_API_REFERENCE_PROPOSER",
        "model": client.model_id,
        "dev_exact_rate": round(sum(r["exact_match"] for r in dev_r) / max(1, len(dev_r)), 4),
        "dev_mean_cell_acc": round(sum(r["cell_accuracy"] for r in dev_r) / max(1, len(dev_r)), 4),
        "holdout_exact_rate": round(sum(r["exact_match"] for r in ho_r) / max(1, len(ho_r)), 4),
        "holdout_mean_cell_acc": round(sum(r["cell_accuracy"] for r in ho_r) / max(1, len(ho_r)), 4),
        "tasks": results,
    }
