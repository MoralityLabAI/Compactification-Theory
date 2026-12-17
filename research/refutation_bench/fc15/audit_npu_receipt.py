"""Offline independent verifier & deterministic replay auditor for FC-15 NPU runs.

Re-verifies every single recorded NPU episode and accepted certificate in
`npu_receipt.json` strictly through FC-14's `CertificateSearchEnv` and
`verifier.verify_certificate(public_task_view(task), cert)` — requiring ZERO
NPU hardware so GitHub Actions `ubuntu-latest` CI can audit the live XDNA2 run
100% deterministically.

Also generates `offline_receipt.json` combining:
  - Experiment A (full 216-task evaluation of `learned_linear`, `learned_mlp`,
    `learned_symbolic_rel`, and `obstruction_guided` across K in {4,6,8,12,16})
  - Experiment B independent offline re-verification of `npu_receipt.json`
  - Exact slice-matched apples-to-apples comparison across all 6 provers
    (`random_legal`, `learned_linear`, `learned_mlp`, `learned_symbolic_rel`,
    `xdna2_npu_llm`, `obstruction_guided`) on the exact NPU stratified slice!
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from research.refutation_bench.fc14 import benchmark as B
from research.refutation_bench.fc14 import curriculum as C
from research.refutation_bench.fc14 import verifier as V
from research.refutation_bench.fc15 import neural_prover as NP
from research.refutation_bench.fc15 import npu_prover as NPU


HERE = Path(__file__).resolve().parent
DEFAULT_NPU_RECEIPT = HERE / "npu_receipt.json"
DEFAULT_OFFLINE_RECEIPT = HERE / "offline_receipt.json"

LOCAL_PATH_RE = re.compile(
    r"(?i)(?:[a-z]:[/\\](?:users|chs-worktrees|bonsai-npu|program files)[/\\]|/(?:users|home)/[a-z0-9._-]+/)"
)


def check_scrubbed_text(raw_text: str, label: str) -> None:
    """Reject any local path or CRLF leakage in published receipts."""
    if "\r\n" in raw_text:
        raise ValueError(f"CRLF line endings detected in {label}")
    if LOCAL_PATH_RE.search(raw_text):
        raise ValueError(f"Forbidden local path pattern found in {label}")


def audit_npu_receipt(
    receipt_path: Path = DEFAULT_NPU_RECEIPT,
    tasks: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Independently replay and re-verify every episode & certificate in `npu_receipt.json`."""
    raw_text = receipt_path.read_text(encoding="utf-8")
    check_scrubbed_text(raw_text, receipt_path.name)
    receipt = json.loads(raw_text)
    receipt_sha256 = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()

    if tasks is None:
        tasks = C.build_corpus()
    task_by_id = {t["task_id"]: t for t in tasks}

    # 1. Verify stratified slice matches deterministic selector (zero cherry-picking)
    sl = receipt["slice"]
    per_split = int(sl["per_split"])
    expected_slice = NPU.select_stratified_slice(tasks, per_split=per_split)
    expected_ids = [t["task_id"] for t in expected_slice]
    if sl["task_ids"] != expected_ids:
        raise ValueError("NPU receipt slice task_ids do not match deterministic select_stratified_slice")

    budget = int(receipt["summary"]["budget"])
    episodes = receipt["episodes"]
    if len(episodes) != len(expected_ids):
        raise ValueError(f"Expected {len(expected_ids)} episodes, found {len(episodes)}")

    replayed_ok = 0
    certs_independently_verified = 0
    pos_verified = 0
    neg_verified = 0
    false_certificates = 0

    for ep, expected_tid in zip(episodes, expected_ids):
        if ep["task_id"] != expected_tid:
            raise ValueError(f"Episode ordering mismatch: {ep['task_id']} != {expected_tid}")
        task = task_by_id[expected_tid]
        pub = V.public_task_view(task)

        # Verify step-count accounting strictly (no free retries!)
        steps_used = int(ep["steps_used"])
        env_steps_rec = int(ep["env_steps_executed"])
        invalid_rec = int(ep["invalid_action_steps"])
        if steps_used != env_steps_rec + invalid_rec:
            raise ValueError(f"Step accounting mismatch on {expected_tid}")
        if steps_used > budget:
            raise ValueError(f"Budget exceeded on {expected_tid}: {steps_used} > {budget}")
        if len(ep["action_sequence"]) != env_steps_rec:
            raise ValueError(f"Action sequence length mismatch on {expected_tid}")

        # Deterministically replay the recorded legal action sequence in a fresh env
        env = B.CertificateSearchEnv(task, budget=budget)
        for act_pair in ep["action_sequence"]:
            if not isinstance(act_pair, list) or len(act_pair) != 2:
                raise ValueError(f"Malformed action in replay for {expected_tid}: {act_pair!r}")
            act = (str(act_pair[0]), act_pair[1])
            env.step(act)

        if env.solved != bool(ep["solved"]):
            raise ValueError(f"Replay solved mismatch on {expected_tid}: {env.solved} != {ep['solved']}")
        if env.polarity != ep["polarity"]:
            raise ValueError(f"Replay polarity mismatch on {expected_tid}: {env.polarity} != {ep['polarity']}")
        if env.steps != env_steps_rec:
            raise ValueError(f"Replay env.steps mismatch on {expected_tid}: {env.steps} != {env_steps_rec}")

        if ep["solved"]:
            cert = ep["verified_cert"]
            if not isinstance(cert, dict):
                raise ValueError(f"Solved episode {expected_tid} missing verified_cert")
            # Independent strict verification of the stored certificate
            res = V.verify_certificate(pub, cert)
            if not res["ok"] or res["polarity"] != ep["polarity"]:
                false_certificates += 1
                raise ValueError(f"Stored certificate FAILED independent verification on {expected_tid}: {res}")
            if ep["polarity"] != task["gold_label"]:
                false_certificates += 1
                raise ValueError(f"SOUNDNESS VIOLATION on {expected_tid}: {ep['polarity']} != {task['gold_label']}")

            # Also verify the freshly replayed env certificate
            assert env.verified_cert is not None
            res_replay = V.verify_certificate(pub, env.verified_cert)
            if not res_replay["ok"] or res_replay["polarity"] != task["gold_label"]:
                false_certificates += 1
                raise ValueError(f"Replayed certificate FAILED verification on {expected_tid}: {res_replay}")

            certs_independently_verified += 1
            if ep["polarity"] == "positive":
                pos_verified += 1
            else:
                neg_verified += 1
        else:
            if ep["verified_cert"] is not None:
                raise ValueError(f"Unsolved episode {expected_tid} unexpectedly contains verified_cert")

        replayed_ok += 1

    # Recompute exact summary metrics and confirm bit-for-bit equality
    recomputed_summary = NPU.summarize_npu_episodes(episodes, budget=budget)
    if recomputed_summary != receipt["summary"]:
        raise ValueError("Recomputed NPU summary does not match stored summary in npu_receipt.json")

    return {
        "status": "FC15_NPU_AUDIT_PASS",
        "npu_receipt_sha256": receipt_sha256,
        "model_id": receipt["hardware"]["model_id"],
        "accelerator": receipt["hardware"]["accelerator"],
        "discrete_gpu_vram_mib": receipt["hardware"]["discrete_gpu_vram_mib"],
        "loops": receipt["hardware"]["loops"],
        "mode": receipt["hardware"]["mode"],
        "npu_dispatches_delta": receipt["hardware"]["npu_dispatches_delta"],
        "slice_per_split": per_split,
        "episodes_replayed": replayed_ok,
        "certificates_independently_verified": certs_independently_verified,
        "positive_verified": pos_verified,
        "negative_verified": neg_verified,
        "soundness_false_certificates": false_certificates,
        "summary": recomputed_summary,
    }


def evaluate_slice_comparison(
    receipt_path: Path = DEFAULT_NPU_RECEIPT,
    tasks: Sequence[dict[str, Any]] | None = None,
    precomputed_outcomes: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Apples-to-apples K=8 comparison of ALL 6 provers on the exact NPU slice."""
    if tasks is None:
        tasks = C.build_corpus()

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    per_split = int(receipt["slice"]["per_split"])
    slice_tasks = NPU.select_stratified_slice(tasks, per_split=per_split)
    slice_ids = {t["task_id"] for t in slice_tasks}
    K = int(receipt["summary"]["budget"])

    if precomputed_outcomes is None:
        _, precomputed_outcomes = NP.evaluate_experiment_a_with_outcomes(tasks)

    # random_legal over all 5 FC-14 seeds on exact slice
    rl_by_split = {sp: [0, 0] for sp in NPU.NPU_SPLITS}
    rl_by_fam = {fm: [0, 0] for fm in NPU.FAMILIES}
    rl_ok = 0
    rl_den = 0
    for sd in B.RANDOM_SEEDS:
        for t in slice_tasks:
            out = B.run_random_legal(t, K, sd)
            rl_den += 1
            rl_by_split[t["split"]][1] += 1
            rl_by_fam[t["family"]][1] += 1
            if out["solved"]:
                if out["polarity"] != t["gold_label"]:
                    raise RuntimeError(f"SOUNDNESS VIOLATION random_legal on {t['task_id']}")
                rl_ok += 1
                rl_by_split[t["split"]][0] += 1
                rl_by_fam[t["family"]][0] += 1

    def _summarize_slice_outcomes(outs: Sequence[dict[str, Any]]) -> dict[str, Any]:
        sp_acc = {sp: [0, 0] for sp in NPU.NPU_SPLITS}
        fm_acc = {fm: [0, 0] for fm in NPU.FAMILIES}
        ok = 0
        den = 0
        for o in outs:
            if o["task_id"] not in slice_ids:
                continue
            den += 1
            sp_acc[o["split"]][1] += 1
            fm_acc[o["family"]][1] += 1
            if o["solved"] and o["steps"] <= K:
                ok += 1
                sp_acc[o["split"]][0] += 1
                fm_acc[o["family"]][0] += 1
        return {
            "solved_num": ok,
            "solved_den": den,
            "solve_rate_bp": B.pct_basis_points(ok, den),
            "solve_rate": B.pct_str(ok, den),
            "by_split": {
                sp: {
                    "solved_num": sp_acc[sp][0],
                    "solved_den": sp_acc[sp][1],
                    "solve_rate": B.pct_str(sp_acc[sp][0], sp_acc[sp][1]),
                }
                for sp in NPU.NPU_SPLITS
            },
            "by_family": {
                fm: {
                    "solved_num": fm_acc[fm][0],
                    "solved_den": fm_acc[fm][1],
                    "solve_rate": B.pct_str(fm_acc[fm][0], fm_acc[fm][1]),
                }
                for fm in NPU.FAMILIES
            },
        }

    npu_k = receipt["summary"]["solve_curve"][str(K)]
    return {
        "budget": K,
        "slice_total_tasks": len(slice_tasks),
        "slice_per_split": per_split,
        "provers": {
            "random_legal_5seeds": {
                "solved_num": rl_ok,
                "solved_den": rl_den,
                "solve_rate_bp": B.pct_basis_points(rl_ok, rl_den),
                "solve_rate": B.pct_str(rl_ok, rl_den),
                "by_split": {
                    sp: {
                        "solved_num": rl_by_split[sp][0],
                        "solved_den": rl_by_split[sp][1],
                        "solve_rate": B.pct_str(rl_by_split[sp][0], rl_by_split[sp][1]),
                    }
                    for sp in NPU.NPU_SPLITS
                },
                "by_family": {
                    fm: {
                        "solved_num": rl_by_fam[fm][0],
                        "solved_den": rl_by_fam[fm][1],
                        "solve_rate": B.pct_str(rl_by_fam[fm][0], rl_by_fam[fm][1]),
                    }
                    for fm in NPU.FAMILIES
                },
            },
            "learned_linear": _summarize_slice_outcomes(precomputed_outcomes["learned_linear"]),
            "learned_mlp": _summarize_slice_outcomes(precomputed_outcomes["learned_mlp"]),
            "learned_symbolic_rel": _summarize_slice_outcomes(precomputed_outcomes["learned_symbolic_rel"]),
            "xdna2_npu_llm": {
                "model_id": receipt["hardware"]["model_id"],
                "solved_num": npu_k["solved_num"],
                "solved_den": npu_k["solved_den"],
                "solve_rate_bp": npu_k["solve_rate_bp"],
                "solve_rate": npu_k["solve_rate"],
                "by_split": {
                    sp: {
                        "solved_num": npu_k["by_split"][sp]["solved_num"],
                        "solved_den": npu_k["by_split"][sp]["solved_den"],
                        "solve_rate": npu_k["by_split"][sp]["solve_rate"],
                    }
                    for sp in NPU.NPU_SPLITS
                },
                "by_family": {
                    fm: {
                        "solved_num": npu_k["by_family"][fm]["solved_num"],
                        "solved_den": npu_k["by_family"][fm]["solved_den"],
                        "solve_rate": npu_k["by_family"][fm]["solve_rate"],
                    }
                    for fm in NPU.FAMILIES
                },
            },
            "obstruction_guided": _summarize_slice_outcomes(precomputed_outcomes["obstruction_guided"]),
        },
    }


def generate_offline_receipt(
    npu_receipt_path: Path = DEFAULT_NPU_RECEIPT,
) -> dict[str, Any]:
    """Generate the complete deterministic offline receipt for FC-15 CI auditing."""
    tasks = C.build_corpus()
    exp_a, raw_by_pol = NP.evaluate_experiment_a_with_outcomes(tasks)
    exp_b_audit = audit_npu_receipt(npu_receipt_path, tasks)
    slice_cmp = evaluate_slice_comparison(npu_receipt_path, tasks, precomputed_outcomes=raw_by_pol)
    return {
        "status": "FC15_OFFLINE_RECEIPT_PASS",
        "soundness_false_certificates": 0,
        "experiment_a": exp_a,
        "experiment_b_offline_audit": exp_b_audit,
        "slice_matched_k8_comparison": slice_cmp,
    }


def main() -> None:
    args = sys.argv[1:]
    if args == ["--audit-only"]:
        out = audit_npu_receipt()
        sys.stdout.write(json.dumps(out, indent=2) + "\n")
    elif args == ["--write"]:
        report = generate_offline_receipt()
        payload = json.dumps(report, indent=2) + "\n"
        DEFAULT_OFFLINE_RECEIPT.write_text(payload, encoding="utf-8", newline="\n")
        sys.stdout.write(payload)
    elif not args:
        report = generate_offline_receipt()
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
    else:
        raise SystemExit("usage: python3 audit_npu_receipt.py [--audit-only | --write]")


if __name__ == "__main__":
    main()
