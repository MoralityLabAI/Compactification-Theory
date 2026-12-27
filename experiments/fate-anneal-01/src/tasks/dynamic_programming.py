"""Faithful port of Faith & Fate @1e90edb5 Dynamic Programming (Max Non-Adjacent Subsequence Sum).

Preserves the exact backward DP recurrence `dp[i] = max(dp[i+1], input[i] + dp[i+2], 0)`
and lexicographically smallest forward reconstruction with `can_use_next_item` flag.

Upstream bug documented & fixed:
  In nouhadziri/faith-and-fate@1e90edb5 dynamic_programming/graph_error_analysis.py line 157,
  `compute_depth_graph` iterated `range(len(str(x)))` instead of `range(len(x))`.
  Here we iterate `range(len(arr))` over exact input nodes.
"""
from __future__ import annotations

import ast
import random
import re
from typing import Any

import networkx as nx

from ..graph_metrics import classify_dag_errors, compute_graph_metrics, make_empty_error_report


def solve_dp(arr: list[int]) -> tuple[list[int], list[int]]:
    n = len(arr)
    assert n >= 2
    dp = [0] * n
    dp[n - 1] = max(arr[n - 1], 0)
    dp[n - 2] = max(arr[n - 1], arr[n - 2], 0)
    for i in range(n - 3, -1, -1):
        dp[i] = max(dp[i + 1], arr[i] + dp[i + 2], 0)
    out: list[int] = []
    can_use = True
    for i in range(n - 2):
        if dp[i] == arr[i] + dp[i + 2] and can_use:
            out.append(1)
            can_use = False
        else:
            out.append(2)
            can_use = True
    if dp[n - 2] == arr[n - 2] and can_use:
        out.append(1)
        can_use = False
    else:
        out.append(2)
        can_use = True
    if dp[n - 1] == arr[n - 1] and can_use:
        out.append(1)
    else:
        out.append(2)
    return dp, out


def analyze_dp_motif(arr: list[int]) -> dict[str, Any]:
    dp, out = solve_dp(arr)
    n = len(arr)
    has_tie = False
    for i in range(n - 2):
        if dp[i] > 0 and dp[i + 1] == arr[i] + dp[i + 2]:
            has_tie = True
    all_nonpos = all(v <= 0 for v in arr)
    alt_signs = all((arr[i] > 0) != (arr[i + 1] > 0) for i in range(n - 1) if arr[i] != 0 and arr[i + 1] != 0) and any(v < 0 for v in arr) and any(v > 0 for v in arr)
    if all_nonpos:
        motif = "all_nonpos"
    elif has_tie:
        motif = "tie_break"
    elif alt_signs:
        motif = "alternating_sign"
    elif all(v > 0 for v in arr):
        motif = "all_positive"
    else:
        motif = "mixed_standard"
    return {
        "motif": motif,
        "has_tie": has_tie,
        "all_nonpos": all_nonpos,
        "n_selected": sum(1 for v in out if v == 1),
        "max_sum": dp[0],
    }


def generate_scratchpad_and_graph(arr: list[int]) -> tuple[str, nx.DiGraph, set[str], list[int]]:
    n = len(arr)
    dp, out = solve_dp(arr)
    g = nx.DiGraph()
    base_nodes: set[str] = set()
    for i, v in enumerate(arr):
        nm = f"input[{i}]"
        g.add_node(nm, kind="input", value=v)
        base_nodes.add(nm)
    g.add_node("can[0]", kind="input", value=True)
    base_nodes.add("can[0]")

    lines: list[str] = []
    # Base cases (backward DP matching Faith & Fate)
    g.add_node(f"dp[{n - 1}]", kind="max1_zero", value=dp[n - 1])
    g.add_edge(f"input[{n - 1}]", f"dp[{n - 1}]", operation="max1_zero")
    lines.append(f"dp[{n - 1}] = max(input[{n - 1}], 0) = max({arr[n - 1]}, 0) = {dp[n - 1]}")

    g.add_node(f"dp[{n - 2}]", kind="max2_zero", value=dp[n - 2])
    g.add_edge(f"input[{n - 2}]", f"dp[{n - 2}]", operation="max2_zero")
    g.add_edge(f"input[{n - 1}]", f"dp[{n - 2}]", operation="max2_zero")
    lines.append(f"dp[{n - 2}] = max(input[{n - 2}], input[{n - 1}], 0) = max({arr[n - 2]}, {arr[n - 1]}, 0) = {dp[n - 2]}")

    for i in range(n - 3, -1, -1):
        sum_nm = f"sum[{i}]"
        val_sum = arr[i] + dp[i + 2]
        g.add_node(sum_nm, kind="sum", value=val_sum)
        g.add_edge(f"input[{i}]", sum_nm, operation="sum")
        g.add_edge(f"dp[{i + 2}]", sum_nm, operation="sum")
        g.add_node(f"dp[{i}]", kind="max2_zero", value=dp[i])
        g.add_edge(f"dp[{i + 1}]", f"dp[{i}]", operation="max2_zero")
        g.add_edge(sum_nm, f"dp[{i}]", operation="max2_zero")
        lines.append(f"dp[{i}] = max(dp[{i + 1}], input[{i}]+dp[{i + 2}], 0) = max({dp[i + 1]}, {arr[i]}+{dp[i + 2]}, 0) = {dp[i]}")

    # Reconstruction
    lines.append("Reconstruct (can[0]=True):")
    can_use = True
    for i in range(n - 2):
        lhs = dp[i]
        rhs = arr[i] + dp[i + 2]
        eq_val = (lhs == rhs)
        eq_nm = f"eq[{i}]"
        g.add_node(eq_nm, kind="equals", value=eq_val)
        g.add_edge(f"dp[{i}]", eq_nm, operation="equals")
        g.add_edge(f"sum[{i}]", eq_nm, operation="equals")
        take_val = eq_val and can_use
        and_nm = f"take[{i}]"
        g.add_node(and_nm, kind="and", value=take_val)
        g.add_edge(eq_nm, and_nm, operation="and")
        g.add_edge(f"can[{i}]", and_nm, operation="and")
        out_nm = f"output[{i}]"
        g.add_node(out_nm, kind="map12", value=out[i])
        g.add_edge(and_nm, out_nm, operation="mapping_1_2")
        nxt_can = not take_val
        g.add_node(f"can[{i + 1}]", kind="not", value=nxt_can)
        g.add_edge(and_nm, f"can[{i + 1}]", operation="not")
        lines.append(
            f"i={i}: dp[{i}]==input[{i}]+dp[{i + 2}] ({lhs}=={arr[i]}+{dp[i + 2]}) & can={can_use} -> out[{i}]={out[i]}, can={nxt_can}"
        )
        can_use = nxt_can

    for idx in (n - 2, n - 1):
        eq_val = (dp[idx] == arr[idx])
        eq_nm = f"eq[{idx}]"
        g.add_node(eq_nm, kind="equals", value=eq_val)
        g.add_edge(f"dp[{idx}]", eq_nm, operation="equals")
        g.add_edge(f"input[{idx}]", eq_nm, operation="equals")
        take_val = eq_val and can_use
        and_nm = f"take[{idx}]"
        g.add_node(and_nm, kind="and", value=take_val)
        g.add_edge(eq_nm, and_nm, operation="and")
        g.add_edge(f"can[{idx}]", and_nm, operation="and")
        out_nm = f"output[{idx}]"
        g.add_node(out_nm, kind="map12", value=out[idx])
        g.add_edge(and_nm, out_nm, operation="mapping_1_2")
        if idx == n - 2:
            nxt_can = not take_val
            g.add_node(f"can[{idx + 1}]", kind="not", value=nxt_can)
            g.add_edge(and_nm, f"can[{idx + 1}]", operation="not")
            lines.append(
                f"i={idx}: dp[{idx}]==input[{idx}] ({dp[idx]}=={arr[idx]}) & can={can_use} -> out[{idx}]={out[idx]}, can={nxt_can}"
            )
            can_use = nxt_can
        else:
            lines.append(
                f"i={idx}: dp[{idx}]==input[{idx}] ({dp[idx]}=={arr[idx]}) & can={can_use} -> out[{idx}]={out[idx]}"
            )

    g.add_node("final_output", kind="concat", value=tuple(out))
    for i in range(n):
        g.add_edge(f"output[{i}]", "final_output", operation="concat")
    lines.append(f"Final Answer: output={out}")
    return "\n".join(lines), g, base_nodes, out


def format_prompt(arr: list[int], *, rewrite: bool = False) -> str:
    if not rewrite:
        return (
            "Find the max-sum non-adjacent subsequence (1=chosen, 2=unchosen; ties lexicographically smallest; empty sum=0).\n"
            "Use backward DP: dp[i] = max(dp[i+1], input[i]+dp[i+2], 0), then reconstruct forward with can flag.\n"
            f"End with 'Final Answer: output=[...]'.\nLet's solve input = {arr}.\n"
        )
    return (
        "Select non-adjacent integers maximizing total sum (1 means take, 2 means skip; break ties by smallest list; negative items may be skipped).\n"
        "Show dp[i] from right to left, then reconstruct output[0..n-1] left to right.\n"
        f"Conclude with 'Final Answer: output=[...]'.\nArray = {arr}\n"
    )


def build_example(
    root_id: str,
    seed: int,
    split: str,
    arr: list[int],
    *,
    is_rewrite: bool = False,
    rewrite_kind: str = "orig",
) -> dict[str, Any]:
    scratch, gold_g, base_nodes, out = generate_scratchpad_and_graph(arr)
    metrics = compute_graph_metrics(gold_g, base_nodes)
    minfo = analyze_dp_motif(arr)
    return {
        "item_id": f"{root_id}__{rewrite_kind}",
        "root_id": root_id,
        "seed": seed,
        "split": split,
        "task": "dynamic_programming",
        "band": f"n={len(arr)}",
        "motif": minfo["motif"],
        "motif_meta": minfo,
        "is_rewrite": is_rewrite,
        "rewrite_kind": rewrite_kind,
        "prompt": format_prompt(arr, rewrite=is_rewrite),
        "completion": scratch,
        "gold_answer": str(out),
        "inputs": {"arr": list(arr)},
        "graph_metrics": metrics,
        "verified": verify_solution(arr, scratch),
    }


def make_pair(root_id: str, seed: int, split: str, arr: list[int]) -> list[dict[str, Any]]:
    """Return original + paraphrase rewrite pair preserving exact input & optimal output."""
    return [
        build_example(root_id, seed, split, arr, is_rewrite=False, rewrite_kind="orig"),
        build_example(root_id, seed, split, arr, is_rewrite=True, rewrite_kind="rewrite_para"),
    ]


def parse_final_answer(text: str) -> list[int] | None:
    ms = list(re.finditer(r"output\s*=\s*(\[[0-9,\s-]+\])", text, flags=re.IGNORECASE))
    if not ms:
        return None
    try:
        vals = ast.literal_eval(ms[-1].group(1))
        if isinstance(vals, list) and all(isinstance(v, int) for v in vals):
            return vals
    except Exception:
        return None
    return None


def verify_solution(arr: list[int], text: str) -> bool:
    _, gold_out = solve_dp(arr)
    return parse_final_answer(text) == gold_out


_RE_DP1 = re.compile(r"dp\[(\d+)\]\s*=\s*max\(input\[(\d+)\],\s*0\)\s*=\s*max\(([-0-9]+),\s*0\)\s*=\s*([-0-9]+)")
_RE_DP2_BASE = re.compile(
    r"dp\[(\d+)\]\s*=\s*max\(input\[(\d+)\],\s*input\[(\d+)\],\s*0\)\s*=\s*max\(([-0-9]+),\s*([-0-9]+),\s*0\)\s*=\s*([-0-9]+)"
)
_RE_DPI = re.compile(
    r"dp\[(\d+)\]\s*=\s*max\(dp\[(\d+)\],\s*input\[(\d+)\]\s*\+\s*dp\[(\d+)\],\s*0\)\s*=\s*max\(([-0-9]+),\s*([-0-9]+)\s*\+\s*([-0-9]+),\s*0\)\s*=\s*([-0-9]+)"
)
_RE_REC_I = re.compile(
    r"i=(\d+):\s*dp\[(\d+)\]==input\[(\d+)\]\+dp\[(\d+)\]\s*\(([-0-9]+)==([-0-9]+)\+([-0-9]+)\)\s*&\s*can=(True|False)\s*->\s*out\[(\d+)\]=([12]),\s*can=(True|False)"
)
_RE_REC_BASE2 = re.compile(
    r"i=(\d+):\s*dp\[(\d+)\]==input\[(\d+)\]\s*\(([-0-9]+)==([-0-9]+)\)\s*&\s*can=(True|False)\s*->\s*out\[(\d+)\]=([12]),\s*can=(True|False)"
)
_RE_REC_BASE1 = re.compile(
    r"i=(\d+):\s*dp\[(\d+)\]==input\[(\d+)\]\s*\(([-0-9]+)==([-0-9]+)\)\s*&\s*can=(True|False)\s*->\s*out\[(\d+)\]=([12])(?![,\s]*can=)"
)


def parse_scratchpad_to_graph(arr: list[int], text: str) -> tuple[nx.DiGraph, set[str]]:
    n = len(arr)
    g = nx.DiGraph()
    base_nodes: set[str] = set()
    for i, v in enumerate(arr):
        g.add_node(f"input[{i}]", kind="input", value=v)
        base_nodes.add(f"input[{i}]")
    g.add_node("can[0]", kind="input", value=True)
    base_nodes.add("can[0]")

    parsed_any = False
    for m in _RE_DP1.finditer(text):
        i, inp, _, val = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
        g.add_node(f"dp[{i}]", kind="max1_zero", value=val)
        g.add_edge(f"input[{inp}]", f"dp[{i}]", operation="max1_zero")
        parsed_any = True
    for m in _RE_DP2_BASE.finditer(text):
        i, inp1, inp2, _, _, val = (int(m.group(k)) for k in range(1, 7))
        g.add_node(f"dp[{i}]", kind="max2_zero", value=val)
        g.add_edge(f"input[{inp1}]", f"dp[{i}]", operation="max2_zero")
        g.add_edge(f"input[{inp2}]", f"dp[{i}]", operation="max2_zero")
        parsed_any = True
    for m in _RE_DPI.finditer(text):
        i, ip1, inp, ip2, dp1, ai, dp2, val = (int(m.group(k)) for k in range(1, 9))
        s_nm = f"sum[{i}]"
        g.add_node(s_nm, kind="sum", value=ai + dp2)
        g.add_edge(f"input[{inp}]", s_nm, operation="sum")
        g.add_edge(f"dp[{ip2}]", s_nm, operation="sum")
        g.add_node(f"dp[{i}]", kind="max2_zero", value=val)
        g.add_edge(f"dp[{ip1}]", f"dp[{i}]", operation="max2_zero")
        g.add_edge(s_nm, f"dp[{i}]", operation="max2_zero")
        parsed_any = True

    if not parsed_any:
        raise ValueError("no_dp_nodes_parsed")

    for m in _RE_REC_I.finditer(text):
        i = int(m.group(1))
        dp_v, ai, dp2_v = int(m.group(5)), int(m.group(6)), int(m.group(7))
        can_cur = (m.group(8) == "True")
        out_i = int(m.group(10))
        can_nxt = (m.group(11) == "True")
        if f"sum[{i}]" not in g.nodes:
            g.add_node(f"sum[{i}]", kind="sum", value=ai + dp2_v)
            g.add_edge(f"input[{i}]", f"sum[{i}]", operation="sum")
            g.add_edge(f"dp[{i + 2}]", f"sum[{i}]", operation="sum")
        eq_nm = f"eq[{i}]"
        g.add_node(eq_nm, kind="equals", value=(dp_v == ai + dp2_v))
        g.add_edge(f"dp[{i}]", eq_nm, operation="equals")
        g.add_edge(f"sum[{i}]", eq_nm, operation="equals")
        and_nm = f"take[{i}]"
        g.add_node(and_nm, kind="and", value=((dp_v == ai + dp2_v) and can_cur))
        g.add_edge(eq_nm, and_nm, operation="and")
        if f"can[{i}]" not in g.nodes:
            g.add_node(f"can[{i}]", kind="not", value=can_cur)
        g.add_edge(f"can[{i}]", and_nm, operation="and")
        g.add_node(f"output[{i}]", kind="map12", value=out_i)
        g.add_edge(and_nm, f"output[{i}]", operation="mapping_1_2")
        g.add_node(f"can[{i + 1}]", kind="not", value=can_nxt)
        g.add_edge(and_nm, f"can[{i + 1}]", operation="not")

    for m in _RE_REC_BASE2.finditer(text):
        i = int(m.group(1))
        dp_v, ai = int(m.group(4)), int(m.group(5))
        can_cur = (m.group(6) == "True")
        out_i = int(m.group(8))
        can_nxt = (m.group(9) == "True")
        eq_nm = f"eq[{i}]"
        g.add_node(eq_nm, kind="equals", value=(dp_v == ai))
        g.add_edge(f"dp[{i}]", eq_nm, operation="equals")
        g.add_edge(f"input[{i}]", eq_nm, operation="equals")
        and_nm = f"take[{i}]"
        g.add_node(and_nm, kind="and", value=((dp_v == ai) and can_cur))
        g.add_edge(eq_nm, and_nm, operation="and")
        if f"can[{i}]" not in g.nodes:
            g.add_node(f"can[{i}]", kind="not", value=can_cur)
        g.add_edge(f"can[{i}]", and_nm, operation="and")
        g.add_node(f"output[{i}]", kind="map12", value=out_i)
        g.add_edge(and_nm, f"output[{i}]", operation="mapping_1_2")
        g.add_node(f"can[{i + 1}]", kind="not", value=can_nxt)
        g.add_edge(and_nm, f"can[{i + 1}]", operation="not")

    for m in _RE_REC_BASE1.finditer(text):
        i = int(m.group(1))
        dp_v, ai = int(m.group(4)), int(m.group(5))
        can_cur = (m.group(6) == "True")
        out_i = int(m.group(8))
        eq_nm = f"eq[{i}]"
        g.add_node(eq_nm, kind="equals", value=(dp_v == ai))
        g.add_edge(f"dp[{i}]", eq_nm, operation="equals")
        g.add_edge(f"input[{i}]", eq_nm, operation="equals")
        and_nm = f"take[{i}]"
        g.add_node(and_nm, kind="and", value=((dp_v == ai) and can_cur))
        g.add_edge(eq_nm, and_nm, operation="and")
        if f"can[{i}]" not in g.nodes:
            g.add_node(f"can[{i}]", kind="not", value=can_cur)
        g.add_edge(f"can[{i}]", and_nm, operation="and")
        g.add_node(f"output[{i}]", kind="map12", value=out_i)
        g.add_edge(and_nm, f"output[{i}]", operation="mapping_1_2")

    ans = parse_final_answer(text)
    if ans is not None:
        g.add_node("final_output", kind="concat", value=tuple(ans))
        for i in range(n):
            if f"output[{i}]" in g.nodes:
                g.add_edge(f"output[{i}]", "final_output", operation="concat")
    return g, base_nodes


def _eval_dp_local(node: str, preds: list[str], op: str, g: nx.DiGraph) -> Any:
    pvals = [g.nodes[p]["value"] for p in preds]
    if op == "max1_zero":
        return max(int(pvals[0]), 0)
    if op == "max2_zero":
        return max(max(int(p) for p in pvals), 0)
    if op == "sum":
        return sum(int(p) for p in pvals)
    if op == "equals":
        return pvals[0] == pvals[1]
    if op == "and":
        return bool(pvals[0]) and bool(pvals[1])
    if op == "not":
        return not bool(pvals[0])
    if op == "mapping_1_2":
        return 1 if bool(pvals[0]) else 2
    if op == "concat":
        def _idx(s: str) -> int:
            return int(s.split("[")[1].split("]")[0])
        return tuple(int(g.nodes[p]["value"]) for p in sorted(preds, key=_idx))
    raise ValueError(f"Unknown DP op: {op}")


def evaluate_prediction(item: dict[str, Any], pred_text: str) -> dict[str, Any]:
    arr = [int(v) for v in item["inputs"]["arr"]]
    _, gold_out = solve_dp(arr)
    pred_out = parse_final_answer(pred_text)
    exact = int(pred_out == gold_out)
    _, gold_g, base_nodes, _ = generate_scratchpad_and_graph(arr)
    gold_non_base = len(set(gold_g.nodes) - base_nodes)
    try:
        pred_g, _ = parse_scratchpad_to_graph(arr, pred_text)
        err = classify_dag_errors(pred_g, gold_g, base_nodes, _eval_dp_local)
        err["parse_ok"] = True
        err["parse_error"] = None
    except Exception as exc:
        err = make_empty_error_report(gold_non_base, str(exc))
    return {
        "final_correct": exact,
        "pred_answer": None if pred_out is None else str(pred_out),
        "gold_answer": str(gold_out),
        **err,
    }


def sample_arr_for_band(
    rng: random.Random,
    n: int,
    *,
    allowed_motifs: set[str] | None = None,
    min_val: int = -5,
    max_val: int = 5,
    max_tries: int = 1000,
) -> list[int]:
    for _ in range(max_tries):
        if allowed_motifs == {"all_nonpos"}:
            arr = [rng.randint(min_val, 0) for _ in range(n)]
        elif allowed_motifs == {"all_positive"}:
            arr = [rng.randint(1, max_val) for _ in range(n)]
        elif allowed_motifs == {"tie_break"}:
            arr = [rng.randint(1, max_val) for _ in range(n)]
        else:
            arr = [rng.randint(min_val, max_val) for _ in range(n)]
        info = analyze_dp_motif(arr)
        if allowed_motifs is None or info["motif"] in allowed_motifs:
            return arr
    raise RuntimeError(f"Could not sample DP n={n} in motifs={allowed_motifs}")
