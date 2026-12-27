"""Faithful port of Faith & Fate @1e90edb5 multi-digit multiplication.

Preserves exact digit-by-digit carry/residual partial-product scratchpad semantics
and builds compact, deterministic, parser-roundtrip-verified computation DAGs suited
for short-context RTX 3050 4 GiB evaluation (max_seq_len <= 512..768).

Upstream bug documented & fixed:
  In nouhadziri/faith-and-fate@1e90edb5 multiplication/graph_error_analysis.py line 91,
  `exp_add` summed `predict_graph.nodes[node]['value']` instead of `predict_graph.nodes[p]['value']`.
  Here we compute the true shifted partial-product sum over parent nodes `p`.
"""
from __future__ import annotations

import random
import re
from typing import Any

import networkx as nx

from ..graph_metrics import classify_dag_errors, compute_graph_metrics, make_empty_error_report


def _digits_lsb(x: int) -> list[int]:
    if x == 0:
        return [0]
    out: list[int] = []
    n = x
    while n > 0:
        out.append(n % 10)
        n //= 10
    return out


def analyze_carry_motif(x: int, y: int) -> dict[str, Any]:
    """Classify multiplication carry structure into compositional motifs."""
    dx = _digits_lsb(x)
    dy = _digits_lsb(y)
    has_zero = (0 in dx) or (0 in dy)
    max_chain = 0
    total_carries = 0
    had_double_carry = False
    partials: list[int] = []
    for j, b in enumerate(dy):
        carry = 0
        chain = 0
        for i, a in enumerate(dx):
            raw = a * b
            if raw >= 10:
                total_carries += 1
            s = raw + carry
            if i < len(dx) - 1:
                new_carry = s // 10
                if raw >= 10 and (raw % 10 + carry) >= 10:
                    had_double_carry = True
                if carry > 0 and new_carry > 0:
                    chain += 1
                elif new_carry > 0:
                    chain = 1
                else:
                    chain = 0
                max_chain = max(max_chain, chain)
                carry = new_carry
            else:
                carry = 0
        partials.append(b * x * (10 ** j))
    # Carry in final partial-product sum
    sum_carries = 0
    if len(partials) > 1:
        acc = partials[0]
        for p in partials[1:]:
            c = 0
            a, b = acc, p
            while a > 0 or b > 0 or c > 0:
                t = (a % 10) + (b % 10) + c
                if t >= 10:
                    sum_carries += 1
                    c = 1
                else:
                    c = 0
                a //= 10
                b //= 10
            acc += p
    total_carries += sum_carries

    if has_zero:
        motif = "zero_digit"
    elif max_chain >= 2 or had_double_carry:
        motif = "carry_chain"
    elif total_carries >= 1:
        motif = "single_carry"
    else:
        motif = "no_carry"
    return {
        "motif": motif,
        "has_zero": has_zero,
        "total_carries": total_carries,
        "max_carry_chain": max_chain,
        "sum_carries": sum_carries,
        "had_double_carry": had_double_carry,
    }


def generate_scratchpad_and_graph(x: int, y: int) -> tuple[str, nx.DiGraph, set[str], int]:
    """Generate compact exact step-by-step scratchpad AND gold computation DAG."""
    assert x >= 0 and y >= 0
    dx = _digits_lsb(x)
    dy = _digits_lsb(y)
    g = nx.DiGraph()
    base_nodes: set[str] = set()

    for i, a in enumerate(dx):
        nm = f"x{i}"
        g.add_node(nm, kind="input", value=a, rank=i)
        base_nodes.add(nm)
    for j, b in enumerate(dy):
        nm = f"y{j}"
        g.add_node(nm, kind="input", value=b, rank=j)
        base_nodes.add(nm)

    lines: list[str] = []
    pp_nodes: list[str] = []
    pp_vals: list[int] = []

    for j, b in enumerate(dy):
        carry = 0
        carry_node: str | None = None
        pp_label = chr(ord("A") + j)
        digit_nodes: list[tuple[int, str]] = []
        lines.append(f"Row {pp_label}: {x} * y{j}={b}")
        for i, a in enumerate(dx):
            raw = a * b
            p_node = f"p_{j}_{i}"
            g.add_node(p_node, kind="mul", value=raw, rank=i + j)
            g.add_edge(f"x{i}", p_node, operation="mul")
            g.add_edge(f"y{j}", p_node, operation="mul")

            total = raw + carry
            s_node = f"s_{j}_{i}"
            if carry_node is not None:
                g.add_node(s_node, kind="add_carry", value=total, rank=i + j)
                g.add_edge(p_node, s_node, operation="add")
                g.add_edge(carry_node, s_node, operation="add")
                prev_c = carry
            else:
                s_node = p_node
                prev_c = 0

            if i < len(dx) - 1:
                res = total % 10
                new_carry = total // 10
                r_node = f"r_{j}_{i}"
                c_node = f"c_{j}_{i}"
                g.add_node(r_node, kind="res", value=res, rank=i)
                g.add_edge(s_node, r_node, operation="mod10_res")
                g.add_node(c_node, kind="carry", value=new_carry, rank=i + 1)
                g.add_edge(s_node, c_node, operation="mod10_carry")
                digit_nodes.append((i, r_node))
                lines.append(f"  {pp_label}[{i}]: {a}*{b}+{prev_c}={total} -> d={res}, c={new_carry}")
                carry = new_carry
                carry_node = c_node
            else:
                digit_nodes.append((i, s_node))
                lines.append(f"  {pp_label}[{i}]: {a}*{b}+{prev_c}={total} -> d={total}, c=0")
                carry = 0
                carry_node = None

        pp_val = b * x
        pp_vals.append(pp_val)
        pp_node = f"pp_{j}"
        g.add_node(pp_node, kind="partial", value=pp_val, rank=j)
        for rank_i, dn in digit_nodes:
            g.add_edge(dn, pp_node, operation="concat")
        sh_val = pp_val * (10 ** j)
        sh_node = f"sh_{j}"
        g.add_node(sh_node, kind="shifted", value=sh_val, rank=j)
        g.add_edge(pp_node, sh_node, operation="shift10")
        pp_nodes.append(sh_node)
        lines.append(f"  {pp_label}={pp_val}, shift={sh_val}")

    prod = sum(v * (10 ** j) for j, v in enumerate(pp_vals))
    assert prod == x * y
    ans_node = "answer"
    g.add_node(ans_node, kind="answer", value=prod, rank=0)
    for sn in pp_nodes:
        g.add_edge(sn, ans_node, operation="sum")

    terms = " + ".join(str(v * (10 ** j)) for j, v in enumerate(pp_vals))
    lines.append(f"Sum: {terms} = {prod}")
    lines.append(f"Final Answer: {prod}")
    return "\n".join(lines), g, base_nodes, prod


def format_prompt(x: int, y: int, *, rewrite: bool = False) -> str:
    if not rewrite:
        return (
            f"Multiply {x} by {y} step by step using partial products and carries.\n"
            f"End with 'Final Answer: <integer>'.\n"
            f"Question: What is {x} times {y}?\n"
        )
    return (
        f"Compute the exact product of {x} and {y}. Show each row's digit-by-digit "
        f"product, carry, partial product, shifted value, and sum.\n"
        f"Conclude with 'Final Answer: <integer>'.\n"
        f"Task: {x} * {y} = ?\n"
    )


def build_example(
    root_id: str,
    seed: int,
    split: str,
    x: int,
    y: int,
    *,
    is_rewrite: bool = False,
    rewrite_kind: str = "orig",
) -> dict[str, Any]:
    scratch, gold_g, base_nodes, prod = generate_scratchpad_and_graph(x, y)
    metrics = compute_graph_metrics(gold_g, base_nodes)
    cinfo = analyze_carry_motif(x, y)
    dx_len, dy_len = len(str(x)), len(str(y))
    band = f"{max(dx_len, dy_len)}x{min(dx_len, dy_len)}"
    return {
        "item_id": f"{root_id}__{rewrite_kind}",
        "root_id": root_id,
        "seed": seed,
        "split": split,
        "task": "multiplication",
        "band": band,
        "motif": cinfo["motif"],
        "motif_meta": cinfo,
        "is_rewrite": is_rewrite,
        "rewrite_kind": rewrite_kind,
        "prompt": format_prompt(x, y, rewrite=is_rewrite),
        "completion": scratch,
        "gold_answer": str(prod),
        "inputs": {"x": x, "y": y},
        "graph_metrics": metrics,
        "verified": verify_solution(x, y, scratch),
    }


def make_pair(root_id: str, seed: int, split: str, x: int, y: int) -> list[dict[str, Any]]:
    """Return original + meaning-preserving rewrite pair (operand swap when x!=y, plus wording rewrite)."""
    orig = build_example(root_id, seed, split, x, y, is_rewrite=False, rewrite_kind="orig")
    rx, ry = (y, x) if x != y else (x, y)
    rw = build_example(root_id, seed, split, rx, ry, is_rewrite=True, rewrite_kind="rewrite_comm")
    return [orig, rw]


def verify_solution(x: int, y: int, text: str) -> bool:
    ans = parse_final_answer(text)
    return ans == x * y


def parse_final_answer(text: str) -> int | None:
    patterns = [
        r"Final\s+Answer\s*:\s*([0-9][0-9,]*)",
        r"=\s*([0-9][0-9,]*)\s*(?:###)?\s*$",
        r"answer\s+is\s+([0-9][0-9,]*)",
    ]
    for pat in patterns:
        ms = list(re.finditer(pat, text, flags=re.IGNORECASE | re.MULTILINE))
        if ms:
            return int(ms[-1].group(1).replace(",", ""))
    return None


_RE_STEP = re.compile(
    r"([A-Z])\[(\d+)\]\s*:\s*(\d+)\s*\*\s*(\d+)\s*\+\s*(\d+)\s*=\s*(\d+)\s*->\s*d\s*=\s*(\d+)\s*,\s*c\s*=\s*(\d+)"
)
_RE_PP = re.compile(r"^\s*([A-Z])\s*=\s*(\d+)\s*,\s*shift\s*=\s*(\d+)", flags=re.MULTILINE)
_RE_ROW = re.compile(r"Row\s+([A-Z])\s*:\s*(\d+)\s*\*\s*y(\d+)\s*=\s*(\d+)")


def parse_scratchpad_to_graph(x: int, y: int, text: str) -> tuple[nx.DiGraph, set[str]]:
    """Parse model-generated multiplication scratchpad into a DAG matching gold node names."""
    dx = _digits_lsb(x)
    dy = _digits_lsb(y)
    g = nx.DiGraph()
    base_nodes: set[str] = set()
    for i, a in enumerate(dx):
        g.add_node(f"x{i}", kind="input", value=a, rank=i)
        base_nodes.add(f"x{i}")
    for j, b in enumerate(dy):
        g.add_node(f"y{j}", kind="input", value=b, rank=j)
        base_nodes.add(f"y{j}")

    steps_by_row: dict[int, dict[int, tuple[int, int, int, int, int, int]]] = {}
    for m in _RE_STEP.finditer(text):
        j = ord(m.group(1)) - ord("A")
        i = int(m.group(2))
        a, b, prev_c, total, res, new_c = (int(m.group(k)) for k in range(3, 9))
        steps_by_row.setdefault(j, {})[i] = (a, b, prev_c, total, res, new_c)

    if not steps_by_row:
        raise ValueError("no_step_lines_parsed")

    pp_vals: dict[int, tuple[int, int]] = {}
    for m in _RE_PP.finditer(text):
        j = ord(m.group(1)) - ord("A")
        pp_vals[j] = (int(m.group(2)), int(m.group(3)))

    row_max_j = max(steps_by_row.keys())
    pp_nodes: list[str] = []
    for j in sorted(steps_by_row.keys()):
        if j >= len(dy):
            g.add_node(f"y{j}", kind="input", value=-1, rank=j)
        row_steps = steps_by_row[j]
        max_i = max(row_steps.keys())
        carry_node: str | None = None
        digit_nodes: list[tuple[int, str]] = []
        for i in sorted(row_steps.keys()):
            if i >= len(dx):
                g.add_node(f"x{i}", kind="input", value=-1, rank=i)
            a, b, prev_c, total, res, new_c = row_steps[i]
            p_node = f"p_{j}_{i}"
            # If carry is absent, p_node holds raw product = total - prev_c when model computes inline
            raw_val = (total - prev_c) if carry_node is not None else total
            if carry_node is None:
                p_val = total
            else:
                # Reconstruct model's implied a*b only if exact match; otherwise record total at s_node
                p_val = a * b if (a * b + prev_c == total) else raw_val
            g.add_node(p_node, kind="mul", value=p_val, rank=i + j)
            g.add_edge(f"x{i}", p_node, operation="mul")
            g.add_edge(f"y{j}", p_node, operation="mul")

            if carry_node is not None:
                s_node = f"s_{j}_{i}"
                g.add_node(s_node, kind="add_carry", value=total, rank=i + j)
                g.add_edge(p_node, s_node, operation="add")
                g.add_edge(carry_node, s_node, operation="add")
            else:
                s_node = p_node

            if i < len(dx) - 1:
                r_node = f"r_{j}_{i}"
                c_node = f"c_{j}_{i}"
                g.add_node(r_node, kind="res", value=res, rank=i)
                g.add_edge(s_node, r_node, operation="mod10_res")
                g.add_node(c_node, kind="carry", value=new_c, rank=i + 1)
                g.add_edge(s_node, c_node, operation="mod10_carry")
                digit_nodes.append((i, r_node))
                carry_node = c_node
            else:
                digit_nodes.append((i, s_node))
                carry_node = None

        if j in pp_vals:
            pp_v, sh_v = pp_vals[j]
            pp_node = f"pp_{j}"
            g.add_node(pp_node, kind="partial", value=pp_v, rank=j)
            for _, dn in digit_nodes:
                g.add_edge(dn, pp_node, operation="concat")
            sh_node = f"sh_{j}"
            g.add_node(sh_node, kind="shifted", value=sh_v, rank=j)
            g.add_edge(pp_node, sh_node, operation="shift10")
            pp_nodes.append(sh_node)

    ans = parse_final_answer(text)
    if ans is not None and pp_nodes:
        g.add_node("answer", kind="answer", value=ans, rank=0)
        for sn in pp_nodes:
            g.add_edge(sn, "answer", operation="sum")
    return g, base_nodes


def _eval_mult_local(node: str, preds: list[str], op: str, g: nx.DiGraph) -> Any:
    if op == "mul":
        return int(g.nodes[preds[0]]["value"]) * int(g.nodes[preds[1]]["value"])
    if op == "add":
        return sum(int(g.nodes[p]["value"]) for p in preds)
    if op == "mod10_res":
        return int(g.nodes[preds[0]]["value"]) % 10
    if op == "mod10_carry":
        return int(g.nodes[preds[0]]["value"]) // 10
    if op == "concat":
        # Concatenate digit nodes respecting rank (place value), handling multi-digit top node
        acc = 0
        for p in preds:
            acc += int(g.nodes[p]["value"]) * (10 ** int(g.nodes[p]["rank"]))
        return acc
    if op == "shift10":
        return int(g.nodes[preds[0]]["value"]) * (10 ** int(g.nodes[node]["rank"]))
    if op == "sum":
        # Fixed Faith & Fate upstream bug: sum parent values, NOT node's own value!
        return sum(int(g.nodes[p]["value"]) for p in preds)
    raise ValueError(f"Unknown multiplication op: {op}")


def evaluate_prediction(item: dict[str, Any], pred_text: str) -> dict[str, Any]:
    x, y = int(item["inputs"]["x"]), int(item["inputs"]["y"])
    gold_ans = x * y
    pred_ans = parse_final_answer(pred_text)
    exact = int(pred_ans == gold_ans)
    _, gold_g, base_nodes, _ = generate_scratchpad_and_graph(x, y)
    gold_non_base = len(set(gold_g.nodes) - base_nodes)
    try:
        pred_g, pred_base = parse_scratchpad_to_graph(x, y, pred_text)
        err = classify_dag_errors(pred_g, gold_g, base_nodes, _eval_mult_local)
        err["parse_ok"] = True
        err["parse_error"] = None
    except Exception as exc:
        err = make_empty_error_report(gold_non_base, str(exc))
    return {
        "final_correct": exact,
        "pred_answer": None if pred_ans is None else str(pred_ans),
        "gold_answer": str(gold_ans),
        **err,
    }


def sample_pair_for_band(
    rng: random.Random,
    dx_len: int,
    dy_len: int,
    *,
    allowed_motifs: set[str] | None = None,
    max_tries: int = 2000,
) -> tuple[int, int]:
    lo_x, hi_x = (1, 9) if dx_len == 1 else (10 ** (dx_len - 1), 10 ** dx_len - 1)
    lo_y, hi_y = (1, 9) if dy_len == 1 else (10 ** (dy_len - 1), 10 ** dy_len - 1)
    for _ in range(max_tries):
        x = rng.randint(lo_x, hi_x)
        y = rng.randint(lo_y, hi_y)
        info = analyze_carry_motif(x, y)
        if allowed_motifs is None or info["motif"] in allowed_motifs:
            return x, y
    raise RuntimeError(f"Could not sample ({dx_len},{dy_len}) in motifs={allowed_motifs}")
