"""Fresh procedural generators & exact verifiers for Track A (math, logic, CSP, state tracking).

Guarantees:
- Strictly disjoint RNG seeds across `train`, `dev`, `confirm`, and `confirm_shifted_depth`.
- Exact deterministic ground-truth solvers & answer parsers.
- Equal task information between structured TRM tokens and natural-language Basil-1B prompts.
- Variable recursion depth for shifted-depth extrapolation evaluation.
"""

from __future__ import annotations

import random
import re
from typing import Any

# Compact shared vocabulary for TRM students (covers all 4 families cleanly)
VOCAB_TOKENS: list[str] = [
    "<PAD>", "<BOS>", "<EOS>", "<SEP>",
    "<MATH>", "<LOGIC>", "<CSP>", "<STATE>",
    "=", "_", "->", "(", ")",
    # Operations / logic / state symbols
    "ADD", "SUB", "MUL", "NEG",
    "AND", "OR", "XOR", "NAND", "NOR", "IMP",
    "T", "F",
    "INC", "DEC", "DBL", "FLIP", "STAY", "STEP2",
    "S0", "S1", "S2", "S3", "S4",
    "R0", "R1", "R2", "R3",
    "LT", "GT", "Q",
    # Digits 0..18 for mod-19 math, 1..4 CSP, 0..4 state
    *[f"N{i}" for i in range(19)],
    # Class labels (unified 26-class answer space? We map answer tokens directly into vocab!)
    # Answer index 0..25:
    #   math:  N0..N18 (0..18)
    #   logic: F (19), T (20)
    #   csp:   N1..N4 (mapped to 1..4 via exact value, or dedicated tokens)
    #   state: S0..S4 (21..25)
]
TOKEN_TO_ID: dict[str, int] = {t: i for i, t in enumerate(VOCAB_TOKENS)}
ID_TO_TOKEN: dict[int, str] = {i: t for i, t in enumerate(VOCAB_TOKENS)}
VOCAB_SIZE = len(VOCAB_TOKENS)
MAX_SEQ_LEN = 40

# Canonical 26-way unified answer space (exact bijection per task family!)
# 0..18: math integer mod 19
# 19..20: logic FALSE (19), TRUE (20)
# 21..24: CSP digit 1..4 -> 21 + (d - 1) ... wait keep separate from state:
# Let's make 30-way unified answer space with zero collisions across families:
#   math  0..18 -> 0..18
#   logic F,T   -> 19, 20
#   csp   1..4  -> 21..24
#   state 0..4  -> 25..29
NUM_CLASSES = 30
FAMILY_VALID_CLASSES: dict[str, list[int]] = {
    "math_eval": list(range(0, 19)),
    "logic_bool": [19, 20],
    "csp_grid": [21, 22, 23, 24],
    "state_track": [25, 26, 27, 28, 29],
}


def encode_tokens(tokens: list[str], max_len: int = MAX_SEQ_LEN) -> list[int]:
    ids = [TOKEN_TO_ID["<BOS>"]] + [TOKEN_TO_ID[t] for t in tokens[: max_len - 2]] + [TOKEN_TO_ID["<EOS>"]]
    if len(ids) < max_len:
        ids.extend([TOKEN_TO_ID["<PAD>"]] * (max_len - len(ids)))
    return ids


def class_to_canonical_str(family: str, cls_id: int) -> str:
    if family == "math_eval":
        return str(cls_id)
    if family == "logic_bool":
        return "TRUE" if cls_id == 20 else "FALSE"
    if family == "csp_grid":
        return str(cls_id - 20)
    if family == "state_track":
        return f"S{cls_id - 25}"
    raise ValueError(f"unknown family: {family}")


# ---------------------------------------------------------------------------
# 1. Modular arithmetic chain (`math_eval`, mod 19)
# ---------------------------------------------------------------------------

def _gen_math(rng: random.Random, idx: int, depth: int, split: str) -> dict[str, Any]:
    mod = 19
    val = rng.randint(0, mod - 1)
    cur = val
    ops = []
    tokens = ["<MATH>", f"N{val}"]
    nl_steps = [f"Start with x = {val}."]
    trace_vals = [cur]
    for _ in range(depth):
        op = rng.choice(["ADD", "SUB", "MUL"])
        c = rng.randint(1, 9) if op != "MUL" else rng.randint(2, 5)
        if op == "ADD":
            cur = (cur + c) % mod
            nl_steps.append(f"Add {c} (mod 19).")
        elif op == "SUB":
            cur = (cur - c) % mod
            nl_steps.append(f"Subtract {c} (mod 19).")
        else:
            cur = (cur * c) % mod
            nl_steps.append(f"Multiply by {c} (mod 19).")
        ops.append((op, c))
        tokens.extend([op, f"N{c}"])
        trace_vals.append(cur)
    tokens.extend(["<SEP>", "Q"])
    prompt = (
        "Compute the final value modulo 19 (result in 0..18).\n"
        + " ".join(nl_steps)
        + "\nReply with ONLY the single integer."
    )
    return {
        "id": f"{split}_math_{idx:05d}_d{depth}",
        "family": "math_eval",
        "split": split,
        "depth": depth,
        "tokens": tokens,
        "input_ids": encode_tokens(tokens),
        "target_class": cur,
        "target_str": str(cur),
        "trace_final_intermediates": trace_vals[1:],
        "prompt": prompt,
    }


# ---------------------------------------------------------------------------
# 2. Multi-step Boolean circuit (`logic_bool`)
# ---------------------------------------------------------------------------

def _apply_bool(op: str, a: bool, b: bool) -> bool:
    if op == "AND":
        return a and b
    if op == "OR":
        return a or b
    if op == "XOR":
        return a ^ b
    if op == "NAND":
        return not (a and b)
    if op == "NOR":
        return not (a or b)
    if op == "IMP":
        return (not a) or b
    raise ValueError(op)


def _gen_logic(rng: random.Random, idx: int, depth: int, split: str) -> dict[str, Any]:
    cur = rng.choice([True, False])
    tokens = ["<LOGIC>", "T" if cur else "F"]
    nl_steps = [f"Start with v = {'TRUE' if cur else 'FALSE'}."]
    for _ in range(depth):
        op = rng.choice(["AND", "OR", "XOR", "NAND", "NOR", "IMP"])
        rhs = rng.choice([True, False])
        cur = _apply_bool(op, cur, rhs)
        tokens.extend([op, "T" if rhs else "F"])
        nl_steps.append(f"Update v = v {op} {'TRUE' if rhs else 'FALSE'}.")
    tokens.extend(["<SEP>", "Q"])
    target_str = "TRUE" if cur else "FALSE"
    prompt = (
        "Evaluate this sequential Boolean expression step by step.\n"
        + " ".join(nl_steps)
        + "\nReply with ONLY TRUE or FALSE."
    )
    return {
        "id": f"{split}_logic_{idx:05d}_d{depth}",
        "family": "logic_bool",
        "split": split,
        "depth": depth,
        "tokens": tokens,
        "input_ids": encode_tokens(tokens),
        "target_class": 20 if cur else 19,
        "target_str": target_str,
        "prompt": prompt,
    }


# ---------------------------------------------------------------------------
# 3. Compact 4x4 Latin-square CSP (`csp_grid`, exact unique solution)
# ---------------------------------------------------------------------------

_BASE_LATIN_4 = [
    [1, 2, 3, 4],
    [2, 1, 4, 3],
    [3, 4, 1, 2],
    [4, 3, 2, 1],
]


def _random_latin_4(rng: random.Random) -> list[list[int]]:
    grid = [row[:] for row in _BASE_LATIN_4]
    rows = list(range(4))
    cols = list(range(4))
    syms = [1, 2, 3, 4]
    rng.shuffle(rows)
    rng.shuffle(cols)
    rng.shuffle(syms)
    sym_map = {i + 1: syms[i] for i in range(4)}
    return [[sym_map[grid[r][c]] for c in cols] for r in rows]


def _count_latin4_solutions(grid: list[list[int]], limit: int = 2) -> int:
    empties = [(r, c) for r in range(4) for c in range(4) if grid[r][c] == 0]
    if not empties:
        return 1
    found = 0

    def dfs(k: int) -> None:
        nonlocal found
        if found >= limit:
            return
        if k == len(empties):
            found += 1
            return
        r, c = empties[k]
        used = {grid[r][j] for j in range(4)} | {grid[i][c] for i in range(4)}
        for d in (1, 2, 3, 4):
            if d not in used:
                grid[r][c] = d
                dfs(k + 1)
                grid[r][c] = 0

    dfs(0)
    return found


def _gen_csp(rng: random.Random, idx: int, n_holes: int, split: str) -> dict[str, Any]:
    sol = _random_latin_4(rng)
    puzzle = [row[:] for row in sol]
    coords = [(r, c) for r in range(4) for c in range(4)]
    rng.shuffle(coords)
    removed = []
    for r, c in coords:
        if len(removed) >= n_holes:
            break
        old = puzzle[r][c]
        puzzle[r][c] = 0
        if _count_latin4_solutions([row[:] for row in puzzle], limit=2) == 1:
            removed.append((r, c))
        else:
            puzzle[r][c] = old
    # Ensure at least 1 removed cell and pick query cell among removed
    if not removed:
        r, c = 0, 0
        puzzle[r][c] = 0
        removed.append((r, c))
    qr, qc = rng.choice(removed)
    ans = sol[qr][qc]

    tokens = ["<CSP>"]
    for r in range(4):
        tokens.append(f"R{r}")
        for c in range(4):
            v = puzzle[r][c]
            tokens.append("_" if v == 0 else f"N{v}")
    tokens.extend(["<SEP>", "Q", f"R{qr}", f"N{qc}"])

    grid_str = "\n".join(
        f"Row {r}: " + " ".join("_" if puzzle[r][c] == 0 else str(puzzle[r][c]) for c in range(4))
        for r in range(4)
    )
    prompt = (
        "In this 4x4 Latin square, every row and every column contains each digit 1, 2, 3, 4 exactly once.\n"
        f"{grid_str}\n"
        f"What digit goes in Row {qr}, Column {qc} (0-indexed)? Reply with ONLY a single digit 1-4."
    )
    return {
        "id": f"{split}_csp_{idx:05d}_h{len(removed)}",
        "family": "csp_grid",
        "split": split,
        "depth": len(removed),
        "tokens": tokens,
        "input_ids": encode_tokens(tokens),
        "target_class": 20 + ans,  # 21..24
        "target_str": str(ans),
        "prompt": prompt,
    }


# ---------------------------------------------------------------------------
# 4. Finite-state transition tracking (`state_track`, 5 states)
# ---------------------------------------------------------------------------

def _gen_state(rng: random.Random, idx: int, depth: int, split: str) -> dict[str, Any]:
    s = rng.randint(0, 4)
    tokens = ["<STATE>", f"S{s}"]
    nl_steps = [f"Start at state S{s}."]
    for _ in range(depth):
        cmd = rng.choice(["INC", "DEC", "STEP2", "FLIP", "STAY"])
        if cmd == "INC":
            s = (s + 1) % 5
            nl_steps.append("INC (state = (state+1) mod 5).")
        elif cmd == "DEC":
            s = (s - 1) % 5
            nl_steps.append("DEC (state = (state-1) mod 5).")
        elif cmd == "STEP2":
            s = (s + 2) % 5
            nl_steps.append("STEP2 (state = (state+2) mod 5).")
        elif cmd == "FLIP":
            s = (4 - s) % 5
            nl_steps.append("FLIP (state = 4 - state).")
        else:
            nl_steps.append("STAY (state unchanged).")
        tokens.append(cmd)
    tokens.extend(["<SEP>", "Q"])
    prompt = (
        "Track a 5-state machine with states S0, S1, S2, S3, S4.\n"
        + " ".join(nl_steps)
        + "\nReply with ONLY the final state label (e.g. S2)."
    )
    return {
        "id": f"{split}_state_{idx:05d}_d{depth}",
        "family": "state_track",
        "split": split,
        "depth": depth,
        "tokens": tokens,
        "input_ids": encode_tokens(tokens),
        "target_class": 25 + s,
        "target_str": f"S{s}",
        "prompt": prompt,
    }


def generate_track_a_split(
    split: str,
    n_per_family: int,
    seed: int,
    shifted_depth: bool = False,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for i in range(n_per_family):
        if shifted_depth:
            items.append(_gen_math(rng, i, rng.randint(6, 8), split))
            items.append(_gen_logic(rng, i, rng.randint(6, 8), split))
            items.append(_gen_csp(rng, i, rng.randint(7, 9), split))
            items.append(_gen_state(rng, i, rng.randint(7, 10), split))
        else:
            items.append(_gen_math(rng, i, rng.randint(2, 4), split))
            items.append(_gen_logic(rng, i, rng.randint(2, 4), split))
            items.append(_gen_csp(rng, i, rng.randint(3, 5), split))
            items.append(_gen_state(rng, i, rng.randint(3, 5), split))
    return items


def parse_basil_track_a_answer(family: str, raw_text: str) -> tuple[int | None, str]:
    """Parse Basil-1B answer strictly into the canonical class ID (None if unparseable)."""
    txt = raw_text.strip()
    # Strip optional </think> preamble if emitted
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[1].strip()
    if family == "math_eval":
        m = re.search(r"-?\d+", txt)
        if m:
            v = int(m.group(0)) % 19
            return v, str(v)
        return None, ""
    if family == "logic_bool":
        u = txt.upper()
        # Look at first occurrence of TRUE or FALSE
        mt = re.search(r"\bTRUE\b", u)
        mf = re.search(r"\bFALSE\b", u)
        if mt and (not mf or mt.start() < mf.start()):
            return 20, "TRUE"
        if mf:
            return 19, "FALSE"
        return None, ""
    if family == "csp_grid":
        m = re.search(r"\b([1-4])\b", txt)
        if m:
            d = int(m.group(1))
            return 20 + d, str(d)
        return None, ""
    if family == "state_track":
        m = re.search(r"\bS([0-4])\b", txt.upper())
        if m:
            s = int(m.group(1))
            return 25 + s, f"S{s}"
        m2 = re.search(r"\b([0-4])\b", txt)
        if m2:
            s = int(m2.group(1))
            return 25 + s, f"S{s}"
        return None, ""
    raise ValueError(f"unknown family: {family}")


def verify_track_a_item(item: dict[str, Any], pred_class: int | None) -> bool:
    return pred_class is not None and int(pred_class) == int(item["target_class"])
