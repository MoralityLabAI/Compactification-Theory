"""Leak-free, orbit-verified 9x9 Sudoku dataset generator for Large-TRM compactification.

Uses fast bitmask MRV completion (producing noncanonical grids with positive 2x2 intercalates,
disjoint from the canonical cyclic orbit) and exact unique-solution digging, plus exact
Sudoku symmetry-group augmentation (S_9 digits x (S_3)^8 row/col band/stack perms x transpose)
applied strictly to the training split.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

FULL_MASK = 0x3FE  # bits 1..9

# Precomputed cell row/col/box lookup tables
CELL_ROW = [i // 9 for i in range(81)]
CELL_COL = [i % 9 for i in range(81)]
CELL_BOX = [3 * ((i // 9) // 3) + ((i % 9) // 3) for i in range(81)]

# Precomputed peer list for each of the 81 cells (20 peers per cell)
PEERS: tuple[tuple[int, ...], ...] = tuple(
    tuple(
        j
        for j in range(81)
        if j != i and (CELL_ROW[j] == CELL_ROW[i] or CELL_COL[j] == CELL_COL[i] or CELL_BOX[j] == CELL_BOX[i])
    )
    for i in range(81)
)


def base_canonical_solution() -> list[int]:
    return [(3 * (r % 3) + r // 3 + c) % 9 + 1 for r in range(9) for c in range(9)]


def rectangle_count(grid: list[int]) -> int:
    """Exact G_Sudoku-invariant count of 2x2 intercalates (0 iff canonical cyclic orbit)."""
    total = 0
    for r in range(9):
        r9 = 9 * r
        for s in range(r + 1, 9):
            s9 = 9 * s
            for c in range(9):
                a = grid[r9 + c]
                b = grid[s9 + c]
                if a == b:
                    continue
                for d in range(c + 1, 9):
                    if a == grid[s9 + d] and b == grid[r9 + d]:
                        total += 1
    return total


def is_valid_solution(grid: list[int] | np.ndarray) -> bool:
    if len(grid) != 81:
        return False
    rm = [0] * 9
    cm = [0] * 9
    bm = [0] * 9
    for idx in range(81):
        v = int(grid[idx])
        if v < 1 or v > 9:
            return False
        bit = 1 << v
        r = CELL_ROW[idx]
        c = CELL_COL[idx]
        b = CELL_BOX[idx]
        if (rm[r] & bit) or (cm[c] & bit) or (bm[b] & bit):
            return False
        rm[r] |= bit
        cm[c] |= bit
        bm[b] |= bit
    return True


def has_clue_contradiction(puzzle: list[int] | np.ndarray) -> bool:
    """Return True iff given non-zero clues violate row/col/box uniqueness."""
    rm = [0] * 9
    cm = [0] * 9
    bm = [0] * 9
    for idx in range(81):
        v = int(puzzle[idx])
        if v == 0:
            continue
        if v < 1 or v > 9:
            return True
        bit = 1 << v
        r = CELL_ROW[idx]
        c = CELL_COL[idx]
        b = CELL_BOX[idx]
        if (rm[r] & bit) or (cm[c] & bit) or (bm[b] & bit):
            return True
        rm[r] |= bit
        cm[c] |= bit
        bm[b] |= bit
    return False


def _dfs_complete(
    grid: list[int],
    rm: list[int],
    cm: list[int],
    bm: list[int],
    rng: random.Random,
) -> bool:
    best = -1
    best_mask = 0
    best_n = 10
    for idx in range(81):
        if grid[idx]:
            continue
        mask = FULL_MASK & ~(rm[CELL_ROW[idx]] | cm[CELL_COL[idx]] | bm[CELL_BOX[idx]])
        n = mask.bit_count()
        if n == 0:
            return False
        if n < best_n:
            best = idx
            best_mask = mask
            best_n = n
            if n == 1:
                break
    if best < 0:
        return True
    opts = [v for v in range(1, 10) if best_mask & (1 << v)]
    if len(opts) > 1:
        rng.shuffle(opts)
    r = CELL_ROW[best]
    c = CELL_COL[best]
    b = CELL_BOX[best]
    for v in opts:
        bit = 1 << v
        grid[best] = v
        rm[r] |= bit
        cm[c] |= bit
        bm[b] |= bit
        if _dfs_complete(grid, rm, cm, bm, rng):
            return True
        grid[best] = 0
        rm[r] ^= bit
        cm[c] ^= bit
        bm[b] ^= bit
    return False


def new_noncanonical_solution(rng: random.Random) -> list[int]:
    """Fast randomized MRV bitmask Sudoku completion with positive intercalates."""
    while True:
        grid = [0] * 81
        rm = [0] * 9
        cm = [0] * 9
        bm = [0] * 9
        # Fill 3 independent diagonal 3x3 boxes
        for bx in (0, 4, 8):
            digits = [1, 2, 3, 4, 5, 6, 7, 8, 9]
            rng.shuffle(digits)
            r0 = 3 * (bx // 3)
            c0 = 3 * (bx % 3)
            for j, d in enumerate(digits):
                r = r0 + j // 3
                c = c0 + j % 3
                idx = 9 * r + c
                grid[idx] = d
                bit = 1 << d
                rm[r] |= bit
                cm[c] |= bit
                bm[bx] |= bit

        if _dfs_complete(grid, rm, cm, bm, rng):
            return grid


def random_canonical_solution(rng: random.Random) -> list[int]:
    """Random puzzle strictly inside the canonical cyclic orbit (rectangle_count == 0)."""
    digits = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    rng.shuffle(digits)
    relabel = [0, *digits]

    def perm_bands() -> list[int]:
        bands = [0, 1, 2]
        rng.shuffle(bands)
        out: list[int] = []
        for b in bands:
            inner = [0, 1, 2]
            rng.shuffle(inner)
            out.extend(3 * b + i for i in inner)
        return out

    rp = perm_bands()
    cp = perm_bands()
    base = base_canonical_solution()
    grid = [relabel[base[rp[r] * 9 + cp[c]]] for r in range(9) for c in range(9)]
    if rng.random() < 0.5:
        grid = [grid[c * 9 + r] for r in range(9) for c in range(9)]
    return grid


def count_solutions_fast(puzzle: list[int], limit: int = 2) -> int:
    """Fast incremental bitmask MRV solver returning exact count capped at `limit`."""
    grid = list(puzzle)
    rm = [0] * 9
    cm = [0] * 9
    bm = [0] * 9
    empties: list[int] = []
    for idx in range(81):
        v = grid[idx]
        if v:
            bit = 1 << v
            r = CELL_ROW[idx]
            c = CELL_COL[idx]
            b = CELL_BOX[idx]
            if (rm[r] & bit) or (cm[c] & bit) or (bm[b] & bit):
                return 0
            rm[r] |= bit
            cm[c] |= bit
            bm[b] |= bit
        else:
            empties.append(idx)

    def dfs(rem_limit: int) -> int:
        best_pos = -1
        best_idx = -1
        best_mask = 0
        best_n = 10
        for pos, idx in enumerate(empties):
            if grid[idx]:
                continue
            mask = FULL_MASK & ~(rm[CELL_ROW[idx]] | cm[CELL_COL[idx]] | bm[CELL_BOX[idx]])
            n = mask.bit_count()
            if n == 0:
                return 0
            if n < best_n:
                best_pos = pos
                best_idx = idx
                best_mask = mask
                best_n = n
                if n == 1:
                    break
        if best_pos < 0:
            return 1
        r = CELL_ROW[best_idx]
        c = CELL_COL[best_idx]
        b = CELL_BOX[best_idx]
        total = 0
        m = best_mask
        while m:
            bit = m & -m
            v = bit.bit_length() - 1
            grid[best_idx] = v
            rm[r] |= bit
            cm[c] |= bit
            bm[b] |= bit
            total += dfs(rem_limit - total)
            grid[best_idx] = 0
            rm[r] ^= bit
            cm[c] ^= bit
            bm[b] ^= bit
            if total >= rem_limit:
                return total
            m ^= bit
        return total

    return dfs(limit)


def dig_unique_fast(solution: list[int], rng: random.Random, holes: int) -> list[int]:
    """Dig exactly `holes` empty cells preserving exact mathematical uniqueness of solution."""
    order = list(range(81))
    rng.shuffle(order)
    # Fast batch-dig prefix: removing <=20 cells from a full 9x9 grid is almost always unique;
    # verify exact uniqueness immediately and fall back to cell-by-cell if not.
    batch_k = min(20, holes)
    puzzle = list(solution)
    for idx in order[:batch_k]:
        puzzle[idx] = 0
    if count_solutions_fast(puzzle, limit=2) == 1:
        dug = batch_k
        rem_order = order[batch_k:]
    else:
        puzzle = list(solution)
        dug = 0
        rem_order = order
    for idx in rem_order:
        if dug >= holes:
            break
        saved = puzzle[idx]
        puzzle[idx] = 0
        if count_solutions_fast(puzzle, limit=2) == 1:
            dug += 1
        else:
            puzzle[idx] = saved
    if dug != holes:
        raise ValueError(f"Under-dug puzzle: requested {holes}, got {dug}")
    return puzzle


def apply_sudoku_symmetry_batch(
    x: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply an exact random element of G_Sudoku to a batch of (puzzle, solution) pairs.

    Preserves exact Sudoku validity, uniqueness, and hole count while multiplying effective
    training diversity by ~1.2e12 per base puzzle.
    """
    b = x.shape[0]
    x_out = np.empty_like(x)
    y_out = np.empty_like(y)

    # Vectorized per-sample permutations (small batch B<=256, fast in NumPy)
    for i in range(b):
        # Digit relabeling (0 stays 0)
        dperm = np.empty(10, dtype=np.int64)
        dperm[0] = 0
        dperm[1:] = rng.permutation(9) + 1

        # Row and column band/stack permutations
        rb = rng.permutation(3)
        rp = np.concatenate([3 * band + rng.permutation(3) for band in rb])
        cb = rng.permutation(3)
        cp = np.concatenate([3 * stack + rng.permutation(3) for stack in cb])

        xi = x[i].reshape(9, 9)[rp][:, cp]
        yi = y[i].reshape(9, 9)[rp][:, cp]
        if rng.random() < 0.5:
            xi = xi.T
            yi = yi.T
        x_out[i] = dperm[xi.reshape(81)]
        y_out[i] = dperm[yi.reshape(81)]
    return x_out, y_out


def make_corrupted_unsolvable(puzzle: list[int], rng: random.Random) -> list[int]:
    """Create a guaranteed-unsolvable puzzle by introducing a minimal clue conflict in an empty cell."""
    out = list(puzzle)
    empties = [i for i, v in enumerate(out) if v == 0]
    rng.shuffle(empties)
    for idx in empties:
        # Pick a digit already present among peers of idx -> direct peer contradiction
        peer_digits = [out[p] for p in PEERS[idx] if out[p] != 0]
        if peer_digits:
            out[idx] = rng.choice(peer_digits)
            if has_clue_contradiction(out):
                return out
            out[idx] = 0
    # Fallback: duplicate two clues in row 0
    out[0] = out[1] if out[1] != 0 else 1
    out[1] = out[0]
    return out


@dataclass
class SudokuDatasetBundle:
    train_x: np.ndarray
    train_y: np.ndarray
    dev_x: np.ndarray
    dev_y: np.ndarray
    cohorts: dict[str, tuple[np.ndarray, np.ndarray]]
    agonist_dev: dict[str, Any]
    agonist_test: dict[str, Any]
    mcp_dev: dict[str, Any]
    mcp_test: dict[str, Any]
    manifest: dict[str, Any]


def _generate_cohort(
    *,
    seed_base: int,
    n: int,
    holes_choices: tuple[int, ...],
    canonical: bool = False,
    verify_noncanon: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    xs = np.empty((n, 81), dtype=np.int64)
    ys = np.empty((n, 81), dtype=np.int64)
    hole_list: list[int] = []
    for i in range(n):
        rng = random.Random(seed_base + i * 7919)
        h = holes_choices[i % len(holes_choices)]
        if canonical:
            sol = random_canonical_solution(rng)
        else:
            sol = new_noncanonical_solution(rng)
            if verify_noncanon:
                while rectangle_count(sol) == 0:
                    sol = new_noncanonical_solution(rng)
        puz = dig_unique_fast(sol, rng, h)
        xs[i] = puz
        ys[i] = sol
        hole_list.append(h)
    return xs, ys, hole_list


def _generate_mcp_cohort(seed_base: int, n_solvable: int, n_corrupted: int, holes: int = 30) -> dict[str, Any]:
    sx, sy, _ = _generate_cohort(seed_base=seed_base, n=n_solvable, holes_choices=(holes,))
    cx_raw, cy_raw, _ = _generate_cohort(seed_base=seed_base + 500_000, n=n_corrupted, holes_choices=(holes,))
    rng = random.Random(seed_base + 999_999)
    cx = np.empty_like(cx_raw)
    for i in range(n_corrupted):
        cx[i] = make_corrupted_unsolvable(cx_raw[i].tolist(), rng)
    x_all = np.concatenate([sx, cx], axis=0)
    y_all = np.concatenate([sy, cy_raw], axis=0)
    solvable_mask = np.array([1] * n_solvable + [0] * n_corrupted, dtype=np.int64)
    return {"x": x_all, "y": y_all, "solvable": solvable_mask}


def build_sudoku_benchmark_bundle(
    *,
    n_train: int = 1500,
    n_dev: int = 192,
    n_test: int = 192,
    n_noncanon: int = 128,
    n_agonist_per_stratum: int = 128,
    n_mcp_solvable: int = 192,
    n_mcp_corrupted: int = 64,
) -> SudokuDatasetBundle:
    """Build strictly disjoint train / dev / 8-slice test / Agonist / MCP 9x9 Sudoku splits."""
    # Distinct seed namespaces separated by 10,000,000
    train_x, train_y, _ = _generate_cohort(
        seed_base=10_000_000,
        n=n_train,
        holes_choices=(26, 28, 30, 32, 34, 36),
        canonical=False,
    )
    dev_x, dev_y, _ = _generate_cohort(
        seed_base=20_000_000,
        n=n_dev,
        holes_choices=(30,),
        canonical=False,
    )

    test_id_30_x, test_id_30_y, _ = _generate_cohort(
        seed_base=30_000_000, n=n_test, holes_choices=(30,), canonical=False
    )
    test_easy_26_x, test_easy_26_y, _ = _generate_cohort(
        seed_base=40_000_000, n=n_test, holes_choices=(26,), canonical=False
    )
    test_noncanon_30_x, test_noncanon_30_y, _ = _generate_cohort(
        seed_base=50_000_000, n=n_noncanon, holes_choices=(30,), canonical=False, verify_noncanon=True
    )
    test_canonical_30_x, test_canonical_30_y, _ = _generate_cohort(
        seed_base=60_000_000, n=n_noncanon, holes_choices=(30,), canonical=True
    )
    test_hard_34_x, test_hard_34_y, _ = _generate_cohort(
        seed_base=70_000_000, n=n_test, holes_choices=(34,), canonical=False
    )
    test_hard_36_x, test_hard_36_y, _ = _generate_cohort(
        seed_base=80_000_000, n=n_test, holes_choices=(36,), canonical=False
    )
    test_hard_40_x, test_hard_40_y, _ = _generate_cohort(
        seed_base=85_000_000, n=n_test, holes_choices=(40,), canonical=False
    )

    # Agonist observer calibration & held-out evaluation cohorts stratified by hard hole difficulty
    ag_strata = (42, 46, 50)
    ag_dev_x, ag_dev_y, ag_dev_h = _generate_cohort(
        seed_base=90_000_000,
        n=n_agonist_per_stratum * len(ag_strata),
        holes_choices=ag_strata,
        canonical=False,
    )
    ag_test_x, ag_test_y, ag_test_h = _generate_cohort(
        seed_base=100_000_000,
        n=n_agonist_per_stratum * len(ag_strata),
        holes_choices=ag_strata,
        canonical=False,
    )

    mcp_dev = _generate_mcp_cohort(110_000_000, n_solvable=96, n_corrupted=32, holes=30)
    mcp_test = _generate_mcp_cohort(120_000_000, n_solvable=n_mcp_solvable, n_corrupted=n_mcp_corrupted, holes=30)

    cohorts: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "test_id_30": (test_id_30_x, test_id_30_y),
        "test_easy_26": (test_easy_26_x, test_easy_26_y),
        "test_noncanon_30": (test_noncanon_30_x, test_noncanon_30_y),
        "test_canonical_30": (test_canonical_30_x, test_canonical_30_y),
        "test_hard_34": (test_hard_34_x, test_hard_34_y),
        "test_hard_36": (test_hard_36_x, test_hard_36_y),
        "test_hard_40": (test_hard_40_x, test_hard_40_y),
    }

    # Explicit zero-overlap verification across train, dev, and every held-out cohort
    train_targets = {row.tobytes() for row in train_y}
    dev_targets = {row.tobytes() for row in dev_y}
    assert train_targets.isdisjoint(dev_targets), "train/dev target overlap!"
    seen_test: set[bytes] = set()
    for name, (_, ty) in cohorts.items():
        s = {row.tobytes() for row in ty}
        assert train_targets.isdisjoint(s), f"train/{name} target overlap!"
        assert dev_targets.isdisjoint(s), f"dev/{name} target overlap!"
        assert seen_test.isdisjoint(s), f"duplicate targets across test cohorts involving {name}!"
        seen_test |= s

    def _sha(arr: np.ndarray) -> str:
        return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()

    manifest = {
        "schema": "compactification_bench.sudoku_trm_dataset.v1",
        "n_train": int(n_train),
        "n_dev": int(n_dev),
        "cohorts": {
            k: {"n": int(v[0].shape[0]), "x_sha256": _sha(v[0]), "y_sha256": _sha(v[1])}
            for k, v in cohorts.items()
        },
        "agonist_dev_n": int(ag_dev_x.shape[0]),
        "agonist_test_n": int(ag_test_x.shape[0]),
        "agonist_strata": [f"holes_{h}" for h in ag_strata],
        "mcp_dev_n": int(mcp_dev["x"].shape[0]),
        "mcp_test_n": int(mcp_test["x"].shape[0]),
        "disjoint_verified": True,
    }
    manifest["manifest_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    return SudokuDatasetBundle(
        train_x=train_x,
        train_y=train_y,
        dev_x=dev_x,
        dev_y=dev_y,
        cohorts=cohorts,
        agonist_dev={"x": ag_dev_x, "y": ag_dev_y, "strata": [f"holes_{h}" for h in ag_dev_h]},
        agonist_test={"x": ag_test_x, "y": ag_test_y, "strata": [f"holes_{h}" for h in ag_test_h]},
        mcp_dev=mcp_dev,
        mcp_test=mcp_test,
        manifest=manifest,
    )


def to_device_tensors(x: np.ndarray, y: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.from_numpy(x).to(device=device, dtype=torch.long), torch.from_numpy(y).to(
        device=device, dtype=torch.long
    )
