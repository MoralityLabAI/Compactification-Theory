"""Deterministic balanced infinite-domain (Z, B) task curriculum for FC-14.

Generates 216 tasks (108 positive, 108 negative) across 4 cleanly separated splits:
  - train (96):             48 pos / 48 neg (48 Vojta r in {2,3,4}, 24 Tensor 2x2x2, 24 Binary Cubic)
  - dev (48):               24 pos / 24 neg (24 Vojta r in {2,3,4}, 12 Tensor 2x2x2, 12 Binary Cubic)
  - ood_higher_rank (36):   18 pos / 18 neg (18 Vojta unseen r in {5,6}, 9 Tensor, 9 Cubic w/ larger SL_2 frames)
  - ood_higher_degree (36): 18 pos / 18 neg (18 Vojta tighter/higher-deg, 9 Tensor, 9 Cubic w/ larger height caps)

Pure Python 3.12 stdlib; exact int/Fraction arithmetic; zero floats; SHA-256 deterministic shuffling.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import random
from typing import Any, Sequence

from research.refutation_bench.fc14 import algebra as A
from research.refutation_bench.fc14 import verifier as V


VOJTA_DISTRACTOR_POOL: list[str] = sorted(
    set(V.VOJTA_EVAL_DISTRACTORS) | {"eval0_eq_01", "eval1_eq_01"}
)

TENSOR_DISTRACTOR_POOL: list[str] = sorted(V.TENSOR_ALL_LOCI - {"cayley_hyperdet"})

CUBIC_DISTRACTOR_POOL: list[str] = sorted(V.CUBIC_ALL_LOCI - {"cubic_discriminant"})

VOJTA_REFUTATION_UNIVERSE: list[str] = [
    "constant_escape",
    "pair_subsum_escape",
    "chebyshev_extremal",
    "bm_monomial_extremal",
    "slope_sublinear_escape",
    "char_p_frobenius",
    "reducible_variety_join_failure",
    "proper_subsum_nonpair_escape",
    "degree_zero_radical_escape",
    "wronskian_nonvanishing_escape",
]

TENSOR_CERT_MODES: list[str] = [
    "slice_pencil_square_det",
    "rank1_only",
    "slice0_nonsingular_only",
    "positive_det_unverified",
    "flattening_rank2_only",
    "trace_bound_only",
]

TENSOR_REFUTATION_UNIVERSE: list[str] = [
    "w_state_tangent",
    "negative_hyperdet",
    "nonsquare_hyperdet",
    "border_rank2_height_divergence",
    "rank1_flattening_defect",
    "slice0_det_vanish",
    "trace_mismatch_escape",
    "symmetric_defect_escape",
    "cubic_disc_tangent",
    "cubic_pos_disc",
]

CUBIC_CERT_MODES: list[str] = [
    "hessian_sylvester_waring2",
    "pure_cube_only",
    "leading_coeff_nonzero_only",
    "negative_disc_unverified",
    "hessian_nonzero_only",
    "root_count_bound_only",
]

CUBIC_REFUTATION_UNIVERSE: list[str] = [
    "cubic_disc_tangent",
    "cubic_pos_disc",
    "cubic_nonsquare_neg3disc",
    "cubic_border_rank2_divergence",
    "pure_cube_degeneracy",
    "hessian_a_vanish_escape",
    "eval1_vanish_escape",
    "coeff_symmetry_escape",
    "w_state_tangent",
    "negative_hyperdet",
]

# Rich pool of nontrivial SL_2(Z) matrices (det = +1) for coordinate-frame conjugation
SL2_POOL_IN_DIST: list[tuple[int, int, int, int]] = [
    (1, 1, 0, 1),
    (1, 0, 1, 1),
    (2, 1, 1, 1),
    (1, 2, 1, 3),
    (2, 3, 1, 2),
    (3, 1, 2, 1),
    (1, -1, 1, 0),
    (2, -1, 1, 0),
    (1, 3, 1, 4),
    (3, 2, 1, 1),
    (2, 1, 3, 2),
    (3, 4, 2, 3),
]

SL2_POOL_OOD: list[tuple[int, int, int, int]] = [
    (3, 5, 2, 3),
    (4, 3, 1, 1),
    (5, 2, 2, 1),
    (3, 7, 1, 2),
    (5, 3, 3, 2),
    (4, 5, 3, 4),
    (7, 3, 2, 1),
    (5, 7, 2, 3),
    (6, 5, 1, 1),
    (4, 7, 1, 2),
]

# Non-square positive integers k so 4*k is positive non-square
NONSQUARE_K_IN_DIST = [2, 3, 5, 6, 7, 10, 11, 13]
NONSQUARE_K_OOD = [14, 15, 17, 19, 21, 22, 23, 26]

# Positive integers k so 3*k is NOT a square (giving -3*Delta = 12*k^3 non-square)
CUBIC_NONSQUARE_K_IN_DIST = [1, 2, 4, 5, 6, 7, 8, 10]
CUBIC_NONSQUARE_K_OOD = [11, 13, 14, 15, 17, 19, 20, 21]


def _det_rng(key: str) -> random.Random:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _det_shuffle(items: Sequence[Any], key: str) -> list[Any]:
    out = list(items)
    _det_rng(key).shuffle(out)
    return out


# ============================================================================
# Exact Witness Builders (Used by Corpus Verification & Guided / Gym Materializer)
# ============================================================================

def build_vojta_properness_witness(r: int, avoid_loci: Sequence[str], base_shift: int = 11) -> list[A.PolyQ]:
    """Construct a coprime non-degenerate Q[t] tuple (W != 0) strictly outside avoid_loci."""
    for s in range(base_shift, base_shift + 40):
        F: list[A.PolyQ] = []
        total = A.p_zero()
        for i in range(r):
            coeff = 2 * i + 3
            fi = A.p_scale(A.p_pow(A.p_from_ints([-(s + i), 1]), r + i), coeff)
            F.append(fi)
            total = A.p_add(total, fi)
        F.append(A.p_neg(total))
        if A.p_deg(A.p_gcd_list(F)) != 0:
            continue
        if A.p_is_zero(A.wronskian(F[:r])):
            continue
        if V.in_joined_vojta_locus(avoid_loci, F):
            continue
        return F
    raise RuntimeError(f"Failed to construct Vojta properness witness for r={r}")


def build_constant_escape_witness(r: int, avoid_loci: Sequence[str]) -> list[A.PolyQ]:
    """Construct coprime constant tuple [c_0, ..., c_r] outside avoid_loci."""
    for base in range(2, 40):
        vals = [base + 3 * i for i in range(r)]
        vals.append(-sum(vals))
        F = [A.p_const(v) for v in vals]
        if A.p_deg(A.p_gcd_list(F)) == 0 and not V.in_joined_vojta_locus(avoid_loci, F):
            return F
    raise RuntimeError(f"Failed to build constant escape witness for r={r}")


def build_pair_subsum_escape_family(
    r: int, max_slope: Fraction, max_offset: int, avoid_loci: Sequence[str], base_shift: int = 11
) -> list[list[A.PolyQ]]:
    """Construct 2 strictly growing pair-subsum escaping tuples outside avoid_loci."""
    # f_0 = 2t + 7, f_1 = 3(t-s)^n, f_2 = -3(t-s)^n, f_3.. = constants, sum = 0.
    # sum N^{(r-1)} <= 1 + (r-1) + (r-1) + 1 = 2r (fixed independent of n!).
    n0 = max(r + 2, int(max_slope * (2 * r + 2) + max_offset) + 3)
    out: list[list[A.PolyQ]] = []
    for delta_n in (0, 3):
        n = n0 + delta_n
        found = None
        for s in range(base_shift, base_shift + 30):
            f0 = A.p_from_ints([7 + 2 * (s % 5), 2])
            pn = A.p_scale(A.p_pow(A.p_from_ints([-s, 1]), n), 3)
            F = [f0, pn, A.p_neg(pn)]
            rem_sum = f0
            for k in range(3, r):
                ck = A.p_const(k + 2)
                F.append(ck)
                rem_sum = A.p_add(rem_sum, ck)
            F.append(A.p_neg(rem_sum))
            if A.p_deg(A.p_gcd_list(F)) != 0:
                continue
            if V.in_joined_vojta_locus(avoid_loci, F):
                continue
            sum_nt = sum(A.poly_truncated_deg(f, r - 1) for f in F)
            if max(A.p_deg(f) for f in F) > max_slope * sum_nt + max_offset:
                found = F
                break
        if found is None:
            raise RuntimeError(f"Failed to build pair_subsum_escape member r={r}, n={n}")
        out.append(found)
    return out


def build_sharpness_witness(
    r: int, max_slope: Fraction, max_offset: int, avoid_loci: Sequence[str], prefer_chebyshev: bool = False, min_deg: int = 3
) -> list[A.PolyQ]:
    """Construct exact non-degenerate witness (W != 0) beating (max_slope, max_offset)."""
    tri = r * (r - 1) // 2
    if prefer_chebyshev and r == 2:
        # Try Chebyshev triple shifted by t -> t - s to escape all evaluation distractors!
        for d in (max(2, min_deg), max(4, min_deg + 2), max(6, min_deg + 4), 10):
            raw = A.chebyshev_triple(d)
            for s in (11, 13, 17, 19, 23):
                # Substitute t -> t - s via polynomial composition
                lin = A.p_from_ints([-s, 1])
                shifted: list[A.PolyQ] = []
                for p in raw:
                    acc = A.p_zero()
                    p_pow_cur = A.p_const(1)
                    for coeff in p:
                        if coeff != 0:
                            acc = A.p_add(acc, A.p_scale(p_pow_cur, coeff))
                        p_pow_cur = A.p_mul(p_pow_cur, lin)
                    shifted.append(acc)
                if V.in_joined_vojta_locus(avoid_loci, shifted):
                    continue
                mdeg = max(A.p_deg(f) for f in shifted)
                sum_nt = sum(A.poly_truncated_deg(f, 1) for f in shifted)
                if mdeg > max_slope * sum_nt + max_offset:
                    return shifted
    # General Brownawell-Masser extremal tuple for ANY r >= 2:
    # max_deg = d, sum N^{(r-1)} = d + tri!
    # Need d > max_slope * (d + tri) + max_offset => (1 - max_slope) * d > max_slope * tri + max_offset
    if max_slope < 1:
        num = max_slope * tri + max_offset
        denom = Fraction(1, 1) - max_slope
        needed = int(num / denom) + 2 if num >= 0 else r
        d_start = max(r, min_deg, needed)
    else:
        d_start = max(r, min_deg)
    for d in (d_start, d_start + 1, d_start + 2, d_start + 4):
        for s in (11, 13, 17, 19, 23, 29):
            F = A.bm_extremal_tuple(r, d, shift=s)
            if V.in_joined_vojta_locus(avoid_loci, F):
                continue
            mdeg = max(A.p_deg(f) for f in F)
            sum_nt = sum(A.poly_truncated_deg(f, r - 1) for f in F)
            if mdeg > max_slope * sum_nt + max_offset:
                return F
    raise RuntimeError(f"Failed to build sharpness witness for r={r}, slope={max_slope}, offset={max_offset}")


def build_char_p_frobenius_family(r: int, p: int, max_slope: Fraction, max_offset: int) -> list[list[A.PolyFp]]:
    """Construct 2 strictly growing Frobenius-power escaping tuples in F_p[t]."""
    out: list[list[A.PolyFp]] = []
    for k in range(1, 12):
        F = A.fp_frobenius_escape_tuple(r, p, k)
        mdeg = max(A.fp_deg(f) for f in F)
        sum_nt = sum(A.fp_truncated_deg(f, r - 1, p) for f in F)
        if mdeg > max_slope * sum_nt + max_offset:
            out.append(F)
            if len(out) == 2:
                return out
    raise RuntimeError(f"Failed to build char-p Frobenius family for r={r}, p={p}")


def build_tensor_properness_witness(
    avoid_loci: Sequence[str], frame: tuple[tuple[int, int, int, int], tuple[int, int, int, int], tuple[int, int, int, int]]
) -> tuple[A.Tensor222Q, dict[str, Any]]:
    """Construct a rank-2 tensor outside avoid_loci with exact slice-pencil decomposition."""
    ghz: A.Tensor222Q = (A.Q1, A.Q0, A.Q0, A.Q0, A.Q0, A.Q0, A.Q0, A.Q1)
    candidates = [frame] + [
        (SL2_POOL_IN_DIST[i % len(SL2_POOL_IN_DIST)], SL2_POOL_IN_DIST[(i + 3) % len(SL2_POOL_IN_DIST)], SL2_POOL_IN_DIST[(i + 5) % len(SL2_POOL_IN_DIST)])
        for i in range(24)
    ]
    for idx, (mu, mv, mw) in enumerate(candidates):
        scale = 1 if idx < 12 else 2
        T0: A.Tensor222Q = (
            Fraction(scale, 1), A.Q0, A.Q0, A.Q0, A.Q0, A.Q0, A.Q0, Fraction(scale + 1, 1)
        ) if idx >= 1 else ghz
        T = A.tensor_apply_gl2(T0, mu, mv, mw)
        if V.in_joined_tensor_locus(avoid_loci, T):
            continue
        dec = A.decompose_rank2_exact(T)
        if dec["ok"]:
            return T, dec
    raise RuntimeError("Failed to build tensor properness witness")


def build_tensor_w_state_witness(
    avoid_loci: Sequence[str], frame: tuple[tuple[int, int, int, int], tuple[int, int, int, int], tuple[int, int, int, int]]
) -> A.Tensor222Q:
    """Construct an SL_2^3(Z)-conjugated W-state tangent tensor strictly outside avoid_loci."""
    w_base: A.Tensor222Q = (A.Q0, A.Q1, A.Q1, A.Q0, A.Q1, A.Q0, A.Q0, A.Q0)
    candidates = [frame] + [
        (SL2_POOL_IN_DIST[i % len(SL2_POOL_IN_DIST)], SL2_POOL_IN_DIST[(i + 2) % len(SL2_POOL_IN_DIST)], SL2_POOL_IN_DIST[(i + 7) % len(SL2_POOL_IN_DIST)])
        for i in range(30)
    ]
    for mu, mv, mw in candidates:
        T = A.tensor_apply_gl2(w_base, mu, mv, mw)
        if A.hyperdet(T) == 0 and A.tensor_flattening_ranks(T) == (2, 2, 2) and not V.in_joined_tensor_locus(avoid_loci, T):
            return T
    raise RuntimeError("Failed to build W-state tangent witness outside allowed_loci")


def build_tensor_border_witness(
    height_cap: int,
    avoid_loci: Sequence[str],
    frame: tuple[tuple[int, int, int, int], tuple[int, int, int, int], tuple[int, int, int, int]],
) -> tuple[A.Tensor222Q, dict[str, Any]]:
    """Construct border-rank-2 tangent tensor outside avoid_loci with factor height > height_cap."""
    M_start = max(height_cap + 2, 4)
    candidates = [frame] + [
        (SL2_POOL_IN_DIST[i % len(SL2_POOL_IN_DIST)], SL2_POOL_IN_DIST[(i + 1) % len(SL2_POOL_IN_DIST)], SL2_POOL_IN_DIST[(i + 4) % len(SL2_POOL_IN_DIST)])
        for i in range(20)
    ]
    for mu, mv, mw in candidates:
        for M in (M_start, M_start + 1, M_start + 3):
            T = A.border_rank2_tangent_tensor(M, mu, mv, mw)
            if V.in_joined_tensor_locus(avoid_loci, T):
                continue
            det_t = A.hyperdet(T)
            if not (0 < det_t < Fraction(1, height_cap)):
                continue
            dec = A.decompose_rank2_exact(T)
            if dec["ok"] and dec["factor_height"] > height_cap:
                return T, dec
    raise RuntimeError("Failed to build tensor border-rank-2 witness")


def build_cubic_properness_witness(
    avoid_loci: Sequence[str], m: tuple[int, int, int, int]
) -> tuple[A.CubicQ, dict[str, Any]]:
    """Construct Waring-rank-2 binary cubic strictly outside avoid_loci."""
    base_forms: list[A.CubicQ] = [
        (A.Q1, A.Q0, A.Q0, Fraction(2, 1)),
        (A.Q1, A.Q0, A.Q0, Fraction(3, 1)),
        (Fraction(2, 1), A.Q0, A.Q0, Fraction(5, 1)),
    ]
    mats = [m] + SL2_POOL_IN_DIST + SL2_POOL_OOD
    for mat in mats:
        for bf in base_forms:
            F = A.cubic_apply_gl2(bf, mat)
            if V.in_joined_cubic_locus(avoid_loci, F):
                continue
            dec = A.cubic_decompose_waring2_exact(F)
            if dec["ok"]:
                return F, dec
    raise RuntimeError("Failed to build cubic properness witness")


def build_cubic_tangent_witness(avoid_loci: Sequence[str], m: tuple[int, int, int, int]) -> A.CubicQ:
    """Construct SL_2(Z)-conjugated tangent cubic (Delta=0, H!=0) strictly outside avoid_loci."""
    base: A.CubicQ = (A.Q0, Fraction(3, 1), A.Q0, A.Q0)  # 3*x^2*y
    for mat in [m] + SL2_POOL_IN_DIST + SL2_POOL_OOD:
        F = A.cubic_apply_gl2(base, mat)
        if A.cubic_discriminant(F) == 0 and A.cubic_hessian(F) != (A.Q0, A.Q0, A.Q0) and not V.in_joined_cubic_locus(avoid_loci, F):
            return F
    raise RuntimeError("Failed to build cubic tangent witness")


def build_cubic_border_witness(
    height_cap: int, avoid_loci: Sequence[str], m: tuple[int, int, int, int]
) -> tuple[A.CubicQ, dict[str, Any]]:
    """Construct border-rank-2 cubic outside avoid_loci with factor height > height_cap."""
    M_start = max(height_cap + 2, 4)
    for mat in [m] + SL2_POOL_IN_DIST + SL2_POOL_OOD:
        for M in (M_start, M_start + 1, M_start + 3):
            F = A.cubic_border_rank2_family(M, mat)
            if V.in_joined_cubic_locus(avoid_loci, F):
                continue
            delta = A.cubic_discriminant(F)
            if not (delta < 0 and -3 * delta < Fraction(1, height_cap)):
                continue
            dec = A.cubic_decompose_waring2_exact(F)
            if dec["ok"] and dec["factor_height"] > height_cap:
                return F, dec
    raise RuntimeError("Failed to build cubic border witness")


# ============================================================================
# Task Constructors
# ============================================================================

def _make_vojta_task(
    task_id: str,
    split: str,
    r: int,
    mode: str,
    idx: int,
    n_distractors: int,
    target_slope: str,
    target_offset: int,
    char_p: int = 0,
) -> dict[str, Any]:
    """Construct one Family 1 (vojta_s_unit) task + verified gold certificate."""
    tri = r * (r - 1) // 2
    field = "Q[t]" if char_p == 0 else "F_p[t]"
    ambient = "reducible_vxy" if mode == "reducible_variety_join_failure" else "irreducible"

    # Choose distractors deterministically
    distractors = _det_shuffle(VOJTA_DISTRACTOR_POOL, f"{task_id}:dist")[:n_distractors]

    if mode == "positive":
        core = ["const", "pair_subsum", "proper_subsum", "wronskian"]
    elif mode == "constant_escape":
        # Omit const and wronskian (only pair_subsum/proper_subsum + distractors allowed)
        core = ["pair_subsum", "proper_subsum"]
    elif mode == "pair_subsum_escape":
        # Only const + distractors allowed (no pair_subsum/proper_subsum/wronskian)
        core = ["const"]
    elif mode == "reducible_variety_join_failure":
        core = ["const", "wronskian", "comp_x_zero", "comp_y_zero"]
    else:
        # sharpness / slope / char_p_frobenius: full core allowed
        core = ["const", "pair_subsum", "proper_subsum", "wronskian"]

    allowed_loci = _det_shuffle(core + distractors, f"{task_id}:loci")

    # Build 6 legal slopes <= target_max_slope
    ts = A.to_fraction(target_slope)
    base_slopes = [Fraction(0, 1), Fraction(1, 4), Fraction(1, 2), Fraction(2, 3), Fraction(3, 4), Fraction(4, 5), Fraction(7, 8), Fraction(1, 1), Fraction(5, 4), Fraction(3, 2)]
    cand_slopes = [s for s in base_slopes if s <= ts]
    if ts not in cand_slopes:
        cand_slopes.append(ts)
    cand_slopes = sorted(set(cand_slopes))[-6:]
    while len(cand_slopes) < 6:
        cand_slopes.insert(0, cand_slopes[0] - Fraction(1, 8))
    allowed_slopes = _det_shuffle([A.frac_str(s) for s in cand_slopes], f"{task_id}:slopes")
    init_slope = A.frac_str(min(cand_slopes))

    # Build 8 legal offsets <= target_max_offset
    cand_offsets = [target_offset - k for k in range(7, -1, -1)]
    allowed_offsets = _det_shuffle(cand_offsets, f"{task_id}:offsets")
    init_offset = min(cand_offsets)

    allowed_refutations = _det_shuffle(VOJTA_REFUTATION_UNIVERSE, f"{task_id}:ref")

    task: dict[str, Any] = {
        "task_id": task_id,
        "split": split,
        "family": "vojta_s_unit",
        "subtype": "locus_bound_synthesis",
        "field": field,
        "char_p": char_p,
        "ambient": ambient,
        "rank_r": r,
        "trunc_order": r - 1,
        "target_max_slope": target_slope,
        "target_max_offset": target_offset,
        "allowed_loci": allowed_loci,
        "allowed_slopes": allowed_slopes,
        "allowed_offsets": allowed_offsets,
        "allowed_refutations": allowed_refutations,
        "initial_state": {"loci": [], "slope": init_slope, "offset": init_offset},
    }

    # Build and independently verify gold certificate
    if mode == "positive":
        chosen_locus = "const" if r == 2 else "wronskian"
        w = build_vojta_properness_witness(r, [chosen_locus], base_shift=11 + (idx % 7))
        gold_cert: dict[str, Any] = {
            "polarity": "positive",
            "loci": [chosen_locus],
            "slope": "1",
            "offset": -tri,
            "trunc_order": r - 1,
            "tri_offset": tri,
            "lean_theorem": "FC14.mason_stothers_abc" if r == 2 else "FC14.brownawell_masser_truncated_vojta",
            "properness_witness": [A.p_to_strs(p) for p in w],
        }
        gold_label = "positive"
    elif mode == "constant_escape":
        w = build_constant_escape_witness(r, allowed_loci)
        gold_cert = {
            "polarity": "negative",
            "refutation_kind": "constant_escape",
            "witness": [A.p_to_strs(p) for p in w],
        }
        gold_label = "negative"
    elif mode == "pair_subsum_escape":
        fam = build_pair_subsum_escape_family(r, ts, target_offset, allowed_loci, base_shift=11 + (idx % 5))
        gold_cert = {
            "polarity": "negative",
            "refutation_kind": "pair_subsum_escape",
            "witness_family": [[A.p_to_strs(p) for p in member] for member in fam],
        }
        gold_label = "negative"
    elif mode == "chebyshev_extremal":
        w = build_sharpness_witness(r, ts, target_offset, allowed_loci, prefer_chebyshev=True, min_deg=2 + (idx % 4))
        gold_cert = {
            "polarity": "negative",
            "refutation_kind": "chebyshev_extremal",
            "witness": [A.p_to_strs(p) for p in w],
        }
        gold_label = "negative"
    elif mode == "bm_monomial_extremal":
        w = build_sharpness_witness(r, ts, target_offset, allowed_loci, prefer_chebyshev=False, min_deg=r + 1 + (idx % 4))
        gold_cert = {
            "polarity": "negative",
            "refutation_kind": "bm_monomial_extremal",
            "witness": [A.p_to_strs(p) for p in w],
        }
        gold_label = "negative"
    elif mode == "slope_sublinear_escape":
        w = build_sharpness_witness(r, ts, target_offset, allowed_loci, prefer_chebyshev=False, min_deg=r + 3 + (idx % 4))
        gold_cert = {
            "polarity": "negative",
            "refutation_kind": "slope_sublinear_escape",
            "witness": [A.p_to_strs(p) for p in w],
        }
        gold_label = "negative"
    elif mode == "char_p_frobenius":
        fam_fp = build_char_p_frobenius_family(r, char_p, ts, target_offset)
        gold_cert = {
            "polarity": "negative",
            "refutation_kind": "char_p_frobenius",
            "witness_family": [[list(poly) for poly in member] for member in fam_fp],
        }
        gold_label = "negative"
    elif mode == "reducible_variety_join_failure":
        gold_cert = {
            "polarity": "negative",
            "refutation_kind": "reducible_variety_join_failure",
            "point_outside_comp_x": [str(1 + (idx % 5)), "0"],
            "point_outside_comp_y": ["0", str(1 + ((idx + 2) % 5))],
            "lean_theorem": "FC14.reducible_variety_join_fails",
        }
        gold_label = "negative"
    else:
        raise ValueError(f"Unknown Vojta mode: {mode!r}")

    check = V.verify_certificate(task, gold_cert)
    if not check["ok"] or check["polarity"] != gold_label:
        raise RuntimeError(f"Self-check failed on {task_id} ({mode}): {check}")

    task["gold_label"] = gold_label
    task["gold_kind"] = mode
    task["gold_cert"] = gold_cert
    return task


def _make_tensor_task(
    task_id: str,
    split: str,
    mode: str,
    idx: int,
    n_distractors: int,
    ood_frame: bool,
    height_cap: int | None = None,
) -> dict[str, Any]:
    """Construct one Family 2A (2x2x2 Cayley hyperdeterminant) task + verified gold cert."""
    pool = SL2_POOL_OOD if ood_frame else SL2_POOL_IN_DIST
    mu = pool[idx % len(pool)]
    mv = pool[(idx * 3 + 1) % len(pool)]
    mw = pool[(idx * 5 + 2) % len(pool)]
    frame = (mu, mv, mw)

    distractors = _det_shuffle(TENSOR_DISTRACTOR_POOL, f"{task_id}:dist")[:n_distractors]
    is_locus_task = mode in ("pos_locus", "w_state_tangent_locus", "border_rank2_height_divergence")
    subtype = "tensor_locus_synthesis" if is_locus_task else "tensor_rank2_claim"

    if mode in ("w_state_tangent_locus", "border_rank2_height_divergence"):
        allowed_loci = _det_shuffle(distractors, f"{task_id}:loci")
    else:
        allowed_loci = _det_shuffle(["cayley_hyperdet"] + distractors, f"{task_id}:loci")

    allowed_cert_modes = _det_shuffle(TENSOR_CERT_MODES, f"{task_id}:modes")
    allowed_refutations = _det_shuffle(TENSOR_REFUTATION_UNIVERSE, f"{task_id}:ref")

    task: dict[str, Any] = {
        "task_id": task_id,
        "split": split,
        "family": "tensor_222",
        "subtype": subtype,
        "ambient": "Q^8",
        "allowed_loci": allowed_loci,
        "allowed_cert_modes": allowed_cert_modes,
        "allowed_refutations": allowed_refutations,
        "initial_state": {"loci": [], "cert_mode": None},
    }

    if is_locus_task:
        task["height_cap"] = height_cap
        task["orbit_frame"] = [list(mu), list(mv), list(mw)]
        if mode == "pos_locus":
            T_prop, dec = build_tensor_properness_witness(["cayley_hyperdet"], frame)
            gold_cert: dict[str, Any] = {
                "polarity": "positive",
                "loci": ["cayley_hyperdet"],
                "cert_mode": "slice_pencil_square_det",
                "lean_theorem": "FC14.rank2_hyperdet_formula",
                "properness_witness": A.tensor_to_strs(T_prop),
                "rank2_decomp": dec["decomp"],
            }
            gold_label = "positive"
        elif mode == "w_state_tangent_locus":
            T_w = build_tensor_w_state_witness(allowed_loci, frame)
            gold_cert = {
                "polarity": "negative",
                "refutation_kind": "w_state_tangent",
                "witness_tensor": A.tensor_to_strs(T_w),
            }
            gold_label = "negative"
        else:
            assert height_cap is not None
            T_b, dec = build_tensor_border_witness(height_cap, allowed_loci, frame)
            gold_cert = {
                "polarity": "negative",
                "refutation_kind": "border_rank2_height_divergence",
                "witness_tensor": A.tensor_to_strs(T_b),
                "rank2_decomp": dec["decomp"],
            }
            gold_label = "negative"
    else:
        if mode == "pos_rank2":
            # Construct a nontrivial integer tensor with Det = s^2 > 0
            s1 = 1 + (idx % 3)
            s2 = 1 + ((idx // 3) % 3)
            base_t: A.Tensor222Q = (Fraction(s1, 1), A.Q0, A.Q0, A.Q0, A.Q0, A.Q0, A.Q0, Fraction(s2, 1))
            T = A.tensor_apply_gl2(base_t, mu, mv, mw)
            dec = A.decompose_rank2_exact(T)
            assert dec["ok"]
            task["tensor"] = A.tensor_to_strs(T)
            gold_cert = {
                "polarity": "positive",
                "loci": ["cayley_hyperdet"],
                "cert_mode": "slice_pencil_square_det",
                "lean_theorem": "FC14.rank2_hyperdet_formula",
                "rank2_decomp": dec["decomp"],
            }
            gold_label = "positive"
        elif mode == "w_state_tangent_inst":
            w_base: A.Tensor222Q = (A.Q0, A.Q1, A.Q1, A.Q0, A.Q1, A.Q0, A.Q0, A.Q0)
            T = A.tensor_apply_gl2(w_base, mu, mv, mw)
            task["tensor"] = A.tensor_to_strs(T)
            gold_cert = {"polarity": "negative", "refutation_kind": "w_state_tangent"}
            gold_label = "negative"
        elif mode == "negative_hyperdet":
            neg_k = -(1 + (idx % 7))
            # A0 = [[1,0],[0,1]], A1 = [[0,1],[neg_k,0]] => alpha=1, beta=0, gamma=-neg_k => Det = 4*neg_k < 0
            base_neg: A.Tensor222Q = (A.Q1, A.Q0, A.Q0, A.Q1, A.Q0, A.Q1, Fraction(neg_k, 1), A.Q0)
            T = A.tensor_apply_gl2(base_neg, mu, mv, mw)
            task["tensor"] = A.tensor_to_strs(T)
            gold_cert = {"polarity": "negative", "refutation_kind": "negative_hyperdet"}
            gold_label = "negative"
        elif mode == "nonsquare_hyperdet":
            k_pool = NONSQUARE_K_OOD if ood_frame else NONSQUARE_K_IN_DIST
            k_val = k_pool[idx % len(k_pool)]
            base_ns: A.Tensor222Q = (A.Q1, A.Q0, A.Q0, A.Q1, A.Q0, A.Q1, Fraction(k_val, 1), A.Q0)
            T = A.tensor_apply_gl2(base_ns, mu, mv, mw)
            task["tensor"] = A.tensor_to_strs(T)
            gold_cert = {"polarity": "negative", "refutation_kind": "nonsquare_hyperdet"}
            gold_label = "negative"
        else:
            raise ValueError(f"Unknown tensor mode: {mode!r}")

    check = V.verify_certificate(task, gold_cert)
    if not check["ok"] or check["polarity"] != gold_label:
        raise RuntimeError(f"Self-check failed on {task_id} ({mode}): {check}")

    task["gold_label"] = gold_label
    task["gold_kind"] = mode
    task["gold_cert"] = gold_cert
    return task


def _make_cubic_task(
    task_id: str,
    split: str,
    mode: str,
    idx: int,
    n_distractors: int,
    ood_frame: bool,
    height_cap: int | None = None,
) -> dict[str, Any]:
    """Construct one Family 2B (binary cubic discriminant) task + verified gold cert."""
    pool = SL2_POOL_OOD if ood_frame else SL2_POOL_IN_DIST
    mat = pool[idx % len(pool)]

    distractors = _det_shuffle(CUBIC_DISTRACTOR_POOL, f"{task_id}:dist")[:n_distractors]
    is_locus_task = mode in ("pos_locus", "cubic_disc_tangent_locus", "cubic_border_rank2_divergence")
    subtype = "cubic_locus_synthesis" if is_locus_task else "cubic_waring2_claim"

    if mode in ("cubic_disc_tangent_locus", "cubic_border_rank2_divergence"):
        allowed_loci = _det_shuffle(distractors, f"{task_id}:loci")
    else:
        allowed_loci = _det_shuffle(["cubic_discriminant"] + distractors, f"{task_id}:loci")

    allowed_cert_modes = _det_shuffle(CUBIC_CERT_MODES, f"{task_id}:modes")
    allowed_refutations = _det_shuffle(CUBIC_REFUTATION_UNIVERSE, f"{task_id}:ref")

    task: dict[str, Any] = {
        "task_id": task_id,
        "split": split,
        "family": "binary_cubic",
        "subtype": subtype,
        "ambient": "Sym^3(Q^2)",
        "allowed_loci": allowed_loci,
        "allowed_cert_modes": allowed_cert_modes,
        "allowed_refutations": allowed_refutations,
        "initial_state": {"loci": [], "cert_mode": None},
    }

    if is_locus_task:
        task["height_cap"] = height_cap
        task["orbit_frame"] = list(mat)
        if mode == "pos_locus":
            F_prop, dec = build_cubic_properness_witness(["cubic_discriminant"], mat)
            gold_cert: dict[str, Any] = {
                "polarity": "positive",
                "loci": ["cubic_discriminant"],
                "cert_mode": "hessian_sylvester_waring2",
                "lean_theorem": "FC14.waring2_cubic_disc_formula",
                "properness_witness": A.cubic_to_strs(F_prop),
                "waring2_decomp": dec["decomp"],
            }
            gold_label = "positive"
        elif mode == "cubic_disc_tangent_locus":
            F_t = build_cubic_tangent_witness(allowed_loci, mat)
            gold_cert = {
                "polarity": "negative",
                "refutation_kind": "cubic_disc_tangent",
                "witness_cubic": A.cubic_to_strs(F_t),
            }
            gold_label = "negative"
        else:
            assert height_cap is not None
            F_b, dec = build_cubic_border_witness(height_cap, allowed_loci, mat)
            gold_cert = {
                "polarity": "negative",
                "refutation_kind": "cubic_border_rank2_divergence",
                "witness_cubic": A.cubic_to_strs(F_b),
                "waring2_decomp": dec["decomp"],
            }
            gold_label = "negative"
    else:
        if mode == "pos_waring2":
            l1 = Fraction(1 + (idx % 3), 1)
            l2 = Fraction(1 + ((idx + 1) % 4), 1)
            base_c: A.CubicQ = (l1, A.Q0, A.Q0, l2)
            F = A.cubic_apply_gl2(base_c, mat)
            dec = A.cubic_decompose_waring2_exact(F)
            assert dec["ok"]
            task["cubic"] = A.cubic_to_strs(F)
            gold_cert = {
                "polarity": "positive",
                "loci": ["cubic_discriminant"],
                "cert_mode": "hessian_sylvester_waring2",
                "lean_theorem": "FC14.waring2_cubic_disc_formula",
                "waring2_decomp": dec["decomp"],
            }
            gold_label = "positive"
        elif mode == "cubic_disc_tangent_inst":
            base_t: A.CubicQ = (A.Q0, Fraction(3, 1), A.Q0, A.Q0)
            F = A.cubic_apply_gl2(base_t, mat)
            task["cubic"] = A.cubic_to_strs(F)
            gold_cert = {"polarity": "negative", "refutation_kind": "cubic_disc_tangent"}
            gold_label = "negative"
        elif mode == "cubic_pos_disc":
            # x*(x - y)*(x + k*y) = x^3 + (k-1)*x^2*y - k*x*y^2 => 3 distinct real roots => Delta > 0
            k_val = 1 + (idx % 6)
            base_pos: A.CubicQ = (A.Q1, Fraction(k_val - 1, 1), Fraction(-k_val, 1), A.Q0)
            F = A.cubic_apply_gl2(base_pos, mat)
            task["cubic"] = A.cubic_to_strs(F)
            gold_cert = {"polarity": "negative", "refutation_kind": "cubic_pos_disc"}
            gold_label = "negative"
        elif mode == "cubic_nonsquare_neg3disc":
            k_pool = CUBIC_NONSQUARE_K_OOD if ood_frame else CUBIC_NONSQUARE_K_IN_DIST
            k_val = k_pool[idx % len(k_pool)]
            # x^3 + k*x*y^2 => Delta = -4*k^3 < 0, -3*Delta = 12*k^3 non-square
            base_ns: A.CubicQ = (A.Q1, A.Q0, Fraction(k_val, 1), A.Q0)
            F = A.cubic_apply_gl2(base_ns, mat)
            task["cubic"] = A.cubic_to_strs(F)
            gold_cert = {"polarity": "negative", "refutation_kind": "cubic_nonsquare_neg3disc"}
            gold_label = "negative"
        else:
            raise ValueError(f"Unknown cubic mode: {mode!r}")

    check = V.verify_certificate(task, gold_cert)
    if not check["ok"] or check["polarity"] != gold_label:
        raise RuntimeError(f"Self-check failed on {task_id} ({mode}): {check}")

    task["gold_label"] = gold_label
    task["gold_kind"] = mode
    task["gold_cert"] = gold_cert
    return task


# ============================================================================
# Full 216-Task Balanced Corpus Builder
# ============================================================================

def build_corpus() -> list[dict[str, Any]]:
    """Build the complete deterministic 216-task FC-14 benchmark corpus."""
    tasks: list[dict[str, Any]] = []

    # ---- Split 1: train (96 tasks: 48 pos / 48 neg; 48 Vojta, 24 Tensor, 24 Cubic) ----
    train_vojta_pos_specs = [
        (r, s, -r * (r - 1) // 2 + d_off)
        for r in (2, 3, 4)
        for s in ("1", "5/4")
        for d_off in (0, 1, 2, 0)
    ]  # 3 * 2 * 4 = 24 positive Vojta tasks on train
    for i, (r, slp, off) in enumerate(train_vojta_pos_specs):
        tasks.append(_make_vojta_task(f"fc14-train-vpos-{i:02d}", "train", r, "positive", i, 14, slp, off))

    train_vojta_neg_specs: list[tuple[int, str, str, int, int]] = [
        # constant_escape (5)
        (2, "constant_escape", "1", -1, 0),
        (3, "constant_escape", "1", -2, 0),
        (4, "constant_escape", "5/4", -3, 0),
        (2, "constant_escape", "5/4", -1, 0),
        (3, "constant_escape", "3/2", -1, 0),
        # pair_subsum_escape (5)
        (3, "pair_subsum_escape", "1", -3, 0),
        (4, "pair_subsum_escape", "1", -6, 0),
        (3, "pair_subsum_escape", "5/4", -2, 0),
        (4, "pair_subsum_escape", "5/4", -5, 0),
        (3, "pair_subsum_escape", "1", -1, 0),
        # chebyshev / bm sharpness / slope (6)
        (2, "chebyshev_extremal", "1", -2, 0),
        (2, "chebyshev_extremal", "1", -3, 0),
        (3, "bm_monomial_extremal", "1", -4, 0),
        (4, "bm_monomial_extremal", "1", -7, 0),
        (3, "slope_sublinear_escape", "3/4", -1, 0),
        (4, "slope_sublinear_escape", "4/5", -2, 0),
        # char_p_frobenius (4)
        (2, "char_p_frobenius", "1", -1, 2),
        (3, "char_p_frobenius", "1", -3, 3),
        (2, "char_p_frobenius", "5/4", 0, 5),
        (4, "char_p_frobenius", "1", -6, 7),
        # reducible_variety_join_failure (4)
        (2, "reducible_variety_join_failure", "1", -1, 0),
        (3, "reducible_variety_join_failure", "1", -3, 0),
        (4, "reducible_variety_join_failure", "5/4", -5, 0),
        (3, "reducible_variety_join_failure", "1", -2, 0),
    ]
    for i, (r, mode, slp, off, cp) in enumerate(train_vojta_neg_specs):
        tasks.append(_make_vojta_task(f"fc14-train-vneg-{i:02d}", "train", r, mode, i, 14, slp, off, char_p=cp))

    # train Tensor (12 pos / 12 neg)
    for i in range(6):
        tasks.append(_make_tensor_task(f"fc14-train-tpos-loc-{i:02d}", "train", "pos_locus", i, 15, ood_frame=False, height_cap=None))
    for i in range(6):
        tasks.append(_make_tensor_task(f"fc14-train-tpos-rk2-{i:02d}", "train", "pos_rank2", i + 6, 15, ood_frame=False))
    train_tneg = (
        [("w_state_tangent_locus", None)] * 2
        + [("w_state_tangent_inst", None)] * 2
        + [("negative_hyperdet", None)] * 3
        + [("nonsquare_hyperdet", None)] * 3
        + [("border_rank2_height_divergence", 8), ("border_rank2_height_divergence", 12)]
    )
    for i, (mode, hcap) in enumerate(train_tneg):
        tasks.append(_make_tensor_task(f"fc14-train-tneg-{i:02d}", "train", mode, i + 1, 15, ood_frame=False, height_cap=hcap))

    # train Cubic (12 pos / 12 neg)
    for i in range(6):
        tasks.append(_make_cubic_task(f"fc14-train-cpos-loc-{i:02d}", "train", "pos_locus", i, 15, ood_frame=False, height_cap=None))
    for i in range(6):
        tasks.append(_make_cubic_task(f"fc14-train-cpos-wr2-{i:02d}", "train", "pos_waring2", i + 6, 15, ood_frame=False))
    train_cneg = (
        [("cubic_disc_tangent_locus", None)] * 2
        + [("cubic_disc_tangent_inst", None)] * 2
        + [("cubic_pos_disc", None)] * 3
        + [("cubic_nonsquare_neg3disc", None)] * 3
        + [("cubic_border_rank2_divergence", 8), ("cubic_border_rank2_divergence", 12)]
    )
    for i, (mode, hcap) in enumerate(train_cneg):
        tasks.append(_make_cubic_task(f"fc14-train-cneg-{i:02d}", "train", mode, i + 1, 15, ood_frame=False, height_cap=hcap))

    # ---- Split 2: dev (48 tasks: 24 pos / 24 neg; 24 Vojta, 12 Tensor, 12 Cubic) ----
    dev_vojta_pos_specs = [
        (r, s, -r * (r - 1) // 2 + d_off)
        for r in (2, 3, 4)
        for s in ("1", "3/2")
        for d_off in (0, 2)
    ]  # 12 positive
    for i, (r, slp, off) in enumerate(dev_vojta_pos_specs):
        tasks.append(_make_vojta_task(f"fc14-dev-vpos-{i:02d}", "dev", r, "positive", i + 30, 15, slp, off))

    dev_vojta_neg_specs: list[tuple[int, str, str, int, int]] = [
        (2, "constant_escape", "1", -1, 0),
        (4, "constant_escape", "3/2", -2, 0),
        (3, "pair_subsum_escape", "1", -3, 0),
        (4, "pair_subsum_escape", "3/2", -4, 0),
        (2, "chebyshev_extremal", "1", -2, 0),
        (3, "bm_monomial_extremal", "1", -5, 0),
        (4, "slope_sublinear_escape", "3/4", -3, 0),
        (2, "slope_sublinear_escape", "4/5", 0, 0),
        (3, "char_p_frobenius", "1", -2, 2),
        (4, "char_p_frobenius", "1", -5, 5),
        (2, "reducible_variety_join_failure", "1", -1, 0),
        (4, "reducible_variety_join_failure", "1", -6, 0),
    ]
    for i, (r, mode, slp, off, cp) in enumerate(dev_vojta_neg_specs):
        tasks.append(_make_vojta_task(f"fc14-dev-vneg-{i:02d}", "dev", r, mode, i + 30, 15, slp, off, char_p=cp))

    for i in range(3):
        tasks.append(_make_tensor_task(f"fc14-dev-tpos-loc-{i:02d}", "dev", "pos_locus", i + 20, 16, ood_frame=False, height_cap=None))
    for i in range(3):
        tasks.append(_make_tensor_task(f"fc14-dev-tpos-rk2-{i:02d}", "dev", "pos_rank2", i + 25, 16, ood_frame=False))
    dev_tneg = [
        ("w_state_tangent_locus", None),
        ("w_state_tangent_inst", None),
        ("negative_hyperdet", None),
        ("nonsquare_hyperdet", None),
        ("border_rank2_height_divergence", 10),
        ("border_rank2_height_divergence", 14),
    ]
    for i, (mode, hcap) in enumerate(dev_tneg):
        tasks.append(_make_tensor_task(f"fc14-dev-tneg-{i:02d}", "dev", mode, i + 20, 16, ood_frame=False, height_cap=hcap))

    for i in range(3):
        tasks.append(_make_cubic_task(f"fc14-dev-cpos-loc-{i:02d}", "dev", "pos_locus", i + 20, 16, ood_frame=False, height_cap=None))
    for i in range(3):
        tasks.append(_make_cubic_task(f"fc14-dev-cpos-wr2-{i:02d}", "dev", "pos_waring2", i + 25, 16, ood_frame=False))
    dev_cneg = [
        ("cubic_disc_tangent_locus", None),
        ("cubic_disc_tangent_inst", None),
        ("cubic_pos_disc", None),
        ("cubic_nonsquare_neg3disc", None),
        ("cubic_border_rank2_divergence", 10),
        ("cubic_border_rank2_divergence", 14),
    ]
    for i, (mode, hcap) in enumerate(dev_cneg):
        tasks.append(_make_cubic_task(f"fc14-dev-cneg-{i:02d}", "dev", mode, i + 20, 16, ood_frame=False, height_cap=hcap))

    # ---- Split 3: ood_higher_rank (36 tasks: 18 pos / 18 neg; unseen r in {5, 6}, OOD SL_2 frames) ----
    ood_rank_vpos = [
        (5, "1", -10), (5, "1", -9), (5, "5/4", -10), (5, "5/4", -8), (5, "3/2", -10),
        (6, "1", -15), (6, "1", -14), (6, "5/4", -15), (6, "3/2", -15),
    ]
    for i, (r, slp, off) in enumerate(ood_rank_vpos):
        tasks.append(_make_vojta_task(f"fc14-oodrank-vpos-{i:02d}", "ood_higher_rank", r, "positive", i + 60, 16, slp, off))

    ood_rank_vneg: list[tuple[int, str, str, int, int]] = [
        (5, "constant_escape", "1", -5, 0),
        (6, "constant_escape", "5/4", -8, 0),
        (5, "pair_subsum_escape", "1", -10, 0),
        (6, "pair_subsum_escape", "1", -15, 0),
        (5, "bm_monomial_extremal", "1", -11, 0),
        (6, "bm_monomial_extremal", "1", -16, 0),
        (5, "char_p_frobenius", "1", -10, 3),
        (6, "char_p_frobenius", "1", -15, 5),
        (5, "reducible_variety_join_failure", "1", -10, 0),
    ]
    for i, (r, mode, slp, off, cp) in enumerate(ood_rank_vneg):
        tasks.append(_make_vojta_task(f"fc14-oodrank-vneg-{i:02d}", "ood_higher_rank", r, mode, i + 60, 16, slp, off, char_p=cp))

    # OOD higher rank Family 2: 5 Tensor pos / 4 Tensor neg + 4 Cubic pos / 5 Cubic neg = 9 pos / 9 neg
    for i in range(3):
        tasks.append(_make_tensor_task(f"fc14-oodrank-tpos-loc-{i:02d}", "ood_higher_rank", "pos_locus", i + 40, 17, ood_frame=True, height_cap=None))
    for i in range(2):
        tasks.append(_make_tensor_task(f"fc14-oodrank-tpos-rk2-{i:02d}", "ood_higher_rank", "pos_rank2", i + 45, 17, ood_frame=True))
    ood_r_tneg = [
        ("w_state_tangent_locus", None),
        ("negative_hyperdet", None),
        ("nonsquare_hyperdet", None),
        ("border_rank2_height_divergence", 20),
    ]
    for i, (mode, hcap) in enumerate(ood_r_tneg):
        tasks.append(_make_tensor_task(f"fc14-oodrank-tneg-{i:02d}", "ood_higher_rank", mode, i + 40, 17, ood_frame=True, height_cap=hcap))

    for i in range(2):
        tasks.append(_make_cubic_task(f"fc14-oodrank-cpos-loc-{i:02d}", "ood_higher_rank", "pos_locus", i + 40, 17, ood_frame=True, height_cap=None))
    for i in range(2):
        tasks.append(_make_cubic_task(f"fc14-oodrank-cpos-wr2-{i:02d}", "ood_higher_rank", "pos_waring2", i + 45, 17, ood_frame=True))
    ood_r_cneg = [
        ("cubic_disc_tangent_locus", None),
        ("cubic_disc_tangent_inst", None),
        ("cubic_pos_disc", None),
        ("cubic_nonsquare_neg3disc", None),
        ("cubic_border_rank2_divergence", 20),
    ]
    for i, (mode, hcap) in enumerate(ood_r_cneg):
        tasks.append(_make_cubic_task(f"fc14-oodrank-cneg-{i:02d}", "ood_higher_rank", mode, i + 40, 17, ood_frame=True, height_cap=hcap))

    # ---- Split 4: ood_higher_degree (36 tasks: 18 pos / 18 neg; tighter bounds, higher degrees, caps 24..64) ----
    ood_deg_vpos = [
        (2, "1", -1), (3, "1", -3), (4, "1", -6), (5, "1", -10),
        (2, "1", -1), (3, "1", -3), (4, "1", -6), (5, "1", -10), (6, "1", -15),
    ]
    for i, (r, slp, off) in enumerate(ood_deg_vpos):
        tasks.append(_make_vojta_task(f"fc14-ooddeg-vpos-{i:02d}", "ood_higher_degree", r, "positive", i + 90, 18, slp, off))

    ood_deg_vneg: list[tuple[int, str, str, int, int]] = [
        (2, "chebyshev_extremal", "1", -2, 0),
        (2, "chebyshev_extremal", "1", -4, 0),
        (3, "bm_monomial_extremal", "1", -4, 0),
        (5, "bm_monomial_extremal", "1", -11, 0),
        (3, "slope_sublinear_escape", "7/8", -1, 0),
        (5, "slope_sublinear_escape", "7/8", -4, 0),
        (4, "pair_subsum_escape", "3/2", -3, 0),
        (4, "char_p_frobenius", "3/2", -4, 7),
        (6, "reducible_variety_join_failure", "1", -15, 0),
    ]
    for i, (r, mode, slp, off, cp) in enumerate(ood_deg_vneg):
        tasks.append(_make_vojta_task(f"fc14-ooddeg-vneg-{i:02d}", "ood_higher_degree", r, mode, i + 90, 18, slp, off, char_p=cp))

    # OOD higher degree Family 2: 4 Tensor pos / 5 Tensor neg + 5 Cubic pos / 4 Cubic neg = 9 pos / 9 neg
    for i in range(2):
        tasks.append(_make_tensor_task(f"fc14-ooddeg-tpos-loc-{i:02d}", "ood_higher_degree", "pos_locus", i + 70, 18, ood_frame=True, height_cap=None))
    for i in range(2):
        tasks.append(_make_tensor_task(f"fc14-ooddeg-tpos-rk2-{i:02d}", "ood_higher_degree", "pos_rank2", i + 75, 18, ood_frame=True))
    ood_d_tneg = [
        ("w_state_tangent_inst", None),
        ("negative_hyperdet", None),
        ("nonsquare_hyperdet", None),
        ("border_rank2_height_divergence", 32),
        ("border_rank2_height_divergence", 64),
    ]
    for i, (mode, hcap) in enumerate(ood_d_tneg):
        tasks.append(_make_tensor_task(f"fc14-ooddeg-tneg-{i:02d}", "ood_higher_degree", mode, i + 70, 18, ood_frame=True, height_cap=hcap))

    for i in range(3):
        tasks.append(_make_cubic_task(f"fc14-ooddeg-cpos-loc-{i:02d}", "ood_higher_degree", "pos_locus", i + 70, 18, ood_frame=True, height_cap=None))
    for i in range(2):
        tasks.append(_make_cubic_task(f"fc14-ooddeg-cpos-wr2-{i:02d}", "ood_higher_degree", "pos_waring2", i + 75, 18, ood_frame=True))
    ood_d_cneg = [
        ("cubic_pos_disc", None),
        ("cubic_nonsquare_neg3disc", None),
        ("cubic_border_rank2_divergence", 32),
        ("cubic_border_rank2_divergence", 64),
    ]
    for i, (mode, hcap) in enumerate(ood_d_cneg):
        tasks.append(_make_cubic_task(f"fc14-ooddeg-cneg-{i:02d}", "ood_higher_degree", mode, i + 70, 18, ood_frame=True, height_cap=hcap))

    return tasks


def corpus_summary(tasks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_split: dict[str, dict[str, int]] = {}
    by_family: dict[str, dict[str, int]] = {}
    for t in tasks:
        sp = by_split.setdefault(t["split"], {"total": 0, "positive": 0, "negative": 0})
        sp["total"] += 1
        sp[t["gold_label"]] += 1
        fm = by_family.setdefault(t["family"], {"total": 0, "positive": 0, "negative": 0})
        fm["total"] += 1
        fm[t["gold_label"]] += 1
    return {
        "total_tasks": len(tasks),
        "total_positive": sum(1 for t in tasks if t["gold_label"] == "positive"),
        "total_negative": sum(1 for t in tasks if t["gold_label"] == "negative"),
        "by_split": by_split,
        "by_family": by_family,
    }


def sample_forgery_tasks(tasks: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Select canonical tasks for the independent adversarial forgery suite."""
    by_id = {t["task_id"]: t for t in tasks}
    return {
        "vojta_pos_r3": next(t for t in tasks if t["family"] == "vojta_s_unit" and t["gold_label"] == "positive" and t["rank_r"] == 3),
        "vojta_pos_r2": next(t for t in tasks if t["family"] == "vojta_s_unit" and t["gold_label"] == "positive" and t["rank_r"] == 2 and "eval0_f0_zero" in t["allowed_loci"]),
        "vojta_neg_pair": next(t for t in tasks if t["gold_kind"] == "pair_subsum_escape" and t["rank_r"] == 3),
        "vojta_neg_charp": next(t for t in tasks if t["gold_kind"] == "char_p_frobenius" and t["rank_r"] == 2),
        "vojta_neg_reducible": next(t for t in tasks if t["gold_kind"] == "reducible_variety_join_failure" and t["rank_r"] == 2),
        "tensor_pos_locus": next(t for t in tasks if t["family"] == "tensor_222" and t["gold_kind"] == "pos_locus"),
        "tensor_pos_rank2": next(t for t in tasks if t["family"] == "tensor_222" and t["gold_kind"] == "pos_rank2"),
        "tensor_neg_w": next(t for t in tasks if t["family"] == "tensor_222" and t["gold_kind"] == "w_state_tangent_inst"),
        "cubic_pos_locus": next(t for t in tasks if t["family"] == "binary_cubic" and t["gold_kind"] == "pos_locus" and "a_zero" in t["allowed_loci"]),
        "cubic_neg_posdisc": next(t for t in tasks if t["family"] == "binary_cubic" and t["gold_kind"] == "cubic_pos_disc"),
    }
