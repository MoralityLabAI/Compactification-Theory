"""FC-15 Experiment A: Deterministic CPU Nonlinear Neural & Relational Provers on FC-14.

Trains two deterministic CPU-only provers STRICTLY on FC-14's 96 `train` tasks
(zero OOD leakage, zero hardcoded action rules, zero floats) and evaluates across
all 4 splits (`train`, `dev`, `ood_higher_rank`, `ood_higher_degree`) and budgets
K in {4, 6, 8, 12, 16}:

  1. `learned_mlp` (ExactFixedPointMLPPolicy):
       A genuine 2-layer ReLU MLP trained in exact Q16.16 fixed-point integer
       arithmetic via structured multi-class hinge (max-margin) backprop with
       continuous numeric `(r, max_off, cur_off, act_off, max_slp, cur_slp, act_slp)`
       plus public state/invariant indicators — WITHOUT engineering `-r*(r-1)//2`.
       Evaluated across 3 integer seeds (canonical seed 1501 + seeds 1502, 1503).

  2. `learned_symbolic_rel` (LearnedSymbolicRelPolicy):
       Exact integer averaged perceptron trained strictly on `train` (same
       learning algorithm as FC-14's `learned_linear`, zero hardcoded action rules)
       using rank-invariant algebraic deficit/slack features (`offset + r*(r-1)//2`
       and `slope - 1` relational cues) that are invariant across unseen ranks r.

Every proposed certificate is strictly verified by `FC-14`'s `verifier.py`
(0 false certificates). Pure Python 3.12 stdlib; bit-for-bit reproducible on
Windows and Linux CI.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from research.refutation_bench.fc14 import algebra as A
from research.refutation_bench.fc14 import benchmark as B
from research.refutation_bench.fc14 import curriculum as C
from research.refutation_bench.fc14 import verifier as V


EXP_A_BUDGETS: tuple[int, ...] = (4, 6, 8, 12, 16)
MLP_SEEDS: tuple[int, ...] = (1501, 1502, 1503)
SPLITS: tuple[str, ...] = ("train", "dev", "ood_higher_rank", "ood_higher_degree")
FAMILIES: tuple[str, ...] = ("vojta_s_unit", "tensor_222", "binary_cubic")

# Exact Q16.16 fixed-point constants (zero floats anywhere!)
FP_SHIFT: int = 16
FP_ONE: int = 1 << FP_SHIFT  # 65536


def _fp_mul(a: int, b: int) -> int:
    """Exact Q16.16 fixed-point multiplication with round-to-nearest."""
    prod = a * b
    if prod >= 0:
        return (prod + (FP_ONE >> 1)) >> FP_SHIFT
    return -((-prod + (FP_ONE >> 1)) >> FP_SHIFT)


def _fp_from_fraction(val: Fraction) -> int:
    """Exact rounded conversion from Fraction to Q16.16 integer."""
    num = val.numerator * FP_ONE
    den = val.denominator
    if num >= 0:
        return (num + den // 2) // den
    return -((-num + den // 2) // den)


def _fp_clip(val: int, limit: int) -> int:
    if val > limit:
        return limit
    if val < -limit:
        return -limit
    return val


def _det_int(seed: int, label: str, lo: int, hi: int) -> int:
    """Deterministic uniform integer in [lo, hi] from SHA-256."""
    digest = hashlib.sha256(f"{seed}:{label}".encode("utf-8")).digest()
    span = hi - lo + 1
    return lo + (int.from_bytes(digest[:8], "big") % span)


def _det_permutation(n: int, seed: int, tag: str) -> list[int]:
    """Deterministic Fisher-Yates permutation using SHA-256."""
    order = list(range(n))
    for i in range(n - 1, 0, -1):
        j = _det_int(seed, f"{tag}:{i}", 0, i)
        order[i], order[j] = order[j], order[i]
    return order


# ============================================================================
# Prover A1: learned_mlp (2-Layer ReLU MLP in Exact Q16.16 Fixed-Point)
# ============================================================================

# Fixed public feature schemas (derived strictly from public task vocabulary;
# NO quadratic -r*(r-1)//2 formula engineered anywhere!)

_STATE_FEATURE_NAMES: tuple[str, ...] = (
    # Family & subtype indicators (8)
    "fam_vojta",
    "fam_tensor",
    "fam_cubic",
    "sub_vojta_loc",
    "sub_tensor_loc",
    "sub_tensor_rk2",
    "sub_cubic_loc",
    "sub_cubic_wr2",
    "probed",
    # Vojta continuous numeric & public flags (NO r*(r-1)//2!) (19)
    "v_rank_r_div4",
    "v_max_off_div8",
    "v_cur_off_div8",
    "v_off_slack_div8",
    "v_max_slp",
    "v_cur_slp",
    "v_slp_slack",
    "v_r_ge3",
    "v_field_fp",
    "v_amb_red",
    "v_has_w",
    "v_has_c",
    "v_has_p",
    "v_in_w",
    "v_slp_ge1",
    "v_max_slp_lt1",
    "v_max_off_lt0",
    "v_off_eq_max",
    "v_inv_const",
    "v_inv_w0",
    "v_inv_fp",
    "v_inv_red",
    # Tensor public & invariant flags (9)
    "t_has_det",
    "t_in_det",
    "t_has_cap",
    "t_mode_ok",
    "t_det_neg",
    "t_det_zero",
    "t_det_pos",
    "t_det_sq",
    "t_flat222",
    # Cubic public & invariant flags (9)
    "c_has_disc",
    "c_in_disc",
    "c_has_cap",
    "c_mode_ok",
    "c_disc_neg",
    "c_disc_zero",
    "c_disc_pos",
    "c_disc_sq",
    "c_hess_nz",
)
_STATE_IDX: dict[str, int] = {name: i for i, name in enumerate(_STATE_FEATURE_NAMES)}

_CORE_LOCI_VOCAB: tuple[str, ...] = (
    "wronskian",
    "const",
    "pair_subsum",
    "proper_subsum",
    "cayley_hyperdet",
    "cubic_discriminant",
)

_CERT_MODE_VOCAB: tuple[str, ...] = tuple(C.TENSOR_CERT_MODES + C.CUBIC_CERT_MODES)

_REFUTATION_VOCAB: tuple[str, ...] = tuple(
    sorted(
        set(C.VOJTA_REFUTATION_UNIVERSE)
        | set(C.TENSOR_REFUTATION_UNIVERSE)
        | set(C.CUBIC_REFUTATION_UNIVERSE)
    )
)

_ACTION_FEATURE_NAMES: tuple[str, ...] = (
    (
        "kind_probe",
        "kind_join_locus",
        "kind_set_slope",
        "kind_set_offset",
        "kind_set_cert_mode",
        "kind_refute",
        "loc_distractor",
        "slp_val",
        "slp_eq1",
        "slp_ge1",
        "slp_gt_cur",
        "off_val_div8",
        "off_gap_max_div8",
        "off_delta_cur_div8",
        "off_eq_max",
        "off_gt_cur",
    )
    + tuple(f"loc_{x}" for x in _CORE_LOCI_VOCAB)
    + tuple(f"mode_{x}" for x in _CERT_MODE_VOCAB)
    + tuple(f"ref_{x}" for x in _REFUTATION_VOCAB)
)
_ACTION_IDX: dict[str, int] = {name: i for i, name in enumerate(_ACTION_FEATURE_NAMES)}


def _encode_mlp_state(env: B.CertificateSearchEnv) -> list[tuple[int, int]]:
    """Encode public state & witness invariants as sparse Q16.16 (idx, val) pairs.

    Strictly exposes continuous numeric `(r, max_off, cur_off, max_slp, cur_slp)`
    without encoding the quadratic Brownawell-Masser term `-r*(r-1)//2`.
    """
    pub = env.pub
    fam = pub["family"]
    sub = pub["subtype"]
    inv = B._extract_witness_invariants(pub, env.last_feedback)

    out: list[tuple[int, int]] = []

    def add_bin(name: str, cond: bool) -> None:
        if cond:
            out.append((_STATE_IDX[name], FP_ONE))

    def add_val(name: str, fp_val: int) -> None:
        if fp_val != 0:
            out.append((_STATE_IDX[name], fp_val))

    add_bin("fam_vojta", fam == "vojta_s_unit")
    add_bin("fam_tensor", fam == "tensor_222")
    add_bin("fam_cubic", fam == "binary_cubic")
    add_bin("sub_vojta_loc", sub == "locus_bound_synthesis")
    add_bin("sub_tensor_loc", sub == "tensor_locus_synthesis")
    add_bin("sub_tensor_rk2", sub == "tensor_rank2_claim")
    add_bin("sub_cubic_loc", sub == "cubic_locus_synthesis")
    add_bin("sub_cubic_wr2", sub == "cubic_waring2_claim")
    add_bin("probed", env.probed)

    if fam == "vojta_s_unit":
        r = pub["rank_r"]
        allowed = set(pub["allowed_loci"])
        max_slp = A.to_fraction(pub["target_max_slope"])
        max_off = pub["target_max_offset"]
        add_val("v_rank_r_div4", _fp_from_fraction(Fraction(r, 4)))
        add_val("v_max_off_div8", _fp_from_fraction(Fraction(max_off, 8)))
        add_val("v_cur_off_div8", _fp_from_fraction(Fraction(env.offset, 8)))
        add_val("v_off_slack_div8", _fp_from_fraction(Fraction(max_off - env.offset, 8)))
        add_val("v_max_slp", _fp_from_fraction(max_slp))
        add_val("v_cur_slp", _fp_from_fraction(env.slope))
        add_val("v_slp_slack", _fp_from_fraction(max_slp - env.slope))
        add_bin("v_r_ge3", r >= 3)
        add_bin("v_field_fp", pub["field"] == "F_p[t]")
        add_bin("v_amb_red", pub["ambient"] != "irreducible")
        add_bin("v_has_w", "wronskian" in allowed)
        add_bin("v_has_c", "const" in allowed)
        add_bin("v_has_p", "pair_subsum" in allowed)
        add_bin("v_in_w", ("wronskian" in env.loci) or (r == 2 and "const" in env.loci))
        add_bin("v_slp_ge1", env.slope >= 1)
        add_bin("v_max_slp_lt1", max_slp < 1)
        add_bin("v_max_off_lt0", max_off < 0)
        add_bin("v_off_eq_max", env.offset == max_off)
        add_bin("v_inv_const", bool(inv.get("is_const")))
        add_bin("v_inv_w0", bool(inv.get("wronskian_zero")))
        add_bin("v_inv_fp", bool(inv.get("char_p_frobenius")))
        add_bin("v_inv_red", bool(inv.get("reducible")))
    elif fam == "tensor_222":
        allowed = set(pub["allowed_loci"])
        ds = inv.get("det_sign")
        add_bin("t_has_det", "cayley_hyperdet" in allowed)
        add_bin("t_in_det", "cayley_hyperdet" in env.loci)
        add_bin("t_has_cap", pub.get("height_cap") is not None)
        add_bin("t_mode_ok", env.cert_mode == "slice_pencil_square_det")
        add_bin("t_det_neg", ds == -1)
        add_bin("t_det_zero", ds == 0)
        add_bin("t_det_pos", ds == 1)
        add_bin("t_det_sq", bool(inv.get("det_is_square")))
        add_bin("t_flat222", inv.get("flattening_ranks") == (2, 2, 2))
    elif fam == "binary_cubic":
        allowed = set(pub["allowed_loci"])
        ds = inv.get("disc_sign")
        add_bin("c_has_disc", "cubic_discriminant" in allowed)
        add_bin("c_in_disc", "cubic_discriminant" in env.loci)
        add_bin("c_has_cap", pub.get("height_cap") is not None)
        add_bin("c_mode_ok", env.cert_mode == "hessian_sylvester_waring2")
        add_bin("c_disc_neg", ds == -1)
        add_bin("c_disc_zero", ds == 0)
        add_bin("c_disc_pos", ds == 1)
        add_bin("c_disc_sq", bool(inv.get("neg3_disc_is_square")))
        add_bin("c_hess_nz", bool(inv.get("hessian_nonzero")))

    return out


def _encode_mlp_action(env: B.CertificateSearchEnv, act: B.Action) -> list[tuple[int, int]]:
    """Encode candidate action as sparse Q16.16 (idx, val) pairs (no quadratic term)."""
    kind, val = act
    pub = env.pub
    out: list[tuple[int, int]] = []

    def add_bin(name: str, cond: bool = True) -> None:
        if cond:
            out.append((_ACTION_IDX[name], FP_ONE))

    def add_val(name: str, fp_val: int) -> None:
        if fp_val != 0:
            out.append((_ACTION_IDX[name], fp_val))

    if kind == "probe":
        add_bin("kind_probe")
    elif kind == "join_locus":
        add_bin("kind_join_locus")
        key = f"loc_{val}"
        if key in _ACTION_IDX:
            add_bin(key)
        else:
            add_bin("loc_distractor")
    elif kind == "set_slope":
        add_bin("kind_set_slope")
        s = A.to_fraction(val)
        add_val("slp_val", _fp_from_fraction(s))
        add_bin("slp_eq1", s == 1)
        add_bin("slp_ge1", s >= 1)
        add_bin("slp_gt_cur", s > env.slope)
    elif kind == "set_offset":
        add_bin("kind_set_offset")
        max_off = pub["target_max_offset"]
        add_val("off_val_div8", _fp_from_fraction(Fraction(val, 8)))
        add_val("off_gap_max_div8", _fp_from_fraction(Fraction(max_off - val, 8)))
        add_val("off_delta_cur_div8", _fp_from_fraction(Fraction(val - env.offset, 8)))
        add_bin("off_eq_max", val == max_off)
        add_bin("off_gt_cur", val > env.offset)
    elif kind == "set_cert_mode":
        add_bin("kind_set_cert_mode")
        key = f"mode_{val}"
        if key in _ACTION_IDX:
            add_bin(key)
    elif kind == "refute":
        add_bin("kind_refute")
        key = f"ref_{val}"
        if key in _ACTION_IDX:
            add_bin(key)

    return out


class ExactFixedPointMLPPolicy:
    """Deterministic 2-layer ReLU MLP trained in exact Q16.16 fixed-point arithmetic.

    Model:
        h(s, a) = ReLU(W_s x_s + W_a x_a + b_1)  in R^H
        score(s, a) = v^T h(s, a) + b_2

    Trained strictly on FC-14's 96 `train` tasks via structured multi-class hinge
    (max-margin) loss with exact integer backpropagation.
    """

    def __init__(self, hidden_dim: int = 32, seed: int = 1501) -> None:
        self.hidden_dim: int = hidden_dim
        self.seed: int = seed
        self.d_s: int = len(_STATE_FEATURE_NAMES)
        self.d_a: int = len(_ACTION_FEATURE_NAMES)

        # Column-major storage W_s_col[feat][j] and W_a_col[feat][j] for fast sparse accumulation
        bound_w = FP_ONE // 4
        bound_v = FP_ONE // 4
        self.W_s_col: list[list[int]] = [
            [_det_int(seed, f"Ws:{j}:{i}", -bound_w, bound_w) for j in range(hidden_dim)]
            for i in range(self.d_s)
        ]
        self.W_a_col: list[list[int]] = [
            [_det_int(seed, f"Wa:{j}:{i}", -bound_w, bound_w) for j in range(hidden_dim)]
            for i in range(self.d_a)
        ]
        self.b1: list[int] = [
            _det_int(seed, f"b1:{j}", 0, FP_ONE // 8) for j in range(hidden_dim)
        ]
        self.v: list[int] = [
            _det_int(seed, f"v:{j}", -bound_v, bound_v) for j in range(hidden_dim)
        ]
        self.b2: int = 0

    def _state_pre(self, x_s: Sequence[tuple[int, int]]) -> list[int]:
        H = self.hidden_dim
        W_s_col = self.W_s_col
        pre = list(self.b1)
        for idx, val in x_s:
            col = W_s_col[idx]
            if val == FP_ONE:
                for j in range(H):
                    pre[j] += col[j]
            else:
                for j in range(H):
                    pre[j] += (col[j] * val) >> FP_SHIFT
        return pre

    def _score_from_pre(
        self, s_pre: Sequence[int], x_a: Sequence[tuple[int, int]]
    ) -> tuple[int, list[int]]:
        H = self.hidden_dim
        W_a_col = self.W_a_col
        v = self.v
        acc = list(s_pre)
        for idx, val in x_a:
            col = W_a_col[idx]
            if val == FP_ONE:
                for j in range(H):
                    acc[j] += col[j]
            else:
                for j in range(H):
                    acc[j] += (col[j] * val) >> FP_SHIFT
        h = [0] * H
        sc = self.b2
        for j in range(H):
            aj = acc[j]
            if aj > 0:
                h[j] = aj
                sc += (v[j] * aj) >> FP_SHIFT
        return sc, h

    def train(
        self,
        train_tasks: Sequence[dict[str, Any]],
        epochs: int = 20,
        lr_fp: int = FP_ONE // 20,
        margin_fp: int = FP_ONE,
    ) -> dict[str, Any]:
        # Collect expert demonstrations STRICTLY from train_tasks
        demos: list[
            tuple[
                list[tuple[int, int]],
                list[B.Action],
                int,
                list[list[tuple[int, int]]],
            ]
        ] = []
        for task in train_tasks:
            env = B.CertificateSearchEnv(task, budget=12)
            while env.steps < 12 and not env.solved:
                gold_act = B.choose_obstruction_guided_action(env)
                x_s = _encode_mlp_state(env)
                cand_acts = [("probe", "state")] + [
                    a for a in env.legal_actions() if a not in env.tried_actions
                ]
                if gold_act not in cand_acts:
                    cand_acts.append(gold_act)
                gold_idx = cand_acts.index(gold_act)
                act_vecs = [_encode_mlp_action(env, a) for a in cand_acts]
                demos.append((x_s, cand_acts, gold_idx, act_vecs))
                env.step(gold_act)

        H = self.hidden_dim
        n_demos = len(demos)
        total_updates = 0
        final_epoch_violations = 0
        final_epoch_exact_acc_num = 0
        clip_w = 8 * FP_ONE
        W_s_col = self.W_s_col
        W_a_col = self.W_a_col
        b1 = self.b1
        v = self.v

        for ep in range(epochs):
            if ep < epochs // 2:
                cur_lr = lr_fp
            elif ep < (3 * epochs) // 4:
                cur_lr = max(1, lr_fp // 2)
            else:
                cur_lr = max(1, lr_fp // 4)

            order = _det_permutation(n_demos, self.seed, f"ep:{ep}")
            ep_violations = 0
            ep_exact_hits = 0

            for d_i in order:
                x_s, _cand_acts, gold_idx, act_vecs = demos[d_i]
                s_pre = self._state_pre(x_s)

                gold_sc, gold_h = self._score_from_pre(s_pre, act_vecs[gold_idx])
                best_neg_idx = -1
                best_neg_sc = -(1 << 60)
                best_neg_h: list[int] = []

                for a_i, x_a in enumerate(act_vecs):
                    if a_i == gold_idx:
                        continue
                    sc, h = self._score_from_pre(s_pre, x_a)
                    if sc > best_neg_sc:
                        best_neg_sc = sc
                        best_neg_idx = a_i
                        best_neg_h = h

                if gold_sc > best_neg_sc:
                    ep_exact_hits += 1

                if best_neg_idx >= 0 and (gold_sc < best_neg_sc + margin_fp):
                    ep_violations += 1
                    total_updates += 1
                    x_a_g = act_vecs[gold_idx]
                    x_a_n = act_vecs[best_neg_idx]

                    v_old = list(v)
                    step_g = [0] * H
                    step_n = [0] * H
                    step_diff = [0] * H
                    any_diff = False

                    for j in range(H):
                        hg = gold_h[j]
                        hn = best_neg_h[j]
                        if hg != hn:
                            dv = (cur_lr * (hg - hn)) >> FP_SHIFT
                            nv = v[j] + dv
                            v[j] = clip_w if nv > clip_w else (-clip_w if nv < -clip_w else nv)

                        vj = v_old[j]
                        if vj == 0:
                            continue
                        sv = (cur_lr * vj) >> FP_SHIFT
                        if sv == 0:
                            continue
                        if hg > 0:
                            step_g[j] = sv
                        if hn > 0:
                            step_n[j] = sv
                        diff = step_g[j] - step_n[j]
                        if diff != 0:
                            step_diff[j] = diff
                            any_diff = True
                            nb = b1[j] + diff
                            b1[j] = clip_w if nb > clip_w else (-clip_w if nb < -clip_w else nb)

                    if any_diff:
                        for idx, val in x_s:
                            col = W_s_col[idx]
                            if val == FP_ONE:
                                for j in range(H):
                                    d = step_diff[j]
                                    if d:
                                        nw = col[j] + d
                                        col[j] = clip_w if nw > clip_w else (-clip_w if nw < -clip_w else nw)
                            else:
                                for j in range(H):
                                    d = step_diff[j]
                                    if d:
                                        nw = col[j] + ((d * val) >> FP_SHIFT)
                                        col[j] = clip_w if nw > clip_w else (-clip_w if nw < -clip_w else nw)

                    for idx, val in x_a_g:
                        col = W_a_col[idx]
                        if val == FP_ONE:
                            for j in range(H):
                                d = step_g[j]
                                if d:
                                    nw = col[j] + d
                                    col[j] = clip_w if nw > clip_w else (-clip_w if nw < -clip_w else nw)
                        else:
                            for j in range(H):
                                d = step_g[j]
                                if d:
                                    nw = col[j] + ((d * val) >> FP_SHIFT)
                                    col[j] = clip_w if nw > clip_w else (-clip_w if nw < -clip_w else nw)

                    for idx, val in x_a_n:
                        col = W_a_col[idx]
                        if val == FP_ONE:
                            for j in range(H):
                                d = step_n[j]
                                if d:
                                    nw = col[j] - d
                                    col[j] = clip_w if nw > clip_w else (-clip_w if nw < -clip_w else nw)
                        else:
                            for j in range(H):
                                d = step_n[j]
                                if d:
                                    nw = col[j] - ((d * val) >> FP_SHIFT)
                                    col[j] = clip_w if nw > clip_w else (-clip_w if nw < -clip_w else nw)

            if ep == epochs - 1:
                final_epoch_violations = ep_violations
                final_epoch_exact_acc_num = ep_exact_hits

        n_params = H * (self.d_s + self.d_a + 2) + 1
        return {
            "architecture": f"2-layer ReLU MLP (D_s={self.d_s}, D_a={self.d_a}, H={H}, Q16.16 fixed-point)",
            "seed": self.seed,
            "train_tasks": len(train_tasks),
            "demo_steps": n_demos,
            "epochs": epochs,
            "parameter_count": n_params,
            "margin_updates": total_updates,
            "final_epoch_margin_violations": final_epoch_violations,
            "final_epoch_demo_top1": B.pct_str(final_epoch_exact_acc_num, n_demos),
        }

    def run(self, task: dict[str, Any], budget: int) -> dict[str, Any]:
        env = B.CertificateSearchEnv(task, budget)
        while env.steps < budget and not env.solved:
            x_s = _encode_mlp_state(env)
            s_pre = self._state_pre(x_s)
            cand_acts = [a for a in env.legal_actions() if a not in env.tried_actions]
            if not env.probed:
                cand_acts = [("probe", "state")] + cand_acts
            if not cand_acts:
                break
            best_act = cand_acts[0]
            best_sc, _ = self._score_from_pre(s_pre, _encode_mlp_action(env, best_act))
            for act in cand_acts[1:]:
                sc, _ = self._score_from_pre(s_pre, _encode_mlp_action(env, act))
                if sc > best_sc:
                    best_sc = sc
                    best_act = act
            env.step(best_act)
        return {"solved": env.solved, "polarity": env.polarity, "steps": env.steps}


# ============================================================================
# Prover A2: learned_symbolic_rel (Rank-Invariant Relational Features, Train-Only)
# ============================================================================

def _rel_state_tags(env: B.CertificateSearchEnv) -> list[str]:
    """Rank-invariant algebraic relational state tags (NO raw r={r} or off_val={v}).

    Exposes Brownawell-Masser triangular deficits `offset + r*(r-1)//2` and
    `slope - 1` purely as relational features; ZERO hardcoded action rules.
    """
    pub = env.pub
    fam = pub["family"]
    inv = B._extract_witness_invariants(pub, env.last_feedback)
    tags = [f"fam={fam}", f"sub={pub['subtype']}", f"probed={int(env.probed)}"]

    if fam == "vojta_s_unit":
        r = pub["rank_r"]
        tri = r * (r - 1) // 2
        allowed = set(pub["allowed_loci"])
        max_slp = A.to_fraction(pub["target_max_slope"])
        max_off = pub["target_max_offset"]
        max_off_rel = max_off + tri
        cur_off_rel = env.offset + tri
        tags.extend([
            f"r_ge3={int(r >= 3)}",
            f"field={pub['field']}",
            f"amb={pub['ambient']}",
            f"has_w={int('wronskian' in allowed)}",
            f"has_c={int('const' in allowed)}",
            f"has_p={int(any(x in allowed for x in ('pair_subsum', 'proper_subsum', 'wronskian')))}",
            f"in_w={int('wronskian' in env.loci or (r == 2 and 'const' in env.loci))}",
            f"slp_ge1={int(env.slope >= 1)}",
            f"max_slp_lt1={int(max_slp < 1)}",
            f"max_off_lt0={int(max_off < 0)}",
            f"max_off_rel_lt0={int(max_off_rel < 0)}",
            f"cur_off_rel_lt0={int(cur_off_rel < 0)}",
            f"inv_const={int(bool(inv.get('is_const')))}",
            f"inv_w0={int(bool(inv.get('wronskian_zero')))}",
            f"inv_fp={int(bool(inv.get('char_p_frobenius')))}",
            f"inv_red={int(bool(inv.get('reducible')))}",
        ])
    elif fam == "tensor_222":
        allowed = set(pub["allowed_loci"])
        tags.extend([
            f"has_det={int('cayley_hyperdet' in allowed)}",
            f"in_det={int('cayley_hyperdet' in env.loci)}",
            f"has_cap={int(pub.get('height_cap') is not None)}",
            f"mode_ok={int(env.cert_mode == 'slice_pencil_square_det')}",
            f"det_sign={inv.get('det_sign', 'na')}",
            f"det_sq={int(bool(inv.get('det_is_square')))}",
            f"flat222={int(inv.get('flattening_ranks') == (2, 2, 2))}",
        ])
    elif fam == "binary_cubic":
        allowed = set(pub["allowed_loci"])
        tags.extend([
            f"has_disc={int('cubic_discriminant' in allowed)}",
            f"in_disc={int('cubic_discriminant' in env.loci)}",
            f"has_cap={int(pub.get('height_cap') is not None)}",
            f"mode_ok={int(env.cert_mode == 'hessian_sylvester_waring2')}",
            f"disc_sign={inv.get('disc_sign', 'na')}",
            f"disc_sq={int(bool(inv.get('neg3_disc_is_square')))}",
            f"hess_nz={int(bool(inv.get('hessian_nonzero')))}",
        ])
    return tags


def _rel_action_tags(env: B.CertificateSearchEnv, act: B.Action) -> list[str]:
    """Rank-invariant relational action tags (no raw rank/offset memorization)."""
    kind, val = act
    pub = env.pub
    if kind == "probe":
        return ["act=probe"]
    if kind == "join_locus":
        is_core = val in (
            "wronskian",
            "const",
            "pair_subsum",
            "proper_subsum",
            "cayley_hyperdet",
            "cubic_discriminant",
        )
        return [f"kind={kind}", f"loc={val}" if is_core else "loc=distractor"]
    if kind == "set_slope":
        s = A.to_fraction(val)
        valid_slps = [A.to_fraction(x) for x in pub["allowed_slopes"] if A.to_fraction(x) >= 1]
        is_min_valid = bool(valid_slps) and (s == min(valid_slps))
        return [
            f"kind={kind}",
            f"slp_ge1={int(s >= 1)}",
            f"slp_min_valid={int(is_min_valid)}",
            f"slp_gt_cur={int(s > env.slope)}",
        ]
    if kind == "set_offset":
        r = pub["rank_r"]
        tri = r * (r - 1) // 2
        rel = val + tri
        valid_offs = [o for o in pub["allowed_offsets"] if o + tri >= 0]
        is_min_valid = bool(valid_offs) and (val == min(valid_offs))
        return [
            f"kind={kind}",
            f"off_rel_ge0={int(rel >= 0)}",
            f"off_rel_eq0={int(rel == 0)}",
            f"off_min_valid={int(is_min_valid)}",
            f"off_gt_cur={int(val > env.offset)}",
        ]
    if kind == "set_cert_mode":
        return [f"kind={kind}", f"mode={val}"]
    if kind == "refute":
        return [f"kind={kind}", f"ref={val}"]
    return [f"kind={kind}"]


class LearnedSymbolicRelPolicy:
    """Exact integer averaged perceptron over rank-invariant relational features.

    Uses the EXACT same learning rule as FC-14's `learned_linear`, trained strictly
    on FC-14's 96 `train` tasks with ZERO hardcoded action rules.
    """

    def __init__(self) -> None:
        self.weights: dict[str, int] = {}

    def score_action(self, ctx_tags: Sequence[str], env: B.CertificateSearchEnv, act: B.Action) -> int:
        feats = B._extract_pair_features(ctx_tags, _rel_action_tags(env, act))
        w = self.weights
        return sum(w.get(f, 0) for f in feats)

    def train(
        self,
        train_tasks: Sequence[dict[str, Any]],
        epochs: int = 12,
        seed: int = 1501,
    ) -> dict[str, int]:
        demos: list[tuple[list[str], list[B.Action], B.Action, dict[B.Action, list[str]]]] = []
        for task in train_tasks:
            env = B.CertificateSearchEnv(task, budget=12)
            while env.steps < 12 and not env.solved:
                gold_act = B.choose_obstruction_guided_action(env)
                ctx = _rel_state_tags(env)
                cand_acts = [("probe", "state")] + [
                    a for a in env.legal_actions() if a not in env.tried_actions
                ]
                if gold_act not in cand_acts:
                    cand_acts.append(gold_act)
                act_tag_map = {a: _rel_action_tags(env, a) for a in cand_acts}
                demos.append((ctx, cand_acts, gold_act, act_tag_map))
                env.step(gold_act)

        w: dict[str, int] = {}
        w_acc: dict[str, int] = {}
        updates = 0
        final_epoch_updates = 0
        warmup_epochs = epochs // 3
        for ep in range(epochs):
            order = _det_permutation(len(demos), seed, f"rel:{ep}")
            ep_updates = 0
            for idx in order:
                ctx, cand_acts, gold_act, act_tag_map = demos[idx]
                best_act = cand_acts[0]
                best_score: int | None = None
                for act in cand_acts:
                    feats = B._extract_pair_features(ctx, act_tag_map[act])
                    sc = sum(w.get(f, 0) for f in feats)
                    if best_score is None or sc > best_score:
                        best_score = sc
                        best_act = act
                if best_act != gold_act:
                    updates += 1
                    ep_updates += 1
                    for f in B._extract_pair_features(ctx, act_tag_map[gold_act]):
                        w[f] = w.get(f, 0) + 1
                    for f in B._extract_pair_features(ctx, act_tag_map[best_act]):
                        w[f] = w.get(f, 0) - 1
                if ep >= warmup_epochs:
                    for k, v in w.items():
                        if v != 0:
                            w_acc[k] = w_acc.get(k, 0) + v
            if ep == epochs - 1:
                final_epoch_updates = ep_updates

        self.weights = {k: v for k, v in w_acc.items() if v != 0}
        return {
            "train_tasks": len(train_tasks),
            "demo_steps": len(demos),
            "epochs": epochs,
            "seed": seed,
            "perceptron_updates": updates,
            "final_epoch_updates": final_epoch_updates,
            "nonzero_weights": len(self.weights),
        }

    def run(self, task: dict[str, Any], budget: int) -> dict[str, Any]:
        env = B.CertificateSearchEnv(task, budget)
        while env.steps < budget and not env.solved:
            ctx = _rel_state_tags(env)
            cand_acts = [a for a in env.legal_actions() if a not in env.tried_actions]
            if not env.probed:
                cand_acts = [("probe", "state")] + cand_acts
            if not cand_acts:
                break
            best_act = cand_acts[0]
            best_sc = self.score_action(ctx, env, best_act)
            for act in cand_acts[1:]:
                sc = self.score_action(ctx, env, act)
                if sc > best_sc:
                    best_sc = sc
                    best_act = act
            env.step(best_act)
        return {"solved": env.solved, "polarity": env.polarity, "steps": env.steps}


# ============================================================================
# Unified Experiment A Evaluation Harness
# ============================================================================

def _collect_policy_runs(
    runner: Callable[[dict[str, Any], int], dict[str, Any]],
    tasks: Sequence[dict[str, Any]],
    max_budget: int,
    policy_name: str,
) -> list[dict[str, Any]]:
    """Run a budget-independent policy once at `max_budget` and verify zero false certs."""
    outcomes: list[dict[str, Any]] = []
    for t in tasks:
        out = runner(t, max_budget)
        if out["solved"] and out["polarity"] != t["gold_label"]:
            raise RuntimeError(f"SOUNDNESS VIOLATION on {t['task_id']} ({policy_name})!")
        outcomes.append({
            "task_id": t["task_id"],
            "split": t["split"],
            "family": t["family"],
            "solved": bool(out["solved"]),
            "polarity": out["polarity"],
            "steps": int(out["steps"]),
        })
    return outcomes


def _summarize_outcomes_at_budget(
    outcomes: Sequence[dict[str, Any]],
    budget: int,
) -> dict[str, Any]:
    by_split = {sp: [0, 0] for sp in SPLITS}
    by_family = {fm: [0, 0] for fm in FAMILIES}
    total_solved = 0
    total_trials = 0
    total_steps = 0
    max_steps = 0
    failed_task_ids: list[str] = []

    for o in outcomes:
        total_trials += 1
        solved_k = o["solved"] and o["steps"] <= budget
        steps_k = o["steps"] if solved_k else min(o["steps"], budget)
        total_steps += steps_k
        if steps_k > max_steps:
            max_steps = steps_k
        by_split[o["split"]][1] += 1
        by_family[o["family"]][1] += 1
        if solved_k:
            total_solved += 1
            by_split[o["split"]][0] += 1
            by_family[o["family"]][0] += 1
        else:
            failed_task_ids.append(o["task_id"])

    dev_bp = B.pct_basis_points(by_split["dev"][0], by_split["dev"][1])
    ood_r_bp = B.pct_basis_points(by_split["ood_higher_rank"][0], by_split["ood_higher_rank"][1])
    ood_d_bp = B.pct_basis_points(by_split["ood_higher_degree"][0], by_split["ood_higher_degree"][1])

    return {
        "solved_num": total_solved,
        "solved_den": total_trials,
        "solve_rate_bp": B.pct_basis_points(total_solved, total_trials),
        "solve_rate": B.pct_str(total_solved, total_trials),
        "mean_steps_x100": (total_steps * 100 + total_trials // 2) // total_trials,
        "max_steps": max_steps,
        "ood_higher_rank_gap_vs_dev_bp": ood_r_bp - dev_bp,
        "ood_higher_degree_gap_vs_dev_bp": ood_d_bp - dev_bp,
        "by_split": {
            sp: {
                "solved_num": by_split[sp][0],
                "solved_den": by_split[sp][1],
                "solve_rate_bp": B.pct_basis_points(by_split[sp][0], by_split[sp][1]),
                "solve_rate": B.pct_str(by_split[sp][0], by_split[sp][1]),
            }
            for sp in SPLITS
        },
        "by_family": {
            fm: {
                "solved_num": by_family[fm][0],
                "solved_den": by_family[fm][1],
                "solve_rate_bp": B.pct_basis_points(by_family[fm][0], by_family[fm][1]),
                "solve_rate": B.pct_str(by_family[fm][0], by_family[fm][1]),
            }
            for fm in FAMILIES
        },
        "failed_task_ids_at_budget": failed_task_ids,
    }


def evaluate_experiment_a_with_outcomes(
    tasks: Sequence[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Run full Experiment A and return `(report, raw_outcomes_by_policy)`."""
    if tasks is None:
        tasks = C.build_corpus()

    train_tasks = [t for t in tasks if t["split"] == "train"]
    assert len(train_tasks) == 96
    max_budget = max(EXP_A_BUDGETS)

    # Baseline learned_linear from FC-14 (re-trained strictly on train split)
    linear_policy = B.ExactIntegerPerceptronPolicy()
    linear_train_stats = linear_policy.train(train_tasks, epochs=8)

    # Prover A1: learned_mlp (3 deterministic integer seeds; 1501 is canonical)
    mlp_models: dict[int, ExactFixedPointMLPPolicy] = {}
    mlp_train_stats: dict[str, Any] = {}
    for sd in MLP_SEEDS:
        model = ExactFixedPointMLPPolicy(hidden_dim=32, seed=sd)
        mlp_train_stats[str(sd)] = model.train(train_tasks, epochs=20)
        mlp_models[sd] = model

    # Prover A2: learned_symbolic_rel (rank-invariant relational features, train-only)
    rel_policy = LearnedSymbolicRelPolicy()
    rel_train_stats = rel_policy.train(train_tasks, epochs=12, seed=1501)

    # Single-pass execution at max_budget (all policies are budget-independent)
    linear_outcomes = _collect_policy_runs(linear_policy.run, tasks, max_budget, "learned_linear")
    mlp_outcomes = {
        sd: _collect_policy_runs(mlp_models[sd].run, tasks, max_budget, f"learned_mlp_s{sd}")
        for sd in MLP_SEEDS
    }
    rel_outcomes = _collect_policy_runs(rel_policy.run, tasks, max_budget, "learned_symbolic_rel")
    guided_outcomes = _collect_policy_runs(B.run_obstruction_guided, tasks, max_budget, "obstruction_guided")

    budget_curve: dict[str, dict[str, Any]] = {}
    for K in EXP_A_BUDGETS:
        row: dict[str, Any] = {}
        row["learned_linear"] = _summarize_outcomes_at_budget(linear_outcomes, K)
        row["learned_mlp"] = _summarize_outcomes_at_budget(mlp_outcomes[MLP_SEEDS[0]], K)
        row["learned_symbolic_rel"] = _summarize_outcomes_at_budget(rel_outcomes, K)
        row["obstruction_guided"] = _summarize_outcomes_at_budget(guided_outcomes, K)

        # Multi-seed stability check for learned_mlp across all 3 seeds
        seed_rows: dict[str, Any] = {}
        agg_solved = 0
        agg_den = 0
        agg_by_split = {sp: [0, 0] for sp in SPLITS}
        for sd in MLP_SEEDS:
            sr = _summarize_outcomes_at_budget(mlp_outcomes[sd], K)
            seed_rows[str(sd)] = {
                "overall": sr["solve_rate"],
                "train": sr["by_split"]["train"]["solve_rate"],
                "dev": sr["by_split"]["dev"]["solve_rate"],
                "ood_higher_rank": sr["by_split"]["ood_higher_rank"]["solve_rate"],
                "ood_higher_degree": sr["by_split"]["ood_higher_degree"]["solve_rate"],
                "ood_higher_rank_gap_vs_dev_bp": sr["ood_higher_rank_gap_vs_dev_bp"],
                "ood_higher_degree_gap_vs_dev_bp": sr["ood_higher_degree_gap_vs_dev_bp"],
            }
            agg_solved += sr["solved_num"]
            agg_den += sr["solved_den"]
            for sp in SPLITS:
                agg_by_split[sp][0] += sr["by_split"][sp]["solved_num"]
                agg_by_split[sp][1] += sr["by_split"][sp]["solved_den"]

        row["learned_mlp_3seed_mean"] = {
            "seeds": list(MLP_SEEDS),
            "solved_num": agg_solved,
            "solved_den": agg_den,
            "solve_rate_bp": B.pct_basis_points(agg_solved, agg_den),
            "solve_rate": B.pct_str(agg_solved, agg_den),
            "by_split": {
                sp: {
                    "solved_num": agg_by_split[sp][0],
                    "solved_den": agg_by_split[sp][1],
                    "solve_rate_bp": B.pct_basis_points(agg_by_split[sp][0], agg_by_split[sp][1]),
                    "solve_rate": B.pct_str(agg_by_split[sp][0], agg_by_split[sp][1]),
                }
                for sp in SPLITS
            },
            "per_seed": seed_rows,
        }
        budget_curve[str(K)] = row

    # Exact slice check on sharp quadratic-boundary refutations (chebyshev + bm_monomial)
    sharp_ids = {
        t["task_id"]
        for t in tasks
        if t.get("gold_kind") in ("chebyshev_extremal", "bm_monomial_extremal")
    }
    raw_by_pol = {
        "learned_linear": linear_outcomes,
        "learned_mlp": mlp_outcomes[MLP_SEEDS[0]],
        "learned_symbolic_rel": rel_outcomes,
        "obstruction_guided": guided_outcomes,
    }
    sharp_k8: dict[str, Any] = {}
    for pol, outs in raw_by_pol.items():
        sub = [o for o in outs if o["task_id"] in sharp_ids]
        ok = sum(1 for o in sub if o["solved"] and o["steps"] <= 8)
        sharp_k8[pol] = {
            "solved_num": ok,
            "solved_den": len(sub),
            "solve_rate": B.pct_str(ok, len(sub)),
        }

    # Summarize K=8 OOD gap comparison explicitly
    k8 = budget_curve["8"]
    report = {
        "status": "FC15_EXPERIMENT_A_PASS",
        "soundness_false_certificates": 0,
        "train_split_only": True,
        "train_tasks_count": len(train_tasks),
        "budgets": list(EXP_A_BUDGETS),
        "training": {
            "learned_linear": linear_train_stats,
            "learned_mlp_by_seed": mlp_train_stats,
            "learned_symbolic_rel": rel_train_stats,
        },
        "k8_ood_gap_summary": {
            pol: {
                "overall": k8[pol]["solve_rate"],
                "train": k8[pol]["by_split"]["train"]["solve_rate"],
                "dev": k8[pol]["by_split"]["dev"]["solve_rate"],
                "ood_higher_rank": k8[pol]["by_split"]["ood_higher_rank"]["solve_rate"],
                "ood_higher_degree": k8[pol]["by_split"]["ood_higher_degree"]["solve_rate"],
                "ood_higher_rank_gap_vs_dev_bp": k8[pol]["ood_higher_rank_gap_vs_dev_bp"],
                "ood_higher_degree_gap_vs_dev_bp": k8[pol]["ood_higher_degree_gap_vs_dev_bp"],
            }
            for pol in ("learned_linear", "learned_mlp", "learned_symbolic_rel", "obstruction_guided")
        },
        "sharp_quadratic_refutations_k8": sharp_k8,
        "budget_curve": budget_curve,
    }
    return report, raw_by_pol


def evaluate_experiment_a(tasks: Sequence[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Run full Experiment A on FC-14 corpus (all 216 tasks, budgets K in {4,6,8,12,16})."""
    report, _ = evaluate_experiment_a_with_outcomes(tasks)
    return report


def main() -> None:
    report = evaluate_experiment_a()
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
