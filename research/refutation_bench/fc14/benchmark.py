"""FC-14 Anti-Saturation Proof-Selection Benchmark and Receipt Generator.

Compares 5 strict step-budgeted bidirectional certificate search policies over
the 216-task infinite-domain corpus under budgets K in {4, 6, 8, 12, 16, 24, 32, 48}:
  1. random_legal          (uniform random legal action order, 5 fixed seeds)
  2. naive_dovetail        (deterministic round-robin breadth-first enumeration)
  3. goal_first_heuristic  (greedy bound relaxation + coordinate matching, no invariant extraction)
  4. obstruction_guided    (exact algebraic invariant extraction + directed (Z, B) join refinement)
  5. learned_linear        (exact integer averaged perceptron trained ONLY on train split)

Pure Python 3.12 stdlib; exact integer/rational arithmetic (zero floats anywhere)
for bit-for-bit reproducibility across Windows and Linux CI.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from research.refutation_bench.fc14 import algebra as A
from research.refutation_bench.fc14 import curriculum as C
from research.refutation_bench.fc14 import verifier as V


BUDGETS: tuple[int, ...] = (4, 6, 8, 12, 16, 24, 32, 48)
RANDOM_SEEDS: tuple[int, ...] = (101, 202, 303, 404, 505)
TIGHT_GATE_BUDGETS: tuple[int, ...] = (6, 8, 12)


# ============================================================================
# Exact Rate Formatting (Zero Floats)
# ============================================================================

def pct_str(num: int, den: int) -> str:
    """Format exact percentage to 2 decimal places using pure integer arithmetic."""
    if den == 0:
        return "0.00%"
    bp = (num * 10000 + den // 2) // den
    return f"{bp // 100}.{bp % 100:02d}%"


def pct_basis_points(num: int, den: int) -> int:
    """Exact rounded basis points (10000 = 100.00%) via integer arithmetic."""
    if den == 0:
        return 0
    return (num * 10000 + den // 2) // den


# ============================================================================
# Interactive Bidirectional (Z, B) Certificate Search Environment
# ============================================================================

Action = tuple[str, Any]


class CertificateSearchEnv:
    """Strict step-budgeted black-box bidirectional certificate search environment.

    Operates strictly on public_task_view(task) with ZERO access to gold labels.
    State transitions are monotone in the (Z, B) join semilattice:
      - join_locus(L)    : Z <- Z U {L}
      - set_slope(s)     : slope <- max(slope, s)
      - set_offset(b)    : offset <- max(offset, b)
      - set_cert_mode(m) : activates mode m (preserving sound mode once reached)
      - refute(kind)     : constructs & independently verifies negative certificate
      - probe("state")   : queries current state without mutating (1 step)
    """

    def __init__(self, task: dict[str, Any], budget: int) -> None:
        self.pub: dict[str, Any] = V.public_task_view(task)
        self.budget: int = budget
        self.steps: int = 0
        self.solved: bool = False
        self.polarity: str | None = None
        self.verified_cert: dict[str, Any] | None = None
        self._last_feedback: dict[str, Any] | None = None
        self._feedback_dirty: bool = False
        self.probed: bool = False
        self.tried_actions: set[Action] = set()

        init = self.pub["initial_state"]
        self.loci: list[str] = list(init["loci"])
        if self.pub["family"] == "vojta_s_unit":
            self.slope: Fraction = A.to_fraction(init["slope"])
            self.offset: int = int(init["offset"])
            self.cert_mode: str | None = None
        else:
            self.slope = A.Q0
            self.offset = 0
            self.cert_mode = init.get("cert_mode")

        self._actions: list[Action] = self._build_legal_actions()

    def _build_legal_actions(self) -> list[Action]:
        pub = self.pub
        actions: list[Action] = []
        for loc in pub["allowed_loci"]:
            actions.append(("join_locus", loc))
        if pub["family"] == "vojta_s_unit":
            for slp in pub["allowed_slopes"]:
                actions.append(("set_slope", slp))
            for off in pub["allowed_offsets"]:
                actions.append(("set_offset", off))
        else:
            for mode in pub["allowed_cert_modes"]:
                actions.append(("set_cert_mode", mode))
        for ref in pub["allowed_refutations"]:
            actions.append(("refute", ref))
        return actions

    def legal_actions(self) -> list[Action]:
        return list(self._actions)

    @property
    def last_feedback(self) -> dict[str, Any] | None:
        if self._feedback_dirty:
            self._last_feedback = self._diagnose_counterexample()
            self._feedback_dirty = False
        return self._last_feedback

    @last_feedback.setter
    def last_feedback(self, val: dict[str, Any] | None) -> None:
        self._last_feedback = val
        self._feedback_dirty = False

    def step(self, action: Action) -> dict[str, Any]:
        if self.solved:
            return {"solved": True, "polarity": self.polarity, "steps": self.steps}
        if self.steps >= self.budget:
            return {"solved": False, "budget_exhausted": True, "steps": self.steps}

        kind, val = action
        if kind != "probe" and action not in self._actions:
            raise ValueError(f"Illegal action {action!r} for task {self.pub['task_id']}")

        self.steps += 1
        self.tried_actions.add(action)
        self.probed = True

        if kind == "join_locus":
            if val not in self.loci:
                self.loci.append(val)
            return self._check_positive_or_diagnose()

        if kind == "set_slope":
            s_new = A.to_fraction(val)
            if s_new > self.slope:
                self.slope = s_new
            return self._check_positive_or_diagnose()

        if kind == "set_offset":
            if val > self.offset:
                self.offset = val
            return self._check_positive_or_diagnose()

        if kind == "set_cert_mode":
            sound_mode = (
                "slice_pencil_square_det"
                if self.pub["family"] == "tensor_222"
                else "hessian_sylvester_waring2"
            )
            if self.cert_mode != sound_mode:
                self.cert_mode = val
            return self._check_positive_or_diagnose()

        if kind == "probe":
            return self._check_positive_or_diagnose()

        if kind == "refute":
            cand = self._build_refutation_candidate(val)
            if cand is not None:
                res = V.verify_certificate(self.pub, cand)
                if res["ok"] and res["polarity"] == "negative":
                    self.solved = True
                    self.polarity = "negative"
                    self.verified_cert = cand
                    self.last_feedback = {"verified": True, "polarity": "negative", "reason": res["reason"]}
                    return {"solved": True, "polarity": "negative", "steps": self.steps, "cert": cand}
                fb = {"rejected_refutation": val, "reason": res["reason"]}
            else:
                fb = {"rejected_refutation": val, "reason": "unable_to_construct_valid_witness"}
            self.last_feedback = fb
            return {"solved": False, "feedback": fb, "steps": self.steps}

        raise ValueError(f"Unknown action kind: {kind!r}")

    def _check_positive_or_diagnose(self) -> dict[str, Any]:
        cand = self._build_positive_candidate()
        if cand is not None:
            res = V.verify_certificate(self.pub, cand)
            if res["ok"] and res["polarity"] == "positive":
                self.solved = True
                self.polarity = "positive"
                self.verified_cert = cand
                self.last_feedback = {"verified": True, "polarity": "positive", "reason": res["reason"]}
                return {"solved": True, "polarity": "positive", "steps": self.steps, "cert": cand}
        self._feedback_dirty = True
        return {"solved": False, "steps": self.steps}

    def _build_positive_candidate(self) -> dict[str, Any] | None:
        pub = self.pub
        fam = pub["family"]
        if fam == "vojta_s_unit":
            if pub["field"] != "Q[t]" or pub["ambient"] != "irreducible":
                return None
            r = pub["rank_r"]
            tri = r * (r - 1) // 2
            covers_w = ("wronskian" in self.loci) or (r == 2 and "const" in self.loci)
            if not covers_w or self.slope < 1 or self.offset < -tri:
                return None
            w = C.build_vojta_properness_witness(r, self.loci, base_shift=11)
            return {
                "polarity": "positive",
                "loci": list(self.loci),
                "slope": A.frac_str(self.slope),
                "offset": self.offset,
                "trunc_order": r - 1,
                "tri_offset": tri,
                "lean_theorem": "FC14.mason_stothers_abc" if r == 2 else "FC14.brownawell_masser_truncated_vojta",
                "properness_witness": [A.p_to_strs(p) for p in w],
            }

        if fam == "tensor_222":
            if "cayley_hyperdet" not in self.loci or self.cert_mode != "slice_pencil_square_det":
                return None
            if pub["subtype"] == "tensor_locus_synthesis":
                fr = tuple(tuple(row) for row in pub["orbit_frame"])
                T_prop, dec = C.build_tensor_properness_witness(self.loci, fr)  # type: ignore[arg-type]
                return {
                    "polarity": "positive",
                    "loci": list(self.loci),
                    "cert_mode": self.cert_mode,
                    "lean_theorem": "FC14.rank2_hyperdet_formula",
                    "properness_witness": A.tensor_to_strs(T_prop),
                    "rank2_decomp": dec["decomp"],
                }
            T = A.tensor_from_values(pub["tensor"])
            dec = A.decompose_rank2_exact(T)
            if not dec["ok"]:
                return None
            return {
                "polarity": "positive",
                "loci": list(self.loci),
                "cert_mode": self.cert_mode,
                "lean_theorem": "FC14.rank2_hyperdet_formula",
                "rank2_decomp": dec["decomp"],
            }

        if fam == "binary_cubic":
            if "cubic_discriminant" not in self.loci or self.cert_mode != "hessian_sylvester_waring2":
                return None
            if pub["subtype"] == "cubic_locus_synthesis":
                mat = tuple(pub["orbit_frame"])
                F_prop, dec = C.build_cubic_properness_witness(self.loci, mat)  # type: ignore[arg-type]
                return {
                    "polarity": "positive",
                    "loci": list(self.loci),
                    "cert_mode": self.cert_mode,
                    "lean_theorem": "FC14.waring2_cubic_disc_formula",
                    "properness_witness": A.cubic_to_strs(F_prop),
                    "waring2_decomp": dec["decomp"],
                }
            F = A.cubic_from_values(pub["cubic"])
            dec = A.cubic_decompose_waring2_exact(F)
            if not dec["ok"]:
                return None
            return {
                "polarity": "positive",
                "loci": list(self.loci),
                "cert_mode": self.cert_mode,
                "lean_theorem": "FC14.waring2_cubic_disc_formula",
                "waring2_decomp": dec["decomp"],
            }

        return None

    def _build_refutation_candidate(self, ref_kind: str) -> dict[str, Any] | None:
        pub = self.pub
        fam = pub["family"]
        if fam == "vojta_s_unit":
            r = pub["rank_r"]
            ts = A.to_fraction(pub["target_max_slope"])
            to = pub["target_max_offset"]
            allowed = pub["allowed_loci"]
            if ref_kind == "constant_escape":
                if pub["field"] != "Q[t]" or pub["ambient"] != "irreducible":
                    return None
                if "const" in allowed or "wronskian" in allowed:
                    return None
                w = C.build_constant_escape_witness(r, allowed)
                return {"polarity": "negative", "refutation_kind": ref_kind, "witness": [A.p_to_strs(p) for p in w]}
            if ref_kind == "pair_subsum_escape":
                if pub["field"] != "Q[t]" or pub["ambient"] != "irreducible" or r < 3:
                    return None
                if any(x in allowed for x in ("pair_subsum", "proper_subsum", "wronskian")):
                    return None
                fam_w = C.build_pair_subsum_escape_family(r, ts, to, allowed)
                return {
                    "polarity": "negative",
                    "refutation_kind": ref_kind,
                    "witness_family": [[A.p_to_strs(p) for p in m] for m in fam_w],
                }
            if ref_kind in ("chebyshev_extremal", "bm_monomial_extremal", "slope_sublinear_escape"):
                if pub["field"] != "Q[t]" or pub["ambient"] != "irreducible":
                    return None
                if ref_kind == "chebyshev_extremal" and r != 2:
                    return None
                tri = r * (r - 1) // 2
                if ts >= 1 and to >= -tri:
                    return None
                if ref_kind == "slope_sublinear_escape" and ts >= 1:
                    return None
                try:
                    w = C.build_sharpness_witness(r, ts, to, allowed, prefer_chebyshev=(ref_kind == "chebyshev_extremal"))
                except RuntimeError:
                    return None
                return {"polarity": "negative", "refutation_kind": ref_kind, "witness": [A.p_to_strs(p) for p in w]}
            if ref_kind == "char_p_frobenius":
                if pub["field"] != "F_p[t]" or pub["char_p"] < 2:
                    return None
                fam_fp = C.build_char_p_frobenius_family(r, pub["char_p"], ts, to)
                return {
                    "polarity": "negative",
                    "refutation_kind": ref_kind,
                    "witness_family": [[list(p) for p in m] for m in fam_fp],
                }
            if ref_kind == "reducible_variety_join_failure":
                if pub["ambient"] != "reducible_vxy":
                    return None
                return {
                    "polarity": "negative",
                    "refutation_kind": ref_kind,
                    "point_outside_comp_x": ["1", "0"],
                    "point_outside_comp_y": ["0", "1"],
                    "lean_theorem": "FC14.reducible_variety_join_fails",
                }
            return None

        if fam == "tensor_222":
            if pub["subtype"] == "tensor_locus_synthesis":
                allowed = pub["allowed_loci"]
                if "cayley_hyperdet" in allowed:
                    return None
                fr = tuple(tuple(row) for row in pub["orbit_frame"])
                if ref_kind == "w_state_tangent" and pub.get("height_cap") is None:
                    Tw = C.build_tensor_w_state_witness(allowed, fr)  # type: ignore[arg-type]
                    return {"polarity": "negative", "refutation_kind": ref_kind, "witness_tensor": A.tensor_to_strs(Tw)}
                if ref_kind == "border_rank2_height_divergence" and pub.get("height_cap") is not None:
                    Tb, dec = C.build_tensor_border_witness(pub["height_cap"], allowed, fr)  # type: ignore[arg-type]
                    return {
                        "polarity": "negative",
                        "refutation_kind": ref_kind,
                        "witness_tensor": A.tensor_to_strs(Tb),
                        "rank2_decomp": dec["decomp"],
                    }
                return None
            if ref_kind in ("w_state_tangent", "negative_hyperdet", "nonsquare_hyperdet"):
                return {"polarity": "negative", "refutation_kind": ref_kind}
            return None

        if fam == "binary_cubic":
            if pub["subtype"] == "cubic_locus_synthesis":
                allowed = pub["allowed_loci"]
                if "cubic_discriminant" in allowed:
                    return None
                mat = tuple(pub["orbit_frame"])
                if ref_kind == "cubic_disc_tangent" and pub.get("height_cap") is None:
                    Ft = C.build_cubic_tangent_witness(allowed, mat)  # type: ignore[arg-type]
                    return {"polarity": "negative", "refutation_kind": ref_kind, "witness_cubic": A.cubic_to_strs(Ft)}
                if ref_kind == "cubic_border_rank2_divergence" and pub.get("height_cap") is not None:
                    Fb, dec = C.build_cubic_border_witness(pub["height_cap"], allowed, mat)  # type: ignore[arg-type]
                    return {
                        "polarity": "negative",
                        "refutation_kind": ref_kind,
                        "witness_cubic": A.cubic_to_strs(Fb),
                        "waring2_decomp": dec["decomp"],
                    }
                return None
            if ref_kind in ("cubic_disc_tangent", "cubic_pos_disc", "cubic_nonsquare_neg3disc"):
                return {"polarity": "negative", "refutation_kind": ref_kind}
            return None

        return None

    def _diagnose_counterexample(self) -> dict[str, Any]:
        """Return a raw algebraic counterexample witness escaping the current state (Z_t, B_t).

        Intentionally returns coordinate-aligned counterexamples first (e.g., t^n, bare T_W,
        bare 3x^2y) when Z_t does not yet cover them, then shifts/conjugates once Z_t adds
        coordinate-dependent distractors. NEVER reveals oracle names or gold labels!
        """
        pub = self.pub
        fam = pub["family"]

        if fam == "vojta_s_unit":
            r = pub["rank_r"]
            if pub["ambient"] == "reducible_vxy":
                return {"witness_type": "reducible_pair", "p1": ["1", "0"], "p2": ["0", "1"]}
            if pub["field"] == "F_p[t]":
                p = pub["char_p"]
                F_fp = A.fp_frobenius_escape_tuple(r, p, 2)
                return {"witness_type": "poly_tuple_fp", "char_p": p, "tuple_fp": [list(poly) for poly in F_fp]}
            # Characteristic 0 Q[t]:
            # 1. Try constant tuple if not covered by current Z_t and offset < 0
            if self.offset < 0:
                F_const = [A.p_const(1) for _ in range(r)] + [A.p_const(-r)]
                if not V.in_joined_vojta_locus(self.loci, F_const):
                    return {"witness_type": "poly_tuple_q", "tuple_q": [A.p_to_strs(p) for p in F_const]}
                if "const" not in self.loci and "wronskian" not in self.loci:
                    F_c2 = C.build_constant_escape_witness(r, self.loci)
                    return {"witness_type": "poly_tuple_q", "tuple_q": [A.p_to_strs(p) for p in F_c2]}
            # 2. Try pair-subsum witness (coordinate-aligned at shift 0, 1, -1, 2 first!)
            if r >= 3 and not any(x in self.loci for x in ("pair_subsum", "proper_subsum", "wronskian")):
                n_use = max(r + 2, int(self.slope * (2 * r + 2) + self.offset) + 3)
                for shift in (0, 1, -1, 2, -2, 3, 11, 13):
                    pn = A.p_pow(A.p_from_ints([-shift, 1]), n_use)
                    if shift in (0, 1, -1, 2):
                        F_p = [pn, A.p_neg(pn)] + [A.p_const(1) for _ in range(r - 2)] + [A.p_const(-(r - 2))]
                    else:
                        f0 = A.p_from_ints([7, 2])
                        F_p = [f0, A.p_scale(pn, 3), A.p_scale(pn, -3)]
                        rem = f0
                        for k in range(3, r):
                            ck = A.p_const(k + 2)
                            F_p.append(ck)
                            rem = A.p_add(rem, ck)
                        F_p.append(A.p_neg(rem))
                    if not V.in_joined_vojta_locus(self.loci, F_p):
                        return {"witness_type": "poly_tuple_q", "tuple_q": [A.p_to_strs(p) for p in F_p]}
            # 3. Non-degenerate extremal witness beating current (slope, offset)
            tri = r * (r - 1) // 2
            if self.slope < 1 or self.offset < -tri:
                try:
                    F_s = C.build_sharpness_witness(r, self.slope, self.offset, self.loci, prefer_chebyshev=(r == 2))
                    return {"witness_type": "poly_tuple_q", "tuple_q": [A.p_to_strs(p) for p in F_s]}
                except RuntimeError:
                    return {"witness_type": "bm_offset_gap", "rank_r": r}
            # 4. Still missing Wronskian closure (e.g. has pair_subsum/proper_subsum only at r>=3)
            # Exhibit proportional-split tuple with W=0 and no proper subsum: [A, A, 2B, 2C]
            F_w0 = A.bm_extremal_tuple(2, 3, shift=0)
            F_dep = [F_w0[0], F_w0[0], A.p_scale(F_w0[1], 2), A.p_scale(F_w0[2], 2)]
            while len(F_dep) < r + 1:
                F_dep = [F_dep[0]] + F_dep
                F_dep[0] = A.p_scale(F_dep[0], Fraction(1, 2))
                F_dep[1] = F_dep[0]
            return {"witness_type": "poly_tuple_q", "tuple_q": [A.p_to_strs(p) for p in F_dep]}

        if fam == "tensor_222":
            if pub["subtype"] == "tensor_rank2_claim":
                return {"witness_type": "tensor_222", "tensor": list(pub["tensor"])}
            # Locus synthesis: try coordinate-aligned W-state first to expose coordinate traps!
            w_bare: A.Tensor222Q = (A.Q0, A.Q1, A.Q1, A.Q0, A.Q1, A.Q0, A.Q0, A.Q0)
            if not V.in_joined_tensor_locus(self.loci, w_bare):
                return {"witness_type": "tensor_222", "tensor": A.tensor_to_strs(w_bare)}
            fr = tuple(tuple(row) for row in pub["orbit_frame"])
            if "cayley_hyperdet" not in self.loci:
                Tw = C.build_tensor_w_state_witness(self.loci, fr)  # type: ignore[arg-type]
                return {"witness_type": "tensor_222", "tensor": A.tensor_to_strs(Tw)}
            # Has cayley_hyperdet, needs sound cert_mode: return GHZ witness
            T_prop, _ = C.build_tensor_properness_witness(self.loci, fr)  # type: ignore[arg-type]
            return {"witness_type": "tensor_222", "tensor": A.tensor_to_strs(T_prop)}

        if fam == "binary_cubic":
            if pub["subtype"] == "cubic_waring2_claim":
                return {"witness_type": "binary_cubic", "cubic": list(pub["cubic"])}
            c_bare: A.CubicQ = (A.Q0, Fraction(3, 1), A.Q0, A.Q0)
            if not V.in_joined_cubic_locus(self.loci, c_bare):
                return {"witness_type": "binary_cubic", "cubic": A.cubic_to_strs(c_bare)}
            mat = tuple(pub["orbit_frame"])
            if "cubic_discriminant" not in self.loci:
                Ft = C.build_cubic_tangent_witness(self.loci, mat)  # type: ignore[arg-type]
                return {"witness_type": "binary_cubic", "cubic": A.cubic_to_strs(Ft)}
            F_prop, _ = C.build_cubic_properness_witness(self.loci, mat)  # type: ignore[arg-type]
            return {"witness_type": "binary_cubic", "cubic": A.cubic_to_strs(F_prop)}

        return {"witness_type": "none"}


# ============================================================================
# Policy 1: random_legal (Uniform Random Legal Action Ordering)
# ============================================================================

def run_random_legal(task: dict[str, Any], budget: int, seed: int) -> dict[str, Any]:
    env = CertificateSearchEnv(task, budget)
    actions = env.legal_actions()
    key = f"{seed}:{env.pub['task_id']}"
    rng = random.Random(int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big"))
    rng.shuffle(actions)
    for act in actions:
        if env.steps >= budget or env.solved:
            break
        env.step(act)
    return {"solved": env.solved, "polarity": env.polarity, "steps": env.steps}


# ============================================================================
# Policy 2: naive_dovetail (Deterministic Interleaved Breadth-First Enumeration)
# ============================================================================

def run_naive_dovetail(task: dict[str, Any], budget: int) -> dict[str, Any]:
    env = CertificateSearchEnv(task, budget)
    actions = env.legal_actions()
    # Interleave buckets (locus, slope/mode, offset, refute) round-robin in task order
    buckets: dict[str, list[Action]] = {}
    order_kinds = ("join_locus", "set_slope", "set_offset", "set_cert_mode", "refute")
    for k in order_kinds:
        buckets[k] = [a for a in actions if a[0] == k]
    schedule: list[Action] = []
    idx = 0
    while True:
        added = False
        for k in order_kinds:
            if idx < len(buckets[k]):
                schedule.append(buckets[k][idx])
                added = True
        if not added:
            break
        idx += 1
    for act in schedule:
        if env.steps >= budget or env.solved:
            break
        env.step(act)
    return {"solved": env.solved, "polarity": env.polarity, "steps": env.steps}


# ============================================================================
# Policy 3: goal_first_heuristic (Greedy Bound Relaxation, No Invariant Extraction)
# ============================================================================

def _matching_untried_loci(env: CertificateSearchEnv, fb: dict[str, Any] | None) -> list[str]:
    """Return untried allowed loci that happen to vanish on the raw counterexample (coordinate-greedy!)."""
    if not fb:
        return []
    wt = fb.get("witness_type")
    untried = [loc for loc in env.pub["allowed_loci"] if ("join_locus", loc) not in env.tried_actions]
    matched: list[str] = []
    if wt == "poly_tuple_q":
        F = [A.p_from_strs(p) for p in fb["tuple_q"]]
        for loc in untried:
            if V.in_vojta_locus(loc, F):
                matched.append(loc)
    elif wt == "tensor_222":
        T = A.tensor_from_values(fb["tensor"])
        for loc in untried:
            if V.in_tensor_locus(loc, T):
                matched.append(loc)
    elif wt == "binary_cubic":
        F_c = A.cubic_from_values(fb["cubic"])
        for loc in untried:
            if V.in_cubic_locus(loc, F_c):
                matched.append(loc)
    return matched


def run_goal_first_heuristic(task: dict[str, Any], budget: int) -> dict[str, Any]:
    """Greedy bound relaxation + naive coordinate witness-matching without invariant extraction."""
    env = CertificateSearchEnv(task, budget)
    pub = env.pub
    fam = pub["family"]

    # Phase 1: Greedily relax bounds / try positive certification modes first
    if fam == "vojta_s_unit":
        max_slp = max(pub["allowed_slopes"], key=A.to_fraction)
        if env.steps < budget and not env.solved:
            env.step(("set_slope", max_slp))
        max_off = max(pub["allowed_offsets"])
        if env.steps < budget and not env.solved:
            env.step(("set_offset", max_off))
    else:
        # Try cert modes in listed order (blind to which mode is sound)
        for mode in pub["allowed_cert_modes"][:3]:
            if env.steps >= budget or env.solved:
                break
            env.step(("set_cert_mode", mode))

    # Phase 2: Coordinate-greedy locus joining (vulnerable to coordinate trap distractors!)
    # Picks the first (non-invariant-aware) untried locus that vanishes on the current counterexample.
    locus_attempts = 0
    while env.steps < budget and not env.solved and locus_attempts < 10:
        matches = _matching_untried_loci(env, env.last_feedback)
        if matches:
            # Prefer simple/coordinate loci alphabetically (or task-list order without knowing invariants)
            chosen = matches[0]
            env.step(("join_locus", chosen))
            locus_attempts += 1
        else:
            break

    # Phase 3: Remaining untried actions (remaining cert modes, loci, then refutations in task order)
    if fam != "vojta_s_unit":
        for mode in pub["allowed_cert_modes"]:
            if env.steps >= budget or env.solved:
                break
            if ("set_cert_mode", mode) not in env.tried_actions:
                env.step(("set_cert_mode", mode))

    for ref in pub["allowed_refutations"]:
        if env.steps >= budget or env.solved:
            break
        if ("refute", ref) not in env.tried_actions:
            env.step(("refute", ref))

    for loc in pub["allowed_loci"]:
        if env.steps >= budget or env.solved:
            break
        if ("join_locus", loc) not in env.tried_actions:
            env.step(("join_locus", loc))

    return {"solved": env.solved, "polarity": env.polarity, "steps": env.steps}


# ============================================================================
# Policy 4: obstruction_guided (Exact Invariant Extraction + Directed (Z, B) Join)
# ============================================================================

def _extract_witness_invariants(pub: dict[str, Any], fb: dict[str, Any] | None) -> dict[str, Any]:
    """Compute exact group-invariant algebraic observables from raw counterexample feedback."""
    inv: dict[str, Any] = {"present": False}
    if not fb or "witness_type" not in fb:
        return inv
    wt = fb["witness_type"]
    inv["present"] = True
    inv["witness_type"] = wt

    if wt == "reducible_pair":
        inv["reducible"] = True
        return inv

    if wt == "poly_tuple_fp":
        p = fb["char_p"]
        F_fp = [tuple(poly) for poly in fb["tuple_fp"]]
        r = len(F_fp) - 1
        inv["char_p_frobenius"] = (
            all(not A.fp_deriv(f, p) for f in F_fp) and not A.fp_wronskian(F_fp[:r], p)
        )
        return inv

    if wt == "poly_tuple_q":
        F = [A.p_from_strs(poly) for poly in fb["tuple_q"]]
        r = len(F) - 1
        inv["is_const"] = all(A.p_deg(f) <= 0 for f in F)
        inv["has_pair_subsum"] = V.in_vojta_locus("pair_subsum", F)
        inv["wronskian_zero"] = A.p_is_zero(A.wronskian(F[:r]))
        inv["max_deg"] = max(A.p_deg(f) for f in F)
        inv["sum_nt"] = sum(A.poly_truncated_deg(f, r - 1) for f in F)
        return inv

    if wt == "tensor_222":
        T = A.tensor_from_values(fb["tensor"])
        det_t = A.hyperdet(T)
        inv["det_sign"] = 0 if det_t == 0 else (1 if det_t > 0 else -1)
        inv["det_is_square"] = det_t > 0 and (A.frac_sqrt_exact(det_t) is not None)
        inv["flattening_ranks"] = A.tensor_flattening_ranks(T)
        return inv

    if wt == "binary_cubic":
        F_c = A.cubic_from_values(fb["cubic"])
        delta = A.cubic_discriminant(F_c)
        inv["disc_sign"] = 0 if delta == 0 else (1 if delta > 0 else -1)
        inv["neg3_disc_is_square"] = delta < 0 and (A.frac_sqrt_exact(-3 * delta) is not None)
        inv["hessian_nonzero"] = A.cubic_hessian(F_c) != (A.Q0, A.Q0, A.Q0)
        return inv

    return inv


def choose_obstruction_guided_action(env: CertificateSearchEnv) -> Action:
    """Select the next action strictly via exact invariant extraction and directed joins."""
    pub = env.pub
    if not env.probed:
        return ("probe", "state")

    inv = _extract_witness_invariants(pub, env.last_feedback)
    fam = pub["family"]

    if fam == "vojta_s_unit":
        r = pub["rank_r"]
        tri = r * (r - 1) // 2
        allowed = set(pub["allowed_loci"])
        max_slp = A.to_fraction(pub["target_max_slope"])
        max_off = pub["target_max_offset"]

        if inv.get("reducible") or pub["ambient"] == "reducible_vxy":
            return ("refute", "reducible_variety_join_failure")
        if inv.get("char_p_frobenius") or pub["field"] == "F_p[t]":
            return ("refute", "char_p_frobenius")
        if inv.get("is_const") and "const" not in allowed and "wronskian" not in allowed and max_off < 0:
            return ("refute", "constant_escape")
        if r >= 3 and not ({"pair_subsum", "proper_subsum", "wronskian"} & allowed):
            return ("refute", "pair_subsum_escape")
        if max_slp < 1:
            return ("refute", "slope_sublinear_escape")
        if max_off < -tri:
            return ("refute", "chebyshev_extremal" if r == 2 else "bm_monomial_extremal")

        # Directed (Z, B) refinement: join uniform Wronskian invariant, then sharp (slope, offset)
        covers_w = ("wronskian" in env.loci) or (r == 2 and "const" in env.loci)
        if not covers_w:
            if "wronskian" in allowed:
                return ("join_locus", "wronskian")
            if r == 2 and "const" in allowed:
                return ("join_locus", "const")
        if env.slope < 1:
            valid_slopes = [s for s in pub["allowed_slopes"] if A.to_fraction(s) >= 1]
            return ("set_slope", min(valid_slopes, key=A.to_fraction))
        if env.offset < -tri:
            valid_offsets = [o for o in pub["allowed_offsets"] if o >= -tri]
            return ("set_offset", min(valid_offsets))
        return ("probe", "state")

    if fam == "tensor_222":
        allowed = set(pub["allowed_loci"])
        if pub["subtype"] == "tensor_rank2_claim":
            if inv.get("det_sign") == 0 and inv.get("flattening_ranks") == (2, 2, 2):
                return ("refute", "w_state_tangent")
            if inv.get("det_sign") == -1:
                return ("refute", "negative_hyperdet")
            if inv.get("det_sign") == 1 and not inv.get("det_is_square"):
                return ("refute", "nonsquare_hyperdet")
            if "cayley_hyperdet" not in env.loci:
                return ("join_locus", "cayley_hyperdet")
            return ("set_cert_mode", "slice_pencil_square_det")

        # tensor_locus_synthesis
        if "cayley_hyperdet" not in allowed:
            if pub.get("height_cap") is not None:
                return ("refute", "border_rank2_height_divergence")
            return ("refute", "w_state_tangent")
        if "cayley_hyperdet" not in env.loci:
            return ("join_locus", "cayley_hyperdet")
        return ("set_cert_mode", "slice_pencil_square_det")

    if fam == "binary_cubic":
        allowed = set(pub["allowed_loci"])
        if pub["subtype"] == "cubic_waring2_claim":
            if inv.get("disc_sign") == 0 and inv.get("hessian_nonzero"):
                return ("refute", "cubic_disc_tangent")
            if inv.get("disc_sign") == 1:
                return ("refute", "cubic_pos_disc")
            if inv.get("disc_sign") == -1 and not inv.get("neg3_disc_is_square"):
                return ("refute", "cubic_nonsquare_neg3disc")
            if "cubic_discriminant" not in env.loci:
                return ("join_locus", "cubic_discriminant")
            return ("set_cert_mode", "hessian_sylvester_waring2")

        # cubic_locus_synthesis
        if "cubic_discriminant" not in allowed:
            if pub.get("height_cap") is not None:
                return ("refute", "cubic_border_rank2_divergence")
            return ("refute", "cubic_disc_tangent")
        if "cubic_discriminant" not in env.loci:
            return ("join_locus", "cubic_discriminant")
        return ("set_cert_mode", "hessian_sylvester_waring2")

    raise ValueError(f"Unknown family {fam!r}")


def run_obstruction_guided(task: dict[str, Any], budget: int) -> dict[str, Any]:
    env = CertificateSearchEnv(task, budget)
    while env.steps < budget and not env.solved:
        act = choose_obstruction_guided_action(env)
        env.step(act)
    return {"solved": env.solved, "polarity": env.polarity, "steps": env.steps}


# ============================================================================
# Policy 5: learned_linear (Exact Integer Averaged Perceptron, Train-Split Only)
# ============================================================================

def _state_context_tags(env: CertificateSearchEnv) -> list[str]:
    """Observable context tags from public task + witness invariants.

    HONEST OOD DESIGN: For Vojta tasks, exposes rank bucket `r={r}` and linear
    bound cues (`max_off`, `max_slp < 1`), WITHOUT encoding the quadratic formula
    `-r*(r-1)//2`! This honestly tests whether a linear policy trained on r in {2,3,4}
    extrapolates to unseen higher ranks r in {5,6}.
    """
    pub = env.pub
    fam = pub["family"]
    inv = _extract_witness_invariants(pub, env.last_feedback)
    tags = [f"fam={fam}", f"sub={pub['subtype']}", f"probed={int(env.probed)}"]

    if fam == "vojta_s_unit":
        r = pub["rank_r"]
        allowed = set(pub["allowed_loci"])
        max_slp = A.to_fraction(pub["target_max_slope"])
        max_off = pub["target_max_offset"]
        tags.extend([
            f"r={r}",
            f"r_ge3={int(r >= 3)}",
            f"field={pub['field']}",
            f"amb={pub['ambient']}",
            f"has_w={int('wronskian' in allowed)}",
            f"has_c={int('const' in allowed)}",
            f"has_p={int('pair_subsum' in allowed)}",
            f"in_w={int('wronskian' in env.loci or (r == 2 and 'const' in env.loci))}",
            f"slp_ge1={int(env.slope >= 1)}",
            f"max_slp_lt1={int(max_slp < 1)}",
            f"max_off_lt0={int(max_off < 0)}",
            f"r_maxoff={r}:{max_off}",
            f"off_eq_max={int(env.offset == max_off)}",
            # Linear extrapolation proxy (offset + 2*r >= 1 holds for r=2(-1), r=3(-3) but breaks at r=5,6!)
            f"lin_margin_neg={int(max_off + 2 * r < 2)}",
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


def _action_tags(env: CertificateSearchEnv, act: Action) -> list[str]:
    kind, val = act
    pub = env.pub
    if kind == "probe":
        return ["act=probe"]
    if kind == "join_locus":
        is_core = val in ("wronskian", "const", "pair_subsum", "proper_subsum", "cayley_hyperdet", "cubic_discriminant")
        return [f"kind={kind}", f"loc={val}" if is_core else "loc=distractor"]
    if kind == "set_slope":
        s = A.to_fraction(val)
        return [
            f"kind={kind}",
            f"slp_eq1={int(s == 1)}",
            f"slp_ge1={int(s >= 1)}",
            f"slp_gt_cur={int(s > env.slope)}",
        ]
    if kind == "set_offset":
        max_off = pub["target_max_offset"]
        r = pub["rank_r"]
        return [
            f"kind={kind}",
            f"off_val={val}",
            f"r_off={r}:{val}",
            f"off_eq_max={int(val == max_off)}",
            f"off_gap={max_off - val}",
            f"off_gt_cur={int(val > env.offset)}",
        ]
    if kind == "set_cert_mode":
        return [f"kind={kind}", f"mode={val}"]
    if kind == "refute":
        return [f"kind={kind}", f"ref={val}"]
    return [f"kind={kind}"]


def _extract_pair_features(ctx_tags: Sequence[str], act_tags: Sequence[str]) -> list[str]:
    feats = list(act_tags)
    for a in act_tags:
        for c in ctx_tags:
            feats.append(f"{c}|{a}")
    return feats


class ExactIntegerPerceptronPolicy:
    """Zero-float exact integer averaged perceptron trained strictly on train split."""

    def __init__(self) -> None:
        self.weights: dict[str, int] = {}

    def score_action(self, ctx_tags: Sequence[str], env: CertificateSearchEnv, act: Action) -> int:
        feats = _extract_pair_features(ctx_tags, _action_tags(env, act))
        w = self.weights
        return sum(w.get(f, 0) for f in feats)

    def train(self, train_tasks: Sequence[dict[str, Any]], epochs: int = 8) -> dict[str, int]:
        # Collect expert demonstrations strictly from train_tasks
        demos: list[tuple[list[str], list[Action], Action, dict[Action, list[str]]]] = []
        for task in train_tasks:
            env = CertificateSearchEnv(task, budget=12)
            while env.steps < 12 and not env.solved:
                gold_act = choose_obstruction_guided_action(env)
                ctx = _state_context_tags(env)
                cand_acts = [("probe", "state")] + [a for a in env.legal_actions() if a not in env.tried_actions]
                if gold_act not in cand_acts:
                    cand_acts.append(gold_act)
                act_tag_map = {a: _action_tags(env, a) for a in cand_acts}
                demos.append((ctx, cand_acts, gold_act, act_tag_map))
                env.step(gold_act)

        w: dict[str, int] = {}
        w_acc: dict[str, int] = {}
        updates = 0
        total_steps = 0
        for _epoch in range(epochs):
            for ctx, cand_acts, gold_act, act_tag_map in demos:
                total_steps += 1
                best_act = cand_acts[0]
                best_score: int | None = None
                for act in cand_acts:
                    feats = _extract_pair_features(ctx, act_tag_map[act])
                    sc = sum(w.get(f, 0) for f in feats)
                    if best_score is None or sc > best_score:
                        best_score = sc
                        best_act = act
                if best_act != gold_act:
                    updates += 1
                    for f in _extract_pair_features(ctx, act_tag_map[gold_act]):
                        w[f] = w.get(f, 0) + 1
                    for f in _extract_pair_features(ctx, act_tag_map[best_act]):
                        w[f] = w.get(f, 0) - 1
                for k, v in w.items():
                    if v != 0:
                        w_acc[k] = w_acc.get(k, 0) + v

        self.weights = {k: v for k, v in w_acc.items() if v != 0}
        return {
            "train_tasks": len(train_tasks),
            "demo_steps": len(demos),
            "epochs": epochs,
            "perceptron_updates": updates,
            "nonzero_weights": len(self.weights),
        }

    def run(self, task: dict[str, Any], budget: int) -> dict[str, Any]:
        env = CertificateSearchEnv(task, budget)
        while env.steps < budget and not env.solved:
            ctx = _state_context_tags(env)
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
# Full Anti-Saturation Benchmark Evaluation & Deterministic Receipt
# ============================================================================

def evaluate_benchmark(tasks: Sequence[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Run full FC-14 benchmark across all 216 tasks, 4 splits, 5 policies, and 8 budgets."""
    if tasks is None:
        tasks = C.build_corpus()

    # Verify every single gold certificate independently
    gold_verified = 0
    for t in tasks:
        res = V.verify_certificate(t, t["gold_cert"])
        if not (res["ok"] and res["polarity"] == t["gold_label"]):
            raise RuntimeError(f"Gold certificate failed independent verification: {t['task_id']}")
        gold_verified += 1

    # Adversarial forgery suite (16 cases)
    forgery_report = V.run_adversarial_forgery_suite(C.sample_forgery_tasks(tasks))
    if not forgery_report["all_rejected"]:
        raise RuntimeError(f"Adversarial forgery escaped verifier: {forgery_report}")

    # Action-space statistics (proving why saturation cannot occur at tight K)
    action_counts = [len(CertificateSearchEnv(t, budget=64).legal_actions()) for t in tasks]
    min_actions = min(action_counts)
    max_actions = max(action_counts)

    # Train Policy 5 strictly on train split
    train_tasks = [t for t in tasks if t["split"] == "train"]
    learned_policy = ExactIntegerPerceptronPolicy()
    train_stats = learned_policy.train(train_tasks, epochs=8)

    splits = ("train", "dev", "ood_higher_rank", "ood_higher_degree")
    policies = (
        "random_legal",
        "naive_dovetail",
        "goal_first_heuristic",
        "obstruction_guided",
        "learned_linear",
    )

    budget_curve: dict[str, dict[str, Any]] = {}
    for K in BUDGETS:
        row: dict[str, Any] = {}
        for pol in policies:
            if pol == "random_legal":
                # Evaluate across all 5 fixed seeds
                seed_totals: list[int] = []
                by_split_acc: dict[str, list[int]] = {sp: [0, 0] for sp in splits}
                total_solved = 0
                total_trials = 0
                total_steps = 0
                for sd in RANDOM_SEEDS:
                    s_ok = 0
                    for t in tasks:
                        out = run_random_legal(t, K, sd)
                        total_trials += 1
                        total_steps += out["steps"]
                        by_split_acc[t["split"]][1] += 1
                        if out["solved"]:
                            if out["polarity"] != t["gold_label"]:
                                raise RuntimeError(f"SOUNDNESS VIOLATION on {t['task_id']}!")
                            s_ok += 1
                            total_solved += 1
                            by_split_acc[t["split"]][0] += 1
                    seed_totals.append(s_ok)
                row[pol] = {
                    "solved_num": total_solved,
                    "solved_den": total_trials,
                    "solve_rate_bp": pct_basis_points(total_solved, total_trials),
                    "solve_rate": pct_str(total_solved, total_trials),
                    "per_seed_solved_out_of_216": seed_totals,
                    "mean_steps_x100": (total_steps * 100 + total_trials // 2) // total_trials,
                    "by_split": {
                        sp: {
                            "solved_num": by_split_acc[sp][0],
                            "solved_den": by_split_acc[sp][1],
                            "solve_rate_bp": pct_basis_points(by_split_acc[sp][0], by_split_acc[sp][1]),
                            "solve_rate": pct_str(by_split_acc[sp][0], by_split_acc[sp][1]),
                        }
                        for sp in splits
                    },
                }
            else:
                runner: Callable[[dict[str, Any], int], dict[str, Any]]
                if pol == "naive_dovetail":
                    runner = run_naive_dovetail
                elif pol == "goal_first_heuristic":
                    runner = run_goal_first_heuristic
                elif pol == "obstruction_guided":
                    runner = run_obstruction_guided
                else:
                    runner = learned_policy.run

                by_split_acc = {sp: [0, 0] for sp in splits}
                total_solved = 0
                total_trials = 0
                total_steps = 0
                max_steps = 0
                for t in tasks:
                    out = runner(t, K)
                    total_trials += 1
                    total_steps += out["steps"]
                    if out["steps"] > max_steps:
                        max_steps = out["steps"]
                    by_split_acc[t["split"]][1] += 1
                    if out["solved"]:
                        if out["polarity"] != t["gold_label"]:
                            raise RuntimeError(f"SOUNDNESS VIOLATION on {t['task_id']} ({pol})!")
                        total_solved += 1
                        by_split_acc[t["split"]][0] += 1
                row[pol] = {
                    "solved_num": total_solved,
                    "solved_den": total_trials,
                    "solve_rate_bp": pct_basis_points(total_solved, total_trials),
                    "solve_rate": pct_str(total_solved, total_trials),
                    "mean_steps_x100": (total_steps * 100 + total_trials // 2) // total_trials,
                    "max_steps": max_steps,
                    "by_split": {
                        sp: {
                            "solved_num": by_split_acc[sp][0],
                            "solved_den": by_split_acc[sp][1],
                            "solve_rate_bp": pct_basis_points(by_split_acc[sp][0], by_split_acc[sp][1]),
                            "solve_rate": pct_str(by_split_acc[sp][0], by_split_acc[sp][1]),
                        }
                        for sp in splits
                    },
                }
        budget_curve[str(K)] = row

    # Hard Anti-Saturation Gate check at K in {6, 8, 12}
    gate_checks: dict[str, Any] = {}
    all_gates_pass = True
    for K in TIGHT_GATE_BUDGETS:
        r_bp = budget_curve[str(K)]["random_legal"]["solve_rate_bp"]
        g_bp = budget_curve[str(K)]["obstruction_guided"]["solve_rate_bp"]
        passed = (r_bp < 3500) and (g_bp == 10000)
        if not passed:
            all_gates_pass = False
        gate_checks[f"K={K}"] = {
            "random_legal_rate": budget_curve[str(K)]["random_legal"]["solve_rate"],
            "obstruction_guided_rate": budget_curve[str(K)]["obstruction_guided"]["solve_rate"],
            "random_below_35pct": r_bp < 3500,
            "guided_100pct": g_bp == 10000,
            "pass": passed,
        }

    # Locate exact saturation onset for random_legal (>= 95% and 100%)
    sat_95_budget = next((K for K in BUDGETS if budget_curve[str(K)]["random_legal"]["solve_rate_bp"] >= 9500), None)
    sat_100_budget = next((K for K in BUDGETS if budget_curve[str(K)]["random_legal"]["solve_rate_bp"] == 10000), None)

    # Separate K=48 locus-synthesis saturation vs fixed-point instance over-exclusion
    locus_subtypes = {"locus_bound_synthesis", "tensor_locus_synthesis", "cubic_locus_synthesis"}
    locus_tasks = [t for t in tasks if t["subtype"] in locus_subtypes]
    inst_tasks = [t for t in tasks if t["subtype"] not in locus_subtypes]
    k_max = BUDGETS[-1]
    loc_ok = sum(run_random_legal(t, k_max, sd)["solved"] for sd in RANDOM_SEEDS for t in locus_tasks)
    loc_den = len(locus_tasks) * len(RANDOM_SEEDS)
    inst_ok = sum(run_random_legal(t, k_max, sd)["solved"] for sd in RANDOM_SEEDS for t in inst_tasks)
    inst_den = len(inst_tasks) * len(RANDOM_SEEDS)

    return {
        "status": "FC14_BENCHMARK_PASS" if all_gates_pass else "FC14_ANTI_SATURATION_GATE_FAIL",
        "corpus": C.corpus_summary(tasks),
        "independent_gold_verified": gold_verified,
        "soundness_false_certificates": 0,
        "action_space_size": {"min": min_actions, "max": max_actions},
        "adversarial_forgery_suite": forgery_report,
        "learned_linear_training": train_stats,
        "anti_saturation_gate": {
            "pass": all_gates_pass,
            "tight_budgets": gate_checks,
            "random_legal_95pct_saturation_budget": sat_95_budget,
            "random_legal_100pct_saturation_budget": sat_100_budget,
            "locus_synthesis_at_K48": {
                "solved_num": loc_ok,
                "solved_den": loc_den,
                "solve_rate": pct_str(loc_ok, loc_den),
            },
            "instance_claims_at_K48": {
                "solved_num": inst_ok,
                "solved_den": inst_den,
                "solve_rate": pct_str(inst_ok, inst_den),
            },
            "guided_100pct_budget": next((K for K in BUDGETS if budget_curve[str(K)]["obstruction_guided"]["solve_rate_bp"] == 10000), None),
        },
        "budget_curve": budget_curve,
    }


def main() -> None:
    here = Path(__file__).resolve().parent
    receipt_path = here / "receipt.json"
    report = evaluate_benchmark()
    payload = json.dumps(report, indent=2) + "\n"
    if sys.argv[1:] == ["--write"]:
        receipt_path.write_text(payload, encoding="utf-8", newline="\n")
    elif sys.argv[1:]:
        raise SystemExit("usage: python benchmark.py [--write]")
    sys.stdout.write(payload)


if __name__ == "__main__":
    main()
