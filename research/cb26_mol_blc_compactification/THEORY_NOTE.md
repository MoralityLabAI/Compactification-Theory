# CB26-MOL-BLC Theory Note: BLC-Guided Decomposition of Mixture of Loops Along a Parameter-Compactness Z-Axis

## 1. Problem Formulation: Why Mixture of Loops Resists Naive Compactification

A typed-module **Mixture-of-Loops Transformer (MoLT)** iterates a bank of $K$ parameterized loop blocks $\{M_0, \dots, M_{K-1}\}$ over $R$ recurrent visits with cross-loop prefix KV memory:

$$h^{(r)} = \sum_{k=0}^{K-1} w_{k}^{(r)}(h^{(r-1)})\, M_k\!\left(h^{(r-1)} + x_{\text{emb}} + e_k,\; \mathcal{K}^{(r-1)}\right), \qquad \mathcal{K}^{(r-1)} = [x_{\text{emb}};\, h^{(r-1)}],$$

or, in the sequential composition variant (`J_sequential`), applies $M_{K-1} \circ \dots \circ M_0$ inside each loop.

Empirical findings from **`MOLT-GOBLIN-03`** (`HybridTRMLDT @ 5b8cba5`) established two sharp structural obstacles to compacting Mixture of Loops:
1. **Uniform weight tying collapses functional diversity (`D_tied`):** Sharing one block across all $K$ type embeddings drives inter-module linear CKA to `0.90–0.95` and erases the mixture advantage (`B - D_tied = +0.245` on `cex_repair`).
2. **Black-box logit/hidden distillation fails (`K_distill`):** Training a compact single-block student from scratch via per-loop KL retained **`-0.26 [-0.39, -0.14]`** of the mixture gain.
3. **Dark-fiber variance hides causal structure (`BEHOLDER-HIVE-02` @ `1df4595b`):** Across real frozen recurrent checkpoints, residual variance orthogonal to the readout and constraint adjoints exceeds causal readout variance by up to `1,229:1`, causing variance-only PCA and reconstruction-only `SAE_topk` to achieve high $R^2_{\text{std}}$ while silently destroying causal fidelity (`NK-GDL-01` geometry-without-semantics mirage).

---

## 2. BLC Forward–Backward Module Decomposition Theorem

Let $\mathcal{L}_{\text{fwd}}(\hat{p}, y)$ denote the forward task cross-entropy and let $\mathcal{L}_{\text{BLC-bwd}}(\hat{p}; \mathcal{C}(x))$ denote a **label-free, rule-grounded backward constraint violation operator** computed strictly from observable structural constraints $\mathcal{C}(x)$ (never from held-out answers):
- **Stagecraft:** cross-scene `if_eq` obligation residuals + `if_neq` contradiction-vs-`SAT`/`UNSAT` coherence energy.
- **Sudoku:** doubly-stochastic row, column, and $2\times 2$-box probability conservation + clue-anchor preservation.
- **ARC-2:** color-multiset / non-zero count / palette-support invariants inferred solely from demonstrated `(train_in, train_out)` pairs.
- **ARC-3:** observable wall/no-op admissibility + 2-cycle oscillation-trap penalty inferred from interactive state-transition physics.

### Definition 1 (Per-Module Forward–Backward Saliency Decomposition)
For a frozen MoL model $m_0$ evaluated on development roots $\mathcal{D}_{\text{dev}}$, define the first-order Taylor sensitivity of module $k \in \{0,\dots,K-1\}$ at loop visit $r \in \{1,\dots,R\}$:

$$S_{k,r}^{\text{fwd}} = \mathbb{E}_{\mathcal{D}_{\text{dev}}}\!\left[\left|\langle \nabla_{o_{k,r}} \mathcal{L}_{\text{fwd}},\, o_{k,r}\rangle\right|\right], \qquad S_{k,r}^{\text{bwd}} = \mathbb{E}_{\mathcal{D}_{\text{dev}}}\!\left[\left|\langle \nabla_{o_{k,r}} \mathcal{L}_{\text{BLC-bwd}},\, o_{k,r}\rangle\right|\right].$$

Normalizing across modules gives shares $\tilde{S}_k^{\text{fwd}}, \tilde{S}_k^{\text{bwd}} \in [0,1]$, the **BLC backward ratio**

$$\beta_k = \frac{\tilde{S}_k^{\text{bwd}}}{\tilde{S}_k^{\text{fwd}} + \tilde{S}_k^{\text{bwd}} + \varepsilon},$$

and the **combined BLC causal importance** $I_k^{\text{BLC}} = 0.40\,\tilde{S}_k^{\text{bwd}} + 0.35\,\tilde{S}_k^{\text{fwd}} + 0.25\,\tilde{\Delta}_k^{\text{ablate}}$, where $\tilde{\Delta}_k^{\text{ablate}}$ is the normalized single-module causal ablation drop on $\mathcal{D}_{\text{dev}}$.

Every MoL module decomposes into one of four verifiable empirical roles:
1. **`DARK_REDUNDANT`** ($I_k^{\text{BLC}} < 0.14$): low forward/backward saliency and near-zero ablation drop — prime candidate for complete folding into the shared core.
2. **`BACKWARD_CONSTRAINT_GUARD`** ($\beta_k \ge 0.56$): carries disproportionate backward constraint-enforcement pressure.
3. **`FORWARD_PROPAGATOR`** ($\beta_k \le 0.44$): drives forward predictive readout transitions.
4. **`DUAL_CORE`** ($0.44 < \beta_k < 0.56$, $I_k^{\text{BLC}} \ge 0.14$): jointly supports forward rollout and backward constraint satisfaction.

### Proposition 1 (BLC-Protected Subspace & Asymmetric Core-Plus-Adapter Folding)
Let $U_c \in \mathbb{R}^{d \times d_c}$ ($U_c^\top U_c = I_{d_c}$) be the orthonormal projection spanning:
1. The exact readout subspace $\text{row}(W_{\text{head}})$,
2. The top $r_{\text{adj}}$ eigenvectors of the **BLC-weighted adjoint covariance**
   $$\Sigma_{\text{adj}}(\alpha) = (1-\alpha)\,\frac{G_{\text{fwd}}^\top G_{\text{fwd}}}{\|G_{\text{fwd}}\|_F^2} + \alpha\,\frac{G_{\text{bwd}}^\top G_{\text{bwd}}}{\|G_{\text{bwd}}\|_F^2}, \qquad \alpha \in [0, 1],$$
3. Orthogonal step-balanced RMS-normalized residual states across loops $r = 0 \dots R$.

Then:
- **Zero first-order readout & BLC adjoint leakage on protected span:** For every perturbation $\delta h$ orthogonal to $\text{col}(U_c)$, $\|W_{\text{head}} \delta h\|_2 = 0$ and the leading $\Sigma_{\text{adj}}(\alpha)$ constraint-gradient energy is preserved inside $\text{col}(U_c)$ — unlike variance-only PCA ($\Sigma = H^\top H$), which incurs error proportional to the dark-to-readout variance ratio $\rho_{\text{dark}} = \mathrm{Var}(H_\perp) / \mathrm{Var}(H_{\text{read}})$.
- **Asymmetric Module Folding vs Uniform Tying (`D_tied`):** Retaining the top $n_{\text{spec}}$ modules ranked by $I_k^{\text{BLC}}$ untied while folding remaining modules into a BLC-weighted shared spectral core $W_{\text{shared}}$ plus rank-$r_k$ residual adapters $A_k B_k$ ($r_k \propto I_k^{\text{BLC}}$) and per-loop `PassClockCalibrator` $(\gamma_r, \delta_r)$ strictly breaks the `D_tied` symmetric collapse (`CKA -> 1`) while achieving physical parameter excision $Z_{\text{param}} = P(m_0)/P(m) \in [2\times, 16\times]$.

### Counterexample 1 (Activation Mirage & Dark-Fiber Dissociation — `NK-GDL-01`)
Suppose residual states decompose as $h = h_{\text{read}} + h_{\text{bwd}} + h_{\text{dark}}$ with $\|h_{\text{dark}}\|_2^2 = \rho\,(\|h_{\text{read}}\|_2^2 + \|h_{\text{bwd}}\|_2^2)$ for $\rho \gg 1$. A variance-only (`PCA`) or sparse reconstruction (`SAE_topk`) projector of rank $k < d$ captures $R^2_{\text{std}} \ge \frac{\rho}{\rho+1} \to 1$ while projecting $h_{\text{bwd}} \mapsto 0$, yielding high activation cosine yet collapsing verified constraint satisfaction (high false-consistency error). Conversely, `BiBAE_Positron` (exact logit-weighted Eckart–Young projection) maximizes exact readout causal fidelity $F_{\text{causal}}$ at identical wire byte budget.

### Counterexample 2 (Z-Axis Code-Smuggling & Unbounded Symbolic Externalization)
Suppose a candidate excises 99% of neural weights ($Z_{\text{param}} = 100\times$) while offloading an exact solver or lookup table into external Python code of size $B_{\text{code}}^{\text{zstd}} \gg B_{\text{weights}}$. Parameter count alone would falsely award extreme $Z_{\text{param}}$ dominance. **Compactification Bench CB26 prevents this fail-closed** by:
1. Billing all symbolic guard source code at canonical `zstd -19` bytes in $Z_{\text{MDL}}(m) = B_{\text{MDL}}(m_0)/B_{\text{MDL}}(m)$,
2. Separating pure-weight tiers (`TIER_A0_ZERO_SGD_DIRECT_COMPACT`, `TIER_A1_BOUNDED_CALIBRATION_COMPACT`) from `TIER_B_BLC_CYBORG_HYBRID`, and
3. Flagging `z_smuggling_flag = True` (failing the `provenance` hard gate) whenever any non-Track-B arm carries non-zero symbolic code bytes.

---

## 3. Formal 3D Parameter-Compactness Z-Axis Frontier (`CB26`)

Every candidate operating point $m$ maps onto the 3D objective space $(X, Y, \tilde{Z})$:
- **$X(m) \in [0, 1]$ (Verified Task Utility):** Exact independent symbolic verifier score on held-out roots (`Stagecraft` quad exactness, `Sudoku` unique valid grid exactness, `ARC-2` exact grid match, `ARC-3` live rollout `RHAE`).
- **$Y(m) \in [0, 1]$ (BLC Causal Fidelity):** Joint preservation of native readout distribution ($F_{\text{readout}}$), label-free BLC backward constraint energy ($F_{\text{bwd}}$), and cross-loop prefix-KV memory causality ($F_{\text{mem}}$ under `stale_swap`).
- **$Z(m)$ (Parameter Compactness Z-Axis):**
  $$Z_{\text{param}}(m) = \frac{P(m_0)}{P(m)}, \qquad \tilde{Z}_{\text{param}}(m) = \frac{\log_2 Z_{\text{param}}(m)}{\log_2 R_{\max}} \quad (R_{\max} = 64),$$
  always audited beside effective byte compactness $\tilde{Z}_{\text{MDL}}(m) = \log_2(B_{\text{MDL}}(m_0)/B_{\text{MDL}}(m)) / \log_2 R_{\max}$.

From a method's trajectory across $Z \in \{1\times, 2\times, 4\times, 8\times, 16\times\}$, we compute four strictly non-compensatory Z-axis diagnostics:
1. **Exact 3D Dimension-Sweep Hypervolume $\text{HV}_{3D}(X, Y, \tilde{Z})$ & $\Delta\text{HV}_{3D}(C \mid B)$** (reusing `compactification_bench.scoring.compute_hypervolume_3d`).
2. **Compactness Retention Integral ($\text{AUC}_Z$):** Trapezoidal integral of $X(\log_2 Z)$ normalized over the achieved $\log_2 Z$ span, paired with **Causal-Gated $\text{AUC}_Z^{\text{causal}}$** (weighting by $Y$ and zeroing points that trigger `NK-GDL-01` mirage or provenance failures).
3. **Critical Collapse Knee ($Z^*$):** Maximum $Z_{\text{param}}$ satisfying $X(Z) \ge X(1) - \delta_{\max}$ ($\delta_{\max} = 0.05$) without mirage or gate violation.
4. **Unmodified EvalMath Preflight (`bc45006d...`) & Holm-Bonferroni Paired Root CIs:** Strict independent-root inference with zero floor relaxation and zero pooling across evidence tiers.

---

## 4. Scope Boundaries & What This Theory Does Not Claim

- **No claim of universal zero-SGD victory at extreme $Z = 16\times$:** When `d_compact` drops below the intrinsic task rank (e.g., $d_c \le 12$ on compositional ARC-2 or multi-mechanic ARC-3), zero-SGD analytical projection must degrade (`Track A0`), and bounded calibration (`Track A1`) or from-scratch compact models (`Tier C`) define honest empirical boundaries.
- **Strict DEV/HOLDOUT separation for live `INTELLECT-4` driving:** `PrimeIntellect/INTELLECT-4-free` acts solely as an experimental proposer consuming public `DEV` receipts; all selection bias is exposed on strictly unseen `HOLDOUT` and `OOD` roots, and all 13 protected sealed confirmation reserves remain untouched (`0` reads, `confirmation_authorized = false`).
