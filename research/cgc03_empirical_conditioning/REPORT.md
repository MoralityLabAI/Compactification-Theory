# CGC-03: Empirical Precision-Conditioning & Tensor-Locus Audit on Real `Qwen3-0.6B` LoRA Runs and Real `Qwen3-4B` Weights

**Empirical validation and honest discrepancy audit of `CGC-02` + `CHS-01/02` on real neural networks.** Whereas [`CGC-02`](../cgc02_conditioning_locus/REPORT.md) proved the exact-rational and Lean 4.34.1 theoretical precision-conditioning law (`1.0`/`2.0` bit/octave quantization-knee blowup near $V(\det)$ and $V(\operatorname{Det})$ vs `0.0` slope away from $Z$, with `qwen3_retraining_executed: false`), **CGC-03** puts those predictions to real empirical test across three experiments:

1. **Experiment A (`audit_qwen06b_runs.py`):** Complete statistical audit of all **64 real frozen `Qwen3-0.6B` probe / LoRA / deep-gate runs** committed across all 10 suites in `results/*/results.jsonl` (704 quantized evaluations checked; 100% pass the Fano counting bound).
2. **Experiment B (`train_conditioning_sweep.py`):** Deterministic pure-Python CPU training sweep replicating `src/adapter_bits.py`'s binary-key memorization task across controlled input-feature conditioning $\kappa \in \{1, 2, 4, 8, 16, 32, 64, 128, 256\}$ on linear/bilinear probes, nonlinear SwiGLU gate LoRA (both forced near-singular and nonlinear-escape regimes), an orthogonal $\kappa = 1$ capacity-scaling control (8× stored info), and a plain-GD stall control.
3. **Experiment C (`audit_qwen4b_tensors.py` $\to$ `qwen4b_empirical_receipt.json`):** Executed on an RTX 5080 Laptop GPU (scheduled via `vramorama`) directly on real `Qwen/Qwen3-4B` (`revision 1cfa9a7208912126459214e8b04321603b3df60c`, layers 16–35 + final norm):
   - **Part C1:** Normalized Cayley hyperdeterminant $\widetilde{\operatorname{Det}}(T) = \operatorname{Det}(T) / \|T\|_F^4$ (30,000 real $2\times 2\times 2$ sub-tensors), symmetrized Strassen commutator norm $\widetilde{C}(T)$ (7,500 real $3\times 3\times 3$ sub-tensors), and stratified exact + GPU-batched ALS CP rank-2 optimization & quantization across 840 real `Qwen3-4B` sub-tensors ($\operatorname{Det} > 0$ stratified near vs far from $V(\operatorname{Det})$, plus $\operatorname{Det} < 0$ real rank-3 De Silva–Lim boundary stress test).
   - **Part C2:** Conditioning-intervention rank-1 `gate_proj` LoRA training ($W = 12,288$ trainable parameters, $M = 128$ memorized binary labels) directly through the **real frozen `Qwen3-4B` Layer-35 and Layer-16 SwiGLU MLPs + `RMSNorm`** across $\kappa \in \{1, 4, 16, 64, 256\}$.

> **CI Reproducibility Scope:** Experiments A and B plus full schema, SHA-256, path-scrub, and empirical-invariant verification of `qwen4b_empirical_receipt.json` run **100% deterministically in pure Python 3.12 standard library (zero pip packages)** on `ubuntu-latest` via [`audit.py`](audit.py), reproducing [`receipt.json`](receipt.json) byte-for-byte. `qwen4b_empirical_receipt.json` stores only scrubbed summary telemetry (zero raw weight dumps, zero local paths).

---

## 1. Experiment A — Complete Audit of All 64 Real `Qwen3-0.6B` Runs (`results/*/results.jsonl`)

Every committed `results/*/results.jsonl` suite (`deep-2`, `deep-3`, `fu-a1-eta0.003`, `fu-a1-eta0.01`, `fu-a1-eta0.03`, `fu-a1-eta0.1`, `gd-calib-2`, `pilot-2`, `pilot-3`, `sweep-1`) is hashed and parsed in full: **10 suites, 64 runs, 704 quantized evaluations, `counting_bound_all_ok = true`**.

### Cohort Correlations & Nested Partial Regressions (`knee_bits` as target)

| Cohort | $n$ | `info_bits` $r$ ($R^2$) | `bits_per_param` $r$ | $\frac{1}{2}\log_2 \lambda_{\max}(H)$ $r$ ($\rho$, slope) | `wq50` $r$ ($\rho$, slope) | $\log_2(\text{rank}_{10^{-2}}/W)$ $r$ ($\rho$) | Partial $r$ ($\frac{1}{2}\log_2 H \mid \log_2 I, \log_2 W$) | Partial $r$ (`wq50` $\mid \log_2 I, \log_2 W$) | $R^2(\log_2 I) \to R^2(\log_2 I + \frac{1}{2}\log_2 H)$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All 64 runs** | 64 | `+0.128` (`0.016`) | `-0.348` | **`+0.671`** (`+0.686`, `+0.854`) | **`+0.762`** (`+0.805`, `+0.796`) | `-0.549` (`-0.592`) | **`+0.535`** ($t=4.91$) | **`+0.606`** ($t=5.90$) | `0.219 -> 0.601` (`+0.381`) |
| **Non-chance (`info >= 10`)** | 61 | `+0.089` (`0.008`) | `-0.432` | **`+0.706`** (`+0.698`, `+0.828`) | **`+0.821`** (`+0.863`, `+0.827`) | **`-0.695`** (`-0.712`) | **`+0.495`** ($t=4.31$) | **`+0.680`** ($t=6.99$) | `0.113 -> 0.565` (`+0.451`) |
| **Well-fit (`err <= 0.16`)** | 26 | **`-0.051`** (`0.003`) | **`-0.585`** | **`+0.791`** (`+0.807`, **`+0.871`**) | **`+0.835`** (`+0.874`, **`+0.894`**) | **`-0.769`** (`-0.759`) | **`+0.474`** ($t=2.53$) | **`+0.697`** ($t=4.56$) | **`0.014 -> 0.625`** (`+0.612`) |
| **`sweep-1` non-chance** | 35 | `+0.265` (`0.070`) | `-0.505` | **`+0.785`** (`+0.760`, **`+0.943`**) | **`+0.829`** (`+0.822`, `+0.850`) | **`-0.748`** (`-0.710`) | `+0.495` | `+0.698` | `0.110 -> 0.628` (`+0.517`) |
| **`deep-2 + deep-3` (fixed $W=16{,}384$)** | 10 | **`-0.314`** (`0.099`) | `-0.314` | **`+0.662`** (`+0.717`, `+0.497`) | **`+0.670`** (`+0.829`, `+0.713`) | `-0.399` (`-0.475`) | `+0.671` ($\mid \log_2 I$) | `+0.676` ($\mid \log_2 I$) | `0.048 -> 0.476` (`+0.428`) |
| **`sweep-1` whitened probes** | 12 | `+0.503` (`0.253`) | `+0.488` | `+0.297` (`0.000`, `+0.789`) | `+0.795` (`+0.855`, `+1.136`) | `+0.091` (`+0.121`) | `+0.728` ($\mid \log_2 I$) | `+0.793` ($\mid \log_2 I$) | `0.362 -> 0.700` |
| **Plain GD (`fu-a1` + `gd-calib-2`)** | 7 | `+0.848` (`0.719`) | `+0.851` | `+0.829` (`+0.826`, `+1.284`) | `+0.955` (`+0.991`, `+1.268`) | `+0.773` (`+0.755`) | `-0.225` ($\mid \log_2 I$) | `-0.158` ($\mid \log_2 I$) | `0.940 -> 0.943` |

### Key Confirmations in Experiment A
- **Precision-conditioning separation holds independently of stored bits AND parameter count $W$:** On well-fit real `Qwen3-0.6B` adapters ($n=26$), stored information explains virtually zero variance in the quantization knee ($r = -0.051, R^2 = 0.003$; $\log_2 I$: $R^2 = 0.014$), and stored efficiency (`bits_per_param`) is **negatively** correlated with knee ($r = -0.585$; $\log_2 \text{bpp}$: $r = -0.719, \rho = -0.726$). Adding $\frac{1}{2}\log_2 \lambda_{\max}(H)$ jumps $R^2$ from `0.014` to `0.625` (`+0.612` incremental $R^2$), and partial correlations controlling for **both** $\log_2 I$ and $\log_2 W$ remain strongly positive (`+0.474` for $\frac{1}{2}\log_2 H$, `+0.697` for `wq50`; across all 64 runs `+0.535` and `+0.606`).
- **Proximity to singular locus directly predicts quantization knee:** Relative effective gradient rank $\log_2(\text{rank}_{10^{-2}} / W)$ correlates negatively with `knee_bits` ($r = -0.769, \rho = -0.759$ on well-fit runs; $r = -0.695, \rho = -0.712$ on all 56 non-chance runs with tangent spectra).
- **Fixed-$W$ placement (`deep-2 + deep-3`, $W = 16,384$):** Moving from Layer 27 (`pr = 1.02–1.03`, `hess = 140–1,297`, `info = 106–220`, `knee = 8`, `wq50 = 12.15–13.46`) to Layer 24 / 4-layer spread (`pr = 3.57–15.39`, `hess = 5.4–50.7`, `info = 512–3,284`, `knee = 7–8`, `wq50 = 10.20–11.83`) lifts stored bits up to 31× while knee stays flat or drops.

### Honest Empirical Discrepancies & Nuances in Experiment A
1. **Quadratic Hessian exponent (`+0.427` raw vs `+0.854–0.943` square-root):** Regressing `knee_bits` against raw $\log_2 \lambda_{\max}(H)$ yields slopes of `+0.427` (all 64) / `+0.436` (well-fit) — roughly **half** of `1.0` — because logistic-loss Hessian curvature scales quadratically with inverse singular value ($\lambda_{\max}(H) \propto \kappa^2 \propto 1/\det^2$, consistent with CGC-02 Model 2's $\|z\|_2^2 \propto 1/\det^2$). Using $\log_2\sqrt{\lambda_{\max}(H)} = \frac{1}{2}\log_2 \lambda_{\max}(H)$ recovers empirical slopes `+0.854` (all 64), `+0.871` (well-fit), and `+0.943` (`sweep-1` non-chance), attenuated to `+0.497` on fixed-$W$ `deep-2/3` where the $\frac{1}{2}\log_2 W$ dimensional floor sets a 7–8 bit baseline even at low sharpness.
2. **Low-Hessian, high-knee margin-collapsed runs (Hessian under-prediction):** `sweep-1` `lora:gate r=1` at `M=512, 1024` have low `hessian_top = 20.15, 5.62` yet require `knee = 10, 12` bits! Both are overloaded (`err = 0.350, 0.395`) with collapsed median margins (`m50 = 0.190, 0.116`) while remaining pinned to the singular locus (`pr_trained = 1.02, 1.05`). Because logistic-loss curvature scales with $\sigma(z)(1-\sigma(z))$ and weight scale, `hessian_top` misses margin collapse, whereas `wq50 = 11.97, 12.29` captures it accurately.
3. **Systematic over-prediction by linearized `pred_typ_knee` on sharp LoRA runs:** All top-8 discrepancies between actual `knee_bits` and typical-noise linearized prediction `pred_typ_knee` are strictly **negative** (`actual < pred_typ`), led by `sweep-1 lora:gate r=1 M=256` (`hess = 1,402.93`, `pred_typ = 12` vs actual `knee = 7`, diff `-5`) and `deep-2 27:4 M=512` (`hess = 1,297.39`, `pred_typ = 12` vs actual `knee = 8`, diff `-4`). Correlated low-rank structure, large safety margins (`m50 = 3.09`), and SiLU saturation cushion real rounding relative to independent-noise linearization.
4. **Near-chance 1-bit knee artifact:** `sweep-1 lora:down r=1 M=512` has `err = 0.4629`, `info_bits = 2.0`, `wq50 = 13.49`, `pr = 1.00`, yet `knee_bits = 1` because a near-random classifier cannot degrade by $> 1$ percentage point under 1-bit quantization.
5. **Cover-boundary margin compression inside whitened probes (`sweep-1` probes, $n=12$) & GD co-variation (`fu-a1` + `gd-calib-2`, $n=7$):** Inside whitened probes (`hess` $\in [0.03, 0.50]$), $\rho(\text{knee}, H) = 0.000$; knee peaks at `7–8` bits at $M = 2k$ (Cover's linear separability boundary) and drops back to `3–6` bits at $M = 4k$. Inside plain GD on fixed Layer-27 `lora:gate r=1 M=256`, `info_bits`, `hessian_top`, and `knee` co-vary ($\rho = +0.991$ / $+0.826$) because lowering $\eta$ raises the stability ceiling $2/\eta$, allowing GD to penetrate further into the same ill-conditioned valley.

---

## 2. Experiment B — Controlled Deterministic CPU Bilinear & SwiGLU LoRA Conditioning Sweep (`train_conditioning_sweep.py`)

Pure Python 3.12 standard library using pure IEEE-754 arithmetic (`exp_ieee`, `cos_decay_ieee`, `std_normal_ieee`, bit-identical across Windows and Linux `ubuntu-latest`, 100% counting bound pass across all runs and bit levels) replicating `src/adapter_bits.py`'s logistic loss, cosine Adam / plain GD, and symmetric $2^b$-level per-tensor uniform quantizer across $\kappa \in \{1, 2, 4, 8, 16, 32, 64, 128, 256\}$.

| $\kappa$ | $\log_2 \kappa$ | B1 Probe (`rank1_dom`, 5 seeds) Info / Knee / $\|w\|_2$ / `wq50` | B2a SwiGLU LoRA (`rank1_dom`, 3 seeds) Info / Knee / $\|\Delta W\|_F$ / $H_{\max}$ | B2b SwiGLU Escape (`half_rank`, 3 seeds) Info / Knee / $\|\Delta W\|_F$ | B4 Plain GD (`rank1_dom`, 3 seeds) Info / Knee |
|---:|---:|---|---|---|---|
| 1 | 0 | `8.0` / `1.80` / `2.77` / `2.21` | `8.0` / `4.00` / `340.0` / `0.198` | `8.0` / `2.67` / `428.4` | `8.0` / `2.00` |
| 2 | 1 | `8.0` / `2.00` / `4.81` / `2.31` | `8.0` / `3.33` / `178.7` / `0.830` | `8.0` / `3.33` / `107.9` | — |
| 4 | 2 | `8.0` / `1.80` / `8.79` / `2.46` | `8.0` / `2.33` / `725.8` / `0.063` | `8.0` / `4.33` / `417.8` | `8.0` / `1.67` |
| 8 | 3 | `8.0` / `2.40` / `16.17` / `2.93` | `8.0` / `4.33` / `1285.3` / `3.705` | `8.0` / `1.67` / `185.3` | — |
| 16 | 4 | `8.0` / `3.00` / `30.29` / `3.81` | `6.6` / `5.33` / `2647.1` / `2.574` | `8.0` / `3.33` / `223.6` | `5.10` / `2.33` |
| 32 | 5 | `8.0` / `3.80` / `60.75` / `4.75` | `6.6` / `6.33` / `3078.2` / `5.358` | `8.0` / `3.00` / `174.3` | — |
| 64 | 6 | `8.0` / `5.20` / `123.70` / `5.75` | `6.6` / `7.00` / `3177.1` / `8.459` | `8.0` / `2.67` / `126.7` | `1.51` / `2.00` |
| 128 | 7 | `8.0` / `5.80` / `252.09` / `6.78` | `6.6` / `6.00` / `4263.5` / `6.888` | `8.0` / `3.33` / `135.6` | — |
| 256 | 8 | `8.0` / `6.40` / `376.18` / `7.80` | `6.6` / `8.00` / `5037.5` / `14.841` | `8.0` / `2.33` / `121.5` | `0.62` / `1.00` |

### Key Empirical Findings in Experiment B
- **Track B1 (Adam-trained bilinear probe approaching rank-1 $V(\det)$):** Constant `8.0` stored bits across all 9 conditioning levels; weight norm grows linearly ($\log_2 \|w\|_2$ vs $\log_2 \kappa$ slope **`+0.9362`** for $\kappa \ge 4$), `wq50` grows at **`+0.9164`** bits/octave (`+1.00` bits/octave for $\kappa \ge 16$), and actual post-training quantization knee grows at **`+0.8143` bits/octave** for $\kappa \ge 4$ (`1.80 -> 6.40` bits, $r = +0.9600$) — directly confirming `CGC-02`'s near-`1.0` bit/octave law under real Adam training!
- **Track B2a vs Track B2b (SwiGLU Gate LoRA near-singular blowup vs nonlinear escape):**
  - When features have a Layer-27-like near-rank-1 spectrum (`B2a`), forcing SwiGLU Gate LoRA into the $1/\kappa$ directions drives quantization knee from `2.33` ($\kappa=4$) to **`8.00`** ($\kappa=256$, `slope(k>=4) = +0.7857`, **`+0.9000` bits/octave** across $\kappa \in [8, 64]$, $r = +0.8793$), while $\|\Delta W\|_F$ blows up to `5,037.5` and top Hessian sharpness jumps **75×** (`0.198 -> 14.841`) — even as fixed-budget Adam drops from `8.0` to `6.55` bits (`err = 0.042`), mirroring `sweep-1`.
  - On the **matched `B2b` nonlinear-escape control** (`half_rank_drop`, where the top-$d/2$ well-conditioned subspace already separates the $M=8$ keys nonlinearly, mirroring Layer 24), SwiGLU LoRA achieves constant `8.0` bits with **flat knee slope `-0.0556`** (`2.33` bits at $\kappa=256$), **41× smaller norm** (`121.5`), and **100× flatter Hessian** (`0.148`) across all $\kappa = 1 \dots 256$!
- **Track B3 (Orthogonal $\kappa = 1$ capacity-scaling control, $M = d \in \{8, 16, 32, 64\}$):** Growing stored information **8× (`8 -> 64` bits)** away from $V(\det)$ keeps knee flat at `1.67 -> 1.67 -> 2.67 -> 2.33` (`slope = +0.3000`, `max = 2.67` bits).
- **Track B4 (Plain GD control):** Replicates `fu-a1` vs `sweep-1` — GD fits `8.0` bits at $\kappa = 1, 4$, then stalls at `5.10 -> 1.51 -> 0.62` bits for $\kappa = 16, 64, 256$.

---

## 3. Experiment C — Real `Qwen3-4B` Weight Sub-Tensor Locus & Frozen-Layer LoRA Audit (`qwen4b_empirical_receipt.json`)

Executed on an RTX 5080 Laptop GPU (scheduled via `vramorama`) on local `Qwen/Qwen3-4B` (`revision 1cfa9a7208912126459214e8b04321603b3df60c`, shards 2–3 covering complete layers 16–35 + final norm; `hidden_size = 2560`, `intermediate_size = 9728`, `bfloat16`).

### Part C1: Real `Qwen3-4B` Cayley $\widetilde{\operatorname{Det}}(T)$ & Strassen $\widetilde{C}(T)$ Distributions vs IID Gaussian Null

| Source / Layer | `swiglu` $2\times 2\times 2$ $\operatorname{Det}>0$ / med $|\widetilde{\operatorname{Det}}|$ / $<10^{-3}$ | `gate_proj` $2\times 2\times 2$ $\operatorname{Det}>0$ / med $|\widetilde{\operatorname{Det}}|$ / $<10^{-3}$ | `q_proj` $2\times 2\times 2$ $\operatorname{Det}>0$ / med $|\widetilde{\operatorname{Det}}|$ / $<10^{-3}$ | `swiglu` $3\times 3\times 3$ med $\widetilde{C}(T)$ | `gate_proj` $3\times 3\times 3$ med $\widetilde{C}(T)$ |
|---|---|---|---|---:|---:|
| **IID Gaussian Null** ($n=10\text{k}/5\text{k}$) | `78.57%` / `0.05378` / `1.59%` | — | — | `0.01807` | `0.01807` |
| **Layer 16** | `79.95%` / `0.05016` / `2.15%` | `80.75%` / `0.03531` / `3.45%` | `79.90%` / `0.04159` / `2.25%` | `0.01840` | `0.01169` |
| **Layer 20** | `79.40%` / `0.05035` / `1.80%` | `80.05%` / **`0.02665`** / **`5.30%`** | `81.10%` / `0.03812` / `3.40%` | `0.01699` | **`0.00811`** |
| **Layer 25** | `77.70%` / `0.04968` / `1.75%` | `78.80%` / `0.03402` / `4.00%` | `78.15%` / `0.04094` / `3.00%` | `0.01796` | `0.01143` |
| **Layer 30** | `79.15%` / `0.04936` / `1.60%` | `80.05%` / `0.03933` / `3.25%` | `79.10%` / `0.04198` / `2.60%` | `0.01734` | `0.01357` |
| **Layer 35** | `78.55%` / `0.05012` / `1.85%` | `79.40%` / `0.04575` / `2.55%` | `79.75%` / `0.04758` / `2.05%` | `0.01788` | `0.01556` |

- **Structured near-locus clustering in contiguous `gate_proj` blocks:** Real `Qwen3-4B` `gate_proj` sub-tensors cluster substantially closer to both $V(\operatorname{Det})$ and the rank-$\le 3$ Strassen variety than IID Gaussian noise across **all 5 audited layers**, peaking at Layer 20 (`5.30%` vs `1.59%` Gaussian — **3.33× excess** within $|\widetilde{\operatorname{Det}}| < 10^{-3}$; Strassen median `0.00811` vs `0.01807` — **2.23× lower**). Exact rank-3 control confirms $\max \widetilde{C}(T) = 5.62 \times 10^{-18}$.
- **Honest negative/null contrast on random-coordinate SwiGLU contractions:** Summing over all $d_{\text{mid}} = 9,728$ hidden units acts as a central-limit-theorem average, placing coordinate-projected SwiGLU interaction tensors close to the Gaussian null (`med |\widetilde{Det}| = 0.0494–0.0504` vs `0.0538`; `Strassen = 0.0170–0.0184` vs `0.0181`), while still containing ~20% real rank-3 ($\operatorname{Det} < 0$) and ~2% near-$V(\operatorname{Det})$ sub-tensors.

### Part C1 (cont.): Stratified CP Rank-2 Optimization & Quantization on 840 Real `Qwen3-4B` Sub-Tensors (Layers 16 & 35)

| Family & Stratum | $n$ | Median $\widetilde{\operatorname{Det}}$ | Exact CP2 Med Amp $\alpha$ | Exact CP2 Mean Knee (`5%` tol) | Exact CP2 Med 8-bit Err | ALS CP2 Med Rel Err | ALS CP2 Med Amp $\alpha$ | ALS CP2 Med 8-bit Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`swiglu` Q5 (farthest from $V(\operatorname{Det})$)** | 60 | `+0.22223` | `0.742` | `4.93` | `0.00422` | `0.00000` | `0.741` | `0.00421` |
| **`swiglu` Q3 (mid)** | 60 | `+0.03801` | `0.929` | `5.08` | `0.00451` | `0.00000` | `0.926` | `0.00444` |
| **`swiglu` Q2 (near)** | 60 | `+0.00554` | `1.205` | `5.52` | `0.00564` | `0.00013` | `1.167` | `0.00569` |
| **`swiglu` Q1 (nearest $V(\operatorname{Det})$)** | 60 | `+0.00062` | **`1.943`** | **`6.18`** | **`0.01099`** | `0.00224` | `1.659` | `0.01033` |
| **`swiglu` $\operatorname{Det} < 0$ (rank-3 De Silva–Lim)** | 120 | `-0.02358` | — | — | — | **`0.06410`** | **`3.831`** (`p90: 5.88`) | **`0.06910`** (**16.4×** Q5) |
| **`gate_proj` Q5 (farthest)** | 60 | `+0.21116` | `0.766` | `5.00` | `0.00438` | `0.00000` | `0.764` | `0.00438` |
| **`gate_proj` Q1 (nearest $V(\operatorname{Det})$)** | 60 | `+0.00037` | **`1.319`** | **`6.03`** | **`0.00586`** | `0.00217` | `1.310` | `0.00771` |
| **`gate_proj` $\operatorname{Det} < 0$ (rank-3 De Silva–Lim)** | 120 | `-0.01248` | — | — | — | **`0.04198`** | **`3.359`** (`p90: 5.48`) | **`0.04706`** (**10.7×** Q5) |

- **Exact `1.0` bit/octave quantization blowup vs cancelling-summand amplitude on real `Qwen3-4B` tensors:** Across all 300 $\operatorname{Det} > 0$ real tensors per family, per-factor quantization knee vs $\log_2 \alpha$ obeys slope **`+0.9144`** ($r = +0.8232$, `swiglu`) and **`+1.0203`** ($r = +0.8321$, `gate_proj`), directly matching `CGC-02` Model 3! Proximity $-\log_2 \widetilde{\operatorname{Det}}$ strongly predicts $\log_2 \alpha$ ($\rho = +0.7645$ `swiglu`, $\rho = +0.7057$ `gate_proj`), with a shallower generic-approach exponent (`0.166`/`0.139` vs worst-case W-state ray `0.50`) because generic tensors near $V(\operatorname{Det})$ mix true border-rank cancellation with unbalanced near-rank-1 slices.
- **De Silva–Lim boundary blowup on ~20% of real `Qwen3-4B` sub-tensors ($\operatorname{Det} < 0$):** Rank-2 ALS fails (`median rel_err = 4.2%–6.4%`, `p90 = 12.9%–19.5%`), chases the open boundary $V(\operatorname{Det})$ with **`3.36×–3.83×`** median (`5.48×–5.88×` p90) cancelling summands, and degrades 8-bit quantized error **10.7×–16.4×** relative to Q5!

### Part C2: Conditioning-Intervention LoRA Training Directly on Real Frozen `Qwen3-4B` Layer-35 & Layer-16 SwiGLU MLPs

Rank-1 `gate_proj` LoRA (`W = 12,288` parameters, Adam `lr=0.03`, $M = 128$ binary labels, `100%` exact memorization `info_bits = 128.0` and `counting_bound_all_ok = true` on all 10 runs):

| Layer | $\kappa$ | Info (bits) | Actual Knee (bits) | `pred_typ_knee` | `wq50` | Top Hessian $\lambda_{\max}(H)$ | $\|\Delta W\|_F$ | Steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **L35** | 1 | `128.0` | **`3`** | `3` | `5.81` | `0.0081` | `232.7` | 50 |
| **L35** | 4 | `128.0` | **`3`** | `2` | `5.72` | `0.0660` | `198.4` | 50 |
| **L35** | 16 | `128.0` | **`4`** | `4` | `6.85` | `1.1804` | `123.9` | 100 |
| **L35** | 64 | `128.0` | **`6`** | `6` | `9.63` | `6.3002` | `236.2` | 350 |
| **L35** | 256 | `128.0` | **`8`** | `9` | `11.98` | `45.0774` | `568.2` | 1000 |
| **L16** | 1 | `128.0` | **`2`** | `2` | `5.30` | `0.0553` | `279.7` | 50 |
| **L16** | 4 | `128.0` | **`3`** | `2` | `4.84` | `0.0062` | `239.4` | 50 |
| **L16** | 16 | `128.0` | **`4`** | `3` | `7.08` | `0.6758` | `140.1` | 50 |
| **L16** | 64 | `128.0` | **`4`** | `6` | `8.96` | `53.6483` | `165.7` | 100 |
| **L16** | 256 | `128.0` | **`10`** | `8` | `11.96` | `21.1460` | `1251.5` | 1500 |

- At **strictly constant `128.0` stored bits** (`0.01042` bits/param) on real frozen `Qwen3-4B` SwiGLU layers, pushing input conditioning toward the rank-1 singular locus drives actual quantization knee from **`3 -> 8` bits** on Layer 35 (`slope(k>=4) = +0.85`, exact **`+1.00` bit/octave** over $\kappa \in [16, 256]$, `hess` up **5,565×**) and **`2 -> 10` bits** on Layer 16 (`slope(k>=4) = +1.05` bits/octave, `wq50` slope `+0.873`).
- **Honest nuance in Part C2:** Raw $\|\Delta W\|_F$ dips at $\kappa = 16$ (`123.9`/`140.1`) before jumping at $\kappa = 256$ (`568.2`/`1251.5`) because `RMSNorm` normalizes input row scale and early-stop overshoot produces larger margins (`13.3–21.2`) at small $\kappa$ than at $\kappa = 256$ (`4.0–6.4`). Quantization knee tracks **gradient × scale / margin** (`wq50` & `pred_typ_knee`, within ±1–2 bits across all 10 runs), not raw weight norm alone.

---

## 4. Reproduction & Verification

Pure Python 3.12 standard library (zero pip packages required for full CI verification):

```bash
# 1. Syntax check with warnings as errors
python3 -W error -m compileall -q research/cgc03_empirical_conditioning

# 2. Run all deterministic unit tests (Experiments A, B, and C receipt verification)
python3 -W error -m unittest discover -s research/cgc03_empirical_conditioning -p 'test_*.py' -v

# 3. Reproduce receipt.json from scratch and diff byte-for-byte
python3 -W error research/cgc03_empirical_conditioning/audit.py > /tmp/cgc03-receipt.json
diff -u research/cgc03_empirical_conditioning/receipt.json /tmp/cgc03-receipt.json

# 4. Verify SHA-256 bundle manifest and LF line endings
python3 research/cgc03_empirical_conditioning/manifest.py
```
