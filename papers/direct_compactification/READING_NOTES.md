# Reading Notes: Direct Model Compactification & Mechanistic Intervention

Each entry maps a primary research source to concrete Compactification Bench v2 tracks, accumulated `Compactification-Theory` theorems, and a falsifiable verification gate.

### doubleai2026compression · Compression and Mechanistic Intervention: How Targeted Model Compression Leads to Compute Multipliers (2026)

Authors: doubleAI Research. [Original reference](https://www.doubleai.com/research/compression-and-mechanistic-intervention).

**Compactification application:** Demonstrates 62x parameter compression of a 19M Looped mdlARC transformer to a 305K neuro-symbolic model (74.38% vs 3.62% for 300K KL distillation) via FFN pruning, Chebyshev SiLU folding, activation-weighted SVD, exact rank-14 token factorization, histogram attention, permutation/lattice codes, Z3 SMT switch compilation, MILP FFN simplification, activation patching, and inserted code layers; also compresses Qwen4-35B-A3B for 4x less HBM or >2x batched B200 decode throughput within 5% on LiveBench and MMLU-Pro.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR`, `B_VISIT_COMPILED_CYBORG`, `C_TRAJECTORY_DEPTH`, `D_SLICE_RETENTION` | `CGC-01`, `CGC-02`, `PSS-01`, `RC-01`, `LSV-15`, `EBC-01`

**Verification gate:** Does the extracted subcircuit or compiled rule preserve exact downstream decisions under held-out OOD shifts and stay strictly within the zstd-19 MDL budget?

### doubleai2026redesign · Can LLMs Redesign Themselves as They Train? (2026)

Authors: doubleAI Research. [Original reference](https://www.doubleai.com/research/can-llms-redesign-themselves-as-they-train).

**Compactification application:** Introduces mechanistic intervention — placing an agent inside a model's training and inference loop to diagnose phantom gradients and inject gated code layers directly into residual streams.

**Tracks & repo mathematics:** `B_VISIT_COMPILED_CYBORG` | `RC-01`, `SCM-15`

**Verification gate:** Does the extracted subcircuit or compiled rule preserve exact downstream decisions under held-out OOD shifts and stay strictly within the zstd-19 MDL budget?

### cale2026reasoningcore · Unified Zero-SGD Pure-BF16 Reasoning Core Extraction on Qwen4-35B-A3B (2026)

Authors: Cale Experimentation. [Pinned reference (commit 896370a3)](https://github.com/ParkingSoman/Cale_Experimentation/blob/896370a30bb4111aea0c57e3449b20917deccc0e/CURRENT_FOCUS.md).

**Compactification application:** Extracts pure-BF16 models from Qwen4-35B-A3B with zero SGD via MoE neuron carving, 5%-ridge on-policy Cholesky covariance refit, zero-router DenseSwiGLU absorption below 1.4B, and strict attention/DeltaNet purity. Reported results show substantial nuance: 2.961B (`U17D_1_Raw32K`) achieves `2/8` arithmetic, `3/6` Socratic, `1/7` tool tasks, `26.2 tok/s` on M5 (with hallucinations and tool recovery explicitly listed as open problems); 2.173B drops to `0/8` arithmetic and `1/6` Socratic; 599M preserves grammar while reasoning largely disappears. Crucially identifies the compression floor (~1.4B) inside the retained attention/recurrent backbone rather than expert neurons, proposing structured cross-layer weight sharing to break below it — directly intersecting Compactification-Theory's looped-model research.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR`, `C_TRAJECTORY_DEPTH`, `D_SLICE_RETENTION` | `EBC-01`, `CGC-01`, `CGC-04`, `RC-01`

**Verification gate:** Under independent reasoning, retrieval/tool fidelity, 8-slice retention, and safety/hallucination-abstention checks, does zero-SGD MoE carving clear all blocking gates, or does breaking the ~1.4B backbone floor require cross-layer weight sharing (looped quotient) plus EBC-01/CGC-02 controls?

### shalevshwartz2026 · Alignment via Generalization (2026)

Authors: Shai Shalev-Shwartz and Amnon Shashua. [Original reference](https://arxiv.org/abs/2610.34242).

**Compactification application:** Frames requirement-preserving generalization (Aligned-PAC), motivating Compactification Bench's held-out sentinel slice floor (Track D) and OOD perturbation gate (Track B) against requirement overfitting.

**Tracks & repo mathematics:** `B_VISIT_COMPILED_CYBORG`, `D_SLICE_RETENTION` | `IC-01`, `CGC-01`

**Verification gate:** When all weights, indices, codebooks, adapters, and zstd-19 code bytes are billed honestly, does the candidate beat matched-budget scratch_small, kl_distilled, and native_ptq baselines?

### vakde2026 · Looped mdlARC: Small Looped Transformers for ARC-AGI (2026)

Authors: Mithil Vakde. [Original reference](https://mvakde.github.io/blog/looped-mdlarc/).

**Compactification application:** Open 8-block transformer looping its middle 4 blocks across multiple passes; serves as the exact 19M teacher architecture for DoubleAI's 62x mechanistic compactification and anchors Track C recurrent-depth evaluation.

**Tracks & repo mathematics:** `C_TRAJECTORY_DEPTH` | `RC-01`, `PEF-01`, `NOR-10`, `SCM-15`

**Verification gate:** Does the compactified recurrent state preserve exact multi-step trajectories at K_extrap > K_train with B >= k(K_extrap-1)+1 bits (PEF-01), distinct NOR basin bits, and bounded Endpoint-Trajectory Gap G_ET?

### gao2025weightsparse · Weight-sparse transformers have interpretable circuits (2025)

Authors: Leo Gao, Achyuta Rajaram, Jacob Coxon, Soham V. Govande, Bowen Baker et al.. [Original reference](https://arxiv.org/abs/2511.13653).

**Compactification application:** Shows that constraining transformers to sparse weights yields minimal, extractable task circuits — directly motivating sparse-weight MDL accounting (billing sparse indices alongside nonzero weights).

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR`, `B_VISIT_COMPILED_CYBORG` | `RC-01`, `SMC-12`, `PSS-01`

**Verification gate:** Does the extracted subcircuit or compiled rule preserve exact downstream decisions under held-out OOD shifts and stay strictly within the zstd-19 MDL budget?

### yan2026swd · Sparse Weight Decomposition for Efficient Circuit Extraction (2026)

Authors: Chuanhao Yan, Xuhan Huang, Yawen Duan, Zhenfei Yin, Hang Zhao et al.. [Original reference](https://arxiv.org/abs/2608.03913).

**Compactification application:** Reparameterizes pre-existing dense projections into two sparse factors for post-hoc circuit extraction and direct compression without training from scratch.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR` | `CGC-01`, `PSS-01`, `SMC-14`

**Verification gate:** Does the extracted subcircuit or compiled rule preserve exact downstream decisions under held-out OOD shifts and stay strictly within the zstd-19 MDL budget?

### conmy2023acdc · Towards Automated Circuit Discovery for Mechanistic Interpretability (2023)

Authors: Arthur Conmy, Augustine N. Mavor-Parker, Aengus Lynch, Stefan Heimersheim and Adria Garriga-Alonso. [Original reference](https://arxiv.org/abs/2304.14997).

**Compactification application:** Automates causal edge pruning (ACDC) in transformer computational graphs; pairs with activation patching and CGC-01 protected tangent spectra to isolate minimal task-preserving subcircuits.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR`, `B_VISIT_COMPILED_CYBORG` | `CGC-01`, `SCM-15`

**Verification gate:** Does the extracted subcircuit or compiled rule preserve exact downstream decisions under held-out OOD shifts and stay strictly within the zstd-19 MDL budget?

### meng2022rome · Locating and Editing Factual Associations in GPT (2022)

Authors: Kevin Meng, David Bau, Alex Andonian and Yonatan Belinkov. [Original reference](https://arxiv.org/abs/2202.05262).

**Compactification application:** Establishes causal tracing (activation patching) and direct rank-one weight surgery (ROME), direct antecedents to DoubleAI Step 11 patching diagnosis and Compactification-Theory PSS-01 protected surgery.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR`, `B_VISIT_COMPILED_CYBORG` | `PSS-01`, `CGC-01`

**Verification gate:** Does the extracted subcircuit or compiled rule preserve exact downstream decisions under held-out OOD shifts and stay strictly within the zstd-19 MDL budget?

### weiss2021rasp · Thinking Like Transformers (2021)

Authors: Gail Weiss, Yoav Goldberg and Eran Yahav. [Original reference](https://arxiv.org/abs/2106.06981).

**Compactification application:** Defines RASP, a symbolic computational model of transformer attention and FFN operations, providing the formal target language for Track B symbolic circuit compilation.

**Tracks & repo mathematics:** `B_VISIT_COMPILED_CYBORG` | `RC-01`, `CGC-04`

**Verification gate:** Does the extracted subcircuit or compiled rule preserve exact downstream decisions under held-out OOD shifts and stay strictly within the zstd-19 MDL budget?

### lindner2023tracr · Tracr: Compiled Transformers as a Laboratory for Interpretability (2023)

Authors: David Lindner, Janos Kramar, Sebastian Farquhar, Matthew Rahtz, Thomas McGrath and Vladimir Mikulik. [Original reference](https://arxiv.org/abs/2301.05062).

**Compactification application:** Compiles RASP programs into exact transformer weights; Track B Visit-Compiled Cyborg runs the inverse compiler, recovering exact symbolic rules from trained weights and charging zstd-19 bytes.

**Tracks & repo mathematics:** `B_VISIT_COMPILED_CYBORG` | `RC-01`, `CGC-04`

**Verification gate:** Does the extracted subcircuit or compiled rule preserve exact downstream decisions under held-out OOD shifts and stay strictly within the zstd-19 MDL budget?

### gao2024sae · Scaling and Evaluating Sparse Autoencoders (2024)

Authors: Leo Gao, Tom Dupre la Tour, Henk Tillman, Gabriel Goh, Rajan Troll et al.. [Original reference](https://arxiv.org/abs/2406.04093).

**Compactification application:** Introduces TopK sparse autoencoders for feature extraction; connects directly to Compactification-Theory SMC-12..14 self-selection cones and SCM-15 Atlas-Transport VPD visit-conditioned adapters.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR`, `C_TRAJECTORY_DEPTH` | `SMC-12`, `SMC-14`, `SCM-15`

**Verification gate:** Does the extracted subcircuit or compiled rule preserve exact downstream decisions under held-out OOD shifts and stay strictly within the zstd-19 MDL budget?

### lecun1990obd · Optimal Brain Damage (1990)

Authors: Yann LeCun, John S. Denker and Sara A. Solla. [Original reference](https://proceedings.neurips.cc/paper/1989/hash/6c9882bbac1c7093bd25041881277658-Abstract.html).

**Compactification application:** Pioneers second-order diagonal-Hessian saliency for direct post-training weight removal without distillation from scratch.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR` | `CGC-02`, `PSS-01`

**Verification gate:** Does the pruned or factorized operator preserve the protected observer kernel K = ker DP(h) (CGC-01) and avoid the raw-weight SVD failure mode under matched MDL bytes?

### hassibi1993obs · Second Order Derivatives for Network Pruning: Optimal Brain Surgeon (1993)

Authors: Babak Hassibi and David G. Stork. [Original reference](https://proceedings.neurips.cc/paper/1992/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html).

**Compactification application:** Uses full inverse-Hessian compensation to adjust remaining weights after pruning, anticipating SparseGPT, OBC, and CGC-01 Theorem CGC-03 minimum-norm Newton repair.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR` | `CGC-01`, `CGC-02`, `PSS-01`

**Verification gate:** Does the pruned or factorized operator preserve the protected observer kernel K = ker DP(h) (CGC-01) and avoid the raw-weight SVD failure mode under matched MDL bytes?

### frankle2019lth · The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks (2019)

Authors: Jonathan Frankle and Michael Carbin. [Original reference](https://arxiv.org/abs/1803.03635).

**Compactification application:** Explains why direct compactification from a large trained network succeeds where training or KL-distilling a small model from scratch fails — cited by DoubleAI to explain the 74.38% vs 3.62% gap.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR`, `C_TRAJECTORY_DEPTH` | `CT-02`, `CGC-01`

**Verification gate:** Does the pruned or factorized operator preserve the protected observer kernel K = ker DP(h) (CGC-01) and avoid the raw-weight SVD failure mode under matched MDL bytes?

### hu2022lora · LoRA: Low-Rank Adaptation of Large Language Models (2022)

Authors: Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li et al.. [Original reference](https://arxiv.org/abs/2106.09685).

**Compactification application:** Defines low-rank factorized weight updates billed to B_adapters in the MDL ledger; Compactification-Theory CGC-02 proves conditioning-induced quantization bit floors on rank-1 LoRA factors.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR`, `B_VISIT_COMPILED_CYBORG` | `CGC-02`, `PSS-01`, `adapter_bits`

**Verification gate:** Does the pruned or factorized operator preserve the protected observer kernel K = ker DP(h) (CGC-01) and avoid the raw-weight SVD failure mode under matched MDL bytes?

### hsu2022fwsvd · Language Model Compression with Weighted Low-Rank Factorization (2022)

Authors: Yen-Chang Hsu, Ting Hua, Sungen Chang, Qian Lou, Yilin Shen and Hongxia Jin. [Original reference](https://arxiv.org/abs/2207.00112).

**Compactification application:** Replaces unweighted parameter SVD with Fisher-weighted low-rank factorization (FWSVD), directly illustrating the CGC-01 counterexample where raw weight SVD destroys task-critical directions.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR` | `CGC-01`, `CGC-02`

**Verification gate:** Does the pruned or factorized operator preserve the protected observer kernel K = ker DP(h) (CGC-01) and avoid the raw-weight SVD failure mode under matched MDL bytes?

### frantar2022obc · Optimal Brain Compression: A Framework for Accurate Post-Training Quantization and Pruning (2022)

Authors: Elias Frantar, Sidak Pal Singh and Dan Alistarh. [Original reference](https://arxiv.org/abs/2208.11580).

**Compactification application:** Unifies exact second-order pruning and post-training quantization via layerwise Hessian-weighted output reconstruction.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR` | `CGC-02`, `PSS-01`

**Verification gate:** Does the pruned or factorized operator preserve the protected observer kernel K = ker DP(h) (CGC-01) and avoid the raw-weight SVD failure mode under matched MDL bytes?

### frantar2023sparsegpt · SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot (2023)

Authors: Elias Frantar and Dan Alistarh. [Original reference](https://arxiv.org/abs/2301.00774).

**Compactification application:** Achieves one-shot 50%+ unstructured and semi-structured sparsity on large transformers via approximate Hessian updates without retraining from scratch.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR` | `CGC-01`, `PSS-01`

**Verification gate:** Does the pruned or factorized operator preserve the protected observer kernel K = ker DP(h) (CGC-01) and avoid the raw-weight SVD failure mode under matched MDL bytes?

### sun2023wanda · A Simple and Effective Pruning Approach for Large Language Models (2023)

Authors: Mingjie Sun, Zhuang Liu, Anna Bair and J. Zico Kolter. [Original reference](https://arxiv.org/abs/2306.11695).

**Compactification application:** Prunes weights by product of weight magnitude and input activation norm (Wanda), aligning weight removal with realized dev-activation geometry.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR` | `CGC-01`, `LSV-15`

**Verification gate:** Does the pruned or factorized operator preserve the protected observer kernel K = ker DP(h) (CGC-01) and avoid the raw-weight SVD failure mode under matched MDL bytes?

### xia2024sheared · Sheared LLaMA: Accelerating Language Model Pre-training via Structured Pruning (2024)

Authors: Mengzhou Xia, Tianyu Gao, Zhiyuan Zeng and Danqi Chen. [Original reference](https://arxiv.org/abs/2310.06694).

**Compactification application:** Targeted structured pruning to a fixed hardware-friendly shape plus brief dynamic recovery; establishes a key structured-pruning baseline for dual-regime serving speed.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR`, `D_SLICE_RETENTION` | `CT-02`, `EBC-01`

**Verification gate:** Does the pruned or factorized operator preserve the protected observer kernel K = ker DP(h) (CGC-01) and avoid the raw-weight SVD failure mode under matched MDL bytes?

### yuan2023asvd · ASVD: Activation-aware Singular Value Decomposition for Compressing Large Language Models (2023)

Authors: Zhihang Yuan, Yuzhang Shang, Yue Song, Dawei Yang, Qiang Wu et al.. [Original reference](https://arxiv.org/abs/2312.05821).

**Compactification application:** Scales weights by activation distributions prior to SVD truncation, mirroring DoubleAI Step 4 activation-weighted SVD and CGC-01 data-conditioned subspaces.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR` | `CGC-01`, `CGC-02`

**Verification gate:** Does the pruned or factorized operator preserve the protected observer kernel K = ker DP(h) (CGC-01) and avoid the raw-weight SVD failure mode under matched MDL bytes?

### wang2024svdllm · SVD-LLM: Truncation-aware Singular Value Decomposition for Large Language Model Compression (2024)

Authors: Xin Wang, Yu Zheng, Zhongwei Wan and Mi Zhang. [Original reference](https://arxiv.org/abs/2403.07378).

**Compactification application:** Uses Cholesky input-activation whitening so singular values map monotonically to output reconstruction loss, matching Eckart-Young optimality in output space.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR` | `CGC-01`, `CGC-03`

**Verification gate:** Does the pruned or factorized operator preserve the protected observer kernel K = ker DP(h) (CGC-01) and avoid the raw-weight SVD failure mode under matched MDL bytes?

### men2024shortgpt · ShortGPT: Layers in Large Language Models are More Redundant Than You Expect (2024)

Authors: Xin Men, Mingyu Xu, Qingyu Zhang, Bingning Wang, Hongyu Lin et al.. [Original reference](https://arxiv.org/abs/2403.03853).

**Compactification application:** Identifies redundant transformer layers via Block Influence (cosine similarity across residual stream), providing a direct depth-compression diagnostic.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR` | `CT-02`, `SCM-15`

**Verification gate:** Does the pruned or factorized operator preserve the protected observer kernel K = ker DP(h) (CGC-01) and avoid the raw-weight SVD failure mode under matched MDL bytes?

### muralidharan2024minitron · Compact Language Models via Pruning and Knowledge Distillation (2024)

Authors: Saurav Muralidharan, Sharath Turuvekere Sreenivas, Raviraj Joshi, Marcin Chochowski, Mostofa Patwary et al.. [Original reference](https://arxiv.org/abs/2407.14679).

**Compactification application:** Combines width/depth/head/MLP structured pruning with brief logit-distillation recovery (Minitron), forming a direct comparison point against pure mechanistic compactification.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR`, `D_SLICE_RETENTION` | `CT-02`

**Verification gate:** Does the pruned or factorized operator preserve the protected observer kernel K = ker DP(h) (CGC-01) and avoid the raw-weight SVD failure mode under matched MDL bytes?

### slepian1965perm · Permutation Modulation (1965)

Authors: David Slepian. [Original reference](https://doi.org/10.1109/PROC.1965.3680).

**Compactification application:** Introduces signed-permutation vector constellations (orbit under the hyperoctahedral group B_n), the exact mathematical structure used in DoubleAI Step 6 permutation codes.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR` | `RC-01`, `PEF-01`

**Verification gate:** Do ill-conditioned layers near algebraic exceptional loci V(det) receive sufficient precision (CGC-02: 2^b >= 2M+4), and are codebooks and indices fully billed to B_MDL?

### berger1972perm · Permutation Codes for Sources (1972)

Authors: Toby Berger, Frederick Jelinek and Jack K. Wolf. [Original reference](https://doi.org/10.1109/TIT.1972.1054729).

**Compactification application:** Proves optimal rate-distortion source coding using signed permutation codebooks over sorted positive template vectors.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR` | `RC-01`

**Verification gate:** Do ill-conditioned layers near algebraic exceptional loci V(det) receive sufficient precision (CGC-02: 2^b >= 2M+4), and are codebooks and indices fully billed to B_MDL?

### conway1999lattices · Sphere Packings, Lattices and Groups (3rd Edition) (1999)

Authors: John H. Conway and Neil J. A. Sloane. [Original reference](https://doi.org/10.1007/978-1-4757-6568-7).

**Compactification application:** Foundational reference on E8, Leech, and spherical Z^d integer-shell lattice quantizers underlying QuIP# and DoubleAI Steps 9 and 11 (Z^16 shell ||z||_2^2 <= 280).

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR` | `PEF-01`, `CGC-02`

**Verification gate:** Do ill-conditioned layers near algebraic exceptional loci V(det) receive sufficient precision (CGC-02: 2^b >= 2M+4), and are codebooks and indices fully billed to B_MDL?

### frantar2023gptq · GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers (2023)

Authors: Elias Frantar, Saleh Ashkboos, Torsten Hoefler and Dan Alistarh. [Original reference](https://arxiv.org/abs/2210.17323).

**Compactification application:** Layerwise second-order post-training quantization (3-4 bit); forms part of the mandatory native_ptq matched-budget baseline family.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR` | `CGC-02`, `CGC-03`

**Verification gate:** Do ill-conditioned layers near algebraic exceptional loci V(det) receive sufficient precision (CGC-02: 2^b >= 2M+4), and are codebooks and indices fully billed to B_MDL?

### xiao2023smoothquant · SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models (2023)

Authors: Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth and Song Han. [Original reference](https://arxiv.org/abs/2211.10438).

**Compactification application:** Applies a diagonal scaling gauge transform migrating activation outliers into weights for W8A8 serving, connecting directly to diagonal gauge invariance in CGC-01 and LSV-15.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR` | `LSV-15`, `CGC-01`, `CGC-02`

**Verification gate:** Do ill-conditioned layers near algebraic exceptional loci V(det) receive sufficient precision (CGC-02: 2^b >= 2M+4), and are codebooks and indices fully billed to B_MDL?

### lin2024awq · AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration (2024)

Authors: Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen et al.. [Original reference](https://arxiv.org/abs/2306.00978).

**Compactification application:** Protects the ~1% activation-salient weight channels via per-channel scaling; mandatory native_ptq matched-budget baseline in Section 2.1.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR`, `D_SLICE_RETENTION` | `CGC-02`, `CGC-03`

**Verification gate:** Do ill-conditioned layers near algebraic exceptional loci V(det) receive sufficient precision (CGC-02: 2^b >= 2M+4), and are codebooks and indices fully billed to B_MDL?

### egiazarian2024aqlm · Extreme Compression of Large Language Models via Additive Quantization (2024)

Authors: Vage Egiazarian, Andrei Panferov, Denis Kuznedelev, Elias Frantar, Artem Babenko et al.. [Original reference](https://arxiv.org/abs/2401.06118).

**Compactification application:** Multi-codebook additive vector quantization down to 2 bits/weight, billed explicitly across B_weights, B_indices, and B_codebooks in the MDL byte ledger.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR` | `RC-01`, `CGC-02`

**Verification gate:** Do ill-conditioned layers near algebraic exceptional loci V(det) receive sufficient precision (CGC-02: 2^b >= 2M+4), and are codebooks and indices fully billed to B_MDL?

### tseng2024quipsharp · QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks (2024)

Authors: Albert Tseng, Jerry Chee, Qingyao Sun, Volodymyr Kuleshov and Christopher De Sa. [Original reference](https://arxiv.org/abs/2402.04396).

**Compactification application:** Combines randomized Hadamard incoherence transforms with E8 lattice vector quantization for 2-bit weight compression, directly bridging conditioning and lattice coding.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR` | `CGC-02`, `PEF-01`

**Verification gate:** Do ill-conditioned layers near algebraic exceptional loci V(det) receive sufficient precision (CGC-02: 2^b >= 2M+4), and are codebooks and indices fully billed to B_MDL?

### tseng2024qtip · QTIP: Quantization with Trellises and Incoherence Processing (2024)

Authors: Albert Tseng, Qingyao Sun, David Hou and Christopher De Sa. [Original reference](https://arxiv.org/abs/2406.11235).

**Compactification application:** Uses stateful trellis-coded quantization to achieve near-rate-distortion bounds at ultra-low bitrates without large explicit codebook tables.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR` | `RC-01`, `PEF-01`

**Verification gate:** Do ill-conditioned layers near algebraic exceptional loci V(det) receive sufficient precision (CGC-02: 2^b >= 2M+4), and are codebooks and indices fully billed to B_MDL?

### ma2024bitnet · The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits (2024)

Authors: Shuming Ma, Hongyu Wang, Lingxiao Ma, Lei Wang, Wenhui Wang et al.. [Original reference](https://arxiv.org/abs/2402.17764).

**Compactification application:** Ternary {-1, 0, +1} weights (1.58 bits/weight); anchors the ternary baseline comparison (cf. DoubleAI Qwen4-35B-A3B vs Ternary Bonsai) on both density and batched decode throughput.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR`, `D_SLICE_RETENTION` | `CGC-02`, `CGC-03`

**Verification gate:** Do ill-conditioned layers near algebraic exceptional loci V(det) receive sufficient precision (CGC-02: 2^b >= 2M+4), and are codebooks and indices fully billed to B_MDL?

### trefethen2019atap · Approximation Theory and Approximation Practice, Extended Edition (2019)

Authors: Lloyd N. Trefethen. [Original reference](https://doi.org/10.1137/1.9781611975949).

**Compactification application:** Canonical treatment of near-minimax Chebyshev polynomial expansions on compact intervals, directly underlying DoubleAI Step 2 degree-4 Chebyshev folding of SiLU gates.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR` | `LSV-15`, `CGC-02`

**Verification gate:** Does the polynomial or solver-derived simplification stay certified within the LayerNorm transverse margin (LSV-15) and remain valid across unseen inputs without hidden lookup tables?

### katz2017reluplex · Reluplex: An Efficient SMT Solver for Verifying Deep Neural Networks (2017)

Authors: Guy Katz, Clark Barrett, David L. Dill, Kyle Julian and Mykel J. Kochenderfer. [Original reference](https://arxiv.org/abs/1702.01135).

**Compactification application:** Introduces SMT solving over neural network internals, directly anticipating DoubleAI Step 8 Z3 synthesis of minimal discrete attention-switch rules.

**Tracks & repo mathematics:** `B_VISIT_COMPILED_CYBORG` | `RC-01`, `CGC-04`

**Verification gate:** Does the polynomial or solver-derived simplification stay certified within the LayerNorm transverse margin (LSV-15) and remain valid across unseen inputs without hidden lookup tables?

### tjeng2019milp · Evaluating Robustness of Neural Networks with Mixed Integer Programming (2019)

Authors: Vincent Tjeng, Kai Xiao and Russ Tedrake. [Original reference](https://arxiv.org/abs/1711.07356).

**Compactification application:** Formulates exact neural network constraints as Mixed-Integer Linear Programs (MILP), foundation for MILP-based network simplification and certified margins.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR` | `LSV-15`, `CGC-02`

**Verification gate:** Does the polynomial or solver-derived simplification stay certified within the LayerNorm transverse margin (LSV-15) and remain valid across unseen inputs without hidden lookup tables?

### serra2020lossless · Lossless Compression of Deep Neural Networks (2020)

Authors: Thiago Serra, Abhinav Kumar and Srikumar Ramalingam. [Original reference](https://arxiv.org/abs/2001.00218).

**Compactification application:** Uses MILP (LEO) to detect always-linear or constant activation units over an input domain and fold them exactly, direct precursor to DoubleAI Step 10 MILP FFN simplification.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR` | `LSV-15`, `CGC-04`

**Verification gate:** Does the polynomial or solver-derived simplification stay certified within the LayerNorm transverse margin (LSV-15) and remain valid across unseen inputs without hidden lookup tables?

### dehghani2019universal · Universal Transformers (2019)

Authors: Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit and Lukasz Kaiser. [Original reference](https://arxiv.org/abs/1807.03819).

**Compactification application:** Introduces weight-tied recurrent depth across transformer blocks, trading parameter MDL for recurrent step count T as formalized in RC-01.

**Tracks & repo mathematics:** `C_TRAJECTORY_DEPTH` | `RC-01`, `PEF-01`

**Verification gate:** Does the compactified recurrent state preserve exact multi-step trajectories at K_extrap > K_train with B >= k(K_extrap-1)+1 bits (PEF-01), distinct NOR basin bits, and bounded Endpoint-Trajectory Gap G_ET?

### bai2019deq · Deep Equilibrium Models (2019)

Authors: Shaojie Bai, J. Zico Kolter and Vladlen Koltun. [Original reference](https://arxiv.org/abs/1909.01377).

**Compactification application:** Computes fixed points F(h)=h of weight-tied infinite-depth layers with O(1) memory, directly connecting to Compactification-Theory NOR-08..10 attractors and CTC-01 equilibrium computation.

**Tracks & repo mathematics:** `C_TRAJECTORY_DEPTH` | `NOR-08`, `NOR-10`, `CTC-01`

**Verification gate:** Does the compactified recurrent state preserve exact multi-step trajectories at K_extrap > K_train with B >= k(K_extrap-1)+1 bits (PEF-01), distinct NOR basin bits, and bounded Endpoint-Trajectory Gap G_ET?

### giannou2023looped · Looped Transformers as Programmable Computers (2023)

Authors: Angeliki Giannou, Shashank Rajput, Jy-yong Sohn, Kangwook Lee, Jason D. Lee and Dimitris Papailiopoulos. [Original reference](https://arxiv.org/abs/2301.13196).

**Compactification application:** Proves constant-size looped transformers simulate universal instruction sets (SUBLEQ, linear algebra), foundational to RC-01 Proposition 1 and Track C depth extrapolation.

**Tracks & repo mathematics:** `C_TRAJECTORY_DEPTH`, `B_VISIT_COMPILED_CYBORG` | `RC-01`, `CGC-04`

**Verification gate:** Does the compactified recurrent state preserve exact multi-step trajectories at K_extrap > K_train with B >= k(K_extrap-1)+1 bits (PEF-01), distinct NOR basin bits, and bounded Endpoint-Trajectory Gap G_ET?

### geiping2025recurrent · Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach (2025)

Authors: Jonas Geiping, Sean McLeish, Neel Jain, John Kirchenbauer, Siddharth Singh et al.. [Original reference](https://arxiv.org/abs/2502.05171).

**Compactification application:** Scales recurrent-depth language models (Huginn) to arbitrary test-time unroll depths K_extrap > K_train, motivating Track C trajectory retention and PEF-01 precision-depth bounds.

**Tracks & repo mathematics:** `C_TRAJECTORY_DEPTH` | `PEF-01`, `NOR-10B`, `SCM-15`

**Verification gate:** Does the compactified recurrent state preserve exact multi-step trajectories at K_extrap > K_train with B >= k(K_extrap-1)+1 bits (PEF-01), distinct NOR basin bits, and bounded Endpoint-Trajectory Gap G_ET?

### zhu2025ouro · Scaling Latent Reasoning via Looped Language Models (2025)

Authors: Rui-Jie Zhu, Zixuan Wang, Kai Hua, Tianyu Zhang, Ziniu Li et al.. [Original reference](https://arxiv.org/abs/2510.25741).

**Compactification application:** Demonstrates pre-trained looped language models (Ouro) matching larger non-looped parameter counts via iterative latent reasoning and entropy-regularized depth allocation.

**Tracks & repo mathematics:** `C_TRAJECTORY_DEPTH` | `PEF-01`, `RC-01`, `SCM-15`

**Verification gate:** Does the compactified recurrent state preserve exact multi-step trajectories at K_extrap > K_train with B >= k(K_extrap-1)+1 bits (PEF-01), distinct NOR basin bits, and bounded Endpoint-Trajectory Gap G_ET?

### hinton1993mdl · Keeping Neural Networks Simple by Minimizing the Description Length of the Weights (1993)

Authors: Geoffrey E. Hinton and Drew van Camp. [Original reference](https://doi.org/10.1145/168304.168306).

**Compactification application:** Applies Rissanen's MDL principle directly to neural network weight precision and coding cost, motivating Section 1.1 MDL byte accounting over naive parameter counting.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR` | `RC-01`, `adapter_bits`

**Verification gate:** When all weights, indices, codebooks, adapters, and zstd-19 code bytes are billed honestly, does the candidate beat matched-budget scratch_small, kl_distilled, and native_ptq baselines?

### romero2015fitnets · FitNets: Hints for Thin Deep Nets (2015)

Authors: Adriana Romero, Nicolas Ballas, Samira Ebrahimi Kahou, Antoine Chassang, Carlo Gatta and Yoshua Bengio. [Original reference](https://arxiv.org/abs/1412.6550).

**Compactification application:** Extends endpoint KL distillation to intermediate-layer hint matching, illuminating why endpoint-only KL distillation suffers catastrophic Endpoint-Trajectory Gap G_ET on algorithmic tasks.

**Tracks & repo mathematics:** `C_TRAJECTORY_DEPTH` | `IC-01`, `CT-02`

**Verification gate:** When all weights, indices, codebooks, adapters, and zstd-19 code bytes are billed honestly, does the candidate beat matched-budget scratch_small, kl_distilled, and native_ptq baselines?

### blier2018mdl · The Description Length of Deep Learning Models (2018)

Authors: Leonard Blier and Yann Ollivier. [Original reference](https://arxiv.org/abs/1802.07044).

**Compactification application:** Measures empirical description lengths of deep models via prequential and variational coding, separating real compression from unbilled hyperparameter or side-information costs.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR` | `RC-01`, `PEF-01`

**Verification gate:** When all weights, indices, codebooks, adapters, and zstd-19 code bytes are billed honestly, does the candidate beat matched-budget scratch_small, kl_distilled, and native_ptq baselines?

### zhou2019pacbayes · Non-Vacuous Generalization Bounds at the ImageNet Scale: a PAC-Bayesian Compression Approach (2019)

Authors: Wenda Zhou, Victor Veitch, Morgane Austern, Ryan P. Adams and Peter Orbanz. [Original reference](https://arxiv.org/abs/1804.05862).

**Compactification application:** Proves non-vacuous generalization guarantees directly from compressed neural network code lengths, establishing the formal PAC-Bayes payoff of minimizing B_MDL(m).

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR`, `D_SLICE_RETENTION` | `RC-01`, `IC-01`

**Verification gate:** When all weights, indices, codebooks, adapters, and zstd-19 code bytes are billed honestly, does the candidate beat matched-budget scratch_small, kl_distilled, and native_ptq baselines?

### lotfi2022pacbayes · PAC-Bayes Compression Bounds So Tight That They Can Explain Generalization (2022)

Authors: Sanae Lotfi, Marc Finzi, Sanyam Kapoor, Andres Potapczynski, Micah Goldblum and Andrew Gordon Wilson. [Original reference](https://arxiv.org/abs/2211.13609).

**Compactification application:** Compresses weights inside low-dimensional subspaces with quantization to obtain tight non-vacuous PAC-Bayes bounds, paralleling subspace projection + lattice quantization in Track A.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR` | `CGC-01`, `CGC-02`, `RC-01`

**Verification gate:** When all weights, indices, codebooks, adapters, and zstd-19 code bytes are billed honestly, does the candidate beat matched-budget scratch_small, kl_distilled, and native_ptq baselines?

### agarwal2024gkd · On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes (2024)

Authors: Rishabh Agarwal, Nino Vieillard, Yongchao Zhou, Piotr Stanczyk, Sabela Ramos et al.. [Original reference](https://arxiv.org/abs/2306.13649).

**Compactification application:** Addresses train-inference distribution mismatch in autoregressive KL distillation; sets the upper-bound context for the mandatory kl_distilled baseline in Section 2.1.

**Tracks & repo mathematics:** `C_TRAJECTORY_DEPTH`, `D_SLICE_RETENTION` | `CT-02`, `IC-01`

**Verification gate:** When all weights, indices, codebooks, adapters, and zstd-19 code bytes are billed honestly, does the candidate beat matched-budget scratch_small, kl_distilled, and native_ptq baselines?

### lotfi2024tokens · Unlocking Tokens as Data Points for Generalization Bounds on Larger Language Models (2024)

Authors: Sanae Lotfi, Marc Finzi, Yilun Kuang, Tim G. J. Rudner, Micah Goldblum and Andrew Gordon Wilson. [Original reference](https://arxiv.org/abs/2407.18158).

**Compactification application:** Derives token-level martingale PAC-Bayes compression bounds up to 70B LLMs via structured factorization and quantization, directly linking MDL compression to LLM generalization.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR`, `D_SLICE_RETENTION` | `RC-01`, `CGC-02`

**Verification gate:** When all weights, indices, codebooks, adapters, and zstd-19 code bytes are billed honestly, does the candidate beat matched-budget scratch_small, kl_distilled, and native_ptq baselines?

### zitzler1999hypervolume · Multiobjective Evolutionary Algorithms: A Comparative Case Study and the Strength Pareto Approach (1999)

Authors: Eckart Zitzler and Lothar Thiele. [Original reference](https://doi.org/10.1109/4235.797969).

**Compactification application:** Introduces the dominated hypervolume (S-metric) indicator for strict multi-objective front comparison, directly defining Section 2.3 Delta HV_pi on Density and Serving planes.

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR`, `B_VISIT_COMPILED_CYBORG`, `C_TRAJECTORY_DEPTH`, `D_SLICE_RETENTION` | `RC-01`, `EBC-01`

**Verification gate:** Does the candidate simultaneously achieve strict non-dominance, positive convex-hull LP lift (Delta_hull > 0), and positive 3D hypervolume improvement (Delta HV > 0) without failing any Track D slice floor?

### fonseca2006hso · An Improved Dimension-Sweep Algorithm for the Hypervolume Indicator (2006)

Authors: Carlos M. Fonseca, Luis Paquete and Manuel Lopez-Ibanez. [Original reference](https://doi.org/10.1109/CEC.2006.1688440).

**Compactification application:** Provides the exact O(n log n) 3D dimension-sweep hypervolume algorithm implemented in Compactification Bench for exact deterministic Delta HV_pi scoring wrt z_ref = (0.50, 0.0, 0.0).

**Tracks & repo mathematics:** `A_WEIGHT_OPERATOR`, `B_VISIT_COMPILED_CYBORG`, `C_TRAJECTORY_DEPTH`, `D_SLICE_RETENTION` | `RC-01`

**Verification gate:** Does the candidate simultaneously achieve strict non-dominance, positive convex-hull LP lift (Delta_hull > 0), and positive 3D hypervolume improvement (Delta HV > 0) without failing any Track D slice floor?
