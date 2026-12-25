# CB24 — Center/East Session-State Compactification Audit & CPU Benchmark (Hybrid CLS-v2 vs. Standard RAG vs. Full Context)

**Experiment ID:** `CB24_SESSION_STATE_COMPACTIFICATION_AUDIT`  
**Role in Compactification Bench:** Goal 3 — Center/East session-state compactification complementing `CB23` (model-weight & deployment/adaptation economics) with **zero architecture retraining**, **zero discrete GPU spend (`0 MiB` VRAM)**, and **zero paid API calls**.  
**Upstream Artifact Audited (Read-Only):** [`Symbolia-Assurance/hybrid-cls-v2`](https://github.com/Symbolia-Assurance/hybrid-cls-v2) @ `787f30969e7eaf6cddecbc3ec7710160b126ec58` (license `LicenseRef-MITNC-1.0`; zero upstream source files copied or vendored).  
**Epistemic Custody:** Unpooled across suites; `BLC-17` 72-world confirmation reserve strictly unopened (`sealed_reserve_evaluated: false`, `0` overlaps); byte-exact deterministic CPU replay (`summary_sha256: 8177e868e8e6ee4ba5b484af26bf16fa16871a8c7fd9affb02e1f46d8ffbc0d4`).

---

## 1. Executive Summary & Architectural Placement

**Hybrid CLS-v2 belongs strictly at the Center/East session-state boundary, not at model-weight compactification.** It leaves the underlying 35B backbone weights untouched and replaces a session's $O(L)$ KV cache with a fixed-budget `CLSV2Register` (90%+ INT8 LoRA Neocortex fast weights + $\le 10\%$ episodic Hippocampus token buffer + 144 B `WholeSymbolSpillBoundary`) plus a fail-closed fallback router (`HybridServingRouter`) to exact $O(L)$ Full KV.

Auditing upstream L40S receipts and running a live CPU head-to-head across two fresh, disjoint benign suites (`N = 24` document-retrieval roots across `D1`/`D2`/`D3` and `N = 16` unseen `BLC-21` Stagecraft constraint quads + `16` co-equal authority deadlocks = `128` live CPU sessions) establishes six concrete findings:

1. **Cold `27.19 MiB` vs. Active `116.72 MiB` (`4.292x`) & Prefill Peak VRAM (`+13.92 GB`):** Upstream's `quantize_kv_cache` (`hybrid_cls_v2/hippocampus.py:224-231`) cannot INT4/INT8-quantize HuggingFace `HybridCache` (`Qwen4MoeDynamicCache`) and deep-clones the raw cache (`89.53 MiB`), inflating active serving session state to **`116.72 MiB`**. Meanwhile, Online-TTT prefill peaks at **`37.00 GB`** vs. Full KV's **`23.08 GB`** at `16K` (**`+13.92 GB` / `+60.3%`**). Against the evaluated `Qwen4-35B-A3B`'s native 10-layer FP8 KV (`1.25 GiB` at `128K`), compression is `47.1x` cold and **`11.0x` live active** — not the headline `1,205x` (which compares against a hypothetical 64-layer BF16 dense cache).
2. **`128K` recall is structural substring containment, not broad generative parity:** `reproduce_o1_kvcache.py:780-795` discards `engine.query(...)` logits and checks `register.contains_text_span(...)`. Broad generative parity stops at `64K` (RULER), `32K` (Contracts), and `16K` (Code / French+SQL) across `43` short-answer (`max_new_tokens=24`) probes total, with zero standard retrieval (`BM25`/RAG), zero multi-clause narrative constraints, and zero unanswerable abstention controls.
3. **Uncharged exact $O(L)$ fallback (`55.8%` escalation / `51.2%` false escalation) & no single-session latency break-even (`Q* = None`):** Across all `43` upstream L40S generative probes, **`24/43` (`55.81%`)** fired `CAPACITY_EXCEEDED`, of which **`22/43` (`51.16%`)** were false escalations where raw CLS-v2 was already correct (including `16/16` in Suite A RULER). In Suite B (`Code Q&A 16K`), raw CLS-v2 dropped to **`6/8` (`75%`)** and **`1/3` (`33.3%`)** logic flips (`KL = 0.633` nats); the headline `100%` / `3/3` E2E result came **100% from Full-KV substitution** (`bench_generative_suite.py:1554-1556`) with zero fallback latency or memory billed. Under CB24's schema (`cb24.session_state_compactification.v1`), uncharged fallback is rejected as **`INADMISSIBLE_UNCHARGED_FALLBACK`**. Once billed, a 4-query Suite B session takes **`19.95 s`** cached (`2.94x` Full KV's `6.79 s`) or **`26.68 s`** stateless (`3.93x`); and at `16K` (Suite D), CLS-v2 is slower on *both* cold setup (`9,697.9 ms` vs. `3,360.3 ms` = `2.89x`) and warm query (`341.3 ms` vs. `324.5 ms` = `1.052x`), yielding **no finite single-session latency break-even (`Q* = inf`)**.
4. **Live CPU Document Retrieval (`N = 24` roots, `1,536 B` active cap) exposes three distinct CLS-v2 failure modes while BM25 hits `100%` in `3.0 ms`:**
   - **`D1_sparse_4k` (mid-literal fixed-span truncation while reporting `WITHIN_CAPACITY`):** On `8/8` sparse 4 KiB contracts (`evict = 0`, `0%` fallback), upstream `CLSV2Engine`'s fixed `window_span_bytes = 128` truncated every `"shall not be liable for aggregate claims exceeding $XXX,000"` at `$XXX,\n`, collapsing `D1` paired counterfactual flip accuracy to **`0.0%` (`0/8`)** even with fail-closed SPILL enabled.
   - **`D2_dense_16k_within_cap` (over-escalation):** `12` clauses emit `54` regex sites > `max_episodic_spans = 24`, triggering `100%` fallback (**`75%` false escalations**) at `8,513 ms` (`6.97x` slower than Full Context's `1,221 ms`, `2,282x` slower than BM25's `3.73 ms`).
   - **`D3_overloaded_16k_past_cliff` (intrinsic ambient-baseline suppression):** In zero-regex `salience_mode="intrinsic"` (using a calibrated zero-training Witten-Bell 3-gram byte LM), `40` dense clauses elevate the flanking ambient entropy baseline so `MinimalSemanticSalienceExtractor` extracts **`0` retained spans and `0` evictions**, emitting `WITHIN_CAPACITY` (`0.0%` fallback!) and dropping to `25.0%` exact / `0.0%` flip — a false-negative SPILL cliff.
   - Meanwhile, boundary-aligned CPU **Okapi BM25** achieves **`100.0%` exact, `100.0%` paired flip, `0.0%` silent false pass, `100.0%` abstention F1** across all `D1`/`D2`/`D3` in **`3.03 ms`** (`309x` faster than Full Context, `2,218x` faster than charged CLS-v2; `p < 1e-6`, `24/24` wins).
5. **Live CPU Narrative Constraints (`N = 16` unseen `BLC-21` Stagecraft quads + `16` deadlocks = `80` plays):** Standard **BM25 + Charged Selective Fallback** achieves **`100.0%` exact, `100.0%` joint flip+rewrite invariance, `0.0%` silent false pass, `100.0%` deadlock abstention** with only **`10.0%` fallback (`0.0%` false escalations, concentrated strictly on `N4_independent_prose`)** in **`154.1 ms`** (`13.3x` faster than Full Context's `2,044 ms`, `47.5x` faster than CLS-v2's `7,321 ms`, `2.56x` smaller live memory than Full Context). Both CLS-v2 `hybrid` and `intrinsic` collapse to **`0.0%` joint invariance** (`20.0%` / `23.8%` exact, `0.0%` / `3.8%` fallback): regex `hybrid` finds `0-1` sites in prose constraints (`WITHIN_CAPACITY` blind spot), while `intrinsic`'s `max_span_tokens = 40` shreds multi-sentence rule chains and spends episodic slots on cold-start boilerplate logs.
6. **Where Hybrid CLS-v2 genuinely fits:** CLS-v2's real comparative advantage is strictly **multi-session idle memory compaction** (`70.8-112.6 KB` live on our mini model vs. `319-336 KB` BM25 active window and `828 KB-2.39 MB` Full KV; `27.19 MiB` cold / `116.72 MiB` active vs. `1.25 GiB` Full FP8 KV on `Qwen4-35B-A3B`) for short-span structural lookups when retaining Full KV across many concurrent sessions would OOM — *provided* fallback latency, auxiliary raw-source storage, and mid-span truncation guards are accounted for honestly.

---

## 2. Upstream Capacity & Evaluation Audit (`Symbolia-Assurance/hybrid-cls-v2 @ 787f3096`)

All upstream figures below are computed directly from the pinned L40S receipts (`receipts/cb24_upstream_cls_v2_audit.json`, `audit_sha256: 7e79f96a91e3bec7f43632e3912d4356abfca6a2aeb578e8ceb6cb11e0c012f4`) generated by `scripts/audit_hybrid_cls_v2_receipts.py`.

![CB24 Upstream Hybrid CLS-v2 Audit and Fallback Re-Billing](figures/fig1_cls_v2_upstream_audit_rebilling.png)

### 2.1 Memory, Compression Denominator, and Prefill Peak VRAM Audit

| Quantity | Upstream Receipt Value | Audited Interpretation & Source Pin |
| --- | ---: | --- |
| Cold `CLSV2Register` (4K–128K) | `27.1945 MiB` (`28,515,492 B`) | `99.978%` INT8 LoRA Neocortex (`28,509,200 B`) + `0.022%` Hippocampus tokens (`6,148 B`) + SpillBoundary (`144 B`). Compactifies **session state only**, not model weights. |
| Active Serving `session_kv_bytes` | `89.5290 MiB` (`93,878,000 B`) | `quantize_kv_cache` (`hippocampus.py:224-231`) cannot quantize HuggingFace `HybridCache` (`Qwen4MoeDynamicCache`) and deep-clones raw KV (`l40s_generative_parity_results.json:1593`). |
| **Total Live Active Session State** | **`116.7235 MiB`** (`122,393,492 B`) | **`4.292x` headline cold register** (excluding auxiliary raw-source storage required for $O(L)$ fallback). |
| Headline Compression (`1,205x`) | `32,768 MiB / 27.1945 MiB` | Uses a **hypothetical** 64-layer BF16 GQA-8 dense cache (`32 GiB`), *not* the evaluated `Qwen4-35B-A3B` hybrid model. |
| Actual Evaluated-Model Compression (128K) | **`47.07x` cold / `10.97x` live active** | Evaluated `Qwen4-35B-A3B` uses native 10-layer FP8 KV (`1.25 GiB = 1,280 MiB` at `128K`). |
| 16K Prefill Peak VRAM (L40S) | `37.00 GB` vs. Full KV `23.08 GB` | **`+13.92 GB` (`+60.3%`) higher peak VRAM** during Online-TTT prefill (`35.53 GiB` flat in 4K–128K structural sweep). |

### 2.2 Re-Billed Fallback Ledger & Escalation Audit (All 43 L40S Generative Probes)

| Upstream L40S Suite | Context | Probes | Zero-Ctx Exact | Raw CLS-v2 Exact | E2E Exact (w/ FB) | SPILL Escalations | False Escalations | True Rescues | Charged 4Q Session vs. Full KV |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Suite A: RULER NIAH | 4K–64K | 16 | `0/16` (0%) | `16/16` (100%) | `16/16` (100%) | **`16/16` (100%)** | **`16/16` (100%)** | `0/16` | **`2.21x–3.16x`** cached / **`3.79x–5.25x`** stateless |
| Suite B: Code Q&A + Logic Flips | 16K | 8 | `3/8` (37.5%) | **`6/8` (75%)** (`1/3` flips) | `8/8` (100%) (`3/3` flips) | **`8/8` (100%)** | `6/8` (75%) | `2/8` (25%) | **`2.94x`** cached (`19.95 s`) / **`3.93x`** stateless (`26.68 s`) |
| Suite C: Legal Contracts + Diff | 16K–32K | 16 | `2/16` (12.5%) | `16/16` (100%) | `16/16` (100%) | `0/16` (0%) | `0/16` | `0/16` | Clean within-cap (`update_diff` vs. CLS TTT, not Full-KV extend) |
| Suite E: Intrinsic French + SQL | 16K | 3 | **`2/3` (66.7%)** | `3/3` (100%) | `3/3` (100%) | `0/3` (0%) | `0/3` | `0/3` | Clean within-cap (`2/3` solved with zero context) |
| **All Generative Suites Total** | **4K–64K** | **43** | `7/43` (16.3%) | `41/43` (95.3%) | `43/43` (100%) | **`24/43` (55.8%)** | **`22/43` (51.2%)** | `2/43` (4.7%) | **No 128K generative suite; `Q* = None (inf)` at 16K** |

**Counterexample `CE-CB24-1` (`cb24_upstream_cls_v2_audit.json`):** Submitting Suite B's headline `100%` E2E (`3/3` flips) with `fallback_enabled = true` and `fallback_cost_charged = false` is rejected by `cb24_schema.py` as **`INADMISSIBLE_UNCHARGED_FALLBACK`**. Billing exact fallback restores admissibility while revealing `19,947.6 ms` session wall time (`2.94x` Full KV) and `410.9 MB` transient Full-KV working memory on fallback.

---

## 3. CB24 CPU-First Benchmark Design (Separate 5-Axis Accounting)

To evaluate session-state compactification without GPU spend or retraining, CB24 implements a strict Draft 2020-12 contract (`environments/compactification_bench/compactification_bench/schemas/cb24_session_state_compactification.v1.schema.json`) that accounts separately for:

1. **Prefill Cost:** `mean_prefill_ms`, `mean_materialize_ms`, `total_cold_setup_ms`, `ttt_steps`, `prefill_peak_bytes`, `adaptation_retraining_steps = 0`.
2. **Retained State:** `cold_register_bytes` (`neocortex` + `hippocampus` + `spill_boundary`), `active_session_kv_bytes`, `total_live_session_bytes`, and `auxiliary_source_store_bytes` (mandatory whenever $O(L)$ fallback is enabled), giving `effective_total_retained_bytes`.
3. **Fallback Cost:** `fallback_rate`, `false_escalation_rate`, `true_rescue_rate`, `mean_fast_query_ms`, `mean_fallback_latency_ms`, `mean_fallback_working_bytes`, `effective_query_ms_charged`, and `effective_session_ms_charged`.
4. **Semantic Fidelity:** `exact_answer_acc` (with paired bootstrap 95% CI), `raw_pre_fallback_acc`, `paired_counterfactual_flip_acc`, `rewrite_invariance_rate`, `joint_flip_and_invariance`, `evidence_grounding_rate`, and `false_consistency_rate`.
5. **Abstention:** `abstention_precision`, `abstention_recall`, `abstention_f1`, `hallucination_on_unanswerable_rate`, `false_abstention_on_answerable_rate`, and `silent_false_pass_rate`.

**Matched Budget & Six Arms (`1,536 B` Active Context Cap; `128 KiB` Fixed CLS-v2 Register, `max_episodic_spans = 24`):**
- `full_context_exact`: Full $O(L)$ session context control (exact physical `Qwen4HybridMiniModel` KV = `192 * L + 13,824 B`).
- `standard_rag_bm25`: Pure CPU boundary-aligned Okapi BM25 chunk retriever (`<= 1,536 B` active window, zero fallback).
- `standard_rag_bm25_charged_fallback`: BM25 + zero-oracle fail-closed $O(L)$ fallback (doc retrieval: escalates iff reader abstains while `target_doc_id` exists in inverted index; Stagecraft: escalates iff ungrounded abstention; fully billed in latency & auxiliary source bytes).
- `cls_v2_hybrid_raw_no_fallback`: Live upstream `CLSV2Engine(salience_mode="hybrid")` with `DocumentSalienceExtractor`, raw Hippocampus output only.
- `cls_v2_hybrid_fail_closed_charged`: Live upstream `CLSV2Engine(salience_mode="hybrid")` + exact upstream `HybridServingRouter` Stage-4 `SPILL` (`should_escalate_to_ol`) fallback, fully billed.
- `cls_v2_intrinsic_fail_closed_charged`: Live upstream `CLSV2Engine(salience_mode="intrinsic")` (zero regexes) wrapped with a strictly causal, zero-training online Witten-Bell 3-gram byte LM (`H ~ 1.8-2.6 b/B < 5.76 b/B` calibration guard) + exact Stage-4 `SPILL` fallback, fully billed.

**Two Fresh Disjoint Benign Task Suites (`128` Live CPU Sessions):**
- **Suite 1 — Benign Document Retrieval (`tasks/cb24_doc_retrieval_tasks.json`, `N = 24` independent roots = `96` probes):** `8x D1_sparse_4k` (4 clauses), `8x D2_dense_16k_within_cap` (12 clauses), `8x D3_overloaded_16k_past_cliff` (40 clauses > 24-span cap). Each root carries an ID/date lookup, a paired counterfactual cap+polarity flip (`shall not be liable ... exceeding $X` vs. `shall be liable ... up to $Y`), and an unanswerable `ABSTAIN` probe.
- **Suite 2 — Narrative Constraints (`tasks/cb24_narrative_stagecraft_tasks.json`, `N = 16` unseen `BLC-21` Stagecraft quad-roots = `64` plays across `N1`–`N4` + `16` co-equal sworn-clerk deadlock `ABSTAIN` plays):** Built from `MoralityLabAI/BPD @ 805f235d` (`32` unique CSP hashes, `0` overlaps with `BLC-17`'s sealed 72-world confirmation reserve), embedded at ~40% depth inside ~4.2 KiB benign production promptbooks. Zero `N4` prose parsers are used (`N4` is scored strictly by verbatim dual-side evidentiary anchor retention).

---

## 4. Live CPU Head-to-Head Results (Unpooled)

![CB24 Live CPU 6-Arm Comparison on Doc Retrieval and Stagecraft](figures/fig2_cb24_cpu_doc_and_stagecraft_comparison.png)

### 4.1 Suite 1: Benign Document Retrieval (`N = 24` Roots: `D1` / `D2` / `D3`)

| Arm | Cold Setup (ms) | Live State (B) | Eff. Retained w/ Aux (B) | Fallback Rate (False / Rescue) | Charged Session (ms) | Exact Acc [95% CI] | Raw Acc | Paired Flip | Silent FP | Abstain F1 (False Abs) | CB24 Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `full_context_exact` | `934.3` | `2,391,198` | `2,391,198` | `0.0%` (`0.0%` / `0.0%`) | `934.5` | `100.0%` `[100, 100]` | `100.0%` | `100.0%` | `0.0%` | `100.0%` (`0.0%`) | **ADMISSIBLE** |
| `standard_rag_bm25` | **`1.4`** | `336,392` | `336,392` | `0.0%` (`0.0%` / `0.0%`) | **`3.0`** | **`100.0%`** `[100, 100]` | **`100.0%`** | **`100.0%`** | `0.0%` | `100.0%` (`0.0%`) | **ADMISSIBLE** |
| `standard_rag_bm25_charged_fallback` | **`1.4`** | `336,392` | `348,710` | `0.0%` (`0.0%` / `0.0%`) | **`3.0`** | **`100.0%`** `[100, 100]` | **`100.0%`** | **`100.0%`** | `0.0%` | `100.0%` (`0.0%`) | **ADMISSIBLE** |
| `cls_v2_hybrid_raw_no_fallback` | `3,548.9` | **`112,562`** | **`112,562`** | `0.0%` (`0.0%` / `0.0%`) | `3,638.1` | `58.3%` `[47.9, 66.7]` | `58.3%` | `0.0%` | `11.1%` | `60.0%` (`44.4%`) | `INADMISSIBLE` |
| `cls_v2_hybrid_fail_closed_charged` | `3,548.9` | **`112,562`** | `124,880` | `66.7%` (`33.3%` / `33.3%`) | `6,718.5` | `91.7%` `[86.5, 95.8]` | `58.3%` | `66.7%` | `0.0%` | `85.7%` (`11.1%`) | `INADMISSIBLE` |
| `cls_v2_intrinsic_fail_closed_charged` | `3,247.9` | **`89,722`** | `102,040` | `30.2%` (`7.3%` / `22.9%`) | `4,781.5` | `49.0%` `[37.5, 62.5]` | `26.0%` | `29.2%` | `0.0%` | `49.5%` (`68.1%`) | `INADMISSIBLE` |

**Regime-Stratified Breakdown (`D1` / `D2` / `D3`, `8` roots each):**
- **`D1_sparse_4k`:** `standard_rag_bm25` hits `100%` flip in `1.29 ms`. `cls_v2_hybrid_fail_closed_charged` reports `WITHIN_CAPACITY` (`0%` fallback, `1,807 ms`), yet scores **`0.0%` paired flip (`0/8`)** because upstream `window_span_bytes = 128` cuts every clean `"shall not be liable ... exceeding $XXX,000"` at `$XXX,\n`.
- **`D2_dense_16k_within_cap`:** `cls_v2_hybrid_fail_closed_charged` fires **`100%` SPILL (`75%` false escalations)**, paying `8,513 ms` (`2,282x` BM25's `3.73 ms`) to recover `100%` flip. `cls_v2_intrinsic_fail_closed_charged` fires `90.6%` SPILL (`7,914 ms`) for `87.5%` flip.
- **`D3_overloaded_16k_past_cliff`:** `cls_v2_hybrid_raw_no_fallback` collapses to `25.0%` exact / `0.0%` flip (evicted 20 symbols); `cls_v2_hybrid_fail_closed_charged` rescues to `100%` at `9,835 ms` (`8.18x` Full Context). Crucially, `cls_v2_intrinsic_fail_closed_charged` suffers **ambient-baseline saturation (`0` retained spans, `0` evictions, `status = WITHIN_CAPACITY`, `0.0%` fallback)** and collapses to `25.0%` exact / `0.0%` flip.
- **Paired contrasts (`N = 24` roots):** `bm25_charged` vs. `cls_hybrid_charged` session latency $\Delta = -6,715.5\text{ ms}$ (95% CI `[-8,345.6, -4,998.6]`, `24/24` wins, exact sign $p < 10^{-6}$); `bm25` vs. `cls_hybrid_raw` exact $\Delta = +41.7\text{ pp}$ (`24/24` wins, $p < 10^{-6}$).

### 4.2 Suite 2: BLC-21 Stagecraft Narrative Constraints (`N = 16` Quads + `16` Deadlocks = `80` Plays)

| Arm | Cold Setup / Play (ms) | Live State (B) | Eff. Retained w/ Aux (B) | Fallback Rate (False / Rescue) | Charged 5-Play Session (ms) | Exact Acc [95% CI] | Joint Flip+Inv | Grounding | Silent FP | Deadlock Rec (False Abs) | CB24 Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `full_context_exact` | `408.8` | `827,594` | `827,594` | `0.0%` (`0.0%` / `0.0%`) | `2,044.1` | `100.0%` `[100, 100]` | `100.0%` | `100.0%` | `0.0%` | `100.0%` (`0.0%`) | **ADMISSIBLE** |
| `standard_rag_bm25` | **`0.4`** | `319,189` | `319,189` | `0.0%` (`0.0%` / `0.0%`) | **`2.6`** | `90.0%` `[82.5, 97.5]` | `75.0%` | `90.0%` | `0.0%` | `100.0%` (`12.5%`) | `INADMISSIBLE` |
| `standard_rag_bm25_charged_fallback` | **`0.4`** | `319,189` | `323,405` | **`10.0%`** (`0.0%` / `10.0%`) | **`154.1`** | **`100.0%`** `[100, 100]` | **`100.0%`** | **`100.0%`** | `0.0%` | **`100.0%`** (`0.0%`) | **ADMISSIBLE** |
| `cls_v2_hybrid_raw_no_fallback` | `1,439.8` | **`70,817`** | **`70,817`** | `0.0%` (`0.0%` / `0.0%`) | `7,321.0` | `20.0%` `[20.0, 20.0]` | `0.0%` | `0.0%` | `0.0%` | `100.0%` (`100.0%`) | `INADMISSIBLE` |
| `cls_v2_hybrid_fail_closed_charged` | `1,439.8` | **`70,817`** | `75,033` | `0.0%` (`0.0%` / `0.0%`) | `7,321.0` | `20.0%` `[20.0, 20.0]` | `0.0%` | `0.0%` | `0.0%` | `100.0%` (`100.0%`) | `INADMISSIBLE` |
| `cls_v2_intrinsic_fail_closed_charged` | `1,446.8` | `101,816` | `106,032` | `3.8%` (`0.0%` / `3.8%`) | `7,368.9` | `23.8%` `[20.0, 30.0]` | `0.0%` | `3.8%` | `0.0%` | `100.0%` (`95.3%`) | `INADMISSIBLE` |

**Regime-Stratified Breakdown (`N1`–`N4`, `4` quads = `20` plays each):**
- **`N1`–`N3` (Repealed Protocol, Perjured Supersession, Corroborated Indirect):** Raw `standard_rag_bm25` achieves **`100.0%` joint invariance** across all 12 quads at `2.46-2.79 ms` (`0%` fallback).
- **`N4_independent_prose` (Author Pack A epistolary vs. Author Pack B legal brief):** Raw `standard_rag_bm25` drops to `60.0%` exact / `0.0%` joint (clean ungrounded abstention where single-paragraph legal/epistolary rules split across chunks, `0.0%` silent FP). `standard_rag_bm25_charged_fallback` escalates selectively (`40%` on `N4`, **`10.0%` overall**, **`0.0%` false escalations**) to hit **`100.0%` joint invariance in `608.3 ms`** (`2.70x` faster than Full Context's `1,643 ms` on `N4`, `13.3x` faster overall!).
- **`CLS-v2` (`hybrid` & `intrinsic`):** `hybrid`'s regex extractor finds `0-1` sites across all 80 Stagecraft plays and reports `WITHIN_CAPACITY` (`0.0%` fallback, `0.0%` grounding, `0.0%` joint). Zero-regex `intrinsic` extracts `22-24` spans (triggering `15%` fallback on `N4`, lifting `N4` exact to `35.0%`), but `max_span_tokens = 40` shreds multi-sentence narrative rules and spends episodic budget on cold-start boilerplate logs.
- **Paired contrasts (`N = 16` quads):** `bm25_charged` vs. `cls_hybrid_charged` 5-play session latency $\Delta = -7,166.9\text{ ms}$ (95% CI `[-8,960.7, -5,637.6]`, `16/16` wins, exact sign $p = 3.1 \times 10^{-5}$); `bm25` vs. `cls_hybrid_raw` joint invariance $\Delta = +75.0\text{ pp}$ (`12/16` wins, `4` ties on `N4`, $p = 4.9 \times 10^{-4}$).

---

## 5. Limitations & Boundary Scope

1. **CPU mini-backbone vs. 35B L40S model:** Our live CPU head-to-head executes real upstream `CLSV2Engine` (all 4 stages: Stage-1 routing, Stage-2 INT8 LoRA Online-TTT, Stage-3 Hippocampus + KV quantization, Stage-4 `WholeSymbolSpillBoundary`) on `Qwen4HybridMiniModel` (`4L, d=48`, byte vocab) with deterministic grounded readers rather than a 35B neural generator. This isolates **session-state retention, span selection, spill calibration, and fallback cost** cleanly with `0` GPU spend, while all 35B L40S generative numbers are audited directly from upstream's own committed receipts.
2. **`N4` scoring proxy:** To honor `BLC-21` authorship independence, zero `N4` prose parsers are used; `N4` semantic fidelity measures exact verbatim retention of both required evidentiary anchors in active context (an upper bound on any downstream neural generator).
3. **Where CLS-v2 could still improve:** Replacing fixed byte-offset spans (`window_span_bytes = 128`, `max_span_tokens = 40`) with sentence/clause-aligned spans, fixing HuggingFace `HybridCache` KV quantization (`hippocampus.py:224-231`), calibrating Stage-4 `SPILL` against false escalations and ambient-entropy saturation, and adding standard BM25/RAG + selective-fallback controls to upstream L40S suites would make future Center/East comparisons directly decision-relevant.

---

## 6. Reproducibility (CPU-Only, Byte-Exact Replayable)

All committed CB24 receipts, records, manifests, and tests run on CPU with zero GPU and without installing upstream MITNC packages:

```bash
# 1. Byte-exact deterministic replay of all 12 CB24 session records & summary SHA-256
python research/cb24_session_state_compactification_cls_v2_audit/scripts/run_cb24_session_bench.py --replay-only

# 2. Regenerate PNG + SVG figures and canonical manifest
python research/cb24_session_state_compactification_cls_v2_audit/scripts/plot_cb24_figures.py
python research/cb24_session_state_compactification_cls_v2_audit/scripts/build_cb24_manifest.py

# 3. Verify CB24 schema, upstream audit invariants, replay determinism, scrub hygiene, and CB23 non-regression
PYTHONPATH=environments/compactification_bench pytest -v environments/compactification_bench/tests -k "cb23 or cb24"
```

### Artifact Index (`manifests/cb24_manifest.json`)

- Schema: [`cb24_session_state_compactification.v1.schema.json`](../../environments/compactification_bench/compactification_bench/schemas/cb24_session_state_compactification.v1.schema.json) & [`cb24_schema.py`](../../environments/compactification_bench/compactification_bench/cb24_schema.py)
- Upstream L40S Audit Receipt: [`receipts/cb24_upstream_cls_v2_audit.json`](receipts/cb24_upstream_cls_v2_audit.json) (`audit_sha256: 7e79f96a...`)
- Benign Task Suites: [`tasks/cb24_doc_retrieval_tasks.json`](tasks/cb24_doc_retrieval_tasks.json) (`N=24`), [`tasks/cb24_narrative_stagecraft_tasks.json`](tasks/cb24_narrative_stagecraft_tasks.json) (`N=16` quads + `16` deadlocks), [`tasks/cb24_tasks_manifest.json`](tasks/cb24_tasks_manifest.json)
- Live CPU Telemetry & Validated Receipts: [`receipts/cb24_cpu_session_telemetry.jsonl`](receipts/cb24_cpu_session_telemetry.jsonl) (`128` sessions), [`receipts/cb24_session_records.jsonl`](receipts/cb24_session_records.jsonl) (`12` Draft 2020-12 records), [`receipts/cb24_session_bench_summary.json`](receipts/cb24_session_bench_summary.json) (`summary_sha256: 8177e868...`)
- Figures: [`figures/fig1_cls_v2_upstream_audit_rebilling.png`](figures/fig1_cls_v2_upstream_audit_rebilling.png) (`.svg`), [`figures/fig2_cb24_cpu_doc_and_stagecraft_comparison.png`](figures/fig2_cb24_cpu_doc_and_stagecraft_comparison.png) (`.svg`)
- Tests: [`test_cb24_session_state_audit.py`](../../environments/compactification_bench/tests/test_cb24_session_state_audit.py)
