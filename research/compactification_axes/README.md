# CTA-01: Four axes of compactification and their accounting boundary

**Research note — 24 December 2026.** Definitions, elementary deductions and a proposed evaluation contract; no new model training, benchmark run, or Lean proof is claimed.

## 1. Four different reductions

Compactification should be relative to a declared computation, task distribution, precision, and resource boundary. In particular, the word "compact" can refer to four different reductions:

| Axis | Object being reduced | Reference example | Cost that must remain visible |
|---|---|---|---|
| Depth | Number of distinct physical parameter blocks versus executed visits | Aleph / Gimme; recurrent layer schedules | Each visit still consumes compute; activation and cache storage may grow |
| Token/time | Stored history versus a recurrent sufficient state | Gated DeltaNet in Qwen3.5 | Information lost through the state update; full-attention layers still retain a history |
| Workspace | Model-visible context versus external evidence and summaries | Prime Agent / INTELLECT-4 RLM | External storage, reads, verification, and all model calls |
| Sparse activation | Parameters used per token versus parameters stored | INTELLECT-5-mini MoE | Full weight storage, routing and communication, actual executed FLOPs |

These axes are neither synonymous nor automatically additive. See [LSA dynamical signatures](https://github.com/MoralityLabAI/LoopedTransformers/blob/21296c4892fdb8daac9f43cb9f9eee53427f1217/docs/lsa_typed_architecture_calculus_v0.md) for the distinction between physical layers, visits, forcing and state geometry.

## 2. Exact and approximate sufficiency of history

Let \(H_t=(x_1,\ldots,x_t)\) denote a history, and fix a family \(\mathcal U\) of admissible future inputs or task queries. Let \(Y(H_t,u)\) denote the reference task response to \(u\in\mathcal U\). Define

\[
 H\sim_{\mathcal U} H' \quad\Longleftrightarrow\quad
 Y(H,u)=Y(H',u)\ \text{for all }u\in\mathcal U .
\]

A state map \(\phi:H\mapsto s\) is sufficient for this interface if \(Y(H,u)=D(\phi(H),u)\) for some readout \(D\). Exact dynamical closure further requires \(\phi(H\mathbin{\Vert}x)=F_x(\phi(H))\) on the declared history domain. Sufficiency by itself does not establish such closure; a query-specific summary can have the correct current answer and still discard evidence needed later.

For a fixed metric \(d\) on task responses, an approximate compactification incurs

\[
 \epsilon(\phi,D;\mathcal U)
 =\sup_{H,u} d\!\left(Y(H,u),D(\phi(H),u)\right).
\]

For empirical work replace the supremum with an explicitly sampled distribution and report the tail or worst-case error separately. If there are \(N\) histories whose future responses under a common query family are pairwise separated by more than \(2\epsilon\) in the supremum metric, a deterministic decoder achieving error at most \(\epsilon\) must distinguish them. Thus a finite code needs at least \(\lceil\log_2 N\rceil\) bits (triangle inequality). The bound depends on the declared interface and available side information.

This is the history-space counterpart of [CGC-01 §§5–6](../causal_gauge_compactification/THEORY.md). That note proves a minimal linear recurrent quotient for controlled affine dynamics via invariant observability row-space closure; it does not establish exact sufficiency for a general nonlinear trained transformer. [NOR-01–10](../nor01_numerical_orbit_sketch/README.md) develops complementary local or conditional recurrent-history approximation certificates. Its contraction hypotheses and source-dependent regimes must not be assumed for arbitrary input-driven memory.

## 3. Token-axis example: Gated DeltaNet

A fixed-shape memory \(S_t\) updated by incoming tokens can represent task-relevant features without keeping a separate key/value pair for every preceding token. For a single head with a matrix memory of shape \(d_k\times d_v\), the matrix occupies \(b_s d_k d_v\) bits at precision \(b_s\). A conventional uncompressed KV cache for a head stores \(t b_{kv}(d_k+d_v)\) bits. These are **state-storage expressions**, not measured end-to-end runtime or accuracy; auxiliary recurrent state, batch and head multiplicities, implementation overhead and differing precision must be added. A hybrid still has an increasing component for each full-attention layer.

Gated DeltaNet uses input-dependent nonlinear projections, read/write behavior and memory updates. It is a token-axis recurrence, not weight tying across depth. Its matrix shape alone establishes neither fidelity to full attention nor lossless history reconstruction. The quotient and distortion definitions above give a way to state those questions without claiming that the older linear or GRU results already certify this architecture.

[Goodfire, *Neuron-Based Attention Might Just Work* (23 Dec 2026)](https://www.goodfire.com/research/neuron-based-attention-might-just-work) identifies readable native nonlinear features in Qwen3.5-2B's DeltaNet layers, and separately retrofits nonlinear Q/K feature bases into Inkling-2 Mini. This motivates studying the geometry of the actual computational state rather than only a detached reconstruction. Their study does not establish a universally interpretable basis, exact state compression, or equivalence of recurrent visits.

## 4. Workspace-axis example: RLM

A recursive language model can work with records outside its immediate input window. Denote the externally retained, authorized workspace by \(W_t\) and the currently presented evidence by \(c_t\). Distinguish \(c_t\)'s token count from the size and cost of \(W_t\), and from the cost of checking that a summary still reflects its sources. Two short summaries are not interchangeable simply because a current answer agrees: later task requests may differentiate them. In an audit, missing, stale or unsupported evidence should be separately recorded, not hidden by a favorable average score.

[Prime Agent](https://github.com/PrimeIntellect-ai/prime-agent) uses a persistent programmatic workspace; [INTELLECT-4](https://www.primeintellect.ai/blog/intellect-4) is a 284B-total/13B-active post-trained MoE designed for that interaction style. The [technical report](https://www.primeintellect.ai/papers/intellect-4.pdf) describes the native training harness. This is computation and context at the *system* boundary, not evidence that the transformer's layers are depth-recurrent. Report resource use over the entire declared task, including external work; do not count only the foreground model.

## 5. Active-compute axis: INTELLECT-5-mini

[Prime's December 22 pretraining report](https://www.primeintellect.ai/pretraining) describes 87B total parameters, 3.6B active per token, 5.5T training tokens and approximately 5.5 days on 1,024 H100s. Its reported filtered UncheatableEval loss is 0.5540 bits/byte overall and 0.3485 bits/byte on code. Its active/total parameter ratio is about \(0.0414\); it is not a 3.6B-weight model. Neither the ratio nor the pretraining-loss frontier proves a storage reduction, an agentic capability result, or superiority of a specific architectural ingredient. The detailed architecture and ablation report was still forthcoming at this note's date.

A comparison of pretraining efficiency should use the same reference text bytes, report data contamination checks, and disclose the assumptions behind compute estimates. Bits/byte and nats/byte differ by \(\ln 2\); neither should be silently compared with nats/token across tokenizers. Loss estimates on a fixed domain are not substitutes for behavioral verification.

## 6. A common cost and fidelity contract

For a declared model, precision, backend, workload and task interface, record a vector rather than one compression multiplier:

\[
 \mathcal C=(B_{\rm weights},B_{\rm latent},B_{\rm KV},
 B_{\rm workspace},F_{\rm executed},N_{\rm tokens},T_{\rm elapsed},
 \epsilon_{\rm task}).
\]

Here \(B\) terms are measured bits (distinguish peak live memory from persistent storage), \(F\) is executed work or a documented estimate, and the token and time totals cover all authorized components of the task. Separately record training data exposure, training compute, provenance, correctness and collateral/safety outcomes. Do not sum incomparable units; report a Pareto frontier conditional on a fixed fidelity requirement and non-compensatory safety gates. State which resource was reduced and which resource increased. A no-change result or failure to preserve the task is a valid outcome.

**Illustrative lower-bound control.** If a benign history contains \(m\) independent bits and a future query may ask for any bit with exact deterministic recovery, there are \(2^m\) distinguishable histories: at least \(m\) bits of retained information are necessary unless supplied elsewhere. If the only query is the parity, a single bit suffices under the same exact contract. A lower-dimensional task state is meaningful only relative to what must be recoverable.

## 7. Evidence boundary

Native recurrence learned throughout pretraining and extra visits added by retrofit are different optimization regimes. The latter must qualify independently; a short adaptation run is not evidence of long-run architectural dominance. Report matched ordinary baseline results for benign state tracking and retrieval, fresh cases and lengths, retention and resource accounting. No existing CGC or NOR certificate is transferred to Qwen or Prime models by analogy alone.

This note connects the mathematical language of task-relative sufficiency, state closure, resource accounting and evaluation to the four axes. It does not establish a universal architectural scaling law or establish a result about a particular pretrained model.
