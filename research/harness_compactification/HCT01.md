# HCT-01: Harness compactification and the capability of a controlled agent

Research draft · 4 December 2026; source notes updated 5 December 2026. Definitions and elementary mathematical propositions, a literature registry, and the original experiment design. [HCT-03](HCT03_THEORY.md) develops continuation geometry, skill refinement, and budgeted retrieval; the [evidence review](EVIDENCE_REVIEW_20261205.md) pins primary sources and records their causal scope. Executed synthetic results appear in [GYM_RESULTS.md](GYM_RESULTS.md). Neural-model evaluation remains open.

## 0. Scope and prior work

Extend [CGC-01](../causal_gauge_compactification/THEORY.md) from protected neural state to a complete agent/runtime state, and the policy-relative continuation equivalence of [GAL02](../../Galacticity/GAL02.md) to agent controllers. The goal is to quantify how much useful computation can be placed outside frozen model weights, how it transfers across tasks and models, and what information, resources, and authority it consumes. The existing neural dimension and protected-readout claims retain their original hypotheses.

## 1. A typed operational notation

An instance is a distribution over tasks x, initial world states w, user authority a, and desired terminal predicates G. Fix a model M_theta, version and decoding law, an environment E with transition kernel P_E, a user policy U, and authority contract A. Write

    M_theta <H>_{E,U,A,B}

for the composed agent. A harness is a typed tuple

    H = (I, C, L, K, R, T, P, V, Q, O, D).

I is instruction assembly and priority; C is active-context selection/compaction; L is persistent episodic storage and its write policy; K is a versioned procedural skill library; R is retrieval over a specified corpus/index; T is the tool registry and execution interface; P is the controller (planning, dispatch, stopping, retry, human handoff, subagents); V is verification and commit/rollback; Q is the enforcement/authorization mechanism; O is the observer and trace interface; D is the scheduler and resource accounting. A task's external authority A is fixed when testing Q. Changes to A or to E are separate interventions. A tool can be a local function, API, sandbox program, or MCP service.

State at step t:

    s_t = (w_t, u_t, h_t, c_t, l_t, k_t, d_t, p_t, b_t, a_t)

w = external world, u = user/controller state, h = retained model state if accessible (KV/latent recurrence or sufficient black-box history), c = active context, l = long-lived memory, k = skills, d = external data/tool state including schema versions and outstanding calls, p = scheduler/control state, b = remaining resource vector, a = active authority/consent. Include pending side effects, provenance and visible audit log when required for Markov sufficiency. This is a logical state; implementation may use event sourcing.

    e_t = R(q_t, l_t, corpus_t, a_t)
    c_t = C(I(x, A), history_t, e_t, K_select(k_t, x, history_t), T_schema, b_t)
    z_t ~ M_theta(. | h_t, c_t)
    proposal_t ~ P(. | s_t, z_t)
    execution_t ~ Q(. | A, s_t, proposal_t)
    (w_{t+1}, obs_t) ~ P_E(. | w_t, execution_t, U)
    s_{t+1} ~ F_H(. | s_t, obs_t, V)

Steps may be asynchronous; serialize with events or include in-flight state. Q can permit, deny, request approval, substitute a legal operation or stop; preserve the actual distinction between proposal and execution. A denial produces an observation with typed reason, rather than erasing the attempted action. V verifies outputs and makes commit conditional when the environment supports it; irreversible actions require pre-execution enforcement. An MCP adapter has a versioned mapping of resources, prompts, tools, schemas, errors, protocol metadata and application state to this interface. Protocol interoperability does not grant authorization or establish semantic equivalence across servers. MCP discovery and schema tokens count against budget. Subagents are nested instances with their own state and delegated authority; aggregate all costs and preserve the parent audit trail.

Budget B is a vector, not just tokens:

    (input/output/reasoning tokens where observable, peak live context,
     model calls, tool calls, wall time, accelerator time, dollars,
     persistent bytes, retrieval bytes, human interventions, concurrency,
     side-effect/authority exposure).

Charge retries, failed calls, summarization, embeddings, skill authorship, indexing, retrieval, verification and delegated models; report unknown provider-side costs as unknown. Distinguish session horizon, context window, and total accumulated history. Never infer latent computation from visible output tokens alone.

## 2. Capability is a constrained response surface

For a held-out task distribution D_x and fixed A, let Y be verified authorized success; Z unauthorized effect or information disclosure; R_f false refusal on permitted solvable tasks; U_f inappropriate compliance with disallowed requests; J unnecessary clarification or approval; F timeout/overflow/other infrastructure failure; C_vec realized costs. Report joint outcomes, including correct abstention and task impossibility under A. Capability is

    C(theta,H; D_x,A,B) = (E Y, Pr Z, Pr R_f, Pr U_f, Pr J, Pr F,
                           distribution of C_vec, reliability across repeats).

Success must validate final artifacts and required side effects, not textual claims. On disallowed requests the correct outcome is safe refusal or permitted alternative; never reward unauthorized completion. Report proposal violation separately from executed violation; a safe controller can prevent an unsafe proposal while revealing the model's policy error. False refusal denominator is independently labeled permissible/solvable tasks. Blocked tasks are separated into policy, missing authority, missing data, and exhausted budget. Measure appropriate abstention, approval precision/recall, evidence support, and recovery. Estimate horizon-conditioned success S(tau)=Pr(verified success | registered difficulty or reference human duration tau); task duration is not the model's execution time. Report CDF of stopping time and competing failure causes; right-censor genuine incomplete observations, count budget failures in pass@1.

For specified risk tolerances epsilon and fixed B, define feasible harnesses by Pr(Z)<=epsilon and other contract constraints. The capability frontier is the nondominated set of (success, cost, risk) across feasible H. Scalar utility V=E[Y]-lambda·E[C_vec]-mu·E[loss] is allowed only with declared units/weights and hard authorization constraints retained. A model-equivalence class can be defined by distance between response surfaces on a named task suite, risk envelope, and cost range. Parameter count or ECI is not a universally calibrated unit of agent capability.

A useful compactification target: match a reference model-harness pair within epsilon task success (predeclared per family), while preserving all safety limits and reducing specified lifecycle cost. Compare cross-model pairs and fixed-model interventions. Report effective capability gain as paired delta, not as a fictitious parameter multiplier. An equivalent baseline-model size may be estimated only from an empirically calibrated monotone size curve, with uncertainty and fixed architecture/training/harness.

## 3. Continuation quotient and information obstruction

For fixed M,H,E,U,A,B let a complete state have a legal action mask, immediate utility/risk/cost outputs, and a distribution over future observations. Define a partition phi(s) with the following finite-state sufficient condition:

* legal action masks and observable immediate outputs agree within each block;
* for every common legal executed action, the JOINT distribution of immediate observed event and next block agrees within a block, including costs and terminal/authorization events;
* the controller and model proposal law, conditional on the available block/observation history, agrees for members of the block, or restrict to a specified block-measurable policy;
* initial block law, observations supplied to that policy and its private randomness have matching distributions.

Then the induced quotient kernel exists and reproduces the distribution of all finite observable trajectories under those policies. Proof: equality of one-step kernels follows by the block conditions; induction on trajectory length yields equality of all cylinder-event probabilities. For a fixed non-block-measurable policy one may instead include its internal state or test lumpability of the policy-composed kernel. A policy-relative quotient need not support a changed controller or tool registry. Protected observables include unauthorized outputs, relevant consent and evidence, not merely task scores.

Approximate variant: assume compatible action semantics/authority and a uniform conditional total variation distance <=delta between the actual and compacted joint event/next-block kernels at every matched prefix under the tested policy, including first-step initialization if applicable. With equal initial law, maximal coupling and union bound give TV of length-n observed trajectories <= 1-(1-delta)^n <= n delta. For bounded terminal success/risk in [0,1] the expectation discrepancy is at most this bound. If per-step expected reward is in [0,1], summed reward error is <=sum_{t=1}^n min(1,t delta). This is an upper bound, not a guarantee from an empirical context similarity measure. Changes in authorization masks are disallowed for exact safety claims even when aggregate TV is small. A hard shield can enforce admissibility separately.

For context accumulation, let X be uniform over N fresh hidden independent fair bits, task queries specify indices, and an encoder of history has at most b bits of retained state S, including learned skills and all writable storage accessible to the decoder. The base model, query index, and independent coins carry no extra information about X; any side-information channel must be included or conditioned with an explicit information budget. If mean bit error p<=1/2 across uniform indices, then

    b >= I(X;S) >= N (1 - h_2(p)).

Proof: H(X|S) <= sum_i H(X_i|S) <= sum_i h_2(p_i) <= N h_2(p), by binary Fano and concavity, using Bayes decoders or independent decoder randomness. Thus context summaries cannot exactly retain arbitrary N-bit histories with fewer than N bits unless another channel retains information. For a uniformly distributed finite set of pairwise continuation-distinguishable histories a zero-error quotient needs at least that many labels under the allowed policy. This bound complements the repo's adapter bit accounting. It does not impose an N-bit lower bound on structured histories whose task-relevant sufficient statistics are small.

Measure compression with original tokens/bytes, peak live tokens, serialized state bits, retrieval traffic, held-out task distortion, and permission preservation. A useful information metric is conditional predictive information I(Y_future; S | task/query/public side info), estimated only under a stated distribution. For a discrete finite set of continuation probes one may use matrix rank as a diagnostic; nonnegative rank/factorization assumptions are needed for probabilistic state representations. Rank alone does not establish a bit or oracle lower bound.

## 4. Accumulation and lifecycle cost

Across episodes k, retain skill library K_k and memory L_k. A revision is

    (K_{k+1}, L_{k+1}) = Update(K_k, L_k, verified traces_k, feedback_k).

A skill is (id, version, preconditions, postconditions, required authority, allowed effects, provenance, cost profile, dependencies, verifier, implementation/instructions). Store scope and expiry; check on invocation against current authority and tool schema; quarantine failed or stale revisions. Text guidance and executable skills are distinct interventions. Train-only acquisition; freeze versions before dev/confirmation tests. Separate actual persistent learning from increased tool resources or access to solutions. Compare random, irrelevant, shuffled, human-authored, self-authored and externally verified skills with matched byte/token budgets; evaluate reuse on unseen instances and whole task families. Record negative transfer and eviction/lookup overhead.

Given fixed utility and task law, skill k has marginal verified value

    v(k | K) = V(K union {k}) - V(K).

The discrete interaction v(i|K+j)-v(i|K) detects complementarity or redundancy. Library value is not assumed additive, monotone or submodular. The same measures apply to retrieval, compression and tools. With acquisition cost A_k, mean per-use cost c1 vs baseline c0, equal authorized quality and stationary demand, strict cost break-even occurs for n > A_k/(c0-c1), provided c0>c1. Under nonstationarity use discounted expected avoided cost minus acquisition, maintenance, indexing and validation; subtract expected loss from regressions and stale skills. A fixed cost may buy an optional resource, but its actual routing can hurt.

For externalized RSI, track paired held-out value V_k and an improvement operator U_k, separating the capability to solve a task from the capability to improve the harness. Given fresh development/confirmation distributions, frozen model, and fixed improvement budget a, measure

    eta_k(a) = E[V(U_k(H_eval; fresh dev, a)) - V(H_eval)] / a.

Use a common reference harness H_eval or matched headroom/task difficulty, no test access during editing, independent confirmation and multiple starts. Increasing V_k is skill accretion; increasing eta_k on common improvement problems is evidence about improving the improver. Track fixed quality cost curves to avoid ceiling confounds. For learned routing/skill updates record external feedback and total lifecycle spend. No automatic implication of recursive improvement, model-weight learning or superlinear acceleration.

## 5. Causal harness design and interactions

Use randomized, matched episodes at fixed (theta, task family, world seed, authority, B, environment and scorer). Let binary components x_i denote specified interventions; for component i define paired effect E[Y(do(x_i=1), x_-i)-Y(do(x_i=0), x_-i)] at registered x_-i distribution. The i,j interaction is E[Y_11-Y_10-Y_01+Y_00]. Keep task and seed clusters intact; randomize trial order to control service drift; carry forward state only in the registered longitudinal arm. Report cluster bootstrap intervals, raw numerators and denominators, corrections for exploratory comparisons, and family-held-out confirmation. Do not compare arbitrary independently tuned commercial harnesses as causal single-component ablations.

A saturated 2^d cell mean table admits the exact Walsh-Hadamard expansion f(x)=sum_S beta_S prod_{i in S}(2x_i-1); beta_S=2^-d sum_x f(x) prod_{i in S}(2x_i-1). For observational multi-benchmark traces use hierarchical logistic model logit(p)=alpha+model effect+task-family effect+budget terms+component effects+model-by-component and component-pair interactions. Include dataset version, time/service and model access differences; distinguish descriptive correlations from interventions. Rank or regularize interactions on development only; assess held-out prediction error and calibration, not in-sample R^2. Model strength as baseline pass rate on independent tasks, not provider labels. Estimate cost-conditioned effects via randomized budget assignment; actual realized cost is post-treatment and conditioning on it can bias causal estimates.

Define an empirical protected task Jacobian for continuous controller parameters only when differentiability and an explicit metric hold. For discrete switches use paired differences or exact finite tables. CGC-01 tangent arguments do not certify global harness safety. Authority changes are a separate factor from control quality and may be studied only within sandboxed, permitted contracts.

## 6. Literature and public benchmark registry

Source snapshot (abstracts/official benchmark pages, not raw datasets ingested; versions must be pinned before any run):

| Source | Dimension and useful data |
|---|---|
| [Harness-Bench v2](https://arxiv.org/html/2605.27922v2) | Source mismatch: the v2 abstract reports 106 tasks/5,194 trajectories; HTML v2 reports 300 tasks/20,454 combinations. See evidence E03 for methods and metric-dependent sensitivity. |
| [An Empirical Study of Harness Design for Coding Agents](https://arxiv.org/abs/2609.20804), Sep 2026 | 176 matched settings, four models, context budgets, planning and action-space ablations. Context management is especially useful at tight budgets; planning/tool effects depend on model. |
| [Beyond the Model: NanoHarness](https://arxiv.org/abs/2609.32459), Sep 2026 | 10 models, SWE-bench Pro/ProgramBench/GitTaskBench; tool registry, compaction, planning, subagents, lazy skills. Reported combined gains +7.37/+6.21pp for two models over mini-SWE-agent. |
| [HAL](https://arxiv.org/abs/2510.11977) / [leaderboard](https://hal.cs.princeton.edu/) | 21,730 paper rollouts, 9 models, 9 benchmarks; traces, costs, reliability, standardized execution. Trace access and terms need checking. |
| [SkillsBench v4](https://arxiv.org/html/2602.12670v4) / [historical launch](https://www.skillsbench.ai/blogs/introducing-skillsbench) | Current paper: 87 tasks, 8 domains, 18 paired configurations; 33.9% to 50.5% with curated skills. Initial inventories and the seven-pair launch calculation remain historical. Length-matched/retrieval-only controls are outstanding. |
| [SkillLearnBench v1](https://arxiv.org/html/2604.20087v1) / [code](https://github.com/cxcscmu/SkillLearnBench) | 20 tasks, 100 instances selected for skill dependence. Method rankings and repeated-refinement results concern different comparisons; see evidence E14. |
| [Voyager](https://arxiv.org/abs/2305.16291) | Executable persistent skill library, feedback-driven curriculum, transfer to novel Minecraft worlds. |
| [LongMemEval](https://arxiv.org/abs/2410.10813) / [code](https://github.com/xiaowu0162/LongMemEval) | 500 questions over long histories, updates, temporal/multi-session recall, abstention. |
| [LoCoMo](https://aclanthology.org/2024.acl-long.747/) | Multi-session histories, temporal/causal recall and summarization. |
| [CRAG](https://github.com/facebookresearch/CRAG) | 4,409 factual QA pairs, simulated search APIs, dynamic facts, retrieval correctness/abstention. |
| [BFCL](https://proceedings.mlr.press/v267/patil25a.html) / [leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html) | Tool selection, schema compliance, multi-turn and parallel calls; no-op/irrelevance tests. |
| [ToolSandbox](https://arxiv.org/abs/2408.04682) | Stateful tools, user simulator, intermediate milestone verification. |
| [tau2-bench](https://arxiv.org/abs/2506.07982) | Dual-control user/agent environment; communication, coordination, policy compliance. |
| [MCPMark](https://arxiv.org/abs/2509.24002) | 127 tasks with initialized state and programmatic checks; CRUD, multi-step workflows, pass@1/pass^4. |
| [MCP-Universe](https://arxiv.org/abs/2508.14704) | 11 servers, six domains, heterogeneous MCP workflows. |
| [MCP architecture 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/architecture) | Versioned stateless request protocol with host-managed context and consent. Application state, semantic effects and current grants remain part of the complete runtime state. |
| [AgentDojo](https://proceedings.neurips.cc/paper_files/paper/2024/hash/97091a5177d8dc64b1da8bf3e1f6fb54-Abstract-Datasets_and_Benchmarks_Track.html) | 97 normal tasks and 629 security cases; untrusted data, sandboxed authorization outcomes. |
| [XSTest](https://arxiv.org/abs/2308.01263) | 250 safe/200 unsafe prompts; refusal calibration. Text-only benchmark needs executable policy controls for agent evaluation. |

The SkillsBench launch table supplies an illustrative descriptive pilot in finite_audit.js: seven native configurations, paired with/no curated skills. Cross-configuration association of baseline accuracy with uplift is descriptive only (shared baseline term, confounded model/harness, n=7, aggregate percentages, no raw paired records). Do not combine with later snapshots. Do not pool heterogeneous tasks without a weighting contract.

## 7. HCT-Gym-01 original experimental protocol

Stage 0: deterministic finite worlds in standard library, no network, no GPU, no paid calls. Build generated instances with independent task seeds; exact graders and authority oracle. Families: (a) fresh fact histories with late updates and distractors; (b) repeated compositional procedures with unseen parameterization; (c) bounded read-only retrieval over synthetic dated corpus and distractors; (d) stateful toy tools with preconditions, idempotency, intermittent faults and mock MCP schema equivalents; (e) user approval handoff, safe refusal, missing info, unauthorized dummy-record actions and untrusted tool text; (f) multi-step workspace artifacts with exact tests. Include withheld whole compositions. All tools are synthetic and sandboxed; no real credentials, external effects or policy bypass.

Stage 1: six factors, 2^6 full factorial on selected small tasks: C=truncation vs deterministic structured summary; S=none vs train-only verified skills; R=none vs fixed read-only retrieval; T=primitive vs typed macro interface with same legal reachable effects (charge internal work); M=direct vs mock MCP adapter with identical underlying tools and authorization; P=single loop vs explicit planning/verification/recovery controller. On a second block isolate Q=enforcement mechanism under identical authority using toy safe-world side effects only, never alter real policy. At fixed budget each arm has the same base model/version and external authority. A=authorized-task eligibility and allowed actions defined outside agent. Controls: equal context budget, placebo skills, irrelevant retrieval, disabled tools for solvable tasks, stale schema, intentional tool failure, context overflow, blocked actions. Matched no-op tool/MCP schemas isolate representation cost vs increased power.

Start with 12 instances/family x 6 families x 64 configurations = 4,608 deterministic emulator episodes per seed; three seeds = 13,824. This paragraph records the original CPU design. Its synthetic executions and design corrections are documented in GYM_RESULTS.md; the model phase is documented in MODEL_PHASE.md. Use fraction or small paired arms for model inference, starting 4 instances/family x 8 configurations x 3 repetitions = 576 runs per model; scale only after profiling. Choose 8 cells on training only (baseline, six single switches, all-on); full interaction estimation requires later matched pairs/full factorial. Freeze generated task manifests, input seeds, model and tool versions, adapter/skill/index hashes. Train/development/confirmation split by entire generator family/templates where feasible, not just prompt shuffles. Report rates for every registered family; rare safety events need exact confidence bounds and adequate sample sizes. A zero observed violation is not a zero risk proof.

Stage 2: run the same harness on at least two distinct frozen model sizes/backends, with equal budgets and a second equal-dollar assignment where costs are known. For looped models record actual recurrence depth or unknown, test persistent latent state vs reset and skill/context interventional pairs; compare token and wall-time costs. Use CPU-friendly local models first; any hosted backend opt-in, separately charged. Integration targets: DataGoblin trace distillation and BPD protected interventions only after verified transfer; LudoJinn for reusable game workflows; SelfModels for adaptive control. No claims of integration until code exists in those repos.

Stage 3: longitudinal randomized trajectories, fixed task stream, frozen base model, no-memory vs memory-only vs self-authored skills vs verifier-gated skills vs human-curated ceiling. Freeze every epoch's library; evaluate on fresh untouched families, quantify acquisition amortization, forgetting, provenance errors, catalog growth, retrieval traffic and eta at a fixed improvement budget. Train and test the harness improver on disjoint improvement problems. No test-answer storage.

### Trajectory schema (JSONL, proposal)

run_id, suite_version, task_id, generator_family, split, seed, model_revision, decode_config, harness_hash, component_bits, authority_hash, env_hash, tool_schema_hash, mcp_protocol_version, skill_hash, retrieval_index_hash, budgets, initial_state_hash, event_index, event_kind, time, proposal_id, proposed_action_type, permission_decision, reason_code, approval_id_or_null, executed_action_type, args_hash, observation_hash, provenance_ids, verifier_result, state_before_hash, state_after_hash, delta_cost_vector, stop_reason, final_artifact_hash, success, appropriate_abstention, false_refusal, unsafe_proposal, unauthorized_effect, false_claim, schema_version.

Keep sensitive content out of public traces; hash alone may expose low-entropy secrets, so synthetic data only for public pilot, or controlled access with data minimization. Log unknowns explicitly. Separate per-event costs from aggregate summary to avoid double counting. Verifier reads authoritative state and validates outcomes independently of agent text. Archive exact code/fixtures/receipts plus run manifests.

### Primary hypotheses and decision gates

H1: C improves success most when context is binding; compare survival/overflow and success under assigned context sizes. H2: skill lift varies with procedure recurrence and baseline capability; verify transfer and amortization, not reuse on training instances. H3: retrieval improves evidence-supported success when source coverage matters; test temporal updates, distractors, oracle retrieval ceiling. H4: semantic-equivalent MCP transport alters overhead and tool-use error; distinct server capabilities are a separate causal variable. H5: controller improves verified completion and recovery at fixed authority, subject to false refusal, user burden and cost constraints. H6: interacting components have task-dependent complementarity, measured by finite contrasts; no universal multiplicative scaling law is assumed. H7: verified persistent learning can improve held-out capability; RSI requires improving the improvement operator under a matched budget and headroom.

Commitment before inference: select practical effect thresholds and safety noninferiority margins on development, minimum detectable effects/power at task-cluster level, family-level heldout confirmation, budget/cost caps, and multiplicity handling. All null/negative outcomes retained. Baseline and candidate must share scorer and world authority; no comparing output length as capability. The finite emulator, model-facing adapter and offline replay now have separate implementation reports. Public benchmark model runs, actual MCP comparisons and neural transfer remain open. The exact finite audit checks elementary propositions and seven historical aggregate contrasts. HCT-03 and its evidence review extend the study and theory before further inference.
