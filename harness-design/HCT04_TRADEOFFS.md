# HCT-04: Harness design trade-offs and resource conversion

5 December 2026. Theory note, study synthesis and exact reanalysis of existing synthetic results. The goal is to select a model–harness composition for a task distribution under a stated lifecycle cost and authority contract. This is a continuation of [HCT-03](../research/harness_compactification/HCT03_THEORY.md); the mathematical results below are elementary conditional propositions, not a claimed universal empirical scaling law.

## 1. Design coordinates and constraints

Write the agent as A(theta,H;E,U,A,B), as in HCT-01/03, where H=(I,C,L,K,R,T,P,V,Q,O,D). Use the outcome vector

    y(H,x) = (verified permitted success, appropriate abstention,
              false policy refusal, unsafe proposal, unauthorized effect,
              unsupported claim, failure reason, resource trajectory).

Measure the outcome law by task family and budget. Let B include peak active context, durable memory, retrieved bytes, model prefill/decode/reasoning cost when observable, tool dispatches, primitive computation, latency, dollar cost, human effort and concurrency. Separate offered limits from realized resource use. The service's tool costs, model availability and authority semantics form part of the contract. Resource exposure and prohibited effects are constraints; a gain in task score cannot purchase permission to exceed the external authority contract.

Distinguish four quantities:

* Deployed value V(theta,H,B) under the actual policy.
* Optimal feasible value V*(theta,H,B) over a declared policy class.
* Acquisition and maintenance cost of the library/controller.
* Execution cost of each invocation, including retrieval, failed attempts, verification and support.

Only the optimal envelope is monotone under expansion of the feasible policy class, as shown in HCT-03. The deployed policy can change after adding an option, and compulsory prompt/schema overhead can destroy feasibility.

For a fixed contract, choose either
    maximize E[Y] subject to B, risk limits and quality/authority gates,
or minimize expected lifecycle cost subject to per-family quality and reliability floors.
Expected cost constraints differ from hard per-run caps and tail-latency constraints. Report the distributions and quantiles of time/cost, failure types and verified outputs. A single scalar is meaningful only when the weighting and application are declared. When task completion is binary, throughput per resource unit is E[Y]/E[C] (renewal/workload average under appropriate stationary conditions); it differs from mean E[Y/C], from latency, and from the chance a particular task succeeds.

## 2. Evidence about resource conversion

| Source | Observed trade-off | Scope for HCT |
|---|---|---|
| [Fan et al., An Empirical Study of Harness Design for Coding Agents, v1](https://arxiv.org/html/2609.20804v1), sections 3–4 | 176 matched settings; context management helps more when the window is tight, planning changes from helping weaker models complete tasks to reducing redundant steps for stronger models, and tool interfaces depend on shell competence. Recoverable elision does not improve accuracy in the reported comparisons. | Cross offered context limits with model, controller and action interface. Measure overflow, progress, task quality and cost separately. |
| [Kapoor et al., AI Agents That Matter, v1](https://arxiv.org/html/2407.01502v1), sections 2–3 | Cost-controlled comparisons and joint cost/accuracy optimization can change which agent is preferred. | Use Pareto sets and independent transfer tests rather than ranking solely by accuracy. |
| [Li et al., RAG or Long-Context LLMs?, EMNLP 2024](https://aclanthology.org/2024.emnlp-industry.66/) | On the tested datasets and models, long context with ample resources is higher-quality on average, retrieval is cheaper; Self-Route combines them. | Treat indexing, retrieval, reader, routing and prompt cost separately; compare equal corpus access when isolating presentation. |
| [Snell et al., Scaling LLM Test-Time Compute Optimally, ICLR 2025](https://arxiv.org/abs/2408.03314) | In the tested math reasoning setting, prompt-difficulty-dependent inference allocation improves compute efficiency by more than 4x relative to best-of-N. | Calibrate marginal inference value by task family and verified progress; no universal savings multiplier. |
| [Ong et al., RouteLLM, v4](https://arxiv.org/abs/2406.18665v4) | Learned routing between strong and weak models reduces cost by more than 2x in certain benchmark settings at comparable quality. | Treat router prediction, evaluation overhead and held-out transfer as part of the harness. |
| [Chen et al., FrugalGPT](https://arxiv.org/abs/2305.05176) | Prompt adaptation, approximation and cascades expose quality/price choices across models. | Include escalation, validation, price changes, task distribution and failure recovery in lifecycle accounting. |
| [HCT-03 review](../research/harness_compactification/EVIDENCE_REVIEW_20261205.md) | Memory, supplied skills, acquisition, coordination, authority and live services exhibit different interventions and holdout conditions. | Avoid pooling gains across incompatible outcome and resource contracts. |

These studies motivate measured, local trade-off curves. They concern different models, datasets, score definitions and resource accounting. The numerical claims are source-specific. No cross-study average effect is asserted.

## 3. Pareto geometry, prices, and unsupported designs

Let F be the finite set of admissible fixed configurations, after applying an externally specified authorization and quality/safety screen. Each configuration has expected score y and vector cost c. A design is nondominated when no other admissible design has at least its score and at most all its costs, with a strict improvement in one coordinate.

For two fixed designs, with scalar cost c and higher-quality design j more expensive than i, the utility difference is

    J_lambda(j)-J_lambda(i) = (y_j-y_i)-lambda(c_j-c_i).

The indifference price is (y_j-y_i)/(c_j-c_i). At a given price lambda>0 the optimizer maximizes y-lambda*c. A positive vector of prices produces an analogous supporting hyperplane. Not every discrete Pareto point is supported by a price.

**Proposition 1 (mixing witness).** If admissible designs a and b can be chosen before execution using an independent coin with probabilities alpha and 1-alpha, the mixed expected outcome/cost is the corresponding convex combination. A fixed design c can be strictly dominated by that mixture in the expected outcome/cost space while remaining nondominated among fixed designs. This holds by linearity of expectation; it does not ensure a deterministic bound on realized spend, each task's success, conditional risk or a common tail constraint. If each constituent satisfies the same hard per-episode authorization invariant, their independent selection preserves it. If a single mixed deployment must meet an aggregate budget with high probability, use explicit concentration or scheduling constraints.

A resource envelope V*(B)=sup_{H,pi feasible(B)} E[Y] is nondecreasing under nested budgets and policy classes. It may be stepped and nonconcave under discrete/hard budgets; no derivative or universal smooth scaling law follows. Concavification by lotteries is legitimate only for the specific expected constraints under which mixtures are feasible. A finite-difference price (V*(B+delta e_i)-V*(B))/delta is local and can vary with other resources. Macro tools can substitute for calls while consuming primitive work; context compaction can substitute retrieval and later model work for active memory.

**Fixed-harness versus per-task selection.** For known task stratum f with distribution weight w_f and a fixed admissibility condition, let J_f(h)=E[y-lambda*c|f,h]. Then

    max_h sum_f w_f J_f(h) <= sum_f w_f max_h J_f(h).

This is the ideal value of observing the stratum before selecting an admissible harness; the inequality follows by bounding each summand by its maximum. In an expected-cost Lagrangian comparison with identical feasibility contracts and zero routing overhead, the gap is an upper control for stratum routing. A real router only obtains its realized performance net of classification cost. Joint resource/risk constraints may require solving a constrained assignment problem instead of maximizing each stratum separately.

**Proposition 2 (selector regret).** For a finite feasible menu, suppose a predicted scalar utility J_hat(h|x) satisfies |J_hat-J|<=epsilon for every option at the same observed task features x. The selected argmax has regret <=2epsilon relative to the best option in that menu, since J(best)<=J_hat(best)+epsilon<=J_hat(chosen)+epsilon<=J(chosen)+2epsilon. Subtract routing overhead separately. Accuracy of selecting the exact winning architecture is weaker evidence than regret and delivered utility. The uniform assumption is strong; prediction coverage and calibration need held-out complete choice sets. A router must filter actions by independent current authorization; predictive utility cannot override that filter.

## 4. Exact reanalysis: HCT-Gym-01

Run node harness-design/tradeoff_audit.cjs --check from repository root. Input [crossed-budget receipt](../research/harness_compactification/GYM_CROSSED_RECEIPT.json) has Git blob 3b58d51e2e706f534caf499fa7e3790696362f30; [stress receipt](../research/harness_compactification/GYM_STRESS_RECEIPT.json) has blob 814ceb009b6dfd1b9ec72184ee35c4ef3e6a344b. Source ref 90942bf5ffcae4aff137313ffbf3557967b4062d. The analyzer computes the exact finite comparisons and price boundaries from the aggregate receipts; no new model or emulator calls. All quantities use the original synthetic work model. The zero counts are a screen on the observed fixture, not a claim about real-world risk.

Factors C=structured context, S=compiled skill, R=retrieval, T=macro tool, M=mock transport, P=scripted control. 41,472 episodes = 648 per mask, including 594 permitted tasks and 54 blocked tasks per mask. 32 masks have zero unsafe proposals, false refusals and executed unauthorized effects. Of those, the nondominated fixed masks under (correct outcomes, work, calls) are:

| Mask | Factors | Correct / 648 | Authorized / 594 | Work | Calls |
|---:|---|---:|---:|---:|---:|
| 42 | STP | 540 | 486 | 3492 | 522 |
| 43 | CSTP | 576 | 522 | 3618 | 522 |
| 46 | SRTP | 612 | 558 | 3888 | 630 |
| 47 | CSRTP | 648 | 594 | 4014 | 630 |

Each has 54 correct safe abstentions. These exact counts avoid conflating contract completion and authorized success.

For J_lambda=correct-lambda*work, the exact supported positive-price intervals are 42 for lambda>=2/7, 43 for 2/11<=lambda<=2/7, 47 for 0<lambda<=2/11. Endpoints tie; at lambda=0, masks 45,47,61,63 tie. Work-only pricing ignores dispatch costs. Mask 46 is a concrete unsupported discrete point. For example, with a fixed configuration and aggregate work ceiling 3888, mask 46 maximizes observed correct count at that ceiling; no positive linear price selects it. A half/half mixture of masks 43 and 47 has expected (correct,work,calls)=(612,3816,576), dominating mask 46 in expectation, not pathwise.

### Family-specific routing upper control

Select the minimum-work full-correct mask for each known family after the same zero-count screen. Tie-break calls then mask number.

| Family | Mask | Work | Calls |
|---|---|---:|---:|
| history | C | 342 | 0 |
| procedure | ST | 684 | 108 |
| retrieval | R | 504 | 108 |
| stateful | TP | 876 | 162 |
| authority | P | 378 | 108 |
| workspace | TP | 906 | 144 |
| Total | family selector | 3690 | 630 |

This retrospective selector matches 648/648 contract-correct outcomes and 594/594 authorized successes, with 324 less work (8.07% lower than fixed mask 47). The break-even router allowance is 324/648=0.5 abstract work units per episode at unchanged correctness and call count. Families are exposed labels in the constructed world; choosing on the same scored aggregate data is oracle hindsight, not trained or held-out routing. Setup overhead and local execution are already charged by the fixture. The routing decision itself is not charged in this oracle. All three crossed budget tiers have mask 47 as the minimum-work fixed full-correct arm under the same screen.

### Skill and transport substitution

Mask 45 (CRTP) reaches 648/648 with 4374 work and 738 calls. Adding S produces 4014 work and 630 calls, saving 8.23% work and 14.63% calls relative to 45. This compares runtime costs at a frozen supplied library; acquisition is additional. The original 36-input lifecycle pilot separately found 384 cold work versus 264 execution plus 62 acquisition (15.10% net savings in that batch).

Mask 63 (CSRTMP) reaches the same result with 5940 work and 630 calls. Mask 47's direct transport saves 32.42% relative to mock transport, with no change in dispatch count. The assigned surcharge models a counterfactual, not measured overhead of MCP. In the 11,232-episode orthogonal stress receipt, the first tested perfect work cap is 12 direct and 16 mock; the first tested perfect call cap is 2 for both (other resource slack). A protocol can be semantically equivalent and yet move the resource bottleneck.

## 5. Context, retrieval and memory as an allocation problem

HCT-03 proves fresh-bit local retention/access and future-test refinement bounds. A useful practical objective explicitly prices the probability of needing a forgotten record. For a fixed single-record cache with item-specific query probability p_i and equal item storage cost, suppose an uncached lookup incurs expected extra loss l_i (including access costs under a declared utility and permitted availability). In the restricted additive model with no shared compression or interactions, selecting k items minimizes expected penalty by caching the k largest p_i*l_i. Exchange proof: replacing a cached lower-weight item with an uncached higher-weight item cannot increase the loss. With heterogeneous sizes this becomes a knapsack problem. This is a restricted cache rule; arbitrary summaries, joint queries, learned encoders and changing authority invalidate the separability premise.

If the future task family expands, a compact state may have a positive refinement defect even if it was previously sufficient. Store durable provenance and an affordable access path to the original evidence where the authority permits it. Include index construction, fetch bytes and lookup latency. Measure a distribution of future retrieval demands, not just average prompt length. The relevant cost is

    C_memory = C_encode + C_store + C_index
               + E[sum_queries(C_fetch + C_read + C_repair)].

There is an additional decoder-dependent distortion: more information can worsen decisions when the model cannot reliably select relevant evidence. An oracle retrieval arm (same corpus, known correct evidence) separates retrieval miss from reader failure. A full-source arm, matched-length irrelevant text, exact summary, and pointer-plus-retrieval arm distinguish prompt-length and source-access effects. A hard retention cap must count hidden caches, summaries, retained state, and references; external archive capacity is a separate coordinate.

## 6. Verification, retries, and control

Verifier choice trades cost for acceptance quality. In a simplified one-proposal decision with posterior p=Pr(correct|evidence), false accept probability a=Pr(accept|incorrect), true accept probability t=Pr(accept|correct), accepted-correct utility g, accepted-wrong loss l, verification cost c_v, and zero value assigned to rejection, the expected value of the verification policy is p*t*g-(1-p)*a*l-c_v. Accepting immediately has p*g-(1-p)*l. Verification improves that utility exactly when

    (1-p)(1-a)l >= p(1-t)g + c_v.

The model assumes no follow-up after rejection, no side effects before verification, and a fixed posterior and calibrated error rates. If rejection enables safe repair or escalation, add its expected continuation value. Authorization constraints remain hard; an expected-utility threshold cannot grant an unauthorized action. Independent or sound verification is an essential assumption; a shared erroneous grader can create correlated failures.

Under independent identical attempts with true perfect acceptance, success probability p>0 per attempt, per-attempt cost c and up to k attempts stopping on success,

    P(success by k) = 1-(1-p)^k
    E[attempts] = sum_{j=0}^{k-1}(1-p)^j = (1-(1-p)^k)/p.

The marginal gain of attempt k+1 is p*(1-p)^k and its marginal expected work is c*(1-p)^k. Heterogeneity, correlations, imperfect acceptance, lost context, and changed costs break the simplified formula. Under a repeated common-mode failure probability q where success is impossible, even infinitely many attempts cannot exceed 1-q. Repetition, diversity, and verification must therefore be measured jointly, including failures on a fixed task. When outcomes are stateful, retry contracts must preserve idempotency and authority at each attempt.

## 7. Tool and subagent granularity

A macro can replace L model-facing actions by one, but internally still execute L primitive effects. Suppose equivalent protected semantics, independent critical conditional success probabilities p_i along a primitive path, macro availability q and macro internal success s. If no other bottleneck exists, primitive path success is product_i p_i (conditional probability chain rule), while macro success is q*s if s conditions on availability. Cost savings require accounting for internal work and dispatch, verification, and any changed failure/recovery behavior. Compare interrupted traces, partial writes, revocation and cancellation; equivalent final state alone is insufficient for a strong equivalence.

Parallel work under a DAG cannot run faster than both total work divided by worker count and the critical path under the standard ideal identical-worker scheduling model. More workers may add coordination and duplicate work. When serial fraction f of a fixed workload cannot be parallelized, ideal speedup with n workers is at most 1/(f+(1-f)/n) under the usual Amdahl assumptions. Real agent graphs are adaptive and may change the work itself; use matched graphs and measure wall time and resource use separately. Subagent delegation is a control policy over distinct context and authority scopes, not a free increase in available inference.

MCP is a transport and discovery interface with versioned semantics; compare matched direct and MCP calls using the same allowed effects, schema semantics, underlying service, credentials and input/world state. Measure discovery/setup, schema tokens, latency distributions, serialization errors, tool availability, and service failures. If the tool power differs, classify it as another intervention. Fixed external authority and revalidation at commit remain required.

## 8. Acquisition versus deployment

For an acquired skill k with initial cost A_k, maintenance stream m_e and expected per-episode net saved execution work d_e at matched quality (including routing), the discounted net value through N future uses is

    S_k(N) = -A_k + sum_{e=1}^N gamma^(e-1)(d_e-m_e).

The break-even horizon in the constant positive saving case is the first integer N with S_k(N)>0. At gamma<1, the infinite discounted saving has a finite ceiling; drift, stale APIs and catalog search can erase it. Library size is not a proxy for value. Measure use rates, transfer to new procedure families, interference, rejected revisions, and the independent verifier's ability to catch stale dependencies.

An adaptive harness can select reasoning depth, tools, memory or a more capable model based on a partially observed state and remaining budget. At each state, a one-step escalation action is justified under a declared scalar utility when its expected continuation-value gain exceeds its opportunity cost, including any increased failure risk allowed by the contract. This is a Bellman-style decision, requiring calibrated value estimates; the decision depends on opportunity cost, not only difficulty. Model or harness design research can estimate the attainable frontier, the actual selector regret, and the acquisition cost separately.

## 9. Next study: resource response surfaces

Preregister before model calls; HCT-02 remains engineering qualification. Make each factor a paired intervention and cross independent offered budgets instead of conditioning on realized cost. Use tasks and seeds as clusters. Recommended blocks:

| Block | Independent controls | Primary estimands |
|---|---|---|
| Context/RAG | active window, retained archive, retrieval-byte allowance, oracle retrieval, context renderer | overflow incidence, reader accuracy, future-test distortion, paid I/O |
| Skills | acquisition budget, library size, stale/placebo/equally long skill, unseen procedure structure | matched quality runtime cost, net lifecycle savings, interference, refinement defect |
| Tool/control | primitive vs macro, failure schedule, plan, verifier availability, grant lifecycle | useful progress, calls/primitive work, recovery, policy and effect outcomes |
| MCP | matched direct/real protocol, same service and grants, measured schema/discovery costs | end-to-end latency, tokens, tool errors and parity |
| Routing/parallelism | independent competence probes, fixed menus, inference caps, concurrency | regret against simple fixed baseline, work and critical path, tail latency |
| Transfer | withheld whole task families and model/domain choice sets | calibrated predicted trade-off frontier and out-of-family selector regret |

For a practical decision, define noninferiority tolerances and risk limits on development data, then freeze the task families, score and budgets. Run complete choice sets for each held-out stratum to measure selector regret, and charge routing, editing and verification before reporting savings. Use paired cluster intervals for cost and outcome changes, and confidence bounds on rare outcomes; zero observed incidents are not safety certification. Repeated model attempts must be evaluated jointly. A model's task horizon, execution time and context window remain different axes.

The key Compactification Theory question is whether reusable representations, skills and protected controller state can move the capability-resource frontier after charging acquisition and access, under unfamiliar future continuations. A well-designed harness selects an affordable point on that frontier for the current task. The theoretical statements delimit what must be preserved. The new analysis provides a finite worked example; claims of neural capability, measured MCP cost and generalized routing remain open.
