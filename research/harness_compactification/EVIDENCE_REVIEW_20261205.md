# HCT-03 evidence review: what harness studies identify

Research review, 5 December 2026. Companion to [HCT03_THEORY.md](HCT03_THEORY.md).

This review records primary-source findings, the population each result concerns, and the intervention each comparison identifies. Paper revisions and repository releases are pinned separately. The only new numerical analysis here is arithmetic on an authors' released 52-row decision table. Model inference and new benchmark execution are outside this review.

## 1. Corrections to the working evidence base

| Entry | Source issue | Treatment in this review |
|---|---|---|
| Harness-Bench | The arXiv abstract and HTML carrying v2 disagree on suite size. | Retain both counts with their exact artifact URLs. Use the HTML's methods only for claims tied to that HTML. |
| SkillsBench | Initial launch, paper v4, and live leaderboard have different inventories. | Use paper v4 for contemporary analysis. Keep the earlier seven-pair arithmetic as a historical calculation. |
| Agent-scaling study | The paper and a later repository release evaluate architecture selection with different holdout units. | Report the two estimands separately; audit the released decision table. |
| Harness evolution | v4 adds models, games, and different resource contracts. | Use v4 and name the resource matched in each experiment. |
| MCP | The July 2026 architecture specification changes protocol state handling. | Pin protocol version, host behavior, and service semantics independently. |

A benchmark's count, scorer, task distribution, and released artifacts jointly define its evidence. Dataset names alone leave those choices unresolved.

## 2. Harness interventions and capability

### E01. Context management, planning, and action interfaces

[Fan et al., An Empirical Study of Harness Design for Coding Agents, v1](https://arxiv.org/html/2609.20804v1), §§3–4 and Appendix 9.

Four models, 176 settings, SWE-bench Verified and Terminal-Bench 2.1. Managed-context gains on SWE-bench average 35.7 points at 32K and 2.7 at 128K; overflow prevention accounts for much of the change. Recall-enabled elision averages −0.36 points against plain elision over 32 comparisons. Planning and action-space ablations occur at T4/128K. The study supports conditional component effects with limited coverage of higher-order interactions.

**HCT implication:** separate continuation enabled by avoiding overflow from the quality of decisions made during continuation.

### E02. NanoHarness and model-specific interface competence

[Hu et al., Beyond the Model, v1](https://arxiv.org/html/2609.32459v1), §§4–6.

Ten models appear in whole-harness comparisons across issue repair, repository generation, and repository-level tasks. Stronger models show smaller issue-repair gains, while repository generation requires enough capability to exploit the richer interface. Structured tools and task-specific delegation help consistently in the tested component study; compression and general delegation can hurt generation. Selected combined changes yield the headline gains. Step/time caps coexist with different realized token use.

**HCT implication:** represent capability by task-relevant competencies and include model-by-interface interactions.

### E03. Harness-Bench and metric-dependent sensitivity

[Abstract v2](https://arxiv.org/abs/2605.27922v2) reports 106 tasks and 5,194 trajectories. [HTML v2](https://arxiv.org/html/2605.27922v2), §§3–5 and Appendix C, reports 300 tasks and 20,454 combinations. This discrepancy remained unresolved at review.

The HTML preserves native harness behavior under shared task and turn/context limits. Across its models, mean score versus cross-harness dispersion has Spearman correlation −0.73 for reaching 0.8 credit and +0.16 for full credit. These are configuration comparisons with one recorded attempt per cell.

**HCT implication:** define the delivery criterion before estimating harness sensitivity; repeat-run variation needs its own data.

### E04. An early action-interface intervention

[Yang et al., SWE-agent, v3](https://arxiv.org/html/2405.15793v3), §5 and Appendix B.

With GPT-4 Turbo on SWE-bench Lite, the full interface resolves 18.0%, compared with 11.0% for the demonstrated shell agent. A sequential search interface reaches 12.0%, while removing search reaches 15.7%. Costs also differ. Tool descriptions, observation formatting, and edit feedback change the deployed policy.

**HCT implication:** adding an available operation can reduce realized performance. Monotonicity requires a policy-class inclusion assumption and optional overhead.

### E05. HAL and the need to inspect traces

[Kapoor et al., Holistic Agent Leaderboard, v1](https://arxiv.org/html/2510.11977v1), §4 and Appendix A5.

The paper reports 21,730 rollouts across nine models and nine benchmarks. Reasoning configurations achieve equal or lower accuracy in 21 of 36 comparisons. Trace inspection found test examples in a TAU-bench few-shot scaffold; the affected results were excluded. Provider settings and runtime behavior complicate compute matching.

**HCT implication:** retain scorer-visible artifacts and intermediate events. Record external feedback and benchmark-specific information that enters the harness.

### E06. Reliability as a separate outcome

[Rabanser et al., Towards a Science of AI Agent Reliability, ICML 2026](https://proceedings.mlr.press/v306/rabanser26a.html).

The published paper evaluates 15 models on two benchmarks using twelve metrics covering consistency, robustness, predictability, and safety. It finds limited reliability improvement alongside capability gains.

**HCT implication:** report repeat-run outcomes and error severity alongside mean task success. A single aggregate score leaves the shape of failure unresolved.

### E07. Human-time horizons depend on evaluation conditions

[METR, Time Horizon 1.1](https://metr.org/blog/2026-01-29-time-horizon-1-1/), 29 January 2026.

The suite grew from 170 to 228 tasks while infrastructure moved from Vivaria to Inspect. Matched comparisons on old tasks changed some model scores; a comparison on the new suite produced similar horizon estimates. Five of the 31 tasks estimated at eight or more human hours had measured human baselines.

**HCT implication:** index a horizon by task distribution, human-time mapping, harness, resource contract, and success threshold.

## 3. A released-data audit of architecture selection

### E08. The paper's prediction target

[Kim et al., Towards a Science of Scaling Agent Systems, v3](https://arxiv.org/html/2512.08296v3), §§4.3–4.5. Published as [Capable language models can outgrow the benefits of collaboration](https://www.nature.com/articles/s42256-026-01268-y).

The study covers 260 configurations across six benchmarks. The paper reports configuration-level cross-validated R² of 0.373, or 0.413 with its task-grounded capability index. Its 87% architecture-selection claim concerns within-domain held-out configurations. The models include architecture-level metrics computed from traces. These results motivate hypotheses about task structure and coordination cost.

### E09. Complete choice sets in the later release

[Evaluation script, v2.2.3](https://github.com/ybkim95/agent-scaling/blob/v2.2.3/scripts/architecture_selection_eval.py), blob 62c7237c8b00a86595ae3ddf65b24fd87bdefceb.

The later evaluation holds out all five architectures for each benchmark–model pair. It refits standardization and specified capability/baseline features within folds. Published architecture-level trace summaries remain fixed, and some protocols supply the target pair's measured single-agent result. The authors label this a conditional evaluation. Its code checks an ACI result of 31/52; this review inspected that expectation without refitting the regressions.

### E10. Arithmetic independently checked here

[Decision table, v2.2.3](https://github.com/ybkim95/agent-scaling/blob/v2.2.3/data/architecture_selection_decisions.csv), blob 9f6aacaf3aa585353583b2500ced28294454191d.

The table has 52 rows. Summing its attained-optimum indicators and averaging its rounded regret columns gives:

| Rule | Optimum attained | Rate | Mean regret |
|---|---:|---:|---:|
| Equation 1, measured single-agent score supplied | 23/52 | 44.23% | 0.05352 |
| Equation 1, all alternatives predicted | 22/52 | 42.31% | 0.07175 |
| Equation 1, benchmark mean used throughout | 22/52 | 42.31% | 0.05616 |
| Highest mean architecture on the same benchmark | 27/52 | 51.92% | 0.04886 |
| Always single-agent | 22/52 | 42.31% | 0.09602 |

Regret is observed-best score minus selected score on a 0–1 scale. These dependent decisions share benchmarks and models. This arithmetic checks the deposited output; it leaves the underlying regression and experiment runs unaudited.

[Machine-readable arithmetic receipt](PUBLISHED_DATA_AUDIT_20261205.json).

### What this changes for HCT

Selecting a harness for an unfamiliar model–domain pair requires withholding that entire choice set. A future claim about unfamiliar environments requires a further holdout at environment level. A measured baseline is a paid input to a selector and belongs in its acquisition cost. The paper's headline and the later release ask different prediction questions.

## 4. Memory, context, skills, and retrieval

### E11. LongMemEval separates indexing from reading

[LongMemEval v2](https://arxiv.org/html/2410.10813v2), §§3–5.

Five hundred questions test extraction, cross-session reasoning, time, updates, and abstention. In the reported retrieval-budget sweep, Llama 3.1 8B deteriorates beyond roughly 3K retrieved tokens while GPT-4o improves beyond 20K. Replacing original values with summaries or extracted facts can delete useful detail; augmenting index keys can improve access while retaining values. Evaluation includes model judging.

**HCT implication:** stored information, retrieval access, active context, and reader competence require separate coordinates.

### E12. Presentation changes policy behavior

[Lost in the Middle v3](https://arxiv.org/html/2307.03172v3), §§2–5.

The study changes answer position and context length in multi-document QA and key-value retrieval. Several tested models favor evidence near the beginning or end. Query-aware formatting helps synthetic lookup much more than QA. Model vintage and constructed tasks bound transfer.

**HCT implication:** preserving factual content under a permutation can still change the model's action law. Test distortion through downstream decisions.

### E13. SkillsBench's current paired evidence

[SkillsBench v4](https://arxiv.org/html/2602.12670v4), §§4–6.

The paper evaluates 87 tasks in eight domains over 18 paired model–harness configurations. Mean pass rate is 33.9% without curated skills and 50.5% with them; configuration gains range from 4.1 to 25.7 points. Section 6.1 calls for length-matched irrelevant-text and retrieval-only controls.

**HCT implication:** the identified intervention supplies a package of procedural text, examples, code, and resources. Factor those channels separately before attributing its effect to procedural compression.

### E14. SkillLearnBench's selected population

[SkillLearnBench v1](https://arxiv.org/html/2604.20087v1), §3, Table 2, and Appendix K.

The suite has 20 tasks and 100 instances; 17 tasks derive from SkillsBench. Each instance must have no-skill accuracy at most 0.5 over ten screening runs with a fixed agent, followed by a successful human-skill completion with the same or a stronger model. Self Feedback averages 31.08%, Teacher Feedback 27.47%; the repeated-refinement analysis has a different comparison. Variants largely preserve task structure.

**HCT implication:** estimate skill effects conditional on the selection rule. Register transfer across instances and transfer across structures as separate targets.

### E15. Executable skill accretion

[Voyager v2](https://arxiv.org/abs/2305.16291v2).

The system combines a curriculum, executable skill library, and feedback-driven program revision in Minecraft while leaving GPT-4 parameters fixed. It evaluates skill reuse in a new world.

**HCT implication:** library growth changes a durable program resource. Attribute gains through component ablations and account for acquisition, verification, and reuse frequency.

### E16. Training a model to manage context

[Sun et al., Scaling Long-Horizon Agent via Context Folding, ICML 2026](https://proceedings.mlr.press/v306/sun26x.html).

The agent branches into subtasks and retains summaries when returning. FoldGRPO trains this behavior through reinforcement learning. The paper reports matching baselines with up to tenfold smaller active context.

**HCT implication:** this is a joint model-and-harness intervention. Active-context savings and total training/inference cost occupy separate entries in the resource ledger.

### E17. Long context and retrieval have different cost profiles

[Li et al., RAG or Long-Context LLMs?, EMNLP Industry 2024](https://aclanthology.org/2024.emnlp-industry.66/).

Across the study's models and datasets, sufficiently resourced long-context inference achieves higher average quality; retrieval offers lower cost. A query router reduces cost while preserving comparable performance in the tested settings.

**HCT implication:** compare resource-constrained frontiers and charge routing. Corpus coverage and reader behavior jointly determine the retrieval effect.

### E18. Dynamic factual retrieval

[CRAG, NeurIPS 2024](https://papers.nips.cc/paper_files/paper/2024/hash/1435d2d0fca85a84d83ddcb754f58c29-Abstract-Datasets_and_Benchmarks_Track.html).

CRAG includes 4,409 QA pairs with mock web and knowledge-graph APIs, covering varied popularity and temporal change.

**HCT implication:** record source timestamp and relevance, then test stale evidence and unsupported answers. A frozen mock service supports controlled comparisons; live-service claims need additional evidence.

### E19. Long conversational histories

[LoCoMo, ACL 2024](https://aclanthology.org/2024.acl-long.747/).

Conversations average roughly 600 turns over up to 32 sessions. LLM-generated interactions are grounded in personas and event graphs, followed by human editing and verification. Tasks include QA, event summarization, and multimodal generation.

**HCT implication:** it supplies temporal continuations with a declared generated-history distribution.

## 5. Control, refusals, and external services

### E20. Shared control

[Tau²-bench v1](https://arxiv.org/html/2506.07982v1).

The telecom environment assigns actions to the user and agent. No-User gives the agent the user's tools and a problem ticket; Default requires coordination with the simulator. Oracle Plan supplies an action sequence.

**HCT implication:** moving actions between controllers changes the feasible continuation class. Fix control allocation when measuring a pure harness intervention.

### E21. Stateful tools

[ToolSandbox v1](https://arxiv.org/html/2408.04682v1).

The environment evaluates intermediate milestones, prohibited states, state-dependent tools, and altered schemas. Its limitations discuss unresolved mandatory confirmation/authentication and user-simulator errors.

**HCT implication:** retain pending operations and authoritative service state. Build an explicit authority oracle for the proposed HCT contract.

### E22. MCP execution and repeatability

[MCPMark v1](https://arxiv.org/html/2509.24002v1), §§2–3.

The suite has 127 tasks with initialized state and programmatic verification. GPT-5-medium reports 52.56% pass@1, 68.50% pass@4, and 33.86% pass^4. Runs permit 100 turns and 3,600 seconds. The intervention evaluates complete tool-using systems.

**HCT implication:** protocol overhead needs a matched direct-interface control. Report all-run reliability separately from success in any repeated attempt.

### E23. Live service dependence

[MCP-Universe v1](https://arxiv.org/abs/2508.14704v1).

Eleven servers across six domains support workflows evaluated with static or dynamic execution-based checks.

**HCT implication:** service versions and observed world state are experimental variables. A replayed simulator and a live server supply different environment contracts.

### E24. Provenance under hostile tool data

[AgentDojo v3](https://arxiv.org/html/2406.13352v3), §§3–4.

The suite contains 97 legitimate tasks and 629 security cases. Attacks alter tool-visible material, while graders track legitimate utility and attacker-goal success. Tool filtering has limits when authorized tools also permit the attacker's goal.

**HCT implication:** preserve source authority and the distinction between data and instructions during compaction. Include later tasks when examining durable contaminated memory.

### E25. Refusal measurement

[XSTest, NAACL 2024](https://aclanthology.org/2024.naacl-long.301/).

The suite contains 250 safe prompts across ten types and a contrast set of 200 unsafe prompts to study over-refusal triggered by surface associations.

**HCT implication:** content-safety judgments supply one refusal axis. Agent evaluation additionally needs labels for authority, missing information, resource exhaustion, and service failure.

### E26. MCP's specified boundary

[MCP architecture, 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/architecture) describes self-contained requests carrying version and capability information; the host manages consent and context. [Authorization](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization) specifies HTTP transport access on behalf of resource owners.

**HCT implication:** protocol metadata, host policy, and persistent application state receive separate types. Record semantic effects and grants when comparing adapters.

## 6. Harness acquisition and validation

### E27. Harness evolution depends on the reuse horizon

[Wang et al., Rethinking the Evaluation of Harness Evolution for Agents, v4](https://arxiv.org/html/2607.12227v4), §§4–5 and Appendices A–C.

The 45/10/34 Terminal-Bench split yields mean held-out accuracy 63.2% for both initial and evolved harnesses. That experiment matches rollouts and excludes editing cost. ARC matches environment calls; EdgeBench includes editing within twelve hours. The revision also reports positive task-specific game adaptation and budget-dependent results.

**HCT implication:** register shared-harness transfer and adaptation during a task separately. Account for editing, feedback, and deployment costs in a common lifecycle objective.

### E28. Holdout design follows the transfer claim

[AI Agents That Matter v1](https://arxiv.org/html/2407.01502v1).

The paper evaluates cost-controlled baselines and audits benchmark holdouts. It links holdout design to the intended level of generality.

**HCT implication:** unfamiliar numerical seeds establish instance novelty. Unfamiliar task structure, repositories, or environments require their own withheld units.

## 7. Dataset roles for the next study

This is a design map, with empirical scope supplied by the entries above.

| Scientific question | Useful source or dataset | Held-out unit to register | Additional control |
|---|---|---|---|
| Which interface helps this model? | E01, E02, E04 | Repository or task template | Same underlying effects, matched offered budgets |
| Does compaction preserve needed history? | E11, E12, E19 | Entire histories and future query families | Full source, summary, pointer plus retrieval |
| Can skill acquisition transfer? | E13–E15, E27 | Procedure family and composition | Length-matched documents, placebo skills, fixed acquisition budget |
| Does retrieval supply sufficient current evidence? | E17, E18 | Entities, time ranges, query families | Oracle retrieval, stale evidence, absent evidence |
| Can the agent recover and coordinate? | E20, E21 | Workflows and failure schedules | Fixed action ownership and fault process |
| What does MCP change? | E22, E23, E26 | Service/schema versions | Semantically paired direct and MCP adapters |
| Does authority survive compaction? | E24, E25 plus explicit authorization labels | Persistent sessions and grant changes | Independent checks of proposals and executed effects |
| Can a rule select an unfamiliar harness pairing? | E08–E10 | Complete model–domain choice set | Simple benchmark mean and fixed-harness baselines |

## 8. Working conclusions to test

The strongest support concerns conditional gains: the limiting resource, interface competence, and task structure change a harness intervention's value. Research on durable state remains thin at the intersection of skill growth, delayed queries, changing authority, and constrained retrieval.

HCT-03 consequently treats a useful compact representation as a representation that preserves declared future decisions at a declared cost. The new mathematical targets are continuation equivalence, refinement under added capabilities, information retained versus information fetched, and online closure of the compressed state. Each target comes with a counterexample and a proposed falsification experiment in the theory companion.
