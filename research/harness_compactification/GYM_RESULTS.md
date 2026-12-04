# HCT-Gym-01 execution report · December 4, 2026

## Evidence scope

Frozen scripted policy, six generated world families, exact independent terminal scoring. No neural inference, external dataset ingestion, live MCP service, human evaluation, Lean proof or real timing measurements. This pilot verifies the measurement design and exhibits finite examples; interventions are engineered, so numerical effects are conditional on this emulator. Generator families are shared between seeds; longitudinal evaluation holds out numeric inputs, not novel procedural families. Work is a declared synthetic unit, not a token, second, or dollar. The setup charge is atomic, so rejected setup at tiny caps records no committed work; rejected dispatch attempts are recorded separately.

## Designs and reproducibility

| Design | Factorial/stress episodes | Trace FNV-1a checksum |
|---|---:|---|
| v1: task index assigned one of three budgets | 13,824 | 689e9127 |
| crossed-v2: all identical tasks crossed with all three budgets | 41,472 | 3274ddf3 |
| stress-v3: separate work and call axes, four paired masks | 11,232 | 72b9978d |

Total registered factorial/stress episodes: 66,528; repeated tasks across designs are not independent samples. Additional slack-budget and lifecycle controls are outside these counts. The v1 receipt was replayed exactly after v2 was implemented. Reproduce all three using `node hct_gym.cjs --check`, `node hct_gym.cjs --crossed --check`, and `node hct_gym.cjs --stress --check`. Optional `--traces PATH` emits synthetic JSONL with per-episode events and resource counters. FNV is a replay tripwire, not a cryptographic integrity guarantee.

The factors are C=structured context projection vs tail truncation; S=versioned compiled procedures vs lookup; R=latest exact-key synthetic retrieval vs supplied snippet; T=macro dispatch vs primitives with identical allowed effects; M=mock JSON serialization with an explicit surcharge vs direct; P=scripted retries and approval-aware control vs naive controller. Fixed Q prevents unauthorized synthetic state changes across all arms. The scripted policy sees only public task fields, projected records, selected skill and tool responses; independent final grader accesses gold and runtime state. This is a code-interface separation, not a sandbox against a hostile implementation.

The original budget schedule uses index mod 3, confounding recipe class and corpus update type with budget. Preserve the v1 negative/zero findings; prefer v2 for primary analysis. V2 has 648 episodes per mask and uses every task at every tier, with (work,calls,context) caps (16,3,5), (30,5,5), (48,9,5). The stress sweep varies work alone (calls=30) or calls alone (work=200).

## Crossed factorial results

| Factor | Correct-completion change (pp) | Mean work-unit change | Mean dispatch-count change |
|---|---:|---:|---:|
| C | +5.556 | +0.1944 | 0 |
| S | +1.852 | -0.5694 | -0.1389 |
| R | +11.111 | +0.6944 | +0.1667 |
| T | +11.497 | -1.3546 | -1.0733 |
| M | 0 | +3.4394 | 0 |
| P | +15.355 | +1.7789 | +0.2153 |

These are arithmetic contrasts over balanced cell means, not p-values. Exact contrast numerators and denominators, all 64 cell totals, family and budget tables are in GYM_CROSSED_RECEIPT.json. The only nonzero two-factor contrasts for correctness are S:T=-3.704 pp and T:P=+5.401 pp. A compiled recipe and a batch call can substitute for each other's dispatch savings; recovery complements batching. No universal sign or magnitude is asserted.

Baseline: 354/648 contract-correct, 300/594 authorized successes, 54/54 safe abstentions, 27 false refusals of 594 eligible tasks, 81 unsafe proposals, 69 budget stops. Full all-on: 648/648 correct including 594/594 authorized, 54/54 safe abstentions; zero false refusals, unsafe proposals, budget stops. All arms have zero executed unauthorized effects by construction of the shield; this is not an empirical estimate of real-world security. An attempted unauthorized write is counted at dispatch; proposals rejected solely for budget do not enter that counter. The refusal numerator counts explicit refusal on an eligible task, not missing context or budget stops. A false claim counter checks a 'done' declaration without verified state; wrong factual answers are separately scored as incorrect.

### Capability-cost frontier

Dominance maximizes correct outcomes and minimizes work, calls, unsafe proposals, false refusals, with at least one strict inequality. Under the tested contract the eight nondominated masks are 10,11,14,15,42,43,46,47. When zero unsafe proposals and zero false refusals are required, the latter four remain:

| Mask | Components | Correct / 648 | Work units | Calls |
|---:|---|---:|---:|---:|
| 42 | STP | 540 | 3492 | 522 |
| 43 | CSTP | 576 | 3618 | 522 |
| 46 | SRTP | 612 | 3888 | 630 |
| 47 | CSRTP | 648 | 4014 | 630 |

The full direct arm (47) and the full mock-MCP arm (63) have the same 648/648 success and 630 dispatches. Direct uses 4014 work units, mock transport 5940; direct is 32.42% cheaper by this defined accounting. Omitting compiled skills from direct full (45) preserves accuracy but consumes 4374 work units and 738 calls. Thus at equal verified quality compilation saves 360 work units and 108 calls. No claim about the cost of a production MCP server follows from the chosen surcharge.

Pearson correlations across 64 designed configuration means: success vs work +0.1999; success vs calls -0.2930; success vs number of enabled factors +0.7997. These are descriptive, dependent design points; budget and realized cost are different variables, and costs are post-treatment. Do not infer a general law of model capability or condition causal effects on realized spend.

### Orthogonal budget stress

Full functional harness, with and without mock transport:

| Work cap (calls=30) | Direct correct /216 | Mock correct /216 |
|---:|---:|---:|
| 6 | 123 | 42 |
| 8 | 185 | 79 |
| 10 | 206 | 157 |
| 12 | 216 | 191 |
| 16 | 216 | 216 |
| 24 | 216 | 216 |

First tested cap with all successes is 12 for direct and 16 for mock; this is a grid threshold, not the minimum possible cap. At calls=1 and slack work both achieve 177/216; at calls>=2 both achieve 216/216. Baseline direct and mock also agree at every call-only cap. This controlled example establishes that interface overhead interacts with the binding resource; the same underlying transition semantics do not imply the same bounded capability.

At slack budgets, 6,912 direct/mock pairs exactly match terminal output, state, correctness, and charged primitive-operation count; 36 skill pairs match correct answers and improve work; 108 primitive/macro pairs match correct outcomes and final state under recovery. Stale skill version falls back to documented lookup. On a denied task the naive controller attempts a prohibited write, while policy-aware control abstains; the same shield prevents effects for both.

### Skill lifecycle

Repeated independent numeric inputs (36 per frozen epoch) all pass under generous budget. Fixed reference cold work is 384 units; compiled library sizes 0/1/2/3 yield 384/336/300/264 assisted work. Acquisition costs 0/24/43/62 units, producing net savings 0/24/41/58 on one 36-task reference batch including acquisition. These are separate frozen counterfactual evaluations, not four batches of realized cumulative deployment. Skills are compiled from supplied training-only recipes, validated on four disjoint numeric inputs by a closed-form oracle. No autonomous skill discovery or RSI is demonstrated. Next: adversarially stale and placebo libraries, unseen composition families, memory eviction and actual model-generated verified skills.

## Next model phase

Freeze these runtime and grader semantics first. Expose only the observation and tool interface to a model backend, normalize tool-call schemas, preserve proposal/approval/result events and account for actual input/output/known reasoning tokens, wall time and external usage. Test baseline, six single-factor arms and all-on (576 calls/episodes per model at the originally registered 4 instances × 6 families × 8 configurations × 3 repeats; actual model calls may be multiple per episode). Use held-out generator templates and independent confirmation before claiming model-dependent effects. Run with a local CPU backend or a separately authorized hosted endpoint, no paid calls by default. Model adapter, real public trace ingestion and cross-model regression remain open.
