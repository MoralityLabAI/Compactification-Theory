# Harness compactification theory

The study entry point and new trade-off research now live in [harness-design](../../harness-design/README.md). Existing runtime and receipts stay here for reproduction.

## Study and theory

- [HCT-03: capability, memory, and continuation geometry](HCT03_THEORY.md)
- [Primary-source evidence review, 5 December 2026](EVIDENCE_REVIEW_20261205.md)
- [Published-data arithmetic receipt](PUBLISHED_DATA_AUDIT_20261205.json)
- [HCT-01: typed harness, finite quotient, and original experiment design](HCT01.md)

HCT-03 develops the test class that defines sufficient state, a refinement bound for later skills, the relation between local memory and retrieval traffic, and a topological compactification of continuation signatures. It distinguishes finite online implementation from abstract behavioral compression. The evidence review records source versions, study populations, resource contracts, and holdout units.

The new arithmetic sums a released 52-row architecture-selection table. The theory consists of paper proofs and empirical hypotheses. Model inference remains a separate phase.

## Finite audit

- [Executable audit](finite_audit.js)
- [Recorded output](FINITE_AUDIT.json)

Run with Node and BigInt support. The audit checks a finite quotient with protected authority, a negative control that erases authority, an exhaustive fresh-bit compression example, interaction arithmetic, and skill amortization. Its seven SkillsBench pairs are historical launch aggregates.

## HCT-Gym-01 synthetic execution

- [Implementation](hct_gym.cjs)
- [Execution report](GYM_RESULTS.md)
- [Initial factorial receipt](GYM_RECEIPT.json): 13,824 episodes
- [Crossed-budget receipt](GYM_CROSSED_RECEIPT.json): 41,472 episodes
- [Orthogonal resource stress receipt](GYM_STRESS_RECEIPT.json): 11,232 episodes

The primary crossed-budget design removes the initial recipe/budget association. All arms preserve the toy world's authority and verify its final state. Work units are defined by the emulator. Actual MCP servers and external benchmark model rollouts require their own experiments.

The previous finite replay passed [hosted CI](https://github.com/MoralityLabAI/Compactification-Theory/actions/runs/47372603410).

## HCT-02 model-facing experiment

- [Model phase, run commands and limits](MODEL_PHASE.md)
- [Model adapter](model_harness.cjs)
- [Inference runner](run_model.cjs)
- [Offline receipt](MODEL_SELFTEST.json)
- [Local HTTP contract](model_transport_test.cjs)

The fixture checks cover 576/576 state/outcome comparisons using 1,692 scripted responses. These qualify the adapter's plumbing. The [bounded free-tier smoke](https://github.com/MoralityLabAI/Compactification-Theory/actions/runs/47428301750) reported a skip because the repository credential was absent.

The current research priority is the literature and theoretical contract in HCT-03.
