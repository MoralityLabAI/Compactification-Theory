# Harness design research

A study of how models, runtime controllers, context management, persistent skills, retrieval, tools, MCP, verification and authority interact under resource limits.

## Study and theory

- [HCT-04: trade-offs and resource conversion](HCT04_TRADEOFFS.md) — Pareto geometry, exact price intervals, selection regret, context/retrieval allocation, verification, repetition, delegation, lifecycle accounting and the resource-response study design.
- [HCT-03: continuation geometry](../research/harness_compactification/HCT03_THEORY.md) — future-test quotients, skill refinement, information/access bounds, policy distortion and compactification.
- [28-entry evidence review](../research/harness_compactification/EVIDENCE_REVIEW_20261205.md) — primary studies, version-specific evidence, dataset scope, holdout design.
- [Published architecture-selection table audit](../research/harness_compactification/PUBLISHED_DATA_AUDIT_20261205.json).
- [HCT-01: operational notation and original protocol](../research/harness_compactification/HCT01.md).

## Reproducible trade-off audit

```sh
node harness-design/tradeoff_audit.cjs --check
```

[Source](tradeoff_audit.cjs) · [Receipt](TRADEOFF_RECEIPT.json).

The reanalysis reads the existing crossed-budget and stress receipts. Four of 64 fixed configurations are nondominated after screening for zero observed unsafe proposals, false refusals and unauthorized effects; one of the four is unsupported by positive work-only linear scalarization. An ideal family selector obtains the same 648/648 correct outcomes with 3690 rather than 4014 work units, before routing overhead. These are synthetic finite-world results and no new model inference or live MCP measurement.

The existing [gym and model-facing runtime](../research/harness_compactification/README.md) remain in their original directory so prior links, exact receipts and CI paths continue to work. [Gym results](../research/harness_compactification/GYM_RESULTS.md) · [Model phase](../research/harness_compactification/MODEL_PHASE.md). New study/theory additions belong here.

The next research priority is paired resource-response experiments with a fixed authority contract, independent held-out task families, actual inference and tool costs, and paid acquisition/selection/verification overhead. HCT-02 is infrastructure qualification; the model inference phase remains separate.
