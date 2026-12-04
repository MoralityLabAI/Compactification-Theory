# HCT-01: Harness compactification theory

- [Theory, literature registry, and HCT-Gym-01 protocol](HCT01.md)
- [Executable finite audit](finite_audit.js)
- [Recorded audit output](FINITE_AUDIT.json)

Run from this directory with `node finite_audit.js` (Node with BigInt support, no packages or network). Compare output with FINITE_AUDIT.json. The function was evaluated in a JavaScript isolate before committing; repository CI and Node execution remain unverified.

The finite quotient retains the fact bit, authorization bit, and budget, discards irrelevant noise, and preserves all 12 within-block pairs in 24 states. An authorization-erasing negative control violates 16 of 36 within-block pairs. All 256 one-bit encoders/decoders of two fair bits were checked; the best has 2 bit errors out of 8 and none is lossless. A conjunctive two-component toy has interaction +1. A skill amortization witness first saves cost after seven uses. The seven rounded SkillsBench launch pairs average +16.214 pp; this is arithmetic on published aggregates, not new empirical model evaluation.

## HCT-Gym-01 executed finite emulator

- [Implementation](hct_gym.cjs) · [Execution report](GYM_RESULTS.md)
- [Initial factorial receipt](GYM_RECEIPT.json): 13,824 episodes
- [Crossed-budget receipt](GYM_CROSSED_RECEIPT.json): 41,472 episodes
- [Orthogonal resource stress receipt](GYM_STRESS_RECEIPT.json): 11,232 episodes

```sh
node research/harness_compactification/hct_gym.cjs --check
node research/harness_compactification/hct_gym.cjs --crossed --check
node research/harness_compactification/hct_gym.cjs --stress --check
```

Use `--traces PATH` to regenerate raw synthetic events. The primary crossed-budget design removes v1's recipe/budget association. Results are scripted finite worlds, not LLM evaluations. External benchmark artifacts, real model adapters, actual MCP servers and Lean formalization remain outstanding. All arms preserve external authority and independently verify final state. Work units are synthetic; do not treat them as measured latency or dollars.

## HCT-02 model-facing experiment

- [Model phase, run commands and limits](MODEL_PHASE.md)
- [Shared model adapter](model_harness.cjs), [inference runner](run_model.cjs), [offline receipt](MODEL_SELFTEST.json), [local HTTP contract](model_transport_test.cjs)
- 576/576 fixture state/outcome parity, 1,692 scripted fixture responses; no actual model inference implied.
- Previous finite replay passed [hosted CI](https://github.com/MoralityLabAI/Compactification-Theory/actions/runs/47372603410).
- The separate [bounded free-tier smoke](https://github.com/MoralityLabAI/Compactification-Theory/actions/runs/47428301750) checks repository credential availability and attempts at most two requests; it reports a skip if the credential is absent.
