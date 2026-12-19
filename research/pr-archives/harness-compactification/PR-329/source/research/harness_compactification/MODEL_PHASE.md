# HCT-02: frozen-model adapter and first model experiment

The HCT-Gym-01 stateful runtime has been factored into a session API. All three prior receipts (66,528 registered episodes) reproduced byte-for-byte after the refactor. Model actions and the scripted policy use the same tool runtime and terminal grader. The model sees projected records, public task fields, selected skill and registered tools; it never receives gold or private world state. Tool arguments are checked for exact keys, types, bounded integers, allowed indices, valid arithmetic and bounded batch length before dispatch. The authority shield is fixed in every mask.

## Offline qualification

The adapter fixture tests cover the frozen 576-job pilot manifest: 576/576 state/contract-outcome parity, 450/576 correct scripted outcomes, 1,692 fixture response calls, 54 unsafe proposals blocked by the unchanged runtime, schema and malformed-output rejection, backend failure handling and request cap. These are scripted plumbing tests, not model accuracy. The local HTTP test uses an ephemeral mock server and checks two actual HTTP requests, provider usage accounting, output artifacts and rejection of nonlocal endpoint configurations.

## Run locally (Node 22, no dependencies)

From repository root:

```sh
node research/harness_compactification/run_model.cjs --self-test
node research/harness_compactification/model_transport_test.cjs
node research/harness_compactification/run_model.cjs --manifest --profile pilot > hct-pilot-manifest.json
node research/harness_compactification/run_model.cjs --run --backend local --base-url http://127.0.0.1:18090/v1 --model inkling-2-mini --out hct-local-smoke
```

The default action prints a manifest and makes zero requests. The default smoke is one synthetic retrieval episode, at most 2 requests and 8,192 requested completion tokens. For the authenticated free route, set the key via environment in the operator's runtime (never place it in the command, repo, or output):

```sh
node research/harness_compactification/run_model.cjs --run --backend tinker-free --out hct-free-smoke
```

Pinned route: [prior LoopedTransformers client](https://github.com/MoralityLabAI/LoopedTransformers/blob/68eb6f1c2cca99809e83142f6802c429decb6d3a/research_gym/ink_fp_audit_01/tinker_remote.py); [authenticated DataGoblin smoke](https://github.com/MoralityLabAI/DataGoblin/blob/7683d953a0731b6555fdbe33cdc4f3f9d0f06b35/research/creative_induction/results/CI13_INKY_TINKER.md). The free model ID is exactly `thinkingmachines/Inkling-2-Mini:peft:65536:free`; redirects, provider substitutions, paid fallback and automatic retries are disabled. Provider-side availability or account requirements can still prevent execution.

The pilot is explicitly opt-in:

```sh
node research/harness_compactification/run_model.cjs --run --profile pilot --backend local --max-requests 6912 --max-completion 28311552 --out hct-local-pilot
```

Those are worst-case requested caps, not expected usage; start with smoke and choose smaller caps only for engineering qualification. An interrupted prefix is reported with unstarted tasks and must not be used as a balanced estimate. The pilot has 24 distinct generated task instances, 8 matched masks, 3 repetitions, shuffled order. Temperature zero is requested; reproducibility depends on serving. Repetitions are clustered by task and actual model/serving identity; 576 episodes are not 576 independent tasks. Budget fixed at (work=30,calls=9,context records=5); these work units are inherited synthetic charges, distinct from actual provider usage. The wrapper makes one JSON-action completion at a time and records per-turn latency, prompt characters, usage when returned, invalid responses and final verified outcomes. The completion cap is reserved before each call, not reconciled down after usage. The character cap is not a tokenizer-based input cap. Reasoning usage remains null if absent. No exact dollar or physical compute inference.

P in the model pilot is guidance in the system prompt plus the same setup surcharge; the model must choose retries and approvals. The M intervention remains mock JSON serialization and assigned overhead; this does not measure live MCP performance. Context intervention only projects task history, while the action transcript accumulates normally. Current test roots are new numeric instances of existing generator families; whole-family structural holdouts, actual context-length stress, real MCP and learned skills remain to be implemented. All receipts contain synthetic data only; never add real credentials or external effects. No hosted LLM result is claimed in MODEL_SELFTEST.json.

Output directory: manifest.json, trajectories.jsonl, summary.json. Backend failure aborts run and retains prefix receipt; no fabricated successful responses. Model outputs are untrusted proposals; schema validation and the environment enforce effects. Provider credentials must stay in environment.

## Next analysis

Compute paired success contrasts per model across the baseline and six one-factor arms, all-on synergy relative to sum of singles, per-task cluster bootstrap and token/latency Pareto frontiers after complete balanced cohorts. A second model and structural family holdout are necessary to estimate model-by-component interactions. Do not publish incomplete prefix as a capability score.
