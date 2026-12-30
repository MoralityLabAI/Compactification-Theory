---
pretty_name: Compactification Bench Unified Examples Dataset (v1)
language:
  - en
license: mit
size_categories:
  - n<1K
task_categories:
  - text-generation
  - question-answering
  - reinforcement-learning
tags:
  - compactification-bench
  - mechanistic-interpretability
  - model-compression
  - mdl
  - pareto
  - verifiers-v2
  - blc
  - cyborg-lm
  - moralitylab
configs:
  - config_name: default
    data_files:
      - split: train
        path: train.jsonl
      - split: dev
        path: dev.jsonl
  - config_name: v1_mechanistic_episodes
    data_files:
      - split: train
        path: tracks/v1_mechanistic_episodes_train.jsonl
      - split: dev
        path: tracks/v1_mechanistic_episodes_dev.jsonl
  - config_name: v21_native_behavior
    data_files:
      - split: train
        path: tracks/v21_native_behavior_train.jsonl
      - split: dev
        path: tracks/v21_native_behavior_dev.jsonl
  - config_name: v22_blc_stagecraft
    data_files:
      - split: train
        path: tracks/v22_blc_stagecraft_train.jsonl
      - split: dev
        path: tracks/v22_blc_stagecraft_dev.jsonl
  - config_name: v25_cyborg_replacement
    data_files:
      - split: train
        path: tracks/v25_cyborg_replacement_train.jsonl
      - split: dev
        path: tracks/v25_cyborg_replacement_dev.jsonl
---

# Compactification Bench Unified Examples Dataset (`cb_examples_v1`)

A curated, **100% live-verified**, multi-track example dataset (`480` examples across `318 train` / `162 dev`, `214` strictly disjoint roots) spanning all four executable surfaces of **Compactification Bench** (`v1.0`, `v2.1`, `v2.2 CB22-BLC`, and `v2.5 CB25-CYBORG`). Every record conforms to the Draft 2020-12 schema [`compactification_bench.examples.v1.schema.json`](../../compactification_bench/schemas/compactification_bench.examples.v1.schema.json), carries a canonical `example_sha256`, and is verified live by Compactification Bench's own deterministic verifiers — with **zero sealed `confirm` split contamination**.

---

## 1. Dataset Composition (`480` Verified Examples)

| Track | Native Schema / Verifier | `train` | `dev` | Total | Task Format | Positive vs. Contrastive Contents |
|---|---|---:|---:|---:|---|---|
| **`v1_mechanistic_episodes`** | `compactification_bench.v1.0` (`CompactificationSession`) | `80` | `40` | **`120`** | `multi_turn_tool_json` | All `5` task families (`24` each): `60` winning `PROMOTE_BOTH` multi-turn trajectories (`strong_reference` mean `0.8869` / `9.16×` MDL; `cale_cross_layer_shared` mean `0.8991` / `10.86×` MDL) + `60` contrastive `REJECT_DOMINATED` failures (`naive` `0.0457`; `ptq_only` `0.0370`), each carrying canonical `receipt_sha256` & 4-pillar audit. |
| **`v21_native_behavior`** | `compactification_bench.v2.1` (`verify_cb21_item` + `evaluate_contract_competence`) | `64` | `64` | **`128`** | `single_turn_json` | All `4` specialty gyms (`32` each: `annotation_native`, `mcp_retrieval_native`, `agonist_native`, `looped_constellation_native`) & `5` categories (`72` exact decisions, `48` justified abstentions, `8` MCP tools; paired twins + compact/full workspace views + `4` privacy canaries), each paired with a live-verified failure (`43` stale-state traps, `29` blanket over-refusals, `28` hallucinations, `8` stale abstention traps, `8` enum-drift aliases, `8` wrong tool args, `4` fail-closed privacy leaks). |
| **`v22_blc_stagecraft`** | `cb22_blc.evidence_constraint_decision.v2.2` (`grade_stage3_decision`) | `96` | `32` | **`128`** | `constraint_extract_and_solve` | All `4` compass pillars (`center`, `west`, `south`, `north`; `32` each) × all `4` regimes (`temporal_obligations`, `incomplete_extraction`, `conflicting_facts`, `mixed_fn_fp`). Live Stage-2 comparison of `direct_answer`, `matched_cost_prose_refinement`, `exact_solver`, `confidence_weighted_exact`, and `bounded_blc` (`101/128` solved by best non-oracle; `27/128` authentic Stage-1 FN/mixed bottlenecks). Diverse contrastive negatives: `34` `ERR_PROSE_ONLY_WRONG`, `31` `ERR_S1_MIXED_EXTRACTION`, `30` `ERR_S1_FN_FALSE_CONSISTENCY`, `24` `ERR_S1_FP_FALSE_UNSAT`, `9` `ERR_S2_SOLVER_FAILURE`. |
| **`v25_cyborg_replacement`** | `cb25.cyborg_replacement.v1` (`FiniteThreeStageNeuralCircuit`) | `78` | `26` | **`104`** | `neural_code_replacement` | `96` structured 3-stage float32 O(64) circuit pairs (`32` each across `arithmetic`, `annotation`, `stagecraft`; `stage_1`+`stage_2` physically excised with `0` excised matmuls, `100%` AST audit passed, `2.834×` mean net MDL ratio) + `8` N4 free-prose honest abstention probes. Every structured pair includes BOTH a live **NK-GDL-01 activation-match mirage** (measured suite cosine `0.9737`, `U = 0.000`) AND a **`sham_excised_corrupted_code`** negative. |
| **Total** | **`compactification_bench.examples.v1`** | **`318`** | **`162`** | **`480`** | **4 formats** | **`134` train roots + `80` dev roots (`0` overlap), `0` sealed `confirm` contamination.** |

---

## 2. Strict Confirm-Split Isolation & Governance

- **`sealed_confirm_splits_touched = false`** and **`confirm_disjointness_verified = true`** (enforced at generation time AND re-verified in [`test_examples_dataset.py`](../../tests/test_examples_dataset.py)):
  - `v1_mechanistic_episodes` uses ONLY `train` (`200_000+`) and `dev` (`300_000+`) seed namespaces; zero `confirm` (`400_000+`) seeds.
  - `v21_native_behavior` uses the `dev` split (`64` items) plus a freshly constructed `train` split using `CB21_TRAIN_DOMAIN_POOL`, verified `100%` disjoint from both `CB21_DOMAIN_POOLS["dev"]` and sealed `CB21_DOMAIN_POOLS["confirm"]`.
  - `v22_blc_stagecraft` uses ONLY the `dev` generator (`DEV_SEED = 20262201`, `32` roots split `r000..r023` → `train`, `r024..r031` → `dev`); zero `CB22_PILLAR_POOLS["confirm"]` tokens or `CONFIRM_SEED` worlds.
  - `v25_cyborg_replacement` partitions the `48` independent CPU circuit roots strictly by `root_id` (`000..011` → `train`, `012..015` → `dev`) plus `6/2` N4 free-prose boundary probes.

---

## 3. Quickstart Usage

### Load with Python Standard Library

```python
import json
from pathlib import Path

base = Path("environments/compactification_bench/datasets/cb_examples_v1")
train = [json.loads(line) for line in (base / "train.jsonl").read_text(encoding="utf-8").splitlines() if line]
dev = [json.loads(line) for line in (base / "dev.jsonl").read_text(encoding="utf-8").splitlines() if line]
print(len(train), len(dev))  # 318 162
```

### Load with HuggingFace `datasets`

```python
from datasets import load_dataset

ds = load_dataset(
    "json",
    data_files={
        "train": "environments/compactification_bench/datasets/cb_examples_v1/train.jsonl",
        "dev": "environments/compactification_bench/datasets/cb_examples_v1/dev.jsonl",
    },
)
# Or load a single track slice, e.g. v1 multi-turn mechanistic trajectories:
v1_ds = load_dataset(
    "json",
    data_files={
        "train": "environments/compactification_bench/datasets/cb_examples_v1/tracks/v1_mechanistic_episodes_train.jsonl",
        "dev": "environments/compactification_bench/datasets/cb_examples_v1/tracks/v1_mechanistic_episodes_dev.jsonl",
    },
)
```

---

## 4. Schema Fields (`compactification_bench.examples.v1`)

Every JSONL line contains the exact 17 top-level keys validated by [`compactification_bench.examples.v1.schema.json`](../../compactification_bench/schemas/compactification_bench.examples.v1.schema.json):
- `schema_version`, `example_id`, `track`, `split`, `root_id`, `family_or_pillar`, `subfamily`, `task_format`, `example_polarity`
- `messages`: OpenAI/HF chat-formatted conversation (`system`, `user`, `assistant`, plus multi-turn `ENVIRONMENT_OBSERVATION` turns on `v1_mechanistic_episodes`)
- `gold_target`: verified gold output, action sequence, extracted clauses, or AST-audited replacement code
- `contrastive_negative`: live-verified failure witness (`REJECT_DOMINATED`, privacy canary leak, stale-state trap, blanket over-refusal, Stage-1 FN/FP error, NK-GDL-01 activation mirage, or sham-excised code)
- `verifier_outcome`: live deterministic verifier name, pass/fail boolean, verdict/tag, and track-specific audit fields
- `cost_and_mdl_summary`: MDL bytes, canonical `zstd -19` code bytes, workspace UTF-8 bytes, compression ratios, speedups, and Pareto $\Delta\text{HV}$
- `sealed_confirm_disjoint`: always `true`
- `provenance`: source module, native schema version, deterministic seed, and native receipt/record SHA-256
- `example_sha256`: canonical SHA-256 digest of the record (computed with `example_sha256: null`)

---

## 5. Reproduction & Integrity Verification

```bash
# Regenerate all 480 examples + dataset_info.json + SHA256SUMS.json
PYTHONPATH=environments/compactification_bench python -B -m compactification_bench.examples_dataset

# Verify LF-canonical SHA256SUMS.json manifest only
PYTHONPATH=environments/compactification_bench python -B -m compactification_bench.examples_dataset --verify-only

# Run dataset verification suite + all Compactification Bench tests
PYTHONPATH=environments/compactification_bench pytest environments/compactification_bench/tests/test_examples_dataset.py -v
```
