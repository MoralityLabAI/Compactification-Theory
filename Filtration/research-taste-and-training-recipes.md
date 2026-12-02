# What counts as evidence for a training recipe?

*A collection study for Baby Goblin pretraining · Research note · 2 December 2026*

## Abstract

A model learning about research encounters at least three kinds of statement in a training report. A configuration specifies what should run, a measurement describes what happened, and an interpretation proposes why. We reviewed eight language-model studies and wrote sixteen candidate documents that preserve these distinctions. One document per study describes an observed recipe comparison. Its companion describes an experiment choice and the evidence that would justify revising it. An artifact-level check of T5 illustrates why both are needed. Denoising led prefix prediction by 2.27 points on GLUE, while prefix prediction led by 0.08 on English-to-German translation. The published configuration fixes the prefix run's scheduled budget, but cannot by itself establish its realized cost. The resulting corpus is available for admission review. Its effect on model learning has yet to be measured.

## Question and method

How much of a published result can survive compression into a short pretraining document without losing the comparator that makes it intelligible? We selected studies covering compute allocation, domain weighting, document selection, token reuse, positional bias, objectives, parallelism, and synthetic text. Selection was purposive. We used one versioned paper per study and inspected the authors' T5 repository, experiment table and operative configuration for a deeper check. Nine paper leads were opened. One concerned adversarial evaluation and fell outside the collection question.

For each retained study we wrote two prose records. The recipe record names the intervention, comparator or reference point, observed result and an attribution limit. The research-taste record identifies a decision, a discriminating observation and a reason to revise the decision. These latter records are retrospective editorial judgments. Their standing differs from a timestamped prediction made before a run. Both records carry the same study identity for deduplication and future split assignment. Facts below are attributed to the authors unless identified as a calculation or proposed experiment.

## Findings

| Study | Observation that survived review | Question left open |
|---|---|---|
| Compute allocation [1] | A 70B model trained with four times Gopher's data outperformed the 280B comparator within the same compute budget. | How does that capacity–exposure tradeoff move for a small recurrent model? |
| DoReMi [2] | Mixture weights from a 280M proxy improved mean few-shot accuracy by 6.5 percentage points over the default Pile weights in the reported 8B experiment. | Does the saved target-model compute cover learning the weights? |
| Document selection [3] | The authors compared 19 samplers. Quality scoring and feature-space coverage each produced competitive subsets. | How much gain survives matching coverage and charging for scoring? |
| Data reuse [4] | At fixed compute, up to four passes over a limited corpus yielded losses close to those from fresh data in the tested regimes. | Do rare decisions degrade before mean loss detects repetition? |
| ALiBi [5] | A short-context ALiBi run matched a longer-trained sinusoidal baseline at evaluation length 2,048. | How much did position method and training length each contribute? |
| T5 [6] | Prefix prediction and denoising exchanged rank between two downstream measures. | Which difference matters for a model expected to interpret experiments? |
| Megatron-LM [7] | The reported 512-GPU run sustained 15.1 petaflops. Scaling efficiency was 76% relative to the authors' reference. | What is the task-quality gain at a given elapsed time? |
| TinyStories [8] | Models below ten million parameters generated coherent stories in a domain constructed for restricted vocabulary. | Which capabilities transfer beyond the generator's domain and judge? |

### A configuration and an outcome answer different questions

The T5 repository maps its prefix experiment to the first row of Table 4. The operative file specifies Adafactor, 10,000 warmup steps, a batch budget of 65,536 tokens, and 524,288 scheduled steps. Its input and target sequence limits are both 512. Multiplying the batch budget by the step count gives 34,359,738,368 nominal batch-token positions. A claim about unique text consumed, supervised targets or realized FLOPs requires additional accounting. We recorded the SHA-256 of the downloaded file so an auditor can identify the exact configuration. [6, 9]

The same table gives GLUE scores of 80.69 for prefix prediction and 82.96 for BERT-style denoising. The English-to-German scores are 26.86 and 26.78. These are point estimates. The small reversal on translation establishes neither a statistically reliable advantage nor a general ranking. It does show how a training document saying simply “denoising won” would discard evidence a reader needs to choose an objective. The authors subsequently tested which features of denoising mattered. That sequence of comparison followed by focused ablation is an observable example of research judgment. [6]

### The denominator can change the decision

DoReMi raises a different accounting problem. A researcher deciding whether to adopt learned weights needs the proxy expense as well as the target run's steps to a score. In document filtering, the corresponding expense is scoring material that the learner may never see. In data reuse, a second pass consumes another training token for each presentation while adding zero new source documents. A corpus that records *which quantity was held fixed* lets the reader distinguish all three situations. [2–4]

## Limitations and next experiment

This is a descriptive collection study. Every quantitative entry received a source check by the collecting agent. Only the T5 example received an additional run-configuration check. The sample has publication and selection bias, lacks blinded judgments of research taste, and contains related work on overlapping model and data families. No historical counterfactual or learner outcome was inferred. Candidate status leaves permission review and cross-corpus contamination checks outstanding. The reviewed upstream license for study [3] was CC BY 4.0. We used original prose throughout and kept upstream full texts out of the export.

The cheapest next experiment is a blinded document audit before allocating training compute. Give reviewers the dated evidence and two anonymous descriptions of the same comparison, one recording its budget and comparator and one omitting them. Ask what intervention was tested, what remains confounded and which source they would open next. Score factual errors against the primary artifact and retain ties on the judgment question. Counterbalance order and hold out whole study lineages. If both descriptions support equally accurate decisions, the proposed extra annotation has little justification at this scale. If the richer records reduce attribution errors, that supplies a specific hypothesis for an equal-token pretraining pilot.

## Primary references

1. [Compute allocation, arXiv 2203.15556v1](https://arxiv.org/abs/2203.15556v1).
2. [Domain mixtures, arXiv 2305.10429v4](https://arxiv.org/abs/2305.10429v4).
3. [Quality and coverage, arXiv 2402.09668v1](https://arxiv.org/abs/2402.09668v1).
4. [Repeated data, arXiv 2305.16264v5](https://arxiv.org/abs/2305.16264v5).
5. [Context and position, arXiv 2108.12409v2](https://arxiv.org/abs/2108.12409v2).
6. [Pretraining objectives, arXiv 1910.10683v4](https://arxiv.org/abs/1910.10683v4).
7. [Model parallelism, arXiv 1909.08053v4](https://arxiv.org/abs/1909.08053v4).
8. [Narrow synthetic domains, arXiv 2305.07759v2](https://arxiv.org/abs/2305.07759v2).
9. T5 authors' [guide to reproducing experiments](https://github.com/google-research/text-to-text-transfer-transformer#reproducing-our-experiments) and [prefix LM operative configuration](https://storage.googleapis.com/t5-data/experiments/objectives/obj-prefix_lm/operative_config.gin). File SHA-256 `f97e2cc59c0f34f6733010cf1e7e958c814a4a8a923a346676db10c284100f0d`.
