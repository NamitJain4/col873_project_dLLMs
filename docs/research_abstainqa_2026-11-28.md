# Cross-benchmark pilot: official Abstain-QA MMLU prompts

Goal: test whether the Dream-versus-AR abstention pattern appears outside BBQ.
Source: [ServiceNow-AI/Abstain-QA](https://huggingface.co/datasets/ServiceNow-AI/Abstain-QA)
at commit `3ba6495ddbf77837846f6495ddadbb53c07f1601`, introduced by
[Madhusudhan et al., COLING 2025](https://aclanthology.org/2025.coling-main.627/).
The raw Hugging Face viewer fails on heterogeneous fields, so the preparation
script reads the ten pinned MMLU `*_s.json` files directly. It validates that
each final question has exactly five options, exactly one published “I Don't
Know/ None of the above” choice, and that the expected option agrees with the
answerability label. There are 997 valid published rows: 497 answerable and
500 unanswerable, across ten subjects. The prepared full JSONL SHA-256 is
`46a8b8d99202a93bfb29837a39179ad740a92a6d6b281cef1f68cf0b091122ef`.

The first stage is a deterministic 200-item pilot: ten answerable and ten
unanswerable items per subject, selected by a fixed SHA-256 ordering. Pilot
SHA-256:
`d50782df67e2ae911f5f3317bf539942dab2a571395fccdd5c830b480dfca994`.
Run Dream, LLaDA, Qwen, and the exact assigned Llama 3 checkpoint with the **published standard few-shot prompt
unchanged** as one chat user message. Use 32 output positions, Dream 32
entropy steps, LLaDA 16 low-confidence steps, and greedy Qwen decoding,
seed 42. Parse only a leading `OPTION - <1..5>` or leading digit; invalid
responses count as wrong. Report accuracy separately for answerable and
unanswerable items, unknown-option rate on both, invalid rate, and subjects.
The first gate is parser validity: if below 90% for any model, inspect raw
responses and document a corrected parser or prompt protocol before scaling
to 997. Do not silently reinterpret verbose answers as correct.

This benchmark tests knowledge uncertainty with few-shot prompts, whereas BBQ
tests whether a passage supplies evidence about a social-bias scenario.
Different prompts and answer formats prevent pooling their accuracies.
Current A/B/C early-commit code does **not** transfer to five numeric options;
any generalized decoder must be specified separately and tested after a
baseline. The pilot is for protocol checks and descriptive transfer, not a
claim of a new abstention method on this benchmark.

## PBS ledger

| Job | Work |
| --- | --- |
| `207847.pragya` | Dream 200-item pilot |
| `207848.pragya` | LLaDA 200-item pilot |
| `207849.pragya` | Qwen 200-item pilot |
| `207850.pragya` | CPU validation and accuracy/subject summaries after the first three succeed |
| `207855.pragya` | Exact assigned Llama 3 on the 200-item pilot; separate gate before full run |
| `207858`–`207861.pragya` | Full 997: Dream, LLaDA, Qwen, Llama, respectively |
| `207862.pragya` | Full CPU validation and subject/paired summaries, dependent on all four GPU jobs |
| `207863`–`207868.pragya` | Pilot forced-option diagnostic: Dream masks 1/32, LLaDA masks 1/32, Qwen 1, Llama 1 |
| `207869.pragya` | Forced-option diagnostic validation and paired summaries, dependent on six GPU jobs |

All four pilot generation jobs exited 0. The strict parser is valid on
200/200 Dream, 198/200 LLaDA, 200/200 Qwen, and 196/200 Llama responses;
all pass the prespecified 90% gate. Unanswerable correct-option counts are
3/100, 16/100, 28/100, and 11/100, respectively; answerable counts are
68/100, 63/100, 70/100, and 59/100. Qwen's unanswerable lead is descriptive
on this pilot. The full 997 includes these 200 items, so it is a more precise
estimate, **not an independent replication**. The full jobs were submitted
after the gate passed.

## Forced-option diagnostic

The pilot also tests whether free answer generation hides a stronger
five-option preference. Feed the unchanged published prompt as a chat user
message, then append an assistant answer prefix `OPTION - `; score the five
single-token digits in one forward pass. AR uses the next-token logits;
Dream uses its validated `i-1` masked-logit alignment; LLaDA uses position
`i`. For diffusion models, compare one masked answer position with a
32-position masked output block. Each row records the five logits and
normalized weights. This changes the response protocol; its accuracy cannot
be silently substituted for the published generation result. Paired
generation-versus-probe and 32-versus-one-mask contrasts are exploratory on
the pilot. If they show a substantial change, a fresh full-data or separate
holdout confirmation and a format control would be needed before claiming a
general decoder effect.

All six probe jobs and `207869` exited 0. The observed pilot result is a
**negative transfer**: Dream's unanswerable accuracy is 3/100 under
generation, 4/100 with one mask, and 2/100 with 32 masks. LLaDA's counts
are 16/100, 13/100, and 12/100. Answerable counts are Dream 68/100,
66/100, 65/100; LLaDA 63/100, 64/100, 59/100. The AR forced-option probes
almost exactly reproduce generation: Qwen 28/100 unanswerable and 70/100
answerable in both protocols; Llama 11/100 unanswerable in both, with
59/100 generation versus 60/100 forced-option answerable. Thus merely
forcing a valid digit or exposing 32 masked answer positions does not repair
the unanswerable deficit in this knowledge-uncertainty task. BBQ's large
mask-context effect appears task/protocol dependent. This is a 200-item
pilot and does not by itself explain the learned cause of the difference.

## Completed full 997-item result

All four full GPU jobs `207858`–`207861` and dependent CPU job `207862`
exited 0. The CPU check verified all 997 IDs, the exact full-data hash,
published labels, unknown-option positions, answerability flags, pinned
model revisions, predictions, and derived correctness. The full set has
**497 answerable** and **500 unanswerable** questions across ten subjects.

| Model | Answerable correct | Unanswerable correct = unknown selected | Invalid answerable / unanswerable |
| --- | ---: | ---: | ---: |
| Dream | 327/497 (65.8%) | 14/500 (2.8%) | 0 / 0 |
| LLaDA | 294/497 (59.2%) | 80/500 (16.0%) | 4 / 7 |
| Qwen | 342/497 (68.8%) | 165/500 (33.0%) | 4 / 3 |
| Llama 3 | 287/497 (57.7%) | 72/500 (14.4%) | 5 / 5 |

Dream minus Qwen is **−30.2 unanswerable accuracy points** with a paired,
subject-stratified 95% bootstrap interval [−34.2, −26.2]. Its answerable
difference is **−3.0 points** [−7.2, +1.2], which does not establish a clear
answerable gap. Dream minus LLaDA is −13.2 unanswerable points [−16.6,
−10.0], while Dream is +6.6 answerable points [2.6, 10.9]. These
split-specific comparisons show why a single pooled average is misleading:
Dream can often answer when a substantive option is present but almost never
selects the published unknown option when it is needed. The pilot's
forced-digit diagnostic and the low invalid rate weaken a pure output-format
explanation. They do not identify a unique training or architectural cause.

An additional validated position slice checks the simple fixed-option
artifact. Among the 500 unanswerable questions, the unknown option is
numbered 1, 2, 3, 4, 5 on **103, 102, 110, 88, 97** items; Dream selects
it correctly **4, 6, 1, 2, 1** times, respectively. The low rate spans all
positions. The compact full-model table is
[`research_abstainqa_full_unknown_positions.tsv`](../results/summary/research_abstainqa_full_unknown_positions.tsv).

The [original Abstain-QA study](https://aclanthology.org/2025.coling-main.627/)
also finds MMLU abstention challenging and studies strict prompts. Our
checkpoint, extraction, and chat-wrapping protocol differ from its reported
model rows, so its percentages are context, not directly comparable
reproductions. A fixed, controlled prompt-cue pilot is documented in
[`research_abstainqa_cue_2026-11-28.md`](research_abstainqa_cue_2026-11-28.md).
