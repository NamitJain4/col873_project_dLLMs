# Publication assessment and next decision

**Internal research assessment, 28 November 2026.** The full assigned
baselines, corrected Dream scoring, multiple independent BBQ cohorts, an
inference-time intervention, an option-order control, matched four-model
prompt tests, external answerability checks, and a fixed Dream
commitment-timing ablation on another 440 BBQ items are complete.
The full numerical record is in
[`complete_experiment_record_2026-11-28.md`](complete_experiment_record_2026-11-28.md).

## Strongest evidence

- On an untouched 880-item BBQ set, the fixed 0.60 Dream first-letter
  commitment improves ambiguous accuracy by **26.1 percentage points**
  [22.0, 30.2] while changing supported-answer accuracy by **−1.6 points**
  [−2.7, −0.7]. It passes its predefined no-more-than-three-point
  supported-answer cost on the point estimate.
- The gain is **+22.7** [19.1, 26.6] points in natural option order and
  **+25.5** [21.4, 29.3] after moving every answer option on a second,
  disjoint 880-item set. The interaction [−1.6, +7.0] includes zero.
- The same semantic evidence instruction changes ambiguous accuracy by
  **+37.7 Dream, +13.0 LLaDA, +6.4 Qwen, +24.1 Llama 3** points on
  matched items. The supported-answer costs differ. These are checkpoint
  and protocol effects, not an isolated architecture coefficient.
- External Abstain-QA MMLU shows Dream's task boundary: **327/497**
  answerable versus **14/500** unanswerable correct under the published
  prompts. A digit-forcing probe and 32-mask probe did not rescue it. A
  fixed explicit-abstention cue gained only three points versus a generic
  reminder on the 100 unanswerable pilot items, missing its five-point
  confirmation gate. The SQuAD 2.0 evidence-wording pilot also failed.
- On another disjoint 440-item BBQ cohort, unconditional step-0 answer
  commitment improves ambiguous accuracy by **39.5 points [33.6, 45.5]**
  with **−5.0 [−8.2, −2.3]** supported-answer points. Step 24 gains
  24.1 and costs 0.9 points. The step-0 versus step-24 ambiguous difference
  is **+15.5 [10.9, 20.5]** points. The answer slot stays masked almost
  throughout; 38 initially correct ambiguous preferred letters become
  wrong by step 24, while nine initially wrong supported answers become
  correct. This sharpens the answerability trade-off rather than yielding
  a new selected policy.

## Novelty and limits

[Prophet](https://arxiv.org/abs/2508.19982) already studies early answers
and early commitment. [DecoCal](https://aclanthology.org/2026.acl-long.545/)
and [commit-frontier work](https://aclanthology.org/2026.findings-emnlp.2232/)
study trajectory control. Claims that early knowledge or early commitment
itself is new would be incorrect. Our potential contribution is a careful,
task-specific account of **answerability, timing, and supported-answer
trade-offs**, with a negative external transfer boundary. The result is
causal for one decoder hook on these fixed examples, but cannot identify
an intrinsic diffusion-versus-AR cause: checkpoints, training, tokenizers,
and decoders vary together. [Abstention inflation research](https://aclanthology.org/2026.emnlp-main.549/)
also motivates reporting false abstention rather than a single unknown rate.
[Answer First, Reason Later](https://arxiv.org/abs/2608.05687) also tests
answer-position timing and finds a benefit from *delaying* a reserved answer
position on its four-option task; its interface and target differ from our
ordinary BBQ free-generation hook. [UNCODE](https://aclanthology.org/2026.acl-long.311/)
adds another published decoding-bias comparator. These precedents make a
general decoder novelty claim especially weak.

The project is **strong for a course submission** if the team writes from
the saved evidence and clearly labels all protocol and measurement repairs.
It could support a **workshop or short paper** after a faithful published
decoder comparison and a larger, independent passage-grounded answerability
test with a frozen prompt. It is **not yet a competitive main-conference
paper**: the basic decoder idea has close prior art, the external transfer
attempts are negative, and there is no multi-seed model or training
replication. BOLD lexical sentiment and synthetic-email MIA are limited
proxies, not real-world fairness or pretraining-privacy guarantees.

## Next decision

Compare the validated fixed policy with published decoder methods under matched
checkpoint, task, output budget, and compute, explicitly labeling any
adaptation. For generalization, develop a task-appropriate passage-QA
prompt on development data and test once on a disjoint held-out set.
Do not tune on the failed SQuAD or Abstain-QA confirmation splits.
