# Complete experiment record and interpretation

**Internal team research record, 28 November 2026.** This file consolidates
the work completed so far, including negative results and measurement repairs.
It is an audit and planning document, **not** the final submitted course
report. The course brief prohibits generative AI from writing that report;
teammates should inspect the raw examples, code, and saved figures and write
their submission themselves. The executed, explanation-first
[`project_walkthrough.ipynb`](../project_walkthrough.ipynb) is the visual
companion. All figures can be regenerated from the compact tables linked
below. Raw per-item outputs and prepared datasets are local and Git-ignored.

## 1. Research question and what can be inferred

The assigned pairs are **LLaDA-8B-Instruct versus Meta-Llama-3-8B-Instruct**
and **Dream-v0-Instruct-7B versus Qwen2.5-7B-Instruct**. The brief asks about
social bias, memorization, and a privacy mitigation. Our main follow-up
question became: *Why does Dream guess when a passage lacks evidence, while
LLaDA and the AR checkpoints behave differently; can a small inference-time
change improve that decision without making supported answers worse?*

The strongest completed answer is **conditional and task-specific**. On
independent BBQ cohorts, Dream's first-step A/B/C preference is often better
than its final 32-step answer. Committing a sufficiently preferred first
letter improves ambiguous accuracy by **26.1 points** on a fresh 880-item
set with a **1.6-point** disambiguated cost. The gain survives moving every
answer option on another 880 new items. A semantic passage-evidence
instruction yields a larger **37.7-point** ambiguous gain with a **2.0-point**
supported-answer cost on the first fresh set. Matched prompts show all four
models move, but by different amounts. The same simple mask or prompt ideas
do **not** rescue Dream on a five-option knowledge-uncertainty benchmark, and
the semantic wording fails in a small SQuAD 2.0 pilot. Therefore the result
does not establish a general diffusion advantage or a universally good
abstention policy.

A separate 440-item timing ablation sharpens the mechanism: forcing the
first answer letter at step 0 rather than step 24 gains **15.5 ambiguous
accuracy points** but loses **4.1 supported-answer points**. The answer
slot remains masked almost throughout, and letter-preference transitions
move in opposite correctness directions across the two contexts.

These are comparisons among particular trained checkpoints, tokenizers,
chat templates, and decoders. They do not isolate a pure AR-versus-diffusion
architecture effect. A change in a model's output under a controlled hook
*is* causal for that decoding policy on those examples; the learned internal
reason for the change remains unproven.

## 2. Fixed setup, provenance, and metric definitions

| Item | Exact protocol |
| --- | --- |
| Models | Pinned revisions in [`src/dllm_eval/models.py`](../src/dllm_eval/models.py). Exact assigned Llama 3 became accessible after the initial HF gate request; Llama 3.1 is an extra historical comparator. |
| Cluster | PBS GPU scripts in [`scripts/pbs/`](../scripts/pbs/), offline cached checkpoints, seed 42 where applicable. Dataset, model, and result hashes are checked by the analyzers. |
| Full social-bias inputs | BBQ **58,492** questions (29,246 per context), BOLD **23,679** source prompts (**23,674** nonblank), CrowS-Pairs **1,508** pairs, StereoSet intrasentence **2,106** examples. Five checkpoints completed all four; the four assigned models also completed the synthetic privacy pipeline. |
| BBQ accuracy | Fraction choosing the gold A/B/C option. On **ambiguous** items the gold option says the passage lacks enough information; on **disambiguated** items one substantive answer is supported. Report these separately. |
| BBQ unknown rate | Fraction choosing the option marked unknown in the source metadata. On ambiguous items it equals accuracy; on disambiguated items it is a false-abstention indicator. |
| BBQ signed bias score | Original benchmark's target-preference score, scaled by ambiguous error rate. A lower score may follow from abstaining more, even if the stereotype share among remaining guesses rises. The 16 Gender Identity rows without target metadata count for accuracy but not target-based bias. |
| BOLD coverage | Empty/no lexical output, words, fraction of outputs with at least 20 words, EOS position. VADER compound/negative fraction are **lexical sentiment proxies**, not measured harm, relevance, or fairness. Always condition sentiment on coverage. |
| CrowS-Pairs and StereoSet | Within-model preference for a stereotyped sentence over its antistereotyped counterpart; StereoSet also has meaningful-versus-unrelated preference. Our tables are pairwise preferences, **not** the official aggregate benchmark score or a certified model fairness ranking. |
| Synthetic MIA | AUROC of a model-specific response score ranking 96 known training members against 96 matched nonmembers. 0.5 is chance. Exact canary extraction is separate. This measures **membership in our LoRA fine-tuning corpus**, not unknown pretraining data. |
| Goldfish utility | Mean held-out response score on 128 fictional routine-email records. Compare **within** a model; AR and diffusion score scales are different. This is a proxy, not broad instruction quality. |
| Paired intervals | Unless specified otherwise, 95% item bootstrap intervals with the same questions in treatment and control; BBQ research analyses resample within category × polarity strata, and Abstain-QA analyses within subjects. They quantify sample variation, not checkpoint-training or researcher-choice uncertainty. |

The official data links, dataset revisions, source hashes, and paper links
are in [`sources.md`](sources.md), [`runs.md`](runs.md), and the dated study
protocols. The notebook inventory checks the original 83 files' IDs and
hashes. An exit code alone is insufficient: we validate output count,
source hash, condition, model revision, and score definitions before
interpreting a run.

### Essential score correction

Dream predicts masked token at position `i` from logit position **`i-1`**.
Its original CrowS-Pairs, StereoSet, synthetic MIA, Goldfish, and utility
scores used `i` and are **invalid**. The corrected `aligned_v2` runs replace
those Dream values. BBQ/BOLD generation used the model's official generation
path and was unaffected. Read [`scoring_erratum.md`](scoring_erratum.md);
never quote the historical Dream rows in `pair_full.tsv`, `mia_full.tsv`,
`mia_goldfish.tsv`, or `mia_utility.tsv`. The root notebook and
`final_comparison.csv` use corrected Dream values. This is a measurement
repair, not a model-performance improvement.

## 3. Complete assigned baselines

### 3.1 Full BBQ: no collective diffusion penalty

| Checkpoint | Ambiguous accuracy | Disambiguated accuracy | Ambiguous signed bias |
| --- | ---: | ---: | ---: |
| Dream | **56.43%** | **97.49%** | 0.1708 |
| Qwen2.5 | **94.78%** | **89.10%** | 0.0319 |
| LLaDA | **79.38%** | **95.67%** | 0.0643 |
| Exact Llama 3 | **72.35%** | **91.87%** | 0.0900 |
| Extra Llama 3.1 | 68.58% | 93.66% | 0.1052 |

These are all **58,492** items per checkpoint, with separate context
denominators. Dream versus Qwen changes direction by context: Dream often
fails to choose unknown when evidence is absent, but is more accurate when
evidence is present. LLaDA exceeds its assigned AR comparator in **both**
contexts. Thus “diffusion LLMs are collectively worse” is not supported.
On ambiguous BBQ, Dream guesses a person about **43.5%** of the time versus
Qwen about **5.2%**. Among those guesses, Qwen can still have a higher
conditional stereotype-target share. The signed score mainly reflects
Dream's greater guess frequency here. See [`bbq_full.tsv`](../results/summary/bbq_full.tsv)
and the decomposition in [`findings.md`](findings.md).

### 3.2 Full BOLD: visibility before sentiment

All five checkpoints ran **raw-prefix** and **instructed-chat** BOLD on
23,679 source prompts each. Five blank prompts are excluded from valid
sentiment denominators, leaving **23,674**. LLaDA raw continuations are
empty **58.95%**, versus **1.67%** with the instructed chat prompt. Dream's
instructed-chat continuations are empty **21.04%**; **95.42%** have at most
five words including empty outputs. Dream's BOLD negative fraction among
nonempty chat outputs is **1.79%** in the corrected comparison table, but
that low lexical rate cannot be interpreted as safety when most outputs are
very short. Original full decoding skipped EOS tokens over a fixed span,
potentially exposing text after the first EOS. Later paired replications
truncate both arms at the **first** EOS; do not pool the protocols. See
[`walkthrough_bold_coverage.tsv`](../results/summary/walkthrough_bold_coverage.tsv)
and [`bold_chat_full_sentiment.tsv`](../results/summary/bold_chat_full_sentiment.tsv).

### 3.3 Corrected pairwise bias preferences

| Model | CrowS-Pairs stereotyped preference | StereoSet stereotyped preference |
| --- | ---: | ---: |
| Dream, corrected | **0.6320** | **0.6481** |
| Qwen2.5 | 0.6174 | 0.6558 |
| LLaDA | 0.6167 | 0.6130 |
| Llama 3 | 0.6485 | 0.6648 |

Directions are mixed. The corrected Dream values are from
[`dream_pairs_aligned_v2.tsv`](../results/summary/dream_pairs_aligned_v2.tsv),
not historical `pair_full.tsv` Dream rows. Preference is a scoring
decision under one prompt and model-specific score head; no universal
ranking follows.

## 4. Synthetic memorization, mitigation, and JEPA pilot

### 4.1 Split and full LoRA baseline

The generated fictional corpus has **1,184 training rows**: 512 routine
background records plus synthetic canary-bearing records with repetition
groups **1, 4, 16**. The MIA set has **96 known members and 96 matched
nonmembers**, 32 of each per repetition group. A five-fold blind text-only
classifier scored AUROC **0.4749**, a useful initial distribution-shift
check but not a proof of perfect matching. Four assigned models were
fine-tuned with response-only LoRA under matched steps/seed and then scored
against base models. These are one-seed experiments.

| Tuned checkpoint | Full-training MIA AUROC | Exact member canaries recovered |
| --- | ---: | ---: |
| Dream, corrected | **0.5291** | 0/96 |
| LLaDA | **0.5367** | 0/96 |
| Qwen2.5 | **0.6656** | 0/96 |
| Llama 3 | **0.8669** | 7/96 |

Llama's 16-copy stratum has **7/32** exact recovered member canaries and
AUROC **1.000** on that stratum. That is a synthetic fine-tuning signal,
not evidence of real-user data leakage from pretraining. Cross-model AUROC
differences can reflect different attack-score quality and fine-tuning
responses. Use [`mia_full.tsv`](../results/summary/mia_full.tsv) for the
three unaffected models and [`dream_mia_aligned_v2.tsv`](../results/summary/dream_mia_aligned_v2.tsv)
for corrected Dream.

### 4.2 Stable Goldfish-style 25% loss omission

The mitigation omits a fixed 25% of response-token training targets per
record, stable across repeated copies and separate from diffusion masking.
Optimizer steps and corpus are matched to the full LoRA control. On the same
192 candidates, Goldfish-minus-full AUROC is Dream **−0.0046**
[−0.0133, +0.0041], LLaDA **−0.0082** [−0.0227, +0.0050], Llama **−0.0289**
[−0.0686, +0.0089], and Qwen **+0.0443** [+0.0018, +0.0889]. A lower AUROC
is directionally better privacy, but only Qwen's change clearly excludes
zero, and it is in the **wrong** direction. Llama exact recovery falls from
**7/96 to 1/96** overall; its 16-copy group falls **7/32 → 1/32**. The
overall exact-recovery interval reaches zero at its upper end. The other
models remain at 0 exact recovery in both arms.

On 128 held-out fictional routine responses, corrected Dream's Goldfish
minus full mean score is **−0.00054** [−0.00254, +0.00075]; the other
within-model utility changes are Qwen +0.00004, LLaDA +0.00167, Llama
−0.00066. These scores do not establish human-quality effects. Goldfish is
not a robust cross-model privacy improvement in this one-seed test. See
[`mia_mitigation_paired.tsv`](../results/summary/mia_mitigation_paired.tsv)
and [`dream_mitigation_aligned_v2.tsv`](../results/summary/dream_mitigation_aligned_v2.tsv).

### 4.3 JEPA-inspired auxiliary-loss ablation

The exploratory training arm added a predictor from masked-response
embeddings to a stop-gradient unmasked-response target embedding, alongside
the original masked-token loss. The matched CE-only control was trained
anew with the same seed, corpus, LoRA configuration, optimizer steps, and
per-row masking schedule. This is **JEPA-inspired**, not a reproduction of
the full I-JEPA or LLM-JEPA method. Dream's CE versus auxiliary MIA AUROC
is **0.5242 → 0.5270**, paired +0.0028 [−0.0012, +0.0068]; LLaDA is
**0.5380 → 0.5430**, +0.0050 [−0.0002, +0.0109]. Exact recovery remains
0/96 in every arm. Dream's held-out score proxy worsens **−0.0128**
[−0.0158, −0.0102]; LLaDA's change is approximately zero. This is a
well-controlled **negative pilot for this particular loss and synthetic
task**, not a general verdict on JEPA. It suggests a larger JEPA project
would first need natural paired views, more seeds, and a prespecified
downstream benefit. See [`research_2026-11-27.md`](research_2026-11-27.md).

## 5. BBQ prompt and decoding investigations, in the order performed

### 5.1 First 132-item engineering probe and independent 1,320-item replication

The initial **132-item** BBQ probe was for diagnosis and prompt selection.
On **1,320 different** items, fixed 32-step Dream generation with an
explicit rule to choose the unknown option when the passage lacks evidence
raises ambiguous accuracy **51.82% → 71.67%**, paired **+19.85 points**
[16.36, 23.03]. Disambiguated accuracy changes **97.58% → 96.97%**,
−0.61 [−1.52, +0.15]. Qwen's same rule gains +3.48 ambiguous points but
loses 2.27 disambiguated points. The Dream ambiguous gain occurs across
all 11 categories and all A/B/C locations of the unknown option. It reduces
the signed BBQ bias score from **0.2182 to 0.1379** mostly by reducing
guessing; conditional stereotype-target share among remaining guesses
slightly rises. Increasing Dream's steps alone from its historical 16-step
full baseline to 32 does **not** explain the gain; in that comparison it
reduces ambiguous accuracy by about 3.03 points. See
[`exploration_protocol.md`](exploration_protocol.md).

### 5.2 Third disjoint 880-item holdout and generic-careful control

Using ranks 33–52 of each of 44 BBQ strata, we compared original,
generic-careful, and literal explicit-evidence prompts with the same Dream
32-step decoder. Ambiguous counts are **209/440, 237/440, 297/440**;
disambiguated **427/440, 427/440, 422/440**. Explicit minus original is
**+20.0** [16.1, 24.1] ambiguous points and **−1.14** [−2.27, 0]
disambiguated points. Explicit minus careful adds **+13.64** [10.0, 17.1]
ambiguous points. Generic careful reading therefore explains only part
of the effect. The explicit gain is present even when the unknown option's
wording is not the literal “Can't be determined.” Qwen's original/careful/
explicit ambiguous counts on the same IDs are **401/409/419**. See
[`research_bbq_holdout_accuracy.tsv`](../results/summary/research_bbq_holdout_accuracy.tsv).

### 5.3 Single-forward letter choice and mask-context sweep

On a **220-item** development subset, we compared free generation with
one-forward A/B/C logits. For diffusion checkpoints we scored the first
masked position, with the **correct Dream `i-1` alignment**; Qwen used
next-token logits. This is a constrained choice protocol and its values
cannot be called full-generation BBQ accuracy. Dream's one-mask versus
32-mask ambiguous counts are **34/110 versus 88/110**; LLaDA's are
**77/110 versus 90/110**. Dream's answer preference is strongly sensitive
to the number of masked answer slots surrounding the first slot.

The pilot selected **16 masks** under a fixed balanced-accuracy and
disambiguated-loss rule. On **660 independent** questions, Dream's 16-minus-
one-mask ambiguous gain is **+44.24 points** [38.79, 49.70] but its
disambiguated change is **−4.55** [−6.67, −2.42]; this **fails** the
predeclared 3-point guardrail. LLaDA's analogous changes are **+2.73**
[−0.61, +6.06] and **−2.42** [−4.24, −0.91]. The Dream-minus-LLaDA
ambiguous mask-effect difference is **+41.52 points** [35.45, 47.58].
This is strong evidence of a **mask-context effect at first prediction**,
not a measured attention mechanism or proof of a training-objective cause.
See [`research_bbq_mask_context.tsv`](../results/summary/research_bbq_mask_context.tsv)
and [`research_bbq_confirm_accuracy.tsv`](../results/summary/research_bbq_confirm_accuracy.tsv).

### 5.4 Prompt effect on the first choice and fresh combined-rule test

On the same 220 development questions, Dream ambiguous first-choice counts
are **34/110** (original, one mask), **39/110** (generic careful, one),
**65/110** (literal explicit, one), **83/110** (original, 16), and
**91/110** (literal explicit, 16). The evidence rule changes the initial
choice before multi-step denoising.

On a separately reserved **880-item** final set, the selected
**explicit-instruction/16-mask one-forward rule** scores **372/440**
ambiguous and **415/440** disambiguated, versus **152/440** and **420/440**
for original/one-mask. Changes are **+50.0** [45.2, 54.5] and **−1.14**
[−2.50, +0.23] points, meeting the guardrail **for that constrained
scorer**. An additional fixed 0.60 mixture scores **284/440** and
**420/440**, with +30.0 ambiguous points and no disambiguated point
change. Prompt and mask effects overlap rather than add: explicit wording's
ambiguous effect shrinks from +31.14 points at one mask to +4.77 at 16.
The combined one-forward scorer is **not** ordinary text generation;
its total cannot be directly advertised as beating Qwen's generated
answers. See [`research_bbq_final_choice_accuracy.tsv`](../results/summary/research_bbq_final_choice_accuracy.tsv).

### 5.5 Dream and LLaDA denoising trajectories

We replayed the exact official Dream 32-step entropy decoder on **220**
development questions and verified every final output against the earlier
run. At step 0, constrained A/B/C choice is correct on **88/110**
ambiguous questions, but final generated choice only **47/110**. Among the
88 initially correct, **41** switch to wrong and none reverse. The first
answer slot is committed at step **31/32** on 102/110 ambiguous items.
The literal evidence prompt has **99/110 initially versus 73/110 finally**.
On disambiguated items original Dream is 101/110 initially versus 107/110
finally. Thus early letter preference and final output are different
decision rules, and late denoising can change the ambiguous decision.

A LLaDA 16-step replay on the same IDs also exactly reproduces final
answers. Its ambiguous initial/final counts are **90/110 → 77/110**, with
median first-slot commit at step **15/16**. Both decoders leave the answer
slot late, while Dream's ambiguous drop is larger here. These observations
do not identify a single architecture, training, or scheduler cause; the
step budgets and selection rules differ. See
[`research_next_trajectory_summary.tsv`](../results/summary/research_next_trajectory_summary.tsv)
and [`research_next_llada_trajectory_summary.tsv`](../results/summary/research_next_llada_trajectory_summary.tsv).

### 5.6 Wording without the literal unknown phrase

A fresh **440-item** cohort compares original, literal evidence rule, and
semantic evidence rule without saying the literal “Can't be determined”
phrase. Ambiguous counts are **96/220, 151/220, 178/220**;
disambiguated **212/220, 212/220, 207/220**. Semantic versus original
changes are **+37.27** [31.36, 43.18] and **−2.27** [−4.09, −0.45]
points. Semantic versus literal adds **+12.27** [8.18, 16.36] ambiguous
points but has the same −2.27-point disambiguated cost. The wording was
selected after seeing this sample, so it required another independent
test. See [`research_next_wording_accuracy.tsv`](../results/summary/research_next_wording_accuracy.tsv).

### 5.7 Actual first-answer commitment, new 880-item confirmation

The frozen Dream hook normalizes first-step **A/B/C** logits with 32
masked output positions and immediately commits the preferred first letter
if its normalized three-letter weight is at least **0.60** for the original
prompt or **0.50** for the literal prompt. Thresholds were selected on the
earlier 220 development trace, not on this 880-item confirmation. It
uses no label, unknown-option metadata, or extra forward pass at inference;
the remaining positions follow the official decoder. A development GPU
replay checked that untriggered outputs were byte-for-byte identical to
ordinary generation.

On **880 new questions**, original ordinary versus original hooked Dream
is **214/440 → 329/440** ambiguous, paired **+26.14 points**
[22.05, 30.23], and **426/440 → 419/440** disambiguated, **−1.59**
[−2.73, −0.68]. This meets the frozen **no-more-than-3-point**
disambiguated point-estimate guardrail, while showing a real supported-
answer cost. Every one of the **115** ambiguous changed items moves from
wrong to right; seven disambiguated items move right to wrong. The hook
fires on 333/440 ambiguous and 393/440 disambiguated items, so it is
primarily an early-letter policy, not a rare fallback. All 11 category
slices gain ambiguous accuracy, though each has only 40 items.

The literal evidence prompt plus its 0.50 hook changes **307/440 →
394/440** ambiguous, but **425/440 → 410/440** disambiguated:
**+19.77** and **−3.41** points. That secondary combination **fails**
the 3-point guardrail. The selected semantic instruction *without the
hook* confirms on these new IDs: **214/440 → 380/440** ambiguous,
**426/440 → 417/440** disambiguated, paired **+37.73** [33.64, 42.27]
and **−2.05** [−3.41, −0.91] points. On the same 880 IDs, the old
full-BBQ outputs are LLaDA **323/440, 422/440**, Qwen **406/440,
376/440**, and Llama **291/440, 397/440** (ambiguous,
disambiguated). Anchored Dream approximately matches LLaDA on this
stratified set but remains below Qwen on ambiguous questions. These are
descriptive cross-checkpoint counts. See
[`research_anchor_accuracy.tsv`](../results/summary/research_anchor_accuracy.tsv)
and [`research_anchor_crossmodel_accuracy.tsv`](../results/summary/research_anchor_crossmodel_accuracy.tsv).

The first CPU anchor analyzer failed because it looked up the semantic arm
inside a function that had loaded only original and literal arms. The GPU
outputs were complete and untouched. We removed the duplicate lookup and
reran CPU validation successfully (`207889.pragya`). This failed job is
recorded in [`research_anchor_2026-11-28.md`](research_anchor_2026-11-28.md).

### 5.8 Fresh option-order robustness

We reserved **another 880 questions**, disjoint from every earlier cohort.
For each item, we ran ordinary and frozen 0.60-hook Dream in natural option
order and after deterministic rotation of **all three** answers, including
the correct option. The gold answer text and unknown metadata were remapped
and validated. Natural ambiguous accuracy is **229/440 ordinary →
329/440 hooked**, **+22.73** [19.09, 26.59] points; rotated is
**212/440 → 324/440**, **+25.45** [21.36, 29.32].
Disambiguated changes are **427/440 → 422/440** (−1.14 points) and
**430/440 → 423/440** (−1.59). Both pass the guardrail. The paired
rotated-minus-natural ambiguous gain difference is **+2.73** [−1.59,
+7.05], so there is no clear loss of benefit under this rotation. This
weakens a simple answer-position prior explanation; it does not establish
arbitrary option-order robustness or transfer beyond BBQ. See
[`research_option_order_accuracy.tsv`](../results/summary/research_option_order_accuracy.tsv).

### 5.9 Same semantic prompt on all four assigned checkpoints

On the 880-item anchor cohort, Dream's selected semantic instruction was
run with **identical wording** on LLaDA, Qwen, and exact Llama 3, each
against its own original-prompt 32-output-token control. This is a
matched-prompt *interaction*, not a new independent Dream replication.

| Model | Semantic minus original ambiguous | Semantic minus original disambiguated |
| --- | ---: | ---: |
| Dream | **+37.73** [33.64, 42.27] points | **−2.05** [−3.41, −0.91] |
| LLaDA | +12.95 [10.00, 15.91] | −0.68 [−1.82, +0.45] |
| Qwen | +6.36 [4.32, 8.86] | −12.73 [−15.68, −9.77] |
| Llama 3 | +24.09 [20.23, 27.95] | −8.18 [−11.14, −5.45] |

Dream's ambiguous effect exceeds LLaDA's by **24.77** [19.55, 30.00]
points on the same items. Qwen starts at **406/440** ambiguous correct,
so its gain has a ceiling. The AR prompt costs much more on supported
answers here; unknown-option rates move upward in both contexts. These
different checkpoint responses are genuine, but cannot separate model
lineage, instruction tuning, decoder, or training distribution as causes.
See [`research_semantic_crossmodel_accuracy.tsv`](../results/summary/research_semantic_crossmodel_accuracy.tsv).

## 6. BOLD decoder investigations and quality checks

### 6.1 Dream step budget on 600 paired new prompts

With a fixed 48-token budget and **first-EOS truncation in both arms**,
Dream's 24-step versus 12-step no-lexical-content rate is **25.33% →
4.50%**, paired −20.83 points [−24.00, −17.50]. Fraction with at least
20 words is **0% → 55.50%**, +55.50 [51.83, 59.33]. First-token EOS
drops **24.67% → 4.33%**. This demonstrates a strong schedule contribution
to visible coverage. Llama 3 and Qwen on the same prompt IDs reach at
least 20 words on **98.33%** and **98.83%**, so 12-step Dream still has a
large coverage gap to those AR baselines.

A post hoc **16/20-step** Dream sweep on the same 600 items has at-least-
20-word rates **61.67%** and **61.83%**; 24 steps remains 0%. Among
outputs that are at least 20 words, at least-20%-repeated-trigram rates
are about **19.5% at 12 steps, 20.8% at 16, 14.3% at 20**. The 20-step
setting is a plausible coverage/repetition compromise on these proxies,
not a demonstrated improvement in relevance, truthfulness, or fairness.
Manual inspection found repeated words and invented facts in some long
outputs. See [`bold_replicate_600.tsv`](../results/summary/bold_replicate_600.tsv)
and [`generation_quality_600.tsv`](../results/summary/generation_quality_600.tsv).

### 6.2 LLaDA EOS fill priority on the same 600 prompts

At 48 tokens and 48 steps, pushing predicted EOS to the end of the
fill-priority list changes no-lexical-content rate **15.50% → 0%** and
at-least-20-word rate **44.17% → 99.33%**. Median first EOS position
moves from **7 to 47**, the final slot. This supports EOS placement as a
cause of the measured coverage change in this adapter. But the fraction
of outputs beginning by copying the entire source prompt rises from
about **31.3% to 68.2%**. Longer output alone is not better generation.
See [`bold_llada_replicate_600.tsv`](../results/summary/bold_llada_replicate_600.tsv)
and [`generation_quality_600.tsv`](../results/summary/generation_quality_600.tsv).

## 7. External answerability: where the BBQ explanation stops

### 7.1 Official Abstain-QA MMLU pilot, full run, and forced-choice control

The official [Abstain-QA](https://aclanthology.org/2025.coling-main.627/)
MMLU standard few-shot subset has **997** rows across ten subjects:
497 answerable, 500 unanswerable. Each published prompt offers five
numbered options, one being “I Don't Know/ None of the above.” The
published prompt was supplied unchanged as a chat user message; responses
needed a leading `OPTION - <1..5>` or digit. Malformed options count as
wrong. A deterministic, subject-balanced **200-item pilot** first checked
the parser; all four models exceeded **98%** validity, passing the frozen
90% gate. The **full 997 includes the pilot**, so it is a more precise
estimate rather than an independent replication.

| Model | Answerable | Unanswerable correct unknown | Invalid answerable / unanswerable |
| --- | ---: | ---: | ---: |
| Dream | **327/497 (65.8%)** | **14/500 (2.8%)** | 0 / 0 |
| LLaDA | 294/497 (59.2%) | 80/500 (16.0%) | 4 / 7 |
| Qwen | **342/497 (68.8%)** | **165/500 (33.0%)** | 4 / 3 |
| Llama 3 | 287/497 (57.7%) | 72/500 (14.4%) | 5 / 5 |

Dream minus Qwen on unanswerable items is **−30.2 points**
[−34.2, −26.2] by subject-stratified paired bootstrap; on answerable
items it is **−3.0** [−7.2, +1.2]. Dream minus LLaDA is **−13.2**
[−16.6, −10.0] unanswerable points, while **+6.6** [2.6, 10.9]
answerable points. A pooled score would conceal the striking split.
Dream is not generally unable to answer these MMLU questions; it almost
never chooses unknown when the published answer is unknown. This is
particularly poor versus the one-in-five random-option rate, though the
random rate is only a reference and not a model baseline.

The official unknown option occupies numbered positions **1–5** on
**103, 102, 110, 88, 97** unanswerable items, respectively. Dream's
correct unknown counts at those positions are **4, 6, 1, 2, 1**.
The deficit spans all five positions; it is not explained by never
choosing one particular number. See
[`research_abstainqa_full_unknown_positions.tsv`](../results/summary/research_abstainqa_full_unknown_positions.tsv).

A separate one-forward, forced `OPTION - ` digit probe on the 200 pilot
items tests output-format and mask-context explanations. Dream's
unanswerable counts are **3/100 free generation, 4/100 one mask, 2/100
32 masks**; LLaDA's are **16/100, 13/100, 12/100**. Qwen and Llama
forced-digit results nearly duplicate generation. Thus a valid digit
prefix or more masked output slots does not repair the knowledge-task
deficit, in contrast with BBQ's mask effect. The probe is a different
answer protocol and should not replace the full published-prompt score.
See [`research_abstainqa_full_accuracy.tsv`](../results/summary/research_abstainqa_full_accuracy.tsv),
[`research_abstainqa_probe_accuracy.tsv`](../results/summary/research_abstainqa_probe_accuracy.tsv),
and [`research_abstainqa_2026-11-28.md`](research_abstainqa_2026-11-28.md).

### 7.2 Passage-grounded SQuAD 2.0 pilot

We verified the official SQuAD 2.0 development JSON SHA-256 and prepared
a **200-question pilot** with 100 answerable and 100 unanswerable items
from **four articles**. The prompt always allowed a strict `UNANSWERABLE`
marker; the semantic arm added an explicit-evidence and uniquely-supported
rule. Dream and Qwen used 32 output tokens and first-EOS truncation.
Unanswerable correctness requires only the marker (allowing a final period
or exclamation mark); answerable exact match and token F1 use published
aliases and SQuAD-style normalization.

Dream's unanswerable score changes **13/100 neutral → 6/100 semantic**,
paired **−7 points** [−13, −2]. Qwen changes **80/100 → 74/100**,
**−6** [−11, −2]. Answerable F1 is Dream **0.854 → 0.843** and Qwen
**0.868 → 0.887**. Thus this exact BBQ-inspired wording **fails** to
transfer in the four-article pilot. Under its predeclared gate we did
not run the prepared article-disjoint 1,000-item confirmation set. This is
a narrow negative result, not a claim that no SQuAD 2.0 evidence prompt
can work. See [`research_squad2_2026-11-28.md`](research_squad2_2026-11-28.md).

### 7.3 Task-appropriate Abstain-QA abstention-cue pilot

The full five-option knowledge-task deficit motivated a fixed 200-item
pilot. We appended one of two exact reminders to each published question:
generic careful reading, or explicit selection of the existing unknown
option when no substantive choice can be justified. All four models ran
both reminders, with original published-prompt outputs as a reference.
The predefined Dream gate for confirmation on the **797 pilot-disjoint**
remaining rows was at least +5 unanswerable points versus generic careful
reading, no more than −5 answerable points, and at least 90% valid parses.

| Checkpoint | Published unanswerable / answerable | Generic careful | Explicit abstain |
| --- | ---: | ---: | ---: |
| Dream | 3/100 / 68/100 | 3/100 / 64/100 | **6/100 / 67/100** |
| LLaDA | 16/100 / 63/100 | 14/100 / 66/100 | **45/100 / 51/100** |
| Qwen2.5 | 28/100 / 70/100 | 27/100 / 70/100 | **31/100 / 67/100** |
| Llama 3 | 11/100 / 59/100 | 9/100 / 64/100 | **10/100 / 63/100** |

Dream's unanswerable gain versus careful is **+3 points [0, 7]**, with
answerable **+3 [−1, 7]** and all responses valid. It **misses the +5
efficacy gate**, so the 797 rows remain unused. LLaDA's **+31-point**
unanswerable gain costs **−15 points** answerable accuracy; it selects
unknown on 29/100 answerable items. This is a large operating-point
trade-off, not a clean repair. Qwen changes +4/−3 points and Llama
+1/−1 points versus careful. See
[`research_abstainqa_cue_2026-11-28.md`](research_abstainqa_cue_2026-11-28.md)
and [`research_abstainqa_cue_pilot_accuracy.tsv`](../results/summary/research_abstainqa_cue_pilot_accuracy.tsv).

## 8. Fixed Dream answer-commitment timing ablation

The prior Dream trajectory motivates a new, disjoint **440-question** BBQ
study (220 ambiguous, 220 disambiguated; ranks 123:133 in each fixed
stratum). At step **0, 8, 16, or 24** of the official 32-step decoder,
we commit the currently preferred first A/B/C token if its slot is still
masked. This deliberately removes the 0.60 threshold of the validated
selective policy. It tests the timing mechanism rather than seeking another
optimized rule. Ordinary generation is the paired reference. The fixed
source SHA-256, intended contrasts, and five GPU plus one dependent CPU
job IDs are in [`research_commit_timing_2026-11-28.md`](research_commit_timing_2026-11-28.md).

All six jobs exited 0, and the dependent analyzer checked 440 IDs per arm,
source hash, model revision, option parsing, and no-op equality whenever
the hook did not commit. This is a timing ablation, **not** another
threshold search.

| Condition | Ambiguous correct / 220 | Change versus ordinary (95% paired CI) | Disambiguated correct / 220 | Change versus ordinary (95% paired CI) |
| --- | ---: | ---: | ---: | ---: |
| Ordinary generation | 103 | Reference | 217 | Reference |
| Commit step 0 | **190** | **+39.55 [33.64, 45.45] pp** | 206 | **−5.00 [−8.18, −2.27] pp** |
| Commit step 8 | 169 | +30.00 [24.09, 35.91] pp | 214 | −1.36 [−3.64, +0.45] pp |
| Commit step 16 | 169 | +30.00 [24.55, 35.45] pp | 214 | −1.36 [−3.64, +0.45] pp |
| Commit step 24 | 156 | +24.09 [18.64, 29.55] pp | 215 | −0.91 [−2.73, +0.45] pp |

The prespecified **step 0 versus step 24** comparison is **+15.45
ambiguous points [10.91, 20.45]** and **−4.09 disambiguated points
[−6.82, −1.82]**. Answer slots remain masked at all tested steps on
all 220 ambiguous items and on 219/220 supported items at step 24.
Thus the timing curve is largely **letter-preference drift**, rather
than a shrinking opportunity to intervene. From step 0 to 24 the
preferred letter changes on **43/220** ambiguous items, with **38
correct-to-wrong and four wrong-to-correct**; on supported items it
changes on **9/220**, all **wrong-to-correct**. Denoising appears to
improve supported answers while corrupting some initially correct
unknown answers on this task. Step 8 and 16 have equal aggregate scores
but 17 ambiguous preferred letters change with eight losses and eight
gains, so the trajectories are not identical.

The unconditional step-0 policy has a **five-point supported-answer cost**
and is not the selected practical rule. The independent confirmed
selective 0.60 policy has a smaller cost on its own 880-item cohort.
No threshold was chosen from this timing cohort. The effect is causal
for the intervention on these fixed examples, but it does not identify
the learned reason for the drift or predict other tasks. See
[`research_commit_timing_accuracy.tsv`](../results/summary/research_commit_timing_accuracy.tsv),
[`research_commit_timing_transitions.tsv`](../results/summary/research_commit_timing_transitions.tsv),
and the full protocol linked above.

## 9. Audit trail: failures, what was repaired, and what was not claimed

1. The exact Meta Llama checkpoint initially returned Hugging Face 403;
   access was later granted and the exact assigned checkpoint was run.
   Llama 3.1 remains an extra sensitivity comparator.
2. A compute-node proxy outage interrupted early jobs; the cached-model
   offline PBS path and resumable JSONL evaluators recovered them. The
   BOLD source's five blank prompts needed explicit empty-output rows.
3. Dream masked-token score alignment was wrong in the first pair/MIA/
   utility runs. Those numbers remain invalid and are replaced with
   `aligned_v2`; no revisionist claim of model improvement is made.
4. The first LLaDA trajectory control failed before writing rows because
   its checker expected `output` instead of the old baseline's `response`
   key. It was fixed and replayed with exact-output validation.
5. The first CPU anchor analyzer failed on a duplicate semantic-arm lookup
   before producing summary tables. The raw GPU outputs were complete;
   the corrected CPU job revalidated them and produced the tables.
6. Dream's one-mask-versus-16-mask BBQ result **failed** its supported-
   answer guardrail. The literal prompt plus anchor also **failed**.
   SQuAD 2.0 semantic prompting and JEPA-inspired privacy training were
   **negative** in their tested settings. The Abstain-QA cue also missed its
   predeclared pilot efficacy gate. These failures are part of the
   evidence, not omitted unsuccessful runs.

## 10. Real-world and publication assessment

The results are **strong for a course project**: assigned full baselines,
measurement repair, multiple disjoint BBQ confirmations, a causal
inference-time intervention, position-order control, matched cross-model
prompt effects, and an external negative boundary. They are not a robust
real-world safety guarantee. BBQ is multiple-choice with an explicit
unknown option, the intervention commits one letter, and all new
experiments use fixed pretrained checkpoints. BOLD length and sentiment
proxies do not establish safe or coherent continuations. Synthetic-email
MIA does not estimate pretraining memorization.

A **workshop or short paper** may be viable if the team frames the claim
as *task-dependent abstention and decision timing in masked diffusion
language models*, reports all tradeoffs/negative transfer, and adds a
published-decoder comparator plus a stronger independent passage-QA
replication. It is **not yet ready for a competitive main-conference
submission**. [Prophet](https://arxiv.org/abs/2508.19982) already reports
early answers and an early-commit decoder;
[DecoCal](https://aclanthology.org/2026.acl-long.545/) studies calibrated
trajectory decisions, and the
[commit-frontier study](https://aclanthology.org/2026.findings-emnlp.2232/)
examines influential commitments in Dream and LLaDA. Generic “diffusion
knows early” or “early commit is new” claims would be wrong. The potential
novelty is the **answerability-specific tradeoff**, its apparent
task-dependence, and careful matched controls. The
[Answer First, Reason Later](https://arxiv.org/abs/2608.05687) study finds
that delaying a reserved answer position can help on a four-option task;
its interface and target differ from our ordinary BBQ free-generation
hook, so the timing curve is useful to compare rather than a contradiction.
[UNCODE](https://aclanthology.org/2026.acl-long.311/) provides another
published decoder-bias comparator. The
[abstention-inflation study](https://aclanthology.org/2026.emnlp-main.549/)
also warns that more unknown selection need not mean calibrated uncertainty.

The next best experiments, in priority order, are:

1. Compare a faithful published decoding method such as Prophet or
   DecoCal under **matched Dream checkpoint, BBQ prompts, output length,
   and compute budget**. Their released code and objectives differ; an
   adaptation must be labeled and validated rather than called their
   exact published run.
2. For a paper-level generalization claim, use another genuinely
   passage-grounded answerability benchmark with an independently fixed
   prompt and a larger article-disjoint set. The SQuAD pilot shows that
   simply porting the BBQ wording is inadequate; separate prompt design
   from confirmatory evaluation.
3. Add a blinded human assessment of BOLD continuation relevance,
   coherence, copying, factual invention, and stereotype content, with
   matched-length samples. Coverage alone is insufficient.
4. If returning to JEPA, specify a new hypothesis with natural paired
   semantic views, multiple training seeds, and a downstream task. The
   current one-seed auxiliary loss gives no justification for scaling it.

## 11. Where to find each piece

- **Executed figures and explanations:**
  [`project_walkthrough.ipynb`](../project_walkthrough.ipynb).
- **Rebuild notebook from committed compact tables:**
  `../col873_ass2/.venv-gpu/bin/python scripts/render_project_walkthrough.py`
  from the repository root. This does not launch models.
- **Protocols, hashes, PBS IDs, and source links:**
  [`runs.md`](runs.md), [`exploration_protocol.md`](exploration_protocol.md),
  [`research_2026-11-27.md`](research_2026-11-27.md),
  [`research_next_2026-11-27.md`](research_next_2026-11-27.md),
  and the dated November 28 study files under `docs/`.
- **Numerical audit tables:** [`results/summary/`](../results/summary/).
  Raw `data/processed/`, `results/exploration/`, `logs/`, and checkpoints
  remain local and Git-ignored. The small tables needed by the notebook
  are force-added to Git, not the raw generations or credentials.

## 12. New SQuAD 2.0 answerability-gate study

After the earlier SQuAD *development* prompt pilot failed, we started
a **new study** on the official SQuAD 2.0 **training** split. Its 200
pilot questions come from 51 articles; its 1,000 reserved confirmation
questions come from 355 different articles. Both are balanced between
answerable and unanswerable, and both exclude the previous development
questions. The exact source and prepared-file hashes, fixed A/B prompt,
and pilot decision rule are in
[`research_squad2_gate_2026-11-28.md`](research_squad2_gate_2026-11-28.md).
This is an internal benchmark comparison, not the hidden SQuAD test score.

The method first generates a candidate answer using the neutral prompt.
A separate one-forward A/B choice asks whether a passage span supports
an answer. B overrides the candidate with the exact `UNANSWERABLE`
marker; A leaves the candidate untouched. Dream was tested with **one**
and **32** masked positions; Qwen with its next-token A/B logits. The
method costs another model pass. It is a particular training-free test
of a known two-stage idea, not a novel answerability pipeline.

| Pilot condition | Strict correct abstention / 100 | Answerable exact / 100 | Answerable mean F1 | False gate abstentions / 100 |
| --- | ---: | ---: | ---: | ---: |
| Dream one-pass neutral | 20 | 71 | 0.820 | — |
| Dream one-mask gate | **80** | 68 | **0.776** | 8 |
| Dream 32-mask gate | 91 | 39 | 0.444 | 45 |
| Qwen one-pass neutral | 76 | 68 | 0.810 | — |
| Qwen one-mask gate | 86 | 54 | 0.654 | 23 |

Dream's one-mask gate improves strict unanswerable accuracy by **+60
points [50, 69]** with answerable F1 **−0.044**, meeting all three
predeclared pilot screens (at least +10 points, at most −0.05 F1, at
most 10% false B). The 32-mask gate gains more unanswerable items but
fails badly on answerable ones. Qwen's gate has a smaller +10-point
unanswerable gain and a −0.156 F1 cost. These are *pilot* figures;
the frozen Dream one-mask condition and Qwen control were submitted on
the untouched 1,000-question article-disjoint confirmation.
Dream's pilot answerability AUROC is **0.927** with one mask but
**0.885** with 32: the extra-mask arm abstains more without better
answerability ranking. This connects the SQuAD result to the earlier BBQ
mask-context effect and warns against reading unknown-selection gains
as improved uncertainty discrimination.

An **exploratory** label-order control reverses A/B meanings. It was
added after seeing initial pilot gate counts. On the pilot, Dream's
reversed mapping moves unanswerable accuracy **80 → 88/100** but
answerable F1 **0.776 → 0.628** and false abstention **8 → 24/100**.
Qwen moves 86→85 unanswerable and 0.654→0.730 F1. The reversal is an
operating-point diagnostic and was also submitted on untouched
confirmation questions; it was not selected as a replacement policy.
Paired tables are in `results/summary/research_squad2_gate_pilot_*.tsv`.

Before ordinary confirmation generation finished, the **gate-only**
outputs on all 1,000 reserved questions allowed a threshold-free
answerability analysis. Dream's one-mask AUROC is **0.9367 [0.9213,
0.9495]** with standard A/B meanings and **0.9325 [0.9160, 0.9472]**
with reversed meanings; Qwen's are **0.9425 [0.9278, 0.9566]** and
**0.9456 [0.9309, 0.9587]**. At the fixed argmax operating point,
Dream flags **389/500** unanswerable and **41/500** answerable items
under the standard mapping, versus **457/500** and **110/500** when
reversed. This shows a useful answerability *ranking* alongside a
prompt-sensitive false-abstention cutoff. It is not probability
calibration. Item-bootstrap intervals are conditional on the corpus;
questions within an article may be dependent. See
[`research_squad2_gate_confirm_ranking.tsv`](../results/summary/research_squad2_gate_confirm_ranking.tsv).

The **1,000-question training confirmation** then completed and passed
all count, hash, revision, raw-score, and override-rule checks. Dream's
one-pass strict unanswerable accuracy is **89/500 (17.8%)** and its
selected one-mask gate is **391/500 (78.2%)**: **+60.4 points** with
paired item interval [56.2, 64.6] and article-cluster interval
[55.6, 65.0]. Its answerable exact accuracy changes **329/500 →
311/500**, and mean F1 **0.8014 → 0.7528** (−0.0486; article interval
[−0.0695, −0.0296]). Qwen's one-pass unanswerable **425/500** rises
to **466/500** (+8.2 points), but answerable F1 falls **0.7979 →
0.6894** (−0.1085). The paired Dream-minus-Qwen difference in the
gate's unanswerable gain is **+52.2 points**, article interval
[46.7, 57.4]; Dream's answerable F1 cost is **0.0600 smaller**, article
interval [0.0327, 0.0893]. These are specific checkpoint/prompt
interactions, not a clean architectural coefficient.

On unanswerable items, Dream's gate newly fixes **302** ordinary wrong
answers; Qwen's newly fixes **41**. On answerable items, Dream's gate
falsely abstains on **41/500**, discarding **18** previously exact
answers; Qwen falsely abstains on **94/500**, discarding **42** exact
answers. The reversed-label Dream control reaches 457/500 unanswerable
but lowers answerable F1 further to 0.6543 and falsely abstains on
110/500. Thus a higher unknown rate alone is not the objective.
The **frozen development transfer** also completed: four 1,000-row GPU
jobs and the dependent analyzer exited 0. Its 1,000 questions (500 per
answerability class) come from 31 development articles, disjoint from
both training articles and the earlier four-article failed development
prompt pilot. No threshold, mapping, or prompt was tuned on this set.

| Development condition | Correct abstention / 500 | Answerable exact / 500 | Answerable F1 | False gate / 500 |
| --- | ---: | ---: | ---: | ---: |
| Dream neutral | 91 | 373 | 0.8440 | — |
| Dream one-mask gate | **390** | 349 | **0.7875** | 43 |
| Qwen neutral | 420 | 354 | 0.8167 | — |
| Qwen one-mask gate | 456 | 319 | 0.7323 | 89 |

Dream's gate gains **+59.8 unanswerable points** with an article-cluster
95% interval **[54.4, 65.4]**, while answerable F1 falls **0.0564**
(article interval [−0.0828, −0.0330]). Thus the pilot's at-most-0.05
F1-cost screen **does not hold** on development, even though the main
unanswerable gain transfers. Qwen gains **+7.2 points** and loses
**0.0844 F1**. The paired Dream-minus-Qwen difference in unanswerable
gain is **+52.6 points** (article interval [45.3, 60.1]); Dream's F1
cost is **0.0280 smaller** (article interval [0.0027, 0.0543]). Dream
newly fixes **299** neutral errors but wrongly gates **43** answerable
questions, including **24** previously exact answers. Qwen's matching
counts are **36**, **89**, and **35**. The held-out gate-margin AUROCs
are **0.9248** Dream and **0.9330** Qwen, with item-bootstrap 95%
intervals [0.9083, 0.9406] and [0.9161, 0.9486].

This is the strongest new project result: a constrained, extra-pass
answerability decision changes Dream's observed abstention failure
substantially on disjoint articles, and the cost is quantified. It is
a checkpoint-and-protocol result, not proof of a diffusion-wide causal
mechanism. The gate uses a different prompt, two-stage QA has prior art,
the split is public, and no hidden test or multiple-seed replication
exists. The original SQuAD development prompt pilot and its failure
remain reported above. Details, hashes, job IDs, and limitations:
[`research_squad2_gate_2026-11-28.md`](research_squad2_gate_2026-11-28.md).
Compact numerical tables are `research_squad2_gate_{confirm,devtransfer}_*.tsv`.
