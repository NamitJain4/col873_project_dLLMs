# Fresh passage-answerability gate study

**Pre-run protocol, 28 November 2026.** The previous 200-question SQuAD
2.0 *development* pilot showed that merely rephrasing the evidence rule
reduced Dream's strict abstention. Its reserved 1,000 development questions
remain unused. This is a **new, separately labeled study** using official
SQuAD 2.0 **training** questions. No item or article from that development
pilot enters this study. The original train JSON is from the
[official site](https://rajpurkar.github.io/SQuAD-explorer/), SHA-256
`68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002`.
The original training split has 130,319 questions in 442 articles.
Deterministic title and question hashes create a balanced **200-item pilot**
(100 answerable, 100 unanswerable; 51 articles) and an article-disjoint
**1,000-item confirmation** (500 per class; 355 articles). Prepared JSONL
hashes are `99d10327857c043b47dfe80ea4a5e311e402aa53d72e5f563903b213832f1be7`
and `fdb0c6aee990e0e1015121ba6a961b364a295ba37ff76fede59911d0bd37f69d`.
Both prepared sets are Git-ignored; source code reconstructs them.

## Question and fixed conditions

Does a **separate answerability decision** recover Dream's missing
`UNANSWERABLE` responses on passage QA without discarding too many
correct supported answers? This is an old QA design pattern, including
[read-then-verify](https://arxiv.org/abs/1808.05759), and not a new
two-stage algorithm. Recent
[answerability-probing work](https://aclanthology.org/2026.wmt-main.129/)
also separates an answerability decision from answer generation, using a
trained activation probe in a cross-lingual task. Our fixed A/B logits
are a training-free, task-specific diagnostic, not its reproduction.
This study tests whether the particular Dream checkpoint
exposes an answerability signal in a constrained first-token decision.

Run the existing **neutral single-pass** prompt and 32-token, 32-step
first-EOS generation for Dream and greedy Qwen. Score strict marker
accuracy on unanswerable items and SQuAD-normalized exact match/F1 on
answerable items. Separately ask the same model to choose **A** if a span
in the passage answers the question, or **B** if the passage cannot answer
it. Use one forward pass to compare the A/B token logits. Dream has two
predeclared contexts: **one** masked first-answer position and **32**
masked answer positions. Qwen uses its next-token logits (one position).
Use each checkpoint's pinned revision and seed 42. The classifier prompt
is fixed in `scripts/eval_squad2_gate_choice.py`; it never contains a
gold answer or known answerability flag.

For the **two-stage override**, if the classifier chooses B, return the
exact marker `UNANSWERABLE`; if it chooses A, retain the independently
generated neutral response. Thus the gate can improve unanswerable marker
accuracy and harm answerable accuracy, but does not change a candidate
answer's wording. Both candidate generation and gate scoring are run for
every item; the method uses an additional model forward pass and is not
compute-matched to the single-pass baseline. Report gate sensitivity and
specificity, false abstention, strict unanswerable accuracy, answerable
EM/F1, balanced accuracy, and paired uncertainty.

**Pilot decision rule.** For Dream, a mask variant passes if the gate
increases unanswerable strict marker accuracy by at least **10 percentage
points** versus its own neutral baseline, lowers answerable mean F1 by no
more than **0.05**, and gives no more than **10%** false B decisions on
answerable items. These point-estimate gates screen utility; they are not
significance tests. If neither passes, stop and report both negative
results. If one passes, freeze it. If both pass, choose the larger
unanswerable gain, then the smaller F1 cost, then one mask on an exact tie.
Run the chosen Dream setting and the fixed Qwen control on the 1,000
article-disjoint questions once. The confirmation set must not tune a
threshold, wording, or mask count. Any improvement is conditional on
SQuAD train articles and this two-pass protocol; it does not establish
general diffusion or real-world safety.

### Label-order stress control, added before confirmation

After inspecting the *pilot's gate-only* counts (80 B decisions on 100
unanswerable and eight on 100 answerable at Dream mask1; mask32: 91 and
45), we added a **separately labeled exploratory control**: reverse the
two letter meanings in the same classifier prompt, making A mean
unanswerable and B mean answerable. This was added after seeing initial
pilot counts, so the pilot reversal is **not** a preregistered independent
claim. It diagnoses whether the apparent gate signal is largely a letter
prior. If the original Dream gate passes the frozen pilot criterion, run
the reversed one-mask gate on the untouched 1,000-item confirmation too,
without selecting or tuning from it. Report both mappings side by side;
do not substitute the reversed arm for the selected policy after seeing
confirmation results.

## Job ledger

| PBS ID | Fixed work |
| --- | --- |
| `209991.pragya` | Dream neutral pilot generation |
| `209992.pragya` | Dream one-mask answerability choice |
| `209993.pragya` | Dream 32-mask answerability choice |
| `209994.pragya` | Qwen neutral pilot generation |
| `209995.pragya` | Qwen next-token answerability choice |
| `209997.pragya` | Dependent CPU validation, paired analysis, and frozen pilot gate |
| `210014.pragya` / `210015.pragya` | Exploratory reversed-label pilot for Dream / Qwen |
| `210019.pragya` | Dependent reversed-label pilot analysis |
| `210034`–`210036.pragya` | Dream confirmation: neutral generation, selected one-mask gate, reversed-label gate |
| `210037`–`210039.pragya` | Qwen confirmation: neutral generation, one-mask gate, reversed-label gate |
| `210040.pragya` | Dependent main confirmation analysis |
| `210041.pragya` | Dependent reversed-label confirmation analysis |
| `210235`–`210238.pragya` | Frozen train-to-dev transfer: Dream neutral/gate, Qwen neutral/gate |
| `210241.pragya` | Dependent transfer validation and paired analysis |

The final result, including failure or stopped confirmation, will be
appended here and to the root walkthrough and complete experiment record.

## Validated pilot and frozen decision

All five primary GPU pilot jobs plus CPU job `209997` exited 0. The CPU
analysis checked the full 200 IDs in every arm, source/model revisions,
input hashes, exact scoring from generated text, and normalized A/B
weights. The predeclared gate selected **Dream mask1**; the confirmation
jobs above use that choice without changing prompts or thresholds.

| Model / policy | Unanswerable strict correct / 100 | Answerable exact / 100 | Answerable mean F1 | Gate says unanswerable on answerable / 100 |
| --- | ---: | ---: | ---: | ---: |
| Dream neutral one pass | 20 | 71 | 0.820 | — |
| Dream one-mask gate | **80** | 68 | **0.776** | 8 |
| Dream 32-mask gate | 91 | 39 | 0.444 | 45 |
| Qwen neutral one pass | 76 | 68 | 0.810 | — |
| Qwen one-mask gate | 86 | 54 | 0.654 | 23 |

Dream's one-mask override improves unanswerable accuracy by **+60 points
[50, 69]** on the paired pilot and lowers answerable mean F1 by **0.044
[−0.086, −0.010]**; 8% of answerable items get a false B decision. It
passes all three frozen pilot screens. The 32-mask arm yields +71 points
unanswerable but loses 0.376 answerable F1 and flags 45% answerable;
it **fails** the utility and false-abstention screens. Qwen's one-mask
gate yields +10 points unanswerable but costs 0.156 F1, showing that a
binary gate is not automatically helpful for the AR comparator.
Dream's pilot A/B-margin AUROC also falls **0.927 → 0.885** from one to
32 masks. More masks produce more abstention but worse answerability
ranking, consistent with an operating-point shift rather than better
discrimination. This limits the interpretation of the earlier BBQ
mask-context gain.

The separately labeled reversed-label pilot (jobs `210014`, `210015`,
`210019`, all exit 0) makes **A** mean unanswerable. Dream's reversed
one-mask gate gets **88/100** unanswerable but only **56/100** answerable
exact and F1 **0.628**; it says unanswerable on **24/100** answerable
questions. Relative to the standard mapping, this is **+8** unanswerable
points with **−0.148** answerable F1. Qwen's reversed mapping changes
86→85 unanswerable, 54→61 answerable exact, and 0.654→0.730 F1.
The letter mapping is therefore an important operating-point variable;
the reversed arm was added after seeing pilot gate-only counts and is
reported as a stress control, not a selected policy. See compact pilot
accuracy, paired, decision, and reversal TSVs in `results/summary/`.

### Threshold-free gate ranking on the untouched confirmation questions

The one-mask **A/B logit margin** can be ranked without selecting any
threshold or depending on the final generated answer. On all 1,000
reserved questions, the unanswerable-vs-answerable AUROC is **0.9367**
[0.9213, 0.9495] for Dream with the standard mapping and **0.9325**
[0.9160, 0.9472] when A/B meanings are reversed. Qwen's corresponding
AUROCs are **0.9425** [0.9278, 0.9566] and **0.9456** [0.9309,
0.9587]. Intervals are class-stratified item bootstraps; articles can
contain multiple questions, so they describe item variation conditional
on this corpus. The standard-mapping Dream gate marks **389/500**
unanswerable and **41/500** answerable questions as unanswerable;
the reversed mapping marks **457/500** and **110/500**. Thus Dream's
one-forward signal *ranks* answerability well under both mappings,
while the zero-gap decision point and false-abstention rate move with
the prompt/letter mapping. This is evidence of a usable constrained
answerability signal, **not proof of calibrated probabilities**. See
`research_squad2_gate_confirm_ranking.tsv`; final-answer effects are
reported below.

### Complete training-split confirmation

All six 1,000-row GPU outputs and both dependent CPU analyzers exited 0.
The analyzers rechecked source hashes, complete IDs, pinned revisions,
gold answerability, generated-answer EM/F1, normalized A/B weights, and
the exact override rule. The main estimate has both paired item and
article-cluster bootstrap intervals. **This 1,000-row set was untouched
during pilot selection.**

| Model / arm | Unanswerable strict correct / 500 | Answerable exact / 500 | Answerable mean F1 | False gate abstentions / 500 |
| --- | ---: | ---: | ---: | ---: |
| Dream neutral | **89** (17.8%) | 329 (65.8%) | 0.8014 | — |
| Dream selected one-mask gate | **391** (78.2%) | 311 (62.2%) | **0.7528** | 41 |
| Qwen neutral | 425 (85.0%) | 320 (64.0%) | 0.7979 | — |
| Qwen one-mask gate | 466 (93.2%) | 278 (55.6%) | 0.6894 | 94 |

Dream's selected gate changes unanswerable accuracy by **+60.4 points**;
paired item 95% interval **[56.2, 64.6]**, article-cluster interval
**[55.6, 65.0]**. Its answerable F1 changes by **−0.0486**; item
interval [−0.0665, −0.0321], article interval [−0.0695, −0.0296].
The point estimate remains near the pilot's five-hundredths cost
screen, but the interval includes larger costs. Qwen's changes are
**+8.2 points** [5.8, 10.6] unanswerable and **−0.1085**
[−0.1351, −0.0843] answerable F1 (item intervals). The matched-item
**Dream-minus-Qwen difference in gate effect** is **+52.2 points**
[47.0, 57.2] by item bootstrap and [46.7, 57.4] by article-cluster
bootstrap; the difference in answerable F1 effects is **+0.0600**
[0.0348, 0.0872] item and [0.0327, 0.0893] article. This is an
interaction among these fixed checkpoints and prompts, not an isolated
architecture effect.

The error-overlap audit explains the trade-off. Dream's gate marks
**389/500** unanswerable items B; **87** of those were already
`UNANSWERABLE` under neutral generation, so **302** are newly corrected.
It also marks **41/500** answerable items B, including **18** neutral
answers that were exactly correct. Qwen newly corrects only **41**
unanswerable items while falsely gating **94** answerable, including
**42** originally exact answers. The reversed-label Dream control reaches
**457/500** unanswerable correct but drops answerable F1 to **0.6543**
and falsely abstains on **110/500**. That mapping was not selected by
the pilot and is a robustness/operating-point diagnostic, not a better
policy under the fixed utility screen.

Compact validated tables: `research_squad2_gate_confirm_{accuracy,paired,interaction,error_overlap,reversal_accuracy,reversal_paired,ranking}.tsv`.

### Frozen train-to-development transfer, declared before any transfer outputs

The selected one-mask Dream gate also has a stronger available transfer
test: the **1,000 previously reserved SQuAD 2.0 development questions**
from 31 articles, SHA-256
`63c91b4b0f548000d6b728ae02feaddd7f76280221cb3618bc4231128079bbc0`.
The original official development source SHA-256 is
`80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8`.
The train and development article-title sets have **zero overlap**;
these 31 development articles are also disjoint from the earlier
four-article failed prompt pilot. We freeze **exactly the train-pilot
selected Dream mask1 method** and the unchanged Qwen mask1 control,
with each model's neutral one-pass baseline. No threshold, mapping,
prompt, or mask count is selected from train confirmation or development
results. The transfer estimate will be reported whether positive or
negative. It remains a public development split, not the hidden SQuAD
test set, and the team's prior dev-prompt failure is disclosed; this
is a new two-stage method rather than a retrofit of that failed prompt.

All four 1,000-row GPU jobs (`210235`–`210238`) and the dependent CPU
analyzer (`210241`) exited 0. The analyzer validated the exact prepared
file hash and question IDs, pinned model revisions, gold labels, raw
answers, gate weights, final-answer scores, and the frozen override rule.
Its paired intervals resample items; the second interval resamples whole
articles, preserving question dependence within a title.

| Development model / arm | Strict correct abstention / 500 | Answerable exact / 500 | Answerable mean F1 | False gate abstentions / 500 |
| --- | ---: | ---: | ---: | ---: |
| Dream neutral | **91** (18.2%) | 373 (74.6%) | 0.8440 | — |
| Dream selected one-mask gate | **390** (78.0%) | 349 (69.8%) | **0.7875** | 43 |
| Qwen neutral | 420 (84.0%) | 354 (70.8%) | 0.8167 | — |
| Qwen one-mask gate | 456 (91.2%) | 319 (63.8%) | 0.7323 | 89 |

Dream's selected gate gives **+59.8 unanswerable points** (paired item
95% interval [55.4, 64.2]; article-cluster [54.4, 65.4]) and costs
**0.0564 answerable F1** (item interval [−0.0758, −0.0382]; article
[−0.0828, −0.0330]). The loss is slightly larger than the pilot's
0.05-F1 selection guardrail, so the guardrail is **not maintained** on
this development set. Qwen gains **+7.2 unanswerable points** (article
[4.2, 10.7]) and loses **0.0844 answerable F1** (article [−0.1127,
−0.0587]). The paired Dream-minus-Qwen difference in gate effect is
**+52.6 unanswerable points** (item [47.6, 57.8]; article [45.3,
60.1]). Its answerable F1 cost is **0.0280 smaller** than Qwen's
(article [0.0027, 0.0543]); this contrast is weaker than on training.
The same-item comparison and article intervals support an interaction
for these checkpoints and prompts, not a causal architecture claim.

The error audit finds **299** newly corrected Dream unanswerable items:
389 are marked B, 90 of them already had a correct neutral abstention.
It also flags **43** answerable items, discarding **24** previously
exact answers. Qwen newly corrects **36** unanswerable items and flags
**89** answerable ones, discarding **35** previously exact answers.
These counts explain why the gate's strong classification signal does
not translate into a free overall gain.

The gate-only development outputs also passed exact ID/hash/revision
validation. Dream's standard one-mask answerability AUROC is **0.9248**
[0.9083, 0.9406], with **389/500** unanswerable detections and
**43/500** false abstentions. Qwen is **0.9330** [0.9161, 0.9486],
with **454/500** and **89/500**. The ranking resembles the training
confirmation despite the article split. AUROC uses class-stratified
item bootstrap, not article bootstrap. The A/B signal is elicited with
a different prompt and an extra forward pass; it does not establish
that ordinary generation exposes the same internal decision. This is
public development data, not a hidden test, and the checkpoints may
have encountered public SQuAD material during pretraining. See compact
`research_squad2_gate_devtransfer_{accuracy,paired,interaction,error_overlap,ranking}.tsv`.
