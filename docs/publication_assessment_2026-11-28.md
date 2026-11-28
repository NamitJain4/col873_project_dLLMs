# Publication assessment and next decision

This is an internal assessment, not a submission draft. As of 2026-11-28,
the root notebook contains complete assigned baselines, corrected Dream
likelihood scores, independent BBQ prompt replications, a masked-answer
context confirmation, a fresh combined-rule test, and a verified Dream
denoising trace. The selective first-answer commit experiment is running.

## What is genuinely strong

- The full assigned benchmarks are complete, and the corrected Dream score
  alignment prevents a material measurement error.
- Dream's explicit evidence rule replicated on disjoint BBQ samples at fixed
  generation settings. A generic careful-reading control explains only part
  of the improvement.
- The first-position mask-context effect is large on an independent 660-item
  sample and substantially larger for Dream than LLaDA. It has a measurable
  disambiguated-answer cost, which we report instead of hiding it.
- The official Dream generation replay reproduces final answers exactly and
  shows that initially correct ambiguous letter choices often change before
  a very late answer-position commitment. This motivates a causal decoder
  intervention that is now preregistered on a fresh 880-item sample.
- The JEPA-inspired auxiliary-loss pilot is a transparent negative result
  with newly trained matched CE controls, but its one-seed synthetic-email
  setup is too narrow for a broad conclusion about JEPA.

## Novelty check against existing work

[Prophet](https://arxiv.org/abs/2508.19982) already reports early answer
convergence in Dream and LLaDA and proposes early commitment. The
[EMNLP 2026 commit-frontier analysis](https://aclanthology.org/2026.findings-emnlp.2232/)
and [DecoCal](https://aclanthology.org/2026.acl-long.545/) examine trajectory
control and calibrated decoding. Therefore “diffusion LLMs know answers
early” and generic early commitment are **not new claims** here. Our possible
contribution is a careful *answerability and bias* study: how a late answer
commit changes abstention, how an evidence rule and mask context interact,
and whether a no-training decoder can improve ambiguous answers while
preserving supported answers. [Abstention inflation research](https://aclanthology.org/2026.emnlp-main.549/)
also shows why more abstention alone does not establish better uncertainty
handling.

## Current verdict

The present project is **strong for a course project** and could form the
basis of a workshop or short paper. It is **not yet ready for a competitive
main-conference submission**. The main open gaps are (1) a causal decoder
intervention confirmed on untouched data, (2) a second answerability dataset
beyond BBQ, (3) comparison to published early-commit/calibration decoders,
(4) robustness to prompt wording, steps, seed, and option order, and (5) a
human or validated quality assessment before making broad fairness claims.
The new 880-item selective-commit run addresses gap 1; it does not by itself
close the others.

## Next decision after the running jobs

If the selective-commit intervention improves ambiguous accuracy within the
predeclared disambiguated guardrail, prioritize a second answerability
benchmark and a published-decoder comparator. If it fails, report the
negative causal test and focus the project on measurement and a descriptive
abstention tradeoff. Do not search thresholds on the confirmation set.
