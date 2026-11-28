# Published decoder comparator audit

**28 November 2026, read-only source inspection.** The
[Prophet paper](https://arxiv.org/abs/2508.19982) reports early answer
convergence and a training-free early-exit decoder, including results on
LLaDA and Dream. The [official repository](https://github.com/pixeli99/Prophet)
was inspected at HEAD commit `460afe41c7063a29a9893675aca07b985997bb83`.
Its `generate_earlyexit.py` `generate()` function
describes itself as **LLaDA generation**. It uses low-confidence token
transfer, a user-supplied `answer_start_pos`, a fixed **five-token** answer
region, and an average top-two **full-vocabulary logit gap**. Its default
phase thresholds are **7.5, 5.0, 2.5** (early/mid/late), and a trigger
fills *all remaining masks* with current predictions and ends decoding.
The repository demo sets an estimated answer offset 100 tokens into a
128-token generation. The public script does **not** expose a Dream
`diffusion_generate` adapter matching our 32-step entropy path, nor a
first-answer-only hook with our normalized A/B/C threshold. See
[the inspected official function](https://github.com/pixeli99/Prophet/blob/460afe41c7063a29a9893675aca07b985997bb83/generate_earlyexit.py).

Consequently, labeling our current Dream experiment as “Prophet” or
comparing its percentages directly to the paper would be misleading.
The practical comparator is a clearly labeled **Prophet-style adaptation**
on the same Dream checkpoint and BBQ prompts, validated with a no-trigger
replay and with steps/forward-pass count recorded. A second route is to
run the released LLaDA function as an official-code comparator on a
matched LLaDA cohort, but its answer-region offset, five-token averaging,
and whole-canvas exit differ from our one-letter policy. Either route
requires freezing any new threshold on development data and a fresh
question set for claims of improvement. This source audit is not an
unreported benchmark result.

[DecoCal](https://aclanthology.org/2026.acl-long.545/) and
[UNCODE](https://aclanthology.org/2026.acl-long.311/) further show that
token confidence and reveal order have established published controls.
The strongest defensible project claim is the **answerability-specific
trade-off and external boundary**, not invention of early commitment.
