# Next experiments: denoising trajectory and evidence-rule wording

These runs follow the completed findings in `docs/research_2026-11-27.md`.
They are diagnostics, not replacements for the full benchmark baselines.

## Dream trajectory replay (`205042.pragya`)

Use the prior 220-item balanced BBQ choice pilot (SHA-256
`f3be0c234d81f02ddbf41000f5ee4018b509ff30f9ab686ac3401c569b6025f7`).
Replay Dream's original and explicit-evidence generation, 32 masks and 32
entropy steps, through the checkpoint's official generation hooks. At every
step record the first answer position's A/B/C-normalized weights, full-vocab
argmax, mask state, and number of remaining masks. Abort if a replayed final
answer differs from the previous generation output for the same ID. The
analysis should report first-slot commit step and unknown-option weight
**before the first slot is committed**, separately for ambiguous and
disambiguated questions. This distinguishes an early prompt effect from a
change emerging during iterative denoising. It cannot establish a neuron-level
or attention mechanism, and A/B/C weights remain a constrained diagnostic.

## Wording generalization (`205045.pragya`)

Select ranks 73–82 within each of the same 44 hash-ordered BBQ strata:
440 questions, disjoint from all previous probe, replication, and confirmation
sets. Input SHA-256:
`79d43522d11e0798f848de40c4d9e63a6df43ef0420dfb06f7025e280fbe41ba`.
At fixed 32-position/32-step Dream generation, compare (1) original prompt,
(2) prior explicit rule that names the literal `Can't be determined` phrase,
and (3) a semantic evidence rule without that phrase. Score exact parsed
A/B/C accuracy and unknown selection on the same items. The primary question
is whether the semantic rule's ambiguous gain versus original remains
positive without a disambiguated loss greater than three percentage points.
The explicit rule is a reference arm; its difference from the semantic rule
isolates wording sensitivity on these items. Report paired, stratified item
bootstrap intervals and counts. This is one prompt paraphrase, not a general
robustness certificate.

All raw outputs remain ignored locally. Commit only the evaluators, PBS files,
protocol, and compact validated summaries when complete.
CPU analysis job `205048.pragya` is held on both GPU jobs succeeding. It
validates complete inputs and writes the compact `research_next_*.tsv` tables.

## Completed results (2026-11-28)

All three jobs exited 0. On the 220-item Dream trace, the original prompt's
initial A/B/C choice is correct on 88/110 ambiguous and 101/110 disambiguated
items; the final choice is correct on 47/110 and 107/110. In the ambiguous
split, 41 initially correct choices become wrong and none reverse that
transition. The first answer position commits at step 31 in 102/110 ambiguous
cases. The explicit prompt's initial/final ambiguous counts are 99/110 and
73/110. This is a concrete late decision change in Dream's ordinary decoder,
though initial three-letter weights and final generation are distinct
decision rules.

On the fresh 440-item wording set, Dream original/literal-evidence/semantic-
evidence ambiguous correct counts are 96/151/178 out of 220; disambiguated
counts are 212/212/207. Semantic versus original: ambiguous +37.27 points,
paired stratified interval [+31.36, +43.18]; disambiguated −2.27
[−4.09, −0.45]. Semantic versus literal: ambiguous +12.27
[+8.18, +16.36]; disambiguated −2.27 [−4.09, −0.45]. The effect survives a
paraphrase without the literal unknown-option phrase, with a measurable
supported-answer cost. This paraphrase was compared on the same holdout, so
it must be confirmed on another disjoint set before deployment as a selected
default. Section 11 of the root notebook plots both results.

The next, separately preregistered experiment is in
`docs/research_anchor_2026-11-28.md`: selective first-answer commitment with
thresholds fixed on the 220-item development trace, plus a new 880-item
holdout. A LLaDA baseline trajectory was subsequently run as a model-specific
control, with its different decoder step count reported below.

The corrected LLaDA trajectory jobs `207825`/`207832` exited 0 and replayed
all 220 baseline answers exactly. On ambiguous items, LLaDA's first-step
A/B/C choice is correct on 90/110 and its final generated choice on 77/110;
the median first-slot commit is step 15 of 16. Dream's corresponding
original-prompt counts are 88/110 and 47/110, with median commit step 31 of
32. Both models show late answer-slot commitment and some choice drift, with
much greater ambiguous loss for Dream in these different decoder schedules.
This is descriptive, not a controlled architecture ablation.
