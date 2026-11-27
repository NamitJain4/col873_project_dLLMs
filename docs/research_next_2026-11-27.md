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
