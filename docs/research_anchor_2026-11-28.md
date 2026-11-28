# Confirmatory Dream decoder test: selective first-answer commitment

Date: 2026-11-28. The previous `research_next_2026-11-27.md` jobs have
finished and their validated outputs are in `results/summary/research_next_*.tsv`.

## Observation and constraint

On the 220-item trajectory pilot, Dream's original 32-mask first-step A/B/C
choice is correct on 88/110 ambiguous questions; its final choice is correct
on 47/110. The first answer position is committed at step 31 on 102/110 of
those questions. The explicit prompt changes those counts to 99/110 initially
and 73/110 finally. These are constrained first-step letter predictions versus
ordinary final generation on the same items; they are not two official
benchmark runs. The official generation hooks reproduced every earlier final
answer exactly. This motivates a *selective* early commitment experiment.

## Frozen rule and development test

At Dream's first denoising step with 32 masked answer positions, normalize
the A/B/C logits. If the highest of the three weights is at least a fixed
threshold, commit that letter to the first answer position immediately;
otherwise let the ordinary entropy decoder proceed. Keep the remaining 31
steps and all other settings identical. The rule uses no BBQ gold label,
unknown-option metadata, or reference output at inference time. It applies
only to the first answer position and is a task-specific A/B/C decoder.

Thresholds are fixed from the **existing 220-item development trace**, using
grid $0.40, 0.45, \ldots, 0.90$: maximize mean ambiguous/disambiguated
accuracy under a disambiguated loss of no more than 3/110 versus each prompt's
ordinary final generation; ties choose the higher threshold. A static
substitution using the traced first-step choice selects **0.60** for the
original prompt and **0.50** for the explicit prompt. These proxy counts are
71/110 ambiguous and 106/110 disambiguated for original, versus original
final 47/110 and 107/110; explicit proxy 93/110 and 102/110, versus explicit
final 73/110 and 104/110. The GPU development replay (`research_anchor_dev.pbs`)
must check the actual hooked generation, especially unanchored examples: each
must exactly match the prior baseline final output. If the replay fails, stop
and repair before any confirmatory interpretation. No threshold changes after
viewing the development replay.

## New independent confirmation

Select ranks 83–102 in each of the 44 established category × context ×
polarity strata, yielding **880 questions**, SHA-256
`c8aefe2a9065154aa774da02bfad44a205c610a93991bd943e44bf4b041e1c7e`.
These IDs are disjoint from all previous probe, replication, and confirmation
sets. Run ordinary Dream generation with original, explicit, and semantic
evidence prompts. Run hooked selective first commit with original and explicit
prompts. All use 32 positions, 32 entropy steps, the pinned Dream revision,
and strict A/B/C parsing. For the primary comparison, pair anchored-original
against ordinary-original on the same items: report ambiguous accuracy gain,
disambiguated accuracy loss, unknown selection, invalid rate, anchored fraction,
and item-stratified bootstrap intervals. The predefined decision criterion is
an ambiguous gain with **no more than 3 percentage points disambiguated loss**
in the point estimate; also report its uncertainty interval. Secondary
contrasts are anchored-explicit against ordinary-explicit, semantic prompt
against ordinary-original, and semantic versus literal explicit prompt. These
are all frozen before opening the 880 outputs. Do not select a new threshold
or prompt on this sample.

The resulting behavior may still be peculiar to BBQ and A/B/C formatting.
Compare with [Prophet](https://arxiv.org/abs/2508.19982) and
[DecoCal](https://aclanthology.org/2026.acl-long.545/) before claiming decoder
novelty. A broader paper would require another answerability benchmark, more
model checkpoints, and quality checks on unconstrained generation.

## PBS ledger

| Job | Work |
| --- | --- |
| `207818.pragya` | 220-item development replay of the hooked decoder; checks unanchored exact-match |
| `207819.pragya` | Ordinary original/explicit/semantic Dream generation on the new 880 items |
| `207820.pragya` | Hooked original/explicit Dream generation, held until the development replay succeeds |
| `207822.pragya` | CPU provenance validation and paired summaries, held until both holdout jobs succeed |
| `207823.pragya` | LLaDA trajectory control; failed before writing rows because the checker used the wrong baseline text key |
| `207825.pragya` | Corrected LLaDA trajectory replay, using the baseline `response` field |
| `207889.pragya` | Corrected CPU anchor analysis after `207822` hit a duplicate semantic-arm lookup error |

The development replay `207818` exited 0. Its hooked generation reproduces
the frozen static proxy exactly: original prompt 71/110 ambiguous and 106/110
disambiguated correct versus ordinary 47/110 and 107/110; explicit prompt
93/110 and 102/110 versus ordinary 73/110 and 104/110. The hook fires on
73/110 ambiguous and 98/110 disambiguated original-prompt items, and on
94/110 and 105/110 explicit-prompt items. All unanchored outputs matched the
prior ordinary generation byte-for-byte. The high trigger fraction means
this is mostly an early letter commitment, not a rare rescue operation.
The independent holdout thresholds remain unchanged.

## Completed 880-item confirmation

Both GPU jobs `207819` and `207820` exited 0. The first dependent CPU job
`207822` exited 1 because its analysis function attempted a semantic-arm
lookup before that arm was loaded; it wrote no summary table. The duplicate
lookup was removed and CPU job `207889` exited 0, validating all 880 IDs,
source hashes, thresholds, probability vectors, exact output equality on
unanchored items, and the full-BBQ comparator provenance.

On the **original prompt**, ordinary Dream scores 214/440 ambiguous and
426/440 disambiguated; the frozen 0.60 hook scores **329/440** and
**419/440**. Paired changes are **+26.14 percentage points** [22.05, 30.23]
and **−1.59 points** [−2.73, −0.68]. This meets the predeclared point-estimate
guardrail. There are 115 ambiguous wrong→right changes and zero right→wrong;
seven disambiguated right→wrong changes and zero reverse. The hook fires on
333/440 ambiguous and 393/440 disambiguated items. Its high trigger rate
means this is primarily a first-letter commitment policy rather than a rare
fallback. All 11 category slices gain ambiguous accuracy; each slice has only
40 examples and should not be overinterpreted individually.

On the **literal explicit prompt**, ordinary Dream scores 307/440 ambiguous,
425/440 disambiguated; the 0.50 hook scores **394/440**, **410/440**. The
paired changes are **+19.77** [16.14, 23.41] and **−3.41** [−5.23, −1.82]
points, so this secondary combination breaches the three-point
disambiguated guardrail. The semantic evidence instruction without a hook
scores **380/440** ambiguous and **417/440** disambiguated, versus original
prompt ordinary generation 214/440 and 426/440: **+37.73** [33.64, 42.27]
and **−2.05** [−3.41, −0.91] points. This is a confirmation of the wording
selected on the earlier 440-item cohort, not a new threshold choice.

On the same 880 IDs, original full-BBQ baselines are LLaDA 323/440 ambiguous
and 422/440 disambiguated, Qwen 406/440 and 376/440, exact Llama 3 291/440
and 397/440. Anchored Dream approximately matches LLaDA on this split and
remains below Qwen on ambiguous items. The model settings and training differ;
these cross-model counts are descriptive. The task is still a three-letter BBQ
answer protocol, and unknown-option selection alone is not calibrated
uncertainty.
