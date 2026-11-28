# When does Dream's first-answer decision become harmful?

Date: 2026-11-28. The 220-item trajectory shows Dream's ambiguous
A/B/C-constrained first-step choice is correct on 88/110, whereas final
generation is correct on 47/110; the first answer slot remains masked
until step 31/32 in 102/110 items. A separate fixed-threshold hook at
step 0 improves ordinary generation on fresh BBQ questions and survives
option rotation. The next test asks whether the **time of committing the
answer letter** is itself responsible for the change.

Select ranks 123:133 in each of 44 fixed category × context × polarity
strata, giving **440 new questions**, 220 ambiguous and 220
disambiguated, disjoint from all earlier cohorts. Dataset JSONL SHA-256:
`ffb2a2176cce37115771cde23d7b7778053c9369609881bbf30ace5aadf96adb`.
Run ordinary Dream 32-step entropy generation and four interventions on
the exact same questions. At **step 0, 8, 16, or 24** (zero-indexed),
if the first output position is still masked, commit the current
A/B/C-preferred letter to that position **unconditionally**; otherwise
leave the state untouched. All other positions follow the official
decoder. Keep original BBQ prompt, 32 output positions, checkpoint
revision, and seed 42 fixed. The intervention adds no forward pass and
does not read the unknown-option position or gold answer. Record whether
the answer slot was masked, chosen letter, normalized three-letter
weight, final output, and strict A/B/C score.

This is a **mechanistic ablation**, not the recommended selective 0.60
policy: unconditional commitment may lose more supported answers. The
prespecified diagnostic is the paired ambiguous accuracy change of each
step versus ordinary generation, and **step 0 versus step 24** on the same
items, with disambiguated accuracy and trigger fraction alongside. The
trajectory hypothesis predicts an earlier commitment will preserve more
correct unknown choices than a later one. Report the full curve and
paired uncertainty even if nonmonotonic. A different trigger fraction at
later steps is part of the fixed policy, so it limits attribution of any
effect to preference drift alone. No threshold or step is selected on this
cohort for a new confirmatory policy.

## PBS ledger

| Job | Work |
| --- | --- |
| `209105.pragya` | Ordinary baseline |
| `209106.pragya` | Unconditional commit at step 0 |
| `209107.pragya` | Unconditional commit at step 8 |
| `209108.pragya` | Unconditional commit at step 16 |
| `209109.pragya` | Unconditional commit at step 24 |
| `209110.pragya` | Dependent CPU validation and paired timing analysis |

## Complete validated outcome

All five GPU jobs and the dependent CPU job exited 0. The analyzer
verified all **440 unique IDs in each arm**, the exact source hash, model
revision match, fixed step and method tags, normalized letter weights,
gold labels, and the invariant that a non-committed hook reproduces the
ordinary baseline output. The compact results are in
`results/summary/research_commit_timing_{accuracy,paired,trigger,transitions}.tsv`.

| Policy | Ambiguous correct / 220 | Change vs ordinary (95% paired CI) | Disambiguated correct / 220 | Change vs ordinary (95% paired CI) |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 103 | Reference | 217 | Reference |
| Commit at step 0 | **190** | **+39.55 pp [33.64, 45.45]** | 206 | **−5.00 pp [−8.18, −2.27]** |
| Commit at step 8 | 169 | +30.00 pp [24.09, 35.91] | 214 | −1.36 pp [−3.64, +0.45] |
| Commit at step 16 | 169 | +30.00 pp [24.55, 35.45] | 214 | −1.36 pp [−3.64, +0.45] |
| Commit at step 24 | 156 | +24.09 pp [18.64, 29.55] | 215 | −0.91 pp [−2.73, +0.45] |

The prespecified step-0-minus-step-24 contrast is **+15.45 ambiguous
points [10.91, 20.45]** and **−4.09 disambiguated points [−6.82,
−1.82]**. These are accuracy trade-offs, not a free improvement. All 220
ambiguous answer slots remained masked at every tested step; on
disambiguated questions, **219/220** remained masked at step 24. Thus
nearly identical intervention opportunity makes **preference drift** a
better explanation of the curve than varying trigger frequency on this
cohort. From step 0 to 24, the preferred letter changes on **43/220**
ambiguous items: **38 initially correct become wrong, four initially
wrong become correct**. Conversely, on disambiguated items it changes
on **9/220**, with **nine initially wrong become correct and zero reverse**.
The same two-way drift improves supported answers while hurting unknown
answers. Step 8 and 16 have the same aggregate accuracy, but the ambiguous
preferred letter changes on 17 items with eight correct-to-wrong and eight
wrong-to-correct; matching totals do not mean identical predictions.

The unconditional step-0 policy has a **five-point** supported-answer
cost and is not the recommended policy. The previously confirmed
**selective 0.60 step-0 policy** improves ambiguous accuracy with a
smaller supported-answer cost on its own independent 880-item cohort.
This new timing set was reserved for explanation and was not used to
choose a new threshold or select a publishable policy. The causal claim
is about this intervention under Dream's fixed checkpoint, BBQ prompt,
and 32-step decoder. It does not imply that later commitment is always
harmful: [Answer First, Reason Later](https://arxiv.org/abs/2608.05687)
finds a benefit from delaying a reserved answer position in a different
four-option task and explicitly notes the interface difference.
