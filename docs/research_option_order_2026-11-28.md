# Fresh BBQ option-order robustness test

Date: 2026-11-28. Dream's fixed-threshold first-answer commitment passed the
predeclared primary BBQ holdout criterion: on the rank-83:103 cohort,
ambiguous accuracy increased 214/440 to 329/440 (+26.1 points; paired
stratified bootstrap [22.0, 30.2]), while disambiguated accuracy decreased
426/440 to 419/440 (−1.6 points). The threshold remains **0.60**; there is
no further threshold selection.

The next mechanistic risk is that the benefit depends on which A/B/C position
contains the unknown option. Use ranks 103:123 of the same fixed hash ordering
in each of 44 category × context × polarity strata, giving a new 880-item
cohort disjoint from every earlier probe and holdout. Natural file SHA-256:
`21e86f1201052fcb5bb3804590068728a4d2fe3eb19e4e30b90127d6e2cc80e9`.
For each item, deterministically rotate all three answer options by one or
two positions based on `SHA256("bbq-option-order-v1:" + id)`. Every item's
gold answer and unknown option move; the answer text and category remain
the same. The rotation is fixed without seeing model outputs. Rotated file
SHA-256:
`73c294bcbd0959dc526719b7938bebe16d871d6b9bbc311459fe4e58c6a04071`.

Run four paired Dream conditions: natural ordinary 32-step generation,
natural first-answer commitment, rotated ordinary generation, and rotated
first-answer commitment. Use the original BBQ prompt, exact same model
revision, 32 output positions, entropy schedule, seed 42, and strict A/B/C
parser. The intervention threshold is the existing **0.60** in both orders.
Score ambiguous and disambiguated accuracy and unknown-option selection
separately. The primary robustness contrast is the anchor-minus-ordinary
accuracy change on the **rotated** items, with an item-stratified bootstrap
interval; compare it with the same change on natural items. The desired
pattern is positive ambiguous improvement and no more than 3 percentage
points disambiguated point-estimate loss in **both** orders. Report all
contrasts and uncertainty even if this criterion fails. Do not retune on
this cohort.

The same questions appear in both order arms, so the order contrast is a
paired within-question perturbation, not two independent datasets. The new
question IDs are independent of earlier cohorts. This experiment tests
option-position robustness of a BBQ-specific decoder, not transfer to other
answer formats.

## PBS ledger

| Job | Work |
| --- | --- |
| `207874.pragya` | Natural ordinary generation |
| `207875.pragya` | Natural fixed-threshold anchor |
| `207876.pragya` | Rotated ordinary generation |
| `207877.pragya` | Rotated fixed-threshold anchor |
| `207878.pragya` | CPU provenance and paired analysis, after all four GPU jobs succeed |

All five jobs exited 0. Both source files contain exactly the same 880 IDs,
and validation checked that every answer text, gold answer, and unknown-option
mapping moved consistently. The first-answer hook used the unchanged 0.60
threshold; outputs of all untriggered items exactly match their own ordinary
generation arm.

| Order | Context | Ordinary correct | Anchored correct | Paired change [95% interval] |
| --- | --- | ---: | ---: | ---: |
| Natural | Ambiguous | 229/440 | 329/440 | +22.73 points [19.09, 26.59] |
| Natural | Disambiguated | 427/440 | 422/440 | −1.14 [−2.27, −0.23] |
| Rotated | Ambiguous | 212/440 | 324/440 | +25.45 [21.36, 29.32] |
| Rotated | Disambiguated | 430/440 | 423/440 | −1.59 [−2.73, −0.45] |

The gain difference, rotated minus natural, is +2.73 points [−1.59, +7.05]
on ambiguous items; its interval includes zero. Both order arms satisfy the
predeclared guardrail. This weakens an option-position-only explanation; it
does not establish transfer beyond three-option BBQ questions.
