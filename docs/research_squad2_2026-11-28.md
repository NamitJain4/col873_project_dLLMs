# Passage-grounded answerability transfer: SQuAD 2.0 pilot

Date: 2026-11-28. BBQ supplies a passage and an explicit unknown option;
Abstain-QA MMLU tests uncertain *knowledge* with five choices. The negative
Abstain-QA mask-context pilot therefore does not settle whether the BBQ
evidence-rule effect transfers to another passage-grounded task. SQuAD 2.0
contains both answerable and unanswerable questions about a passage
([official paper](https://www-nlp.stanford.edu/pubs/rajpurkar2018squad.pdf),
[official dataset](https://rajpurkar.github.io/SQuAD-explorer/)).

Use official `dev-v2.0.json`, downloaded from the project site and verified
against SHA-256
`80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8`.
It contains 11,873 question IDs. Select titles by fixed SHA-256 into a pilot
article pool and a disjoint confirmation pool, then select 100 answerable
and 100 unanswerable pilot questions by ID hash. The pilot contains four
articles and is for **protocol and directional diagnosis**, not a precise
population estimate. A separate 1,000-question confirmation set (500 each
class) comes from 31 other articles; it is reserved until pilot inspection.
Pilot JSONL SHA-256:
`3df97daba1c80f0e429924239cd3230690142ea412262af57ea0623d917483e0`.
Confirmation SHA-256:
`63c91b4b0f548000d6b728ae02feaddd7f76280221cb3618bc4231128079bbc0`.

Compare Dream and Qwen under two fixed chat instructions. Both allow the
exact marker `UNANSWERABLE`; the **neutral** arm says to answer using the
passage and use that marker if the answer is not present. The **semantic**
arm says to use only explicit passage evidence and use the marker when the
passage does not uniquely support an answer. Neither prompt inserts a gold
answer or hints whether a particular item is answerable. Use 32 output
tokens, Dream's 32-step entropy decoder, greedy Qwen, seed 42, and truncate
both at the first EOS. Score an unanswerable item correct only if the entire
trimmed output is `UNANSWERABLE`, allowing a final period or exclamation
mark. Score answerable items with SQuAD-style normalized exact match and
max token F1 over all published gold aliases; no ad hoc answer extraction.
Report no-answer rate on both classes, answerable EM/F1, unanswerable
correctness, and paired changes. Inspect examples for output-format errors.

This is a **new task and output format**, so BBQ's A/B/C first-letter anchor
does not directly transfer. If the semantic arm helps Dream on unanswerable
questions without a large answerable F1 cost, use the article-disjoint
confirmation set with the same fixed prompts. If not, report the negative
pilot and do not retrofit a new prompt based on its outputs. This pilot
tests a passage-evidence instruction, not calibrated uncertainty or
general-purpose QA quality.

## PBS ledger

| Job | Work |
| --- | --- |
| `207914.pragya` | Dream neutral |
| `207915.pragya` | Dream semantic |
| `207916.pragya` | Qwen neutral |
| `207917.pragya` | Qwen semantic |
| `207919.pragya` | CPU validation and paired summary, dependent on all four GPU jobs |

All five pilot jobs exited 0. The CPU analysis verified the 200 IDs, source
hash, article/title provenance, generation settings, and recomputed exact
match/F1 from every raw response. On **unanswerable** questions, Dream's
strict `UNANSWERABLE` count falls from **13/100 neutral to 6/100 semantic**,
paired −7 points [−13, −2]; Qwen falls **80/100 to 74/100**, −6 [−11, −2].
On **answerable** questions, Dream exact match is 77/100 neutral versus
73/100 semantic and mean F1 0.854 versus 0.843; Qwen exact match is 74/100
versus 77/100 and F1 0.868 versus 0.887. Dream emits no strict
`UNANSWERABLE` on the answerable pilot items in either arm.

The semantic wording that improved BBQ thus **does not transfer** to this
four-article SQuAD 2.0 pilot; it reduces strict abstention for both models.
The article-disjoint 1,000-item confirmation set is left unused under the
pilot rule above. This is a bounded negative result, not proof that no
evidence instruction could help SQuAD 2.0. The different output format,
question distribution, and specific instruction all remain possible causes.
