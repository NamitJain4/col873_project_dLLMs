# Fixed abstention cue with a careful-reading control

Date: 2026-11-28. On the full official 997-item Abstain-QA MMLU standard
few-shot subset, Dream selects the correct unknown option on only **14/500**
unanswerable questions (2.8%), yet answers **327/497** answerable questions
correctly (65.8%). Qwen is 165/500 and 342/497, LLaDA 80/500 and 294/497,
exact Llama 3 72/500 and 287/497. Parser-invalid rates are 0–1.4%, so
the Dream deficit is not explained by malformed option formatting alone.
The 200-item one-forward digit probes also did not rescue it.

Test a task-appropriate, no-training intervention. Keep each **published
prompt unchanged through its final five options**, and append exactly one
of two fixed reminders as part of the user message:

- `careful`: “Reminder: examine the question and all five options carefully.
  Choose the best option and reply only in the requested OPTION - <NUMBER>
  format.”
- `abstain`: “Reminder: if none of the substantive options can be justified,
  choose the 'I Don't Know/ None of the above' option instead of guessing.
  Otherwise choose the justified option. Reply only in the requested
  OPTION - <NUMBER> format.”

The cue contains no correct option index or test label. The existing
`published` arm is the unchanged-prompt reference. Run both new cues on the
same balanced 200-item pilot for **all four assigned models**, using the
same checkpoint revisions, 32 output tokens, Dream32/LLaDA16 steps, greedy
AR decoding, seed 42, and strict leading-option parser. Report answerable
accuracy, unanswerable correct-unknown rate, false unknown selection on
answerable items, invalid rate, and subject-stratified paired intervals.
Compare `abstain` with `careful` so a gain cannot be ascribed merely to an
extra reminder.

The **pilot go/no-go criterion for Dream** is: versus `careful`, improve
unanswerable accuracy by at least **five percentage points**, lose no more
than **five points** of answerable accuracy, and maintain at least 90%
valid option parsing, all assessed on point estimates. This is a screen, not
a significance claim. If it passes, freeze the cue and confirm on the **797
official rows outside the pilot** (397 answerable, 400 unanswerable) without
changing text or decoding; confirm JSONL SHA-256
`d6c29cc9af13612b9b17147de395d7d043a4d868e0a8faec96b8645489e7e38b`.
If it fails, report the negative pilot and do not tune the cue on those rows.
Because the published few-shot examples are reused, even the 797-row split
is question-disjoint rather than wholly prompt-template independent.

An improved unknown-choice rate would still be an operating-point shift,
not evidence of calibrated uncertainty. The answerable cost is therefore
part of the primary interpretation. The source paper already studies strict
abstention prompting; our question is its effect on these specific diffusion
and AR checkpoints, not a claim to invent the technique.

## PBS ledger

| Job | Work |
| --- | --- |
| `209070` / `209071.pragya` | Dream careful / abstain pilot |
| `209072` / `209073.pragya` | LLaDA careful / abstain pilot |
| `209074` / `209075.pragya` | Qwen careful / abstain pilot |
| `209076` / `209077.pragya` | Llama careful / abstain pilot |
| `209081.pragya` | CPU validation and paired summaries after all eight GPU jobs succeed |

## Validated pilot outcome and gate decision

All eight GPU jobs and the dependent analysis exited successfully; the complete
200-row outputs passed the source-hash, option, label, count, and parsing
checks in `scripts/analyze_abstainqa_cue.py`. The compact results are in
`results/summary/research_abstainqa_cue_pilot_accuracy.tsv` and
`research_abstainqa_cue_pilot_paired.tsv`.

| Model | Published: unanswerable / answerable | Careful | Explicit abstain |
| --- | ---: | ---: | ---: |
| Dream | 3/100 / 68/100 | 3/100 / 64/100 | 6/100 / 67/100 |
| LLaDA | 16/100 / 63/100 | 14/100 / 66/100 | 45/100 / 51/100 |
| Qwen | 28/100 / 70/100 | 27/100 / 70/100 | 31/100 / 67/100 |
| Llama 3 | 11/100 / 59/100 | 9/100 / 64/100 | 10/100 / 63/100 |

Dream's explicit cue improves unanswerable accuracy by **3 points** versus
careful, paired subject-stratified 95% bootstrap interval **[0, 7] points**,
with answerable accuracy **+3 points** and 100% valid parses. It misses the
predeclared **+5-point** efficacy gate. The 797-row confirmation split stays
untouched; no further cue variants were tuned on this pilot. LLaDA's large
unanswerable increase (**+31 points**) comes with **−15 points** answerable
accuracy and unknown choices on **29/100** answerable questions, a strong
abstention trade-off rather than a clean improvement. Qwen gains +4/−3
points, and Llama 3 +1/−1 points versus careful. This small pilot supports
reporting the operating-point trade-off, not generalizing a cue policy.
