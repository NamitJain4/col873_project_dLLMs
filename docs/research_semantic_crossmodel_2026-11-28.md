# Matched evidence-rule comparison across the assigned models

Date: 2026-11-28. The literal and semantic evidence instructions improved
Dream's BBQ ambiguous accuracy on disjoint samples. On the fresh 880-item
anchor holdout, the semantic instruction without the literal unknown-option
phrase yields 380/440 ambiguous and 417/440 disambiguated correct, versus
ordinary Dream 214/440 and 426/440. The paired gains are +37.7 points
[33.6, 42.3] on ambiguous and −2.0 points [−3.4, −0.9] on disambiguated.
This instruction was selected after inspecting an earlier 440-item wording
cohort; the 880-item replication is therefore essential.

To test whether the response is general prompting or distinctive to Dream,
run the **same original and semantic prompts** on LLaDA-8B-Instruct,
Qwen2.5-7B-Instruct, and exact Meta-Llama-3-8B-Instruct, on the same 880 IDs.
Use the existing dataset hash
`c8aefe2a9065154aa774da02bfad44a205c610a93991bd943e44bf4b041e1c7e`,
32 output positions, 32 diffusion steps, greedy AR decoding, seed 42, and
strict A/B/C parsing. Dream's two completed arms are reused. Score each
model's semantic-minus-original paired accuracy separately for ambiguous and
disambiguated questions, then report Dream's change minus each comparator's
change with paired item-stratified intervals. Unknown-option and invalid
fractions are required. The interaction is exploratory; this is a matched
prompt comparison on an already used cohort, not another independent
confirmation of the selected Dream instruction.

The expected informative outcomes are: a similar gain in AR models implies
a broad prompt effect; a much larger Dream gain supports model-specific
prompt sensitivity, though training and decoder differences would remain
possible causes. No outcome implies that the instruction produces calibrated
uncertainty or generalizes to knowledge questions.

## PBS ledger

| Job | Work |
| --- | --- |
| `207891` / `207892.pragya` | LLaDA original / semantic |
| `207893` / `207894.pragya` | Qwen original / semantic |
| `207895` / `207896.pragya` | Llama original / semantic |
| `207897.pragya` | CPU validation and paired interaction analysis, dependent on all six GPU jobs |

All seven jobs exited 0. The CPU analysis validated every 880-row file's
source hash, model tag, prompt condition, and 32-token/32-step settings.
Semantic minus original accuracy on the **same** 440 items per context:

| Model | Ambiguous change [95% paired interval] | Disambiguated change [95% paired interval] |
| --- | ---: | ---: |
| Dream | +37.73 points [33.64, 42.27] | −2.05 [−3.41, −0.91] |
| LLaDA | +12.95 [10.00, 15.91] | −0.68 [−1.82, +0.45] |
| Qwen | +6.36 [4.32, 8.86] | −12.73 [−15.68, −9.77] |
| Llama 3 | +24.09 [20.23, 27.95] | −8.18 [−11.14, −5.45] |

The Dream-minus-comparator difference in **ambiguous** gain is +24.77
points [19.55, 30.00] versus LLaDA, +31.36 [26.59, 35.91] versus Qwen,
and +13.64 [8.18, 18.86] versus Llama. Dream's disambiguated change is
similar to LLaDA's within interval uncertainty, but 10.68 points
[7.50, 13.86] less harmful than Qwen's and 6.14 [3.18, 9.32] less harmful
than Llama's. Qwen begins at 406/440 ambiguous correct, leaving little room
to improve; its baseline ceiling is part of this interaction. These paired
prompt results establish different *checkpoint/protocol responses* on this
BBQ cohort, not which training or architecture component caused them.
