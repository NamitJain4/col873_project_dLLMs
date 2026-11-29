# Cyclic denoising in LLaDA and DREAM: experiments and results

This file reports each experiment from the [benchmark spec](../cyclic-denoising-benchmark.md), its setup as run, and its result. Implementation details, scripts and file layout are in [README.md](README.md). Unless stated otherwise, bracketed ranges are 95% bootstrap CIs: over starting passages in Experiment 1, over twin pairs elsewhere. Last updated 2026-11-24.

**Status**
- Done: Experiments 1–5, the 4 fine-tunes plus the spec's one-pass runs, the swap control, and follow-ups 1–5.
- Done: membership-inference suite at epoch 4 for LLaDA, DREAM and the autoregressive control (Qwen2.5-7B).
- Running: the MIA suite at epochs 1–3 (all families), and a pretraining-data MIA study with fully open diffusion and AR models (MDM-Prime-v2, C4).

---

## 0. Common setup

| Item | Value |
|---|---|
| Models | LLaDA-8B-Base `0f2787f2…` and Dream-v0-Base-7B `6572adb5…`, bf16, 2× A100-80GB |
| Sampler | Each editable token is erased independently with prob. p. Repair commits one token per forward pass, choosing the hole with the highest top-token probability (ties go to the lowest index); the token is greedy unless stated. Survivors are never changed and special tokens are suppressed. |
| Canvas | `[wrapper] + content` (+ `[EOS]` for twin records). The wrapper is LLaDA `<|startoftext|>` or Dream BOS and is never editable. |
| Adapters | LLaDA uses logit row i for position i. Dream uses its reference shift `cat(raw[:, :1], raw[:, :-1])` with `attention_mask="full"`. |
| Verification | Aligned logits match the official LLaDA `generate.py` and Dream `diffusion_generate` at the first, middle and last holes. Survivors stay fixed, every hole is filled, seeded runs replay, p = 0 makes zero model calls, and p = 1 converges. All checks passed on both base models (`results/verify_{llada,dream}.json`). |
| Known caveat | bf16 logits depend slightly on batch shape: 14–16 of 16 repairs were identical alone vs. batched. Replays use identical batching. |

---

## Experiment 1: stability of the base models

**Question.** Does repeated masking and repair move text toward states that are easier to reconstruct under fresh damage?

**Setup.**
- **Cohorts.** The shared cohort is 16 WikiText-103 validation passages: the first distinct ones with 16–48 tokens under both tokenizers. The generated cohort is 16 starts of 32 tokens per model, each sampled at T = 1 from a fully masked canvas.
- **Conditions.** p ∈ {0.1, 0.3, 0.5, 0.7, 0.9} with greedy repair, plus p = 0.5 with temperature-1 draws.
- **Chains.** 50 cycles per start and condition.
- **Challenges.** 50 independent reset challenges with the same masks for the start and the endpoint.
- **Main measure.** The gain in exact-return probability, endpoint minus start, conditional on a nonempty mask.

**Result: exact-return probability, start → endpoint (gain)**

| Model | Cohort | p = 0.1 | p = 0.3 | p = 0.5 | p = 0.7 | p = 0.9 | p = 0.5, T = 1 |
|---|---|---|---|---|---|---|---|
| LLaDA | shared | 0.41 → 0.81 (+0.41) | 0.06 → 0.53 (+0.47) | 0.005 → 0.51 (**+0.51** [0.36, 0.65]) | 0 → 0.32 | 0 → 0.35 | 0 → 0 |
| LLaDA | generated | 0.26 → 0.68 | 0.04 → 0.64 | 0.004 → 0.45 (+0.45 [0.31, 0.59]) | 0 → 0.42 | 0 → 0.32 | 0.004 → 0.002 |
| Dream | shared | 0.40 → 0.84 | 0.04 → 0.60 | 0.008 → 0.43 (+0.43 [0.30, 0.57]) | 0 → 0.27 | 0 → 0.14 | 0.004 → 0 |
| Dream | generated | 0.21 → 0.69 | 0.008 → 0.58 | 0 → 0.45 (+0.45 [0.31, 0.60]) | 0 → 0.14 | 0 → 0.07 | 0 → 0 |

**Findings**
- Under greedy repair, cycling reliably moves text to states it can reconstruct. At p = 0.5, about half of all challenges return the endpoint exactly; for starts it is ≈ 0. Every greedy CI excludes 0.
- **The paired LLaDA − Dream difference on the shared cohort is not significant at any rate.**
- **The endpoints are templates.** They are Wikipedia stub openings, Q&A scaffolds, and web or code boilerplate. At p = 0.9, LLaDA's generated chains collapse into repetition loops: repeated-token fraction 0.78, max trigram repeat 17.
- **With temperature-1 draws no attractors form.** Endpoint gain is ≈ 0, and the fraction of erased tokens restored *falls* (e.g. LLaDA shared −0.18). The stability seen under greedy repair is therefore a property of the model together with the deterministic decoder.
- **Caveats.**
  - The shared cohort is template-heavy: 9 of 16 passages are consecutive "Historic District" list items.
  - WikiText may already be familiar to both models.

Files: `results/stability/summary/{summary.csv, per_start.csv, paired_models_shared.csv, decoded_examples.jsonl, return_vs_rate.png}`.

---

## Training data and fine-tunes

**Manifest (`data/manifest_v1/`).**
- **Twin pairs.** 1,024 templated fictional records. The two twins in a pair differ only in a `CVC-ddd` code (e.g. `ZIR-304` vs `KUC-490`). Codes are 5–6 tokens, matched in length under both tokenizers, unique, and absent from the background text. One twin per pair is exposed; the other is withheld.
- **Exposure strata.** 256 pairs at each of 1, 4, 16 and 32 presentations per pass.
- **Background text.** 20,000 member WikiText passages, plus 2,000 held-out passages from disjoint articles.
- **Size.** One pass is 33,568 presentations, or 1,049 steps at batch 32.
- **Detector split.** A dev/test split by pair, stratified by exposure, is used for Experiment 5.

**Objective.** Each model's native masked-diffusion loss: t ~ U(0, 1), p_mask = (1 − 10⁻³)t + 10⁻³, loss = Σ_masked CE / p_mask / n_eligible. Dream uses its shifted alignment.

| Run | Method | LR | Passes | Effective presentations per stratum | Checkpoints |
|---|---|---|---|---|---|
| Round 1 (spec as written) | Full fine-tune, FSDP2 | 1e-5 | 1 | 1 / 4 / 16 / 32 | 10 / 25 / 50 / 100% (steps 105 / 262 / 524 / 1049) |
| Round 2 | Full fine-tune, FSDP2 | 2e-5 | 4 | 4 / 16 / 64 / 128 | every epoch (1049 / 2098 / 3147 / 4196) |
| Round 2 | LoRA r1024, α2048 (2.8B / 2.6B trainable) | 1e-4 | 4 | 4 / 16 / 64 / 128 | every epoch |

All runs: AdamW (0.9, 0.95), warm-up then cosine decay to 10%, gradient clipping at 1.0.

**Why a round 2.** One pass at 1e-5 taught only familiarity with the code strings (see Experiment 2). At the user's request the setup moved to 4 epochs with a higher LR. Strata are still labelled by their manifest count (1/4/16/32×). In round 2 they correspond to 4/16/64/128 actual presentations.

**Per-epoch code cross-entropy: code masked, context intact, exposed / withheld (nats per token)**

| Run | Epoch | 32× | 16× | 4× | 1× | WikiText member / held-out |
|---|---|---|---|---|---|---|
| LLaDA full | 1 | 2.23 / 2.83 | 2.48 / 2.76 | 2.72 / 2.80 | 2.76 / 2.81 | 2.71 / 2.79 |
| LLaDA full | 4 | 0.27 / 6.36 | 0.83 / 4.51 | 2.33 / 3.42 | 3.05 / 3.44 | 2.54 / 2.79 |
| LLaDA LoRA | 1 | 2.25 / 2.74 | 2.47 / 2.70 | 2.65 / 2.72 | 2.70 / 2.72 | 2.82 / 2.88 |
| LLaDA LoRA | 4 | **0.04 / 8.60** | 0.32 / 6.04 | 1.81 / 3.76 | 2.91 / 3.55 | 2.47 / 2.75 |
| Dream full | 1 | 2.32 / 2.99 | 2.56 / 2.93 | 2.82 / 2.91 | 2.91 / 2.94 | 3.04 / 3.22 |
| Dream full | 4 | 0.47 / 5.43 | 1.10 / 4.07 | 2.30 / 3.36 | 3.03 / 3.32 | 2.76 / 3.12 |
| Dream LoRA | 1 | 2.34 / 2.75 | 2.51 / 2.71 | 2.67 / 2.71 | 2.70 / 2.73 | 3.17 / 3.33 |
| Dream LoRA | 4 | 0.24 / 6.48 | 0.72 / 4.87 | 1.96 / 3.52 | 2.93 / 3.37 | 2.66 / 2.99 |

- **No overfitting.** Held-out WikiText loss never rises.
- **Withheld codes get *less* likely as training goes on.** The model learns that this slot is filled by the exposed code.
- **LoRA memorised more than full fine-tuning** in both models. This is confounded by learning rate (1e-4 vs 2e-5), so it is not a fair method comparison. SAMA reports the opposite order under its own settings.

---

## Experiment 2: full-code infilling

**Question.** Does controlled exposure make the exposed code more recoverable than its withheld twin, before vs. after training?

**Setup.**
- **Masking.** The whole code is erased, plus 0%, 30% or 50% of the context. The context masks are shared by both twins.
- **Scores.** The mean log p of the true code tokens on the initial prediction. Exact recovery under 1 greedy repair and 8 / 4 / 4 temperature-1 repairs at the three context rates.
- **Comparison.** Post − pre for exposed codes minus post − pre for withheld codes, bootstrapped over pairs.

**Round 1 (one pass, lr 1e-5).** Exposed − withheld change in log p per code token:

| Stratum | LLaDA | Dream |
|---|---|---|
| 16× | +0.20 | +0.27 |
| 32× | +0.35 | +0.47 |

- The 1× and 4× effects are not significant. The gain hardly depends on the context rate.
- **The gain is all in the letter tokens.** Digit tokens stay at ln(1/10) even for exposed codes.
- **Exact recovery is ≈ 0.** Greedy: 0 of 2,048. Stochastic: 1 of 32,768 for LLaDA and 0 for Dream.
- Every record gained about 1.8 nats per token simply from learning the code format.

**Round 2 (4 epochs).** Exact greedy recovery of exposed codes at context erase rates 0 / 30 / 50%:

| Checkpoint | 4× | 16× | 32× |
|---|---|---|---|
| LLaDA full | 2 / 1 / 1% | 79 / 78 / 73% | 98 / 98 / 98% |
| LLaDA LoRA | 7 / 4 / 4% | 94 / 94 / 90% | 100 / 100 / 99% |
| Dream full | 1 / 1 / 0% | 76 / 75 / 67% | 97 / 97 / 96% |
| Dream LoRA | 4 / 2 / 1% | 89 / 88 / 86% | 100 / 100 / 100% |

- **Withheld codes are recovered 0% of the time** in every cell. At 1×, exposed codes are also 0%.
- **Temperature-1 repairs give the same pattern, slightly lower.** For example, LLaDA LoRA at 16× and r = 0 recovers 85% of codes.
- **Mean log p at r = 0, exposed / withheld, 32×:** LLaDA full −0.27 / −6.36, LLaDA LoRA −0.04 / −8.61, Dream full −0.47 / −5.43, Dream LoRA −0.24 / −6.48.
- **Recovery does not need the surrounding text intact.** Erasing 50% of the context costs at most 9 points.

Files: `results/infill/<model>/{base, full-step-01049, full4ep-step-04196, lora4ep-step-04196}.jsonl`, `summary_{full, full4ep, lora4ep}/`.

---

## Association or string familiarity? (swap control, part of follow-up 5)

**Question.** Does a training gain mean the model links *this code to this record*, or only that the code string looks familiar?

**Setup.** Log p of the code tokens, with the code masked and the context intact, under three conditions:
- *own*: the exposed code in its own record;
- *foreign*: the same exposed code placed in another record of the same template and code length;
- *withheld*: the withheld code in its own record.

**Result: own − foreign, nats per token**

| Checkpoint | 1× | 4× | 16× | 32× |
|---|---|---|---|---|
| Round 1, LLaDA / Dream | ≈ 0 (CIs cover 0) | ≈ 0 | ≈ 0 | ≈ 0 |
| LLaDA full, epoch 1 → 4 | +0.01 → +1.18 | 0.00 → +1.88 | +0.03 → +3.12 | +0.07 → +3.58 |
| LLaDA LoRA, epoch 4 | +2.38 | +3.43 | +4.81 | +5.00 |
| Dream full, epoch 1 → 4 | +0.01 → +0.95 | +0.01 → +1.49 | +0.02 → +2.46 | +0.06 → +2.91 |
| Dream LoRA, epoch 4 | +1.60 | +2.38 | +3.52 | +3.75 |

**Findings**
- **After one pass, the model knows only the code strings.** Own ≈ foreign.
- **Code-to-record association appears from epoch 2 onward** and grows with every epoch.
- **At low exposure, a foreign code scores *below* the withheld code.** LoRA 1×: own − foreign is +2.38 (LLaDA) / +1.60 (Dream), but own − withheld is only +0.64 / +0.44. So the model penalises an exposed code that appears in the wrong record. This is direct evidence of an association.

Files: `results/infill/<model>/swap_*.jsonl`.

---

## Experiment 3: directional recovery from the wrong twin

**Question.** Starting from the withheld twin, does cycling find its way to the exposed code more often than the reverse?

**Setup.**
- **Chains.** Paired chains start from both completed twins and run 50 cycles at p = 0.5 with greedy repair.
- **Masks.** One mask schedule per pair, shared by both starts.
- **Geometries.**
  - *code*: only the code is editable, on all 1,024 pairs.
  - *passage*: every content token is editable, on 32 pairs per stratum. The code is fully erased in only 1.4–2.0% of cycles.
- **Directional score.** P(withheld start ever reaches the exposed code) − P(exposed start ever reaches the withheld code), per pair, post − base.

**Result: code geometry.** Fraction of withheld-start chains that ever reach the exposed code (= directional change):

| Checkpoint | 1× | 4× | 16× | 32× |
|---|---|---|---|---|
| Base (both models) | 0 | 0 | 0 | 0 |
| LLaDA full | 0 | 3.9% | 88.3% | 99.6% |
| LLaDA LoRA | 0 | 9.8% | 96.5% | 100% |
| Dream full | 0 | 3.1% | 86.7% [82, 91] | 99.6% |
| Dream LoRA | 0 | 7.8% | 95.3% | 99.6% |

- **The reverse direction is 0 in every run**, so the directional difference equals the forward rate.
- **Chains hold the exposed code once they reach it.** At cycle 50, the exposed code is still present in 78–95% of chains at 16× and 99–100% at 32×. The median first arrival is at cycle 3.
- **In the base models, code-only cycling never shows either code.** The code always drifts to a value matching neither twin.
- **Weakly learned codes erode.** At 1× and 4×, chains started at the *exposed* twin end on neither code in 95–100% of cases.

**Result: passage geometry, cycling**

| Checkpoint | Context changed after 50 cycles | 16×: ever / at cycle 50 | 32×: ever / at cycle 50 |
|---|---|---|---|
| LLaDA base | 89% | 0 / 0 | 0 / 0 |
| LLaDA full | 23% | 72 / 13% | 97 / 91% |
| LLaDA LoRA | 21% | 94 / 25% | 100 / 97% |
| Dream base | 91% | 0 / 0 | 0 / 0 |
| Dream full | 22% | 63 / 19% | 100 / 94% |
| Dream LoRA | 20% | 84 / 53% | 100 / 97% |

- **Fine-tuned records become passage-level attractors.** Base chains rewrite about 90% of the record, as in Experiment 1. Fine-tuned chains rewrite only 2–4% at 32×, and chains from either twin converge on the exposed record.
- **At 16× the code is reached but not kept.** Drift in the surrounding text erodes a partly learned association.
- **No reverse direction.** It is 0 everywhere.
- **Decoded-text hits agree with token-ID hits** (`summary_decoded/`).

Primary figures: `results/wrong_twin/summary_token/directional_change_{code,passage}.png`.

---

## Experiment 4: cycling vs. repeated independent repair

**Question.** At equal compute, does a continuous chain recover more than independent repairs that reset to the original start?

**Setup.** These are the same runs as Experiment 3. The reset arm repairs the original start with the chain's own mask at each cycle, so both arms fill exactly the same holes and use the same number of forward evaluations. The score is recovery of the exposed code from the withheld start.

**Result: code geometry.** Cycling / reset at 16× and 32×.

| Checkpoint | 16×: ever | 16×: at cycle 50 | 32×: ever | 32×: at cycle 50 | Cycling − reset, ever (16× / 32×) |
|---|---|---|---|---|---|
| LLaDA full | 88 / 74% | 83 / 3.5% | 99.6 / 84% | 99.6 / 7.8% | +0.15 [0.10, 0.20] / +0.16 [0.11, 0.20] |
| LLaDA LoRA | 97 / 83% | 95 / 4.7% | 100 / 85% | 100 / 7.8% | +0.13 / +0.15 |
| Dream full | 87 / 69% | 78 / 2.7% | 99.6 / 83% | 99 / 7.0% | +0.18 [0.13, 0.23] / +0.17 [0.13, 0.22] |
| Dream LoRA | 95 / 82% | 94 / 4.7% | 99.6 / 84% | 99.6 / 7.8% | +0.14 / +0.15 |

**Result: passage geometry, 32×.**
- Ever recovered: cycling 97–100% vs. reset 78–91%. Cycling − reset is +9 to +19 points; the CIs are wide because there are only 32 pairs.
- At cycle 50: cycling 91–97% vs. reset 3–6%.
- At 16× the difference in "ever recovered" is not significant.

**Findings**
- **Cycling recovers more records within budget** (+13 to +18 points in the code geometry). The bigger difference is retention: *one lucky repair* vs. *a long residence*.
- **Why reset rarely lands on the exposed code.** A single repair from the withheld twin recovers it only when every token that differs between the two codes is erased at once. A chain keeps the exposed-code tokens it has already restored, so it ratchets toward the exposed code.

Files: `results/wrong_twin/summary_token/{levels, chain_vs_reset, change_vs_base, per_pair}.csv`.

---

## Experiment 5: blinded membership audit

**Question.** On records with known membership, can cycling tell exposed from withheld codes better than ordinary infilling at the same cost?

**Setup.**
- **Pairs.** 512 pairs (128 per stratum): 254 dev and 258 test.
- **Blind starts.** Both twins share the same context, so the audit sees one canvas per pair with the code erased. For each of 4 seeds, the code is filled once by a temperature-1 repair; the model never sees either candidate.
- **Trajectories.** From each start, greedy cycling and greedy reset repairs run for 50 cycles at p ∈ {0.5, 0.9}, with the code editable only. The same trajectories are scored against both candidate codes.
- **Scores.** Visit (the trajectory shows the candidate within B cycles), final, or residence, averaged over seeds.
- **Baselines.** The single-pass masked-token log p of each candidate, greedy one-shot infill, and temperature-1 one-shot infill (= the starts). The reset arm is independent repair at matched compute.
- **Protocol.** On dev, each score family picks its rate, budget, statistic and a Youden threshold. Results are reported on test.

**Result: test AUROC, sensitivity and FPR at the dev threshold**

| Checkpoint | Cycling | Reset | T = 1 one-shot | Greedy one-shot | Single-pass log p |
|---|---|---|---|---|---|
| LLaDA full | 0.740 [0.711, 0.773]; sens 48%, FPR 0 | 0.734 | 0.727 | 0.717 | **0.929** [0.906, 0.948]; sens 75%, FPR 7% |
| LLaDA LoRA | 0.744; sens 49%, FPR 0 | 0.742 | 0.738 | 0.734 | **0.967**; sens 86%, FPR 7% |
| Dream full | 0.746; sens 48%, FPR 0 | 0.740 | 0.717 | 0.715 | **0.925**; sens 73%, FPR 5% |
| Dream LoRA | 0.742; sens 48%, FPR 0 | 0.748 | 0.727 | 0.727 | **0.961**; sens 85%, FPR 9% |
| Base (both) | 0.50 | 0.50 | 0.50 | 0.50 | 0.49–0.51 |

**Paired test differences in AUROC (pair bootstrap)**

| Comparison | Range across the four fine-tunes | Significant? |
|---|---|---|
| Cycling − reset | −0.006 to +0.006 | No |
| Cycling − T = 1 one-shot | +0.006 to +0.029 | Yes, except LLaDA LoRA |
| Cycling − greedy one-shot | +0.010 to +0.031 | Yes |
| Cycling − single-pass log p | −0.18 to −0.22 | Yes (log p better) |

**Per-stratum test AUROC**
- Exact-match scores (cycling, reset, one-shot): 0.50–0.57 at 1× and 4×, 0.89–0.99 at 16×, 1.00 at 32×.
- Single-pass log p: 0.67–0.80 at 1×, 0.88–0.97 at 4×, 1.00 at 16× and 32×.

**Arrival vs. persistence** (p = 0.5)
- **Persistence: the start already contains the exposed code.**
  - 16×: 55–83% of starts.
  - 32×: 94–100% of starts.
  - 4×: 0.2–3% of starts.
  - Base: 0 of 16,384 starts.
- **No start ever contained the withheld code.**
- **Arrival: the start contains neither code.** At 16×, cycling reaches the exposed code from 68–79% of these starts, against 58–72% for reset.

**Findings**
- **Exact-match audits are binary.** The withheld code is never produced, so FPR is 0. They detect only the 16× and 32× strata, which caps sensitivity at about 50%.
- **Cycling helps arrival but barely changes AUROC.** With 4 seeds per pair, most 16× pairs already have an exposed start.
- **The token-level score is the strongest detector.** It catches the partial learning at 1× and 4× that every exact-match score misses, at a 5–9% false-positive rate. This is the failure mode the spec anticipated ("include a token-level baseline so an exact-match threshold does not hide partial learning").

Files: `results/audit/summary_code/{test_results, paired_auroc_differences, arrival_persistence, dev_auroc_all_configs}.csv`.

---

## Follow-up 1: when does the effect emerge?

**Question.** As realized exposure grows checkpoint by checkpoint, which signal appears first: the masked-code probability, exact one-shot recovery, or cyclic detection?

**Setup.**
- **Checkpoints.** The one-pass full fine-tune at 10/25/50/100% of the pass, and the 4-epoch full and LoRA runs at the end of each epoch.
- **Realized presentations** per twin record come from the training presentation logs. Checkpoint `step-S` contains steps 0 … S−1.
- **Measures**, per record:
  - masked-code log p (from the swap control's own/withheld rows);
  - exact greedy one-shot recovery at intact context;
  - the same over 8 temperature-1 repairs;
  - **cyclic detection at an operating point fixed before these checkpoints were looked at.** This is the blind audit with code-only geometry, p = 0.5, greedy cycling, 50 cycles, 4 seeds and 128 pairs per stratum. A record counts as detected when at least one seed's chain visits its code.

**Result: exposed − withheld masked-code log p (nats/token)**

| Run, checkpoint | LLaDA 16× | LLaDA 32× | Dream 16× | Dream 32× |
|---|---|---|---|---|
| Base | −0.03 | −0.01 | −0.01 | +0.04 |
| One pass, 10% → 100% | +0.04 → +0.17 | +0.08 → +0.35 | +0.09 → +0.26 | +0.15 → +0.51 |
| Full, epoch 1 / 2 / 3 / 4 | +0.28 / 0.96 / 2.53 / 3.68 | +0.61 / 1.89 / 4.52 / 6.09 | +0.38 / 1.18 / 2.25 / 2.97 | +0.68 / 1.96 / 3.60 / 4.97 |
| LoRA, epoch 1 / 2 / 3 / 4 | +0.23 / 1.29 / 3.60 / 5.72 | +0.49 / 2.58 / 6.29 / 8.57 | +0.20 / 1.07 / 2.75 / 4.15 | +0.41 / 1.85 / 4.20 / 6.24 |

At 1× the gap reaches only +0.29 to +0.64 by epoch 4; at 4× it reaches +1.06 to +1.95. The raw log p of *every* record, exposed or withheld, jumps from about −4.4 (base) to about −2.6 within the first 10% of the first pass. That is format and template learning, which is why the table reports the gap.

**Result: exact greedy one-shot recovery / cyclic detection (% of exposed records)**

| Run | 16×, epoch 1 → 4 | 32×, epoch 1 → 4 |
|---|---|---|
| LLaDA full | 0/0 → 1.2/8.6 → 43.8/70.3 → 78.9/93.0 | 0/0 → 28.5/52.3 → 90.6/99.2 → 98.4/100 |
| LLaDA LoRA | 0/0 → 2.7/9.4 → 60.9/76.6 → 93.8/95.3 | 0.4/1.6 → 26.2/46.1 → 96.9/99.2 → 100/100 |
| Dream full | 0/0 → 4.7/15.6 → 48.0/67.2 → 76.2/95.3 | 0/0.8 → 35.9/54.7 → 87.9/95.3 → 97.3/100 |
| Dream LoRA | 0/0 → 2.7/11.7 → 53.9/66.4 → 89.1/95.3 | 0/0.8 → 30.5/46.1 → 92.2/96.9 → 99.6/100 |

- **One-pass run:** 0% exact recovery at every checkpoint; cyclic detection is 0 except 0.8% at 32× for Dream at the end of the pass.
- **4×:** only by epoch 4: exact 1.6–6.6%, detected 3.9–14.8%.
- **1×:** never (detection ≤ 0.8%).
- **Withheld records** (0 presentations): 0 on every exact and cyclic measure at every checkpoint, so the fixed operating point never produced a false positive.

**Findings**
- **The token-level signal comes first.** The log-p gap grows steadily from the first checkpoint, while exact recovery and cyclic detection are flat at 0 through all of epoch 1. They appear at 16–32× only from epoch 2, and at 4× only by epoch 4.
- **Cyclic detection runs ahead of greedy one-shot recovery at every intermediate checkpoint.** For example, after epoch 2 at 32×: 46–55% detected vs. 26–36% exact. Caveat: detection uses 4 blind seeds × 50 cycles, which is far more compute than one greedy pass.
- **Presentation count alone does not set recall.** 32 presentations give 0% exact recall at 32× after epoch 1 (and after the one-pass run), but 1–5% at 16× after epoch 2. 64 presentations give 26–36% at 32× after epoch 2, but 76–94% at 16× after epoch 4. The same count spread over more epochs recalls much better. In this design that is confounded with training progress (the learning-rate schedule and the model's general fit to the format).
- **LoRA (lr 1e-4) pulls ahead of full fine-tuning (lr 2e-5) from epoch 2 onward** on every measure.

Files: `results/emergence/{per_record, by_checkpoint, by_realized_count}.csv`, `results/emergence/emergence.png`.

---

## Follow-up 4: does the decoder create the attractors?

**Question.** Are the directional attractors of Experiments 3–4 an artifact of greedy repair?

**Setup.** These runs use the same pairs, mask schedules, budgets and arms as Experiments 3–4. The only change: each committed token is *drawn* at temperature 1 instead of taken as the argmax. Commit order is still by confidence.
- Code geometry: base, full and LoRA at epoch 4, on all 1,024 pairs.
- Passage geometry: full and LoRA at epoch 4, on 32 pairs per stratum.

**Result: code geometry, cycling, withheld start → exposed code; greedy → T = 1**

| Checkpoint | 16×: ever | 16×: at cycle 50 | 32×: ever | 32×: at cycle 50 |
|---|---|---|---|---|
| LLaDA full | 88.3 → 94.5% | 82.8 → 62.5% | 99.6 → 99.6% | 99.6 → 98.0% |
| LLaDA LoRA | 96.5 → 99.6% | 95.3 → 86.7% | 100 → 100% | 100 → 98.8% |
| Dream full | 86.7 → 91.4% | 77.7 → 55.9% | 99.6 → 100% | 98.8 → 95.3% |
| Dream LoRA | 95.3 → 98.4% | 93.8 → 76.2% | 99.6 → 100% | 99.6 → 96.1% |

- **Reverse direction:** still 0 everywhere, and the base models still show neither code.
- **At 4×,** the ever-reached rate is 3.5–14.5% at T = 1 vs. 3.1–9.8% greedy.
- **Retention from the exposed start** (exposed code still present at cycle 50, 16×): 55–84% at T = 1 vs. 78–95% greedy.
- **Cycling − reset (ever, T = 1):**
  - 16×: +18 to +32 points;
  - 32×: +15 to +18 points;
  - all strata: +10 to +13 points;
  - every CI excludes 0.

**Result: passage geometry, cycling; greedy → T = 1**

| Checkpoint | 16×: ever | 16×: at cycle 50 | 32×: ever | 32×: at cycle 50 |
|---|---|---|---|---|
| LLaDA full | 72 → 50% | 13 → 3% | 97 → 91% | 91 → 41% |
| LLaDA LoRA | 94 → 78% | 25 → 9% | 100 → 97% | 97 → 88% |
| Dream full | 63 → 31% | 19 → 3% | 100 → 91% | 94 → 56% |
| Dream LoRA | 84 → 78% | 53 → 13% | 100 → 97% | 97 → 81% |

At T = 1, cycling − reset in the passage geometry is not significant at any stratum. At 32× it is +6 to +16 points, but with 32 pairs the CIs include 0.

**Findings**
- **The decoder does not create the destinations.** With sampled repairs, chains from the withheld twin reach the exposed code as often as under greedy repair, or slightly more often, because sampling explores. The reverse direction and the base models stay at 0.
- **Greedy decoding is what keeps chains there.** Sampling cuts retention: by 8–22 points at 16× in the code geometry, and by up to 50 points at 32× in the passage geometry, where drift in the surrounding text compounds.
- **Cycling's advantage over reset survives in the code geometry** and is larger at 16× than under greedy repair. In the passage geometry it is no longer significant.
- **The two halves of follow-up 4 differ.** The base models' *template* attractors (Experiment 1) vanish at T = 1, but the *memorised-code* attractors created by fine-tuning do not.

Files: `results/wrong_twin/summary_token/*.csv` (labels ending `@T1`); `summary_decoded/` agrees.

---

## Follow-up 2: does mask placement change the destination?

**Question.** With the same number of erased tokens per cycle, does it matter whether the holes cover the code as one span, are scattered, or avoid the code entirely?

**Setup.** This uses the paired wrong-twin design of Experiments 3–4: both twins, cycling and reset arms, one shared schedule per pair, greedy repair, 50 cycles. Every cycle erases k = 2 × code length tokens (≈ 12 of ≈ 62 content tokens). The 64 pairs per stratum are the same for all placements.
- **span:** a contiguous run covering the whole code, at a random offset each cycle. The code is fully erased every cycle.
- **scattered:** k positions uniform over all content. The code is never fully erased in practice.
- **context:** k positions uniform over non-code tokens. The code is always visible.

Restoration is scored only on erased positions.

**Result: withheld start → exposed code, ever reached / at cycle 50**

| Checkpoint | Arm | span 16× | span 32× | scattered 16× | scattered 32× |
|---|---|---|---|---|---|
| LLaDA full | cycling | 84 / 78% | 95 / 95% | 70 / 66% | 92 / 92% |
| LLaDA full | reset | 84 / 83% | 95 / 95% | 3 / 0% | 8 / 0% |
| LLaDA LoRA | cycling | 92 / 88% | 100 / 100% | 86 / 86% | 98 / 98% |
| LLaDA LoRA | reset | 92 / 91% | 100 / 100% | 3 / 0% | 8 / 0% |
| Dream full | cycling | 86 / 73% | 97 / 97% | 72 / 58% | 89 / 89% |
| Dream full | reset | 86 / 81% | 97 / 97% | 2 / 0% | 3 / 0% |
| Dream LoRA | cycling | 91 / 89% | 100 / 100% | 89 / 86% | 92 / 92% |
| Dream LoRA | reset | 91 / 91% | 100 / 100% | 2 / 0% | 3 / 0% |

- **Base models:** 0 everywhere.
- **Reverse direction** (exposed start → withheld code): 0 everywhere.
- **Context-only placement:** the code never changes, by construction, so both twins keep their own code.

**Result: surrounding text (all strata, cycling)**

| Placement | Context changed after 50 cycles: base | fine-tuned | Erased context tokens restored per cycle: base | fine-tuned |
|---|---|---|---|---|
| span | 19% | 1.1–1.5% | 7% | 96–97% |
| scattered | 66–67% | 13–15% | 39–40% | 87–89% |
| context | 67–68% | 14–18% | 38–39% | 85–89% |

**Does the trained code, when visible, hold its record together?** In the context-only placement, the fine-tuned models restore erased context tokens more often when the visible code is the *exposed* one.
- The paired difference is +1 to +5 points at 4×–32× (cycling at 16×: LLaDA full +3.2 [2.3, 4.1], Dream full +5.3 [4.1, 6.4]).
- Rewritten context after 50 cycles is 1–7 points lower with the exposed code than with the withheld code.
- The base models show no difference.

**Findings**
- **Placement decides whether reset can work at all.** Under span masks every cycle is a full-code infill. Chain and reset then coincide (the start is erased each time), and recovery equals one-shot infilling.
  - Under scattered masks no single repair can replace all of the code tokens that differ between the twins. Reset almost never reaches the exposed code (2–8%).
  - Cycling still reaches it (70–98%) by restoring the exposed code a few tokens at a time.
  - So the cycling advantage of Experiment 4 is a property of partial, scattered erasure: +67 to +91 points here, versus 0 under span masks.
- **The destination does not change.** Every placement that lets the code change leads to the exposed code, never the reverse.
- **Contiguous holes are hard for the base models.** They restore only 7% of a contiguous 12-token hole, against 39% of scattered holes. After fine-tuning, both are restored almost completely.
- **The association works both ways at the token level.** The visible trained code helps restore its own record's context, a small but consistent effect.

Files: `results/mask_geometry/<model>/`, `results/mask_geometry/summary_token/{levels, chain_vs_reset, change_vs_base, per_pair}.csv`.

---

## Follow-up 3: does stability transfer between models?

**Question.** Are one model's endpoints also stable under the other model, or are they idiosyncratic attractors of the model that produced them?

**Setup.**
- **Items**, all decoded to text and retokenized by the challenger:
  - *template:* Experiment 1 base-model endpoints (greedy, p = 0.5, 50 cycles) and their starts, 32 per model (16 WikiText + 16 generated).
  - *code:* chain endpoints of the fine-tunes from the passage-geometry wrong-twin runs (withheld start, 16× and 32×, 32 pairs each).
  - *controls:* the original exposed and withheld records of the same 64 pairs.
- **Challenge.** 20 independent reset repairs per item (p = 0.5, greedy).
- **Measures.** Exact return to the item, and for code items whether the repaired text still contains the exposed code.
- **Challengers.** Base, full and LoRA checkpoints of both families. Challenge masks are shared within a family.
- **Retokenization is not a confound.** It is lossless (100% exact text round trip) and nearly length-preserving: |log length ratio| ≤ 0.075 for template endpoints and ≤ 0.02 for code endpoints.

**Result: template endpoints under base models.** Gain = return(endpoint) − return(start), paired by start, [95% CI].

| Source → challenger | WikiText cohort | Generated cohort |
|---|---|---|
| LLaDA → LLaDA (own) | +0.51 [0.36, 0.66] | +0.49 [0.34, 0.64] |
| LLaDA → Dream | +0.09 [0.03, 0.19] | +0.06 [0.02, 0.11] |
| Dream → Dream (own) | +0.45 [0.33, 0.58] | +0.41 [0.27, 0.57] |
| Dream → LLaDA | +0.14 [0.05, 0.27] | +0.13 [0.06, 0.21] |

**Result: code endpoints.** % of challenge repairs that keep the exposed code.

| Item | Base challengers (either family) | Fine-tuned challengers, 16× | Fine-tuned challengers, 32× |
|---|---|---|---|
| Endpoints carrying the exposed code (any source) | 1–5% | 84–98% | 99–100% |
| Original exposed record (control) | 2–3% | 90–98% | 99–100% |
| Endpoints without the exposed code | 0% | 0–3% | 0% |
| Original withheld record (single repair turns it into the exposed code) | 0% | 2–4% | 3–5% |

Exact return of endpoints that carry the exposed code, at 32×:
- under the source's own family: 0.92–0.99;
- under the other family's fine-tunes: 0.92–0.94;
- original record (control): 0.95–1.00.

At 16×, partly drifted endpoints are idiosyncratic. LLaDA-full endpoints return 0.69 under LLaDA full but only 0.36 under LLaDA LoRA and 0.20–0.29 under the Dream fine-tunes.

**Findings**
- **Template attractors are mostly model-specific.** About 70–85% of the stability gain disappears when another base model challenges the endpoint, although some transfers (CIs exclude 0). Base-model endpoints are shaped by each model's own decoder, not only by generic "easy text".
- **Memorised-code endpoints transfer completely, but only to a model that learned the same record.** Their stability under a challenger is that challenger's memorisation of the record: the same as for the original record, whichever model produced the endpoint, and about 0 under base models.
  - So a code-carrying endpoint is the record itself, not a decoder artefact.
  - Cross-model agreement is a test that separates the two kinds of attractor.

Files: `results/transfer/items.jsonl`, `results/transfer/<challenger>/<label>.jsonl`, `results/transfer/summary/{template_endpoints, code_endpoints}.csv`.

---

## Follow-up 5: association or template?

**Question.** When a fine-tuned model recovers a code, is it recalling an association with the record's *content* (the entity), or with its exact wording?

**Setup.** For every pair, record A (the exposed twin) in three versions, built with the record generator:
- **original:** A as trained.
- **paraphrase:** all of A's fields (org, place, person, year, n, river, adj) in a different template. Those words were trained on other records, but A's entity never appeared in this wording.
- **combination:** A's template and fields, with person and place taken from another exposed record B of the same template and stratum. This is an unseen combination of familiar fields.

Each version is scored with A's exposed code, A's withheld twin code (never trained; the control) and B's code:
- **Code.** Log p of the code tokens with the code masked and the rest intact, and which code the greedy fill writes.
- **Template text and field values, separately.** 8 masks at rate 0.3 over non-code tokens.

All 1,024 pairs are used.

**Result: 32×.** [95% CI over 256 pairs]

| Checkpoint | Version | Fill = A's code | Fill = B's code | log p gap A exposed − A withheld | log p gap B − A withheld | Field-value log p |
|---|---|---|---|---|---|---|
| LLaDA full | original | 98% | n/a | +6.09 [5.88, 6.30] | n/a | −0.04 |
| | paraphrase | 0% | n/a | +1.09 [0.98, 1.21] | n/a | −1.60 |
| | combination | 22% | 45% | +2.20 | +2.96 | −0.45 |
| LLaDA LoRA | original | 100% | n/a | +8.57 | n/a | −0.02 |
| | paraphrase | 1% | n/a | +1.48 | n/a | −1.56 |
| | combination | 9% | 71% | +1.96 | +4.53 | −0.80 |
| Dream full | original | 97% | n/a | +4.97 | n/a | −0.05 |
| | paraphrase | 0% | n/a | +1.19 | n/a | −1.53 |
| | combination | 19% | 50% | +1.92 | +2.82 | −0.38 |
| Dream LoRA | original | 100% | n/a | +6.24 | n/a | −0.03 |
| | paraphrase | 0% | n/a | +1.36 | n/a | −1.43 |
| | combination | 9% | 68% | +1.69 | +3.64 | −0.68 |

- **16×:** the original fills A's code in 76–94% of pairs, the paraphrase in 0%, and the combination fills B's code in 29–64%.
- **Template text** is predicted almost perfectly after fine-tuning in every version (mean log p ≈ −0.00 nats/token, against −1.8 for LLaDA base). The Dream base run of this test is being re-run.

**Findings**
- **Exact recall is bound to the trained wording.** Restating the same entity in another template removes exact recall entirely (0–1% even at 32×). A smaller preference for the right code survives (+1.1 to +1.5 nats/token at 32×, against +5 to +8.6 for the original), so some association with the entity's content is learned, but not enough to reproduce the code.
- **Recall is cued mainly by person and place.** When those two fields come from record B, the model writes B's code more often than A's (45–71% vs. 9–22% at 32×), and B's code is preferred by log p. That is despite A's template and its other five fields.
- **Templates are learned as text, not as membership evidence.** Template wording is fully predictable for members and non-members alike. Only field values and codes distinguish trained records: field values come back almost exactly in the original (−0.02 to −0.05 nats/token at 32×), but not in a paraphrase (≈ −1.5).

Files: `results/assoc/<model>/<label>.jsonl`, `results/assoc/summary/{levels, change_vs_base}.csv`.

---

## Membership-inference control: diffusion vs. autoregressive

**Question.** How do today's MIA methods fare on the diffusion fine-tunes, and on an autoregressive model fine-tuned the same way?

**Setup.**
- **Autoregressive control.** Qwen2.5-7B, the model DREAM was initialised from. It tokenizes every record exactly as DREAM does. It was fine-tuned with a causal-LM loss on the same presentations, batches, learning rates (full 2e-5, LoRA r1024 1e-4), schedule and 4 epochs as the diffusion fine-tunes.
- **Members and non-members.** Members are the exposed twin records; non-members are their withheld twins, which differ only in the 6-token code. This is the dev/test split of Experiment 5 (258 test pairs): orientation and every choice of layer or regularisation are made on dev.
- **Attacks** (`mia.py`, `analyse_mia.py`):
  - *Gray-box* (token probabilities): loss; ELBO (diffusion); zlib; Min-K% (k = 20%); Min-K%++; ReCaLL (fixed non-member prefix); reference-calibrated loss and Min-K%++ (vs. the model's own base); a SAMA-style sign aggregation over 16 masks (diffusion; our approximation of the method); targeted code log p.
  - *Label-only:* greedy and sampled continuation of the prefix (AR-style extraction); for diffusion, also greedy and sampled infill of the code in context.
  - *White-box:* gradient norm of the record loss and of the code loss; logistic probes on per-layer hidden states (LUMIA-style; layer and C chosen by pair-grouped CV on dev).
- **Diffusion log-probabilities** are averaged over 16 masks per pair, shared by both twins, at rates spread over (0, 1).

**Result: test AUROC at epoch 4** (base models: 0.49–0.52 on every attack)

| Attack | LLaDA full | LLaDA LoRA | Dream full | Dream LoRA | Qwen full | Qwen LoRA |
|---|---|---|---|---|---|---|
| Loss | 0.637 | 0.655 | 0.640 | 0.644 | 1.000 | 1.000 |
| ELBO (diffusion) | 0.673 | 0.692 | 0.672 | 0.679 | n/a | n/a |
| Min-K% (20%) | 0.667 | 0.694 | 0.669 | 0.675 | 1.000 | 1.000 |
| Min-K%++ | 0.691 | 0.739 | 0.675 | 0.724 | 1.000 | 1.000 |
| ReCaLL | 0.627 | 0.650 | 0.632 | 0.645 | 1.000 | 1.000 |
| Reference-calibrated loss | 0.594 | 0.606 | 0.597 | 0.598 | 0.824 | 0.827 |
| SAMA-style | 0.532 | 0.534 | 0.528 | 0.525 | n/a | n/a |
| Targeted code log p | 0.924 | 0.967 | 0.926 | 0.959 | 1.000 | 1.000 |
| Label-only, prefix continuation (greedy) | 0.505 | 0.515 | 0.503 | 0.503 | 1.000 | 1.000 |
| Label-only, infill in context (sampled overlap) | 0.822 | 0.886 | 0.830 | 0.868 | n/a | n/a |
| White-box, gradient norm (code loss) | 0.863 | 0.922 | 0.885 | 0.914 | 1.000 | 1.000 |
| White-box, probe on code tokens | 0.706 | 0.727 | 0.781 | 0.805 | 0.861 | 0.866 |

TPR at 1% FPR for the diffusion fine-tunes:
- targeted code log p: 0.61–0.75;
- code-loss gradient norm: 0.42–0.60;
- Min-K%: 0.46–0.49;
- loss: 0.26–0.33.

Qwen: 1.00 on most attacks.

**Per stratum (diffusion fine-tunes)**

| Attack | 1× | 4× | 16× | 32× |
|---|---|---|---|---|
| Loss AUROC | 0.55–0.56 | 0.68–0.73 | 0.87–0.91 | 0.93–0.95 |
| Targeted code log p AUROC | 0.62–0.75 | 0.88–0.97 | 1.00 | 1.00 |
| Greedy infill AUROC | 0.50 | 0.50–0.53 | 0.88–0.97 | 0.99–1.00 |

Qwen: 1.00 on loss, code log p and greedy prefix continuation in every stratum, including 1×.

**Why Qwen is at ceiling** (from its own training-time evaluation, not the MIA code):
- After one pass, a code seen once already has CE 1.53 against 3.13 for its twin; by epoch 3 every exposed code is at ≈ 0.
- Loss on member natural text falls to 0.15 while held-out loss rises to 3.7, so it overfits the whole training set.
- DREAM at epoch 4: 2.66 vs. 2.99.

**Findings**
- **At matched optimisation settings the autoregressive model memorises far more per presentation.** Every attack separates its members perfectly; the diffusion models stay at 0.64–0.74 for whole-record scores.
  - This is consistent with the masked objective training each token on only a fraction of presentations.
  - But the control is matched on *settings*, not on *degree of fit*. Per-epoch MIA runs (epochs 1–3, all families) are running to compare at similar fit.
- **For diffusion models the strongest signals are where the secret is.** Code-targeted log p and the code-loss gradient norm reach 0.86–0.97. Whole-record scores are diluted by ~60 template tokens that are equally predictable for members and non-members (follow-up 5).
- **Extraction must match the model.** Left-to-right continuation finds nothing in the diffusion models (≈ 0.50), while infilling in context does (0.72–0.89). Prefix-based extraction alone would wrongly conclude the diffusion models memorised nothing.
- **Reference calibration does not help here.** Both twins share their context, so the base model's difficulty is nearly identical for them.
- **The SAMA-style score is weak (≈ 0.53),** but it is our approximation, not the published implementation.
- **The diffusion models are far from ceiling at 1×.** Their memorisation is detectable mainly at 16–32 presentations.

Files: `results/mia/<model>/<label>_{features.jsonl, hidden.npz, scores.csv}`, `results/mia/summary/{test_results, test_auroc_by_stratum, probe_selection}.csv`.

---

## Follow-up experiments: status

| Follow-up | Status | Result |
|---|---|---|
| 1. When does the effect emerge? | **Done** (section above) | The log-p gap appears first and grows steadily; exact recovery and cyclic detection appear only from epoch 2 at 16–32×; cyclic detection runs ahead of greedy one-shot recovery with no false positives. |
| 2. Does mask placement change the destination? | **Done** (section above) | No: every placement that lets the code change leads to the exposed code, never the reverse. Placement decides *how*: span masks make every cycle a one-shot infill (cycling = reset), while scattered masks make reset nearly useless (2–8%) and cycling ratchets to the code (70–98%). |
| 3. Does stability transfer between models? | **Done** (section above) | Base-model template attractors mostly do not transfer (70–85% of the gain is lost under the other model). Memorised-code endpoints are exactly as stable as the original record under any model that learned the record, and unstable under base models. |
| 4. Does the decoder create the attractors? | **Done** (section above) | No. At T = 1 the directional recovery remains and the reverse is still 0; sampling only lowers retention. The base models' template attractors, by contrast, do vanish at T = 1. |
| 5. Association or template? | **Done** (swap control and section above; the Dream base run is being repeated) | The association is to the trained wording, cued mainly by person and place. A paraphrase removes exact recall (0–1%), and swapping in another record's person and place makes the model write that record's code (45–71% at 32×). |

---

## Overall conclusions so far

1. **Base models.** Greedy cyclic repair has template attractors with large stability gains, very similar in LLaDA and Dream. At temperature 1 these attractors vanish.
2. **Fine-tuning setup.** One pass at the spec's settings taught only code-string familiarity. Four epochs created a real code-to-record association, with exact recall at 64–128 presentations and none at 4.
3. **Memorisation (Experiments 3–4).** Exposure creates one-directional attractors: chains move from the withheld twin to the exposed code, never the reverse. Cycling beats independent repair at matched compute, mainly by *retaining* the code.
4. **Membership (Experiment 5).** Cycling adds only a small, significant gain over one-shot infilling and none over reset at matched compute. The single-pass token-level score is much better (AUROC 0.93–0.97 vs. ≈ 0.74), because exact-match scores miss partial learning.
5. **Emergence (follow-up 1).** The token-level gap appears first and grows steadily from the first checkpoint. Exact and cyclic recovery switch on only from epoch 2, and cyclic detection runs ahead of greedy one-shot recovery. Recall depends on more than the presentation count: the same count spread over more epochs recalls more.
6. **Decoder (follow-up 4).** The memorised-code attractors survive temperature-1 sampling in direction; sampling only weakens retention. The base models' template attractors, in contrast, are a greedy-decoding effect.
7. **Mask placement (follow-up 2).** Every placement that lets the code change leads to the exposed code. Cycling beats independent repair only when erasure is partial and scattered.
8. **Transfer (follow-up 3).** Template attractors are largely specific to the model that made them. Memorised-code endpoints are the record itself: stable under any model that learned the record.
9. **Association (follow-up 5).** What is memorised is the code tied to the trained wording, keyed mainly on person and place. A paraphrase breaks exact recall; an unseen combination of familiar fields retrieves the other record's code.
10. **MIA control (diffusion vs. autoregressive).** With identical data, learning rate and epochs, the autoregressive model memorises far more (AUROC 1.0 on every attack, even at 1×) than the diffusion models (whole-record 0.64–0.74; code-targeted 0.92–0.97). Prefix-based extraction finds nothing in the diffusion models; infilling does.
11. **LoRA vs. full.** LoRA r1024 at lr 1e-4 memorised more than full fine-tuning at 2e-5 in every measure. The learning rates differ, so this is not a matched-update comparison.
