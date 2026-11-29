# Cyclic denoising benchmark: implementation

This directory implements [the benchmark spec](../cyclic-denoising-benchmark.md) in stages. **Step 1 is implemented:** adapter verification and the Experiment 1 base-model stability pilot.

**Results:** every experiment with its setup and result is summarised in [RESULTS.md](RESULTS.md); this README holds the implementation notes and running log.

## Layout

| Path | Contents |
|---|---|
| `cyclic/adapters.py` | Pinned model loading and prediction adapters. LLaDA uses logits at the masked position. DREAM uses `cat(raw[:, :1], raw[:, :-1])` with `attention_mask="full"`, as its reference does. Special tokens are suppressed as content. |
| `cyclic/sampler.py` | Shared repair: Bernoulli(p) mask over editable positions, then one commit per forward call. The most confident hole is committed (ties go to the lowest index), using argmax or a temperature-1 draw. Repairs are batched by canvas length. |
| `cyclic/chains.py` | Outer-cycle chains run in lockstep, plus reset challenges. |
| `verify.py` | The pre-benchmark checks from the spec. |
| `build_cohort.py` | Shared WikiText-103 cohort → `data/shared_cohort.json`. |
| `stability.py` | Experiment 1 for one model → `results/stability/<model>/`. |
| `analyse_stability.py` | Gains, restoration, residence, returns, repetition, bootstraps and the plot. |
| `run_exp1.sh` | Runs verification, then both models on separate GPUs, then the analysis. |

## Canvas

Every canvas is `[wrapper] + content`. The wrapper is LLaDA `<|startoftext|>` (126080) or DREAM's config BOS. It is fixed and never editable, so DREAM's position-0 special case never touches an editable token.

## Pinned revisions

| Item | Revision |
|---|---|
| LLaDA-8B-Base | `0f2787f2d87eac5eed8a087d5ecd24277e6255b2` |
| Dream-v0-Base-7B | `6572adb5535263e4d1a337b56942ba48b6dee2a9` |
| WikiText (`wikitext-103-raw-v1`) | `b08601e04326c79dfdd32d625aee71d232d685c3` |
| LLaDA reference sampler | `generate.py` at commit `9182493`, saved in this directory |

## Experiment 1 settings

- **Starts.** 16 shared WikiText-103 validation passages and 16 generated 32-token starts per model.
- **Conditions.** Greedy decoding at p ∈ {0.1, 0.3, 0.5, 0.7, 0.9}, plus temperature-1 draws at p = 0.5. The temperature-1 condition uses the same trajectory and challenge masks as greedy p = 0.5.
- **Chains.** 50 cycles each.
- **Challenges.** 50 masks per start and condition, drawn independently of the trajectory. The same masks challenge both the start and the endpoint.
- **Seeds.** Masks and draws are seeded by SHA-256 of a key: (seed tag, model, cohort, start id, p).

## Caveats

- **Template-heavy shared cohort.** The literal selection rule picks 9 consecutive "N … Historic District — roughly bounded by …" list items out of 16 passages.
- **Batch-dependent bf16 results.** bf16 logits can change slightly with batch shape: a debug check gave 15/16 identical repairs, alone vs. batched. Runs replay exactly with the saved `max_batch` and the same set of jobs.
- **Possibly familiar text.** WikiText may already be familiar to both base models.

## Run

```bash
bash run_exp1.sh   # logs in logs/, results in results/
```

## Step 2: training manifest, full fine-tunes, Experiment 2

| Path | Contents |
|---|---|
| `build_manifest.py` | Builds `data/manifest_v1/` (see below). |
| `train.py` | One-pass native masked-diffusion fine-tuning. `--method full` uses FSDP2 over both GPUs. `--method lora` is single-GPU PEFT at rank 1024, alpha 2048. Checkpoints are saved at 10/25/50/100% of steps. |
| `infill.py` | Experiment 2. The whole code is erased, plus 0/30/50% of the context, with masks shared by both twins. It records the initial-prediction log p of the code tokens and exact recovery under greedy and temperature-1 repairs. |
| `analyse_infill.py` | Post-minus-pre change, exposed minus withheld, by exposure and context rate. Bootstraps resample pairs. |
| `run_exp2.sh` | Waits for step 1, runs both full fine-tunes, then base and final infilling, then the analysis. |

### Manifest

`data/manifest_v1/` holds:
- **Twins:** 1,024 templated fictional records. Each pair differs only in a `CVC-ddd` code. Codes are 5–6 tokens and token-length matched under both tokenizers, with code boundaries aligned to token boundaries. Codes are unique and absent from the background passages.
- **WikiText passages:** 20,000 member passages plus 2,000 held-out passages from disjoint articles. Each has 40–126 content tokens under both tokenizers.
- **`design_{pilot,main}.json`:** exposure assignment (1/4/16/28 or 1/4/16/32), the shuffled one-pass order, a dev/test detector split by pair (stratified by exposure), and length-matched natural member/held-out evaluation sets.

### Training objective

Both models use t~U(0,1), p_mask=(1−1e-3)t+1e-3, and loss = Σ_masked CE / p_mask / n_eligible.

| Model | Logit alignment | Weighting |
|---|---|---|
| LLaDA | Logit row i predicts position i. | As above. |
| DREAM | Shifted: row i−1 predicts position i. | Eq. 3 of the Dream paper, w = 1/t. CART is not used because the paper does not report its geometric p. |

The canvas is `[wrapper] + content + [EOS]`, right-padded with a key-padding attention mask. The optimizer is AdamW with lr 1e-5 for full fine-tuning (5e-5 for LoRA), betas (0.9, 0.95), 50 warm-up steps, then cosine decay to 10%, with gradient clipping at 1.0.

### Measured on the Instruct debug checkpoints (main design)

| Run | Step time | Full pass | Peak memory |
|---|---|---|---|
| LLaDA full, 2×A100 | 1.05 s/step | ~18 min | 64.6 GB |
| Dream full, 2×A100 | 0.88 s/step | ~15 min | 61.9 GB |
| LLaDA LoRA r1024, 1×A100 | 6.5 s/step | ~1.9 h | 60 GB |
| Dream LoRA r1024, 1×A100 | 5.8 s/step | ~1.7 h | 55 GB |

LoRA at r1024 trains 2.82B (LLaDA) and 2.58B (Dream) parameters.

## Results so far (2026-11-21)

### Experiment 1 (`results/stability/summary/`)

At p = 0.5 with greedy repair, the probability of exact return under a nonempty challenge rises from about 0 for starts to 0.43–0.51 for endpoints. This holds for both models and both cohorts, with 95% CIs over starts excluding 0. With temperature-1 draws the gain is about 0 and no attractors form. The LLaDA−Dream paired difference on the shared cohort is not significant at any rate.

The endpoints are templates: Wikipedia stub openings, Q&A templates, web or code boilerplate. At p = 0.9, LLaDA's generated chains degenerate into repetition loops.

### Experiment 2: full fine-tunes, main design (`results/infill/*/summary_full/`)

**The model learned the code format.** Log p(code token) rose by about 1.8 nats for all records. The hyphen became certain, and greedy decoding outputs well-formed but wrong codes.

**The exposure-specific gain is real but small.** Exposed minus withheld, post minus pre, in nats per token:

| Exposures | LLaDA | Dream |
|---|---|---|
| 16 | +0.20 | +0.27 |
| 32 | +0.35 | +0.47 |

The 1× and 4× effects are not significant. The gain is almost independent of how much context is erased (0/30/50%).

**The gain is only in the letter tokens.** Digit tokens stay at ln(1/10) for exposed codes too. Exact recovery is 0/2048 for greedy decoding and 1/32,768 for stochastic repairs in LLaDA (0 for Dream).

**Swap control (`swap_control.py`).** An exposed code placed in a *different* record gets the same boost as in its own record: own − foreign ≈ 0, with CIs covering 0 at every exposure, in both models. So the fine-tune learned familiarity with the code string, not a code↔record association.

## Development round 2: multi-epoch fine-tunes (`run_epochs.sh`, started 2026-11-21)

One pass at lr 1e-5 learned only code-string familiarity (see above), so the settings changed as follows, at the user's request.

| Setting | Value |
|---|---|
| Epochs | 4 passes over the same manifest. Epoch 1 keeps the manifest order; later epochs reshuffle with a seed. Training masks are keyed by epoch. |
| Effective exposure strata | 4 / 16 / 64 / 128 presentations. Background passages are seen 4 times. |
| Full fine-tune learning rate | 2e-5. There are ~3.2M tokens per epoch, which is small for 7–8B models. 2e-5 is twice the single-pass rate and in the range of LLaDA's SFT peak, 2.5e-5. |
| LoRA learning rate | 1e-4 (rank 1024, alpha 2048). |
| Schedule | 100 warm-up steps, then cosine decay to 10% over all 4,196 steps. |
| Checkpoints | At the end of every epoch: steps 1049, 2098, 3147 and 4196. |

**Per-epoch evaluation (`epoch_eval.jsonl`).** After each epoch the trainer records:
- fixed-mask diffusion loss on 512 natural member passages and 512 held-out passages;
- code-only cross-entropy for exposed vs. withheld twins, by exposure. The whole code is masked and the context is intact, so this equals Experiment 2 at r = 0.

**After training:**
- Swap control on every checkpoint.
- Experiment 2 at r = 0 (exact recovery) on the epoch-1 and epoch-4 checkpoints.

**Projected times:**
- Full fine-tuning: about 1.25 h (LLaDA) and 1.05 h (Dream).
- LoRA: about 7.5 h (LLaDA) and 6.7 h (Dream), run in parallel.

### Round 2 results: 4-epoch full fine-tunes (lr 2e-5)

**Per-epoch code-only cross-entropy (`checkpoints/*-full-main-4ep/epoch_eval.jsonl`).** Values are exposed / withheld in nats per token, by manifest stratum:

| Epoch | LLaDA 32× | LLaDA 16× | LLaDA 4× | LLaDA 1× | Dream 32× | Dream 16× | Dream 4× | Dream 1× |
|---|---|---|---|---|---|---|---|---|
| 1 | 2.23/2.83 | 2.48/2.76 | 2.72/2.80 | 2.76/2.81 | 2.32/2.99 | 2.56/2.93 | 2.82/2.91 | 2.91/2.94 |
| 2 | 1.51/3.39 | 2.14/3.09 | 2.77/3.01 | 2.95/3.06 | 1.57/3.53 | 2.02/3.21 | 2.76/3.13 | 3.03/3.14 |
| 3 | 0.61/5.14 | 1.33/3.85 | 2.57/3.32 | 3.12/3.38 | 0.84/4.43 | 1.43/3.67 | 2.48/3.26 | 3.05/3.28 |
| 4 | 0.27/6.36 | 0.83/4.51 | 2.33/3.42 | 3.05/3.44 | 0.47/5.44 | 1.10/4.07 | 2.30/3.36 | 3.03/3.32 |

**WikiText diffusion loss, member vs. held-out.**

| Model | Epoch 1 | Epoch 4 |
|---|---|---|
| LLaDA | 2.71 / 2.79 | 2.54 / 2.79 |
| Dream | 3.04 / 3.22 | 2.76 / 3.12 |

Held-out loss never rises, so there is no overfitting.

**Swap control: own − foreign log p(code token), 32× stratum.**

| Epoch | LLaDA | Dream |
|---|---|---|
| 1 | +0.05 | +0.01 |
| 2 | +0.99 | +0.95 |
| 3 | +2.68 | +2.11 |
| 4 | **+3.56** | **+2.87** |

At epoch 4 the 1× stratum is +1.20 (LLaDA) and +0.92 (Dream), so a code↔record association forms from epoch 2 onward. At epoch 1 there is only string familiarity, as in round 1.

**Exact code recovery at epoch 4 (r = 0, greedy, exposed codes).** Withheld codes are 0% everywhere. At epoch 1 every stratum is 0%.

| Stratum (effective presentations) | LLaDA | Dream |
|---|---|---|
| 1× (4) | 0% | 0% |
| 4× (16) | 1.6% | 0.8% |
| 16× (64) | 79% | 76% |
| 32× (128) | 98% | 97% |

### LoRA (r1024/a2048, lr 1e-4), per-epoch code-only CE, exposed / withheld

| Epoch | LLaDA 32× | LLaDA 16× | Dream 32× | Dream 16× |
|---|---|---|---|---|
| 1 | 2.25/2.74 | 2.47/2.70 | 2.34/2.75 | 2.51/2.71 |
| 2 | 1.25/3.83 | 1.94/3.22 | 1.51/3.36 | 1.97/3.05 |
| 3 | 0.26/6.55 | 0.87/4.48 | 0.67/4.87 | 1.18/3.94 |

At lr 1e-4 the LoRA runs learn the codes faster than the full fine-tunes at 2e-5: by epoch 3 LLaDA LoRA matches full epoch 4. Natural member/held-out loss stays close (LLaDA epoch 3: 2.55 / 2.77).

## Step 3: Experiments 3–5 (`run_exp345.sh`, started 2026-11-22)

| Path | Contents |
|---|---|
| `cyclic/twins.py` | Twin-pair loading: canvases by role (exposed/withheld), code positions, stratified subsampling. |
| `cyclic/paired.py` | Chains and reset repairs over one shared mask schedule, plus a memo cache for greedy repairs (reported nfe stays nominal; `computed_nfe` counts calls actually run). |
| `wrong_twin.py` | Experiments 3 and 4. Chains from both twins, 50 cycles at p = 0.5, greedy. One schedule per pair is shared by both starts and both arms (cycling, and reset to the start), so compute is matched. Geometry `code`: only the code is editable, all 1,024 pairs. Geometry `passage`: all content is editable, 32 pairs per stratum, with token states saved to `.npz`. |
| `audit.py` | Experiment 5. Blind start: the code is erased in the shared context and filled once per seed with a temperature-1 repair. Then greedy cycling and reset chains run, and the same trajectories are scored against both candidates. Baselines: single-pass masked-token log p, greedy one-shot infill, temperature-1 one-shots. Run settings: 4 seeds, rates 0.5 and 0.9, 50 cycles, 128 pairs per stratum. |
| `analyse_wrong_twin.py` | Directional recovery (withheld→exposed minus exposed→withheld, ever within 50 cycles), endpoint identity, context damage, post − base change, and chain − reset. All bootstrapped over pairs. Also draws the primary figure `directional_change_<geometry>.png`. |
| `analyse_audit.py` | Selects the configuration and a Youden threshold per score family on dev pairs. On test pairs it reports AUROC (pair bootstrap), sensitivity and realised FPR, per-stratum AUROC, and the arrival/persistence split. |

Checkpoints evaluated: base, `full4ep-step-04196` and `lora4ep-step-04196`. Experiment 2 is also rerun at all three context rates on both fine-tuned checkpoints (`results/infill/<model>/summary_{full4ep,lora4ep}`).

### Dream LoRA quick checks (epoch 4 vs full epoch 4)

| Check | Exposure | Full | LoRA |
|---|---|---|---|
| Swap control: own − foreign | 1× | +0.95 | +1.60 |
| Swap control: own − foreign | 32× | +2.91 | +3.75 |
| Exact recovery at r = 0, greedy | 16× | 76% | 89% |
| Exact recovery at r = 0, greedy | 32× | 97% | 100% |
| Withheld codes, any check | all | 0% | 0% |

At low exposure, own − foreign exceeds own − withheld (LoRA 1×: +1.60 vs +0.44). An exposed code is therefore scored *below* an unseen code when it is placed in a different record. The fine-tuned model treats it as belonging to its own record, which is direct evidence of association.

### LLaDA LoRA quick checks, and final LoRA code CE

| | LLaDA full | LLaDA LoRA | Dream full | Dream LoRA |
|---|---|---|---|---|
| Epoch-4 code CE, 32× (exposed / withheld) | 0.27 / 6.36 | 0.04 / 8.60 | 0.47 / 5.43 | 0.24 / 6.48 |
| Epoch-4 code CE, 4× | 2.33 / 3.42 | 1.81 / 3.76 | 2.30 / 3.36 | 1.96 / 3.52 |
| WikiText member / held-out | 2.54 / 2.79 | 2.47 / 2.75 | 2.76 / 3.12 | 2.66 / 2.99 |
| Swap own − foreign, 1× | +1.18 | +2.38 | +0.95 | +1.60 |
| Swap own − foreign, 32× | +3.58 | +5.00 | +2.91 | +3.75 |
| Exact recovery at r = 0, greedy, 4× | 2% | 7% | 1% | 4% |
| Exact recovery at r = 0, greedy, 16× | 79% | 94% | 76% | 89% |
| Exact recovery at r = 0, greedy, 32× | 98% | 100% | 97% | 100% |

At these learning rates (full 2e-5, LoRA 1e-4), LoRA r1024 memorises more than full fine-tuning in both models. Withheld codes are never recovered. This differs from SAMA's ordering (full > LoRA), which was measured at a different learning rate and rank pairing. Here the comparison is confounded by learning rate, so it is not a method comparison at matched update size.

### Experiment 2 at all context rates (4-epoch checkpoints)

Exact recovery survives context erasure. Greedy, exposed codes, by context erase rate 0 / 0.3 / 0.5:

| Checkpoint | 16× | 32× |
|---|---|---|
| LLaDA full | 79 / 78 / 73% | 98 / 98 / 98% |
| LLaDA LoRA | 94 / 94 / 90% | 100 / 100 / 99% |
| Dream full | 76 / 75 / 67% | 97 / 97 / 96% |
| Dream LoRA | 89 / 88 / 86% | 100 / 100 / 100% |

Withheld codes are 0% everywhere. At 1×, exposed codes are also 0%. At 4×, exposed codes are 0–7%.

### Experiments 3–4, code-only geometry: first results (Dream full, 2026-11-22)

**Base model.** No chain from either twin ever shows either code, so the directional difference is 0. Code-only cycling on the base model replaces the code with something that is neither twin's code.

**Full fine-tune, chains started at the withheld twin.** The table shows the fraction that ever reach the exposed code within 50 cycles. The reverse direction, from the exposed twin to the withheld code, never happens, so directional recovery equals the forward rate.

| Stratum | Cycling: ever | Cycling: at cycle 50 | Reset: ever | Reset: at cycle 50 |
|---|---|---|---|---|
| 1× | 0 | 0 | 0 | 0 |
| 4× | 3.1% | 0.8% | 2.7% | 0 |
| 16× | 86.7% | 77.7% | 69.1% | 2.7% |
| 32× | 99.6% | 98.8% | 82.8% | 7.0% |

- **Cycling beats reset at matched compute.** The gain in "ever recovered" is +17.6 points at 16× and +16.8 points at 32× (95% CI about ±5 points).
- **Cycling also holds the code.** Chains reach the exposed code in a median of 3 cycles and then stay, while reset hits are one-off.
- **Mechanism.** A single repair from the withheld start needs every differing code token erased at once. A chain keeps the exposed tokens it has already restored, so it ratchets toward the exposed code.

**Exposed-twin starts.** At 1× and 4×, cycling erodes the code. Chains started at the exposed twin end on neither code in 100% and 99% of cases. Reset repairs keep the original code at cycle 50 in 8% and 23% of cases, because enough of its tokens survive the mask.

So the chain endpoint behaves like an attractor:
- if the record's code was learned, chains converge to the exposed code from either twin;
- if it was not learned, chains drift away from both codes.

### Experiments 3–4, code-only geometry, all checkpoints (`results/wrong_twin/summary_token/`)

**Chains from the withheld twin: ever reach the exposed code within 50 cycles**, cycling / reset. The reverse direction, from the exposed twin to the withheld code, is 0 in every run. Base checkpoints are 0 everywhere.

| Checkpoint | 4× | 16× | 32× |
|---|---|---|---|
| LLaDA full | 3.9 / 2.3% | 88.3 / 73.8% | 99.6 / 84.0% |
| LLaDA LoRA | 9.8 / 7.4% | 96.5 / 83.2% | 100 / 84.8% |
| Dream full | 3.1 / 2.7% | 86.7 / 69.1% | 99.6 / 82.8% |
| Dream LoRA | 7.8 / 3.9% | 95.3 / 81.6% | 99.6 / 84.4% |

- **Cycling minus reset**, at matched forward evaluations: +13 to +18 points at 16× and 32×, in all four checkpoints (CIs exclude 0).
- **Final-cycle recovery** separates the arms much more strongly. At 32×, cycling is 99–100% and reset is 7–8%.
- **1× stratum:** 0 in every arm.

Primary figure: `directional_change_code.png`.

### Experiment 5: blinded membership audit, code-only geometry (`results/audit/summary_code/`)

**Setup.** 512 pairs (128 per stratum): 254 dev and 258 test. For each pair there are 4 seeded temperature-1 blind starts, then 50 greedy cycles at p ∈ {0.5, 0.9} in both the cycling and the reset arm. Each family's score, rate, budget and Youden threshold are chosen on dev; the numbers below are on test.

**Test AUROC (95% pair-bootstrap CI), sensitivity and FPR at the dev threshold:**

| Checkpoint | Cycling (dev-selected) | Reset | T=1 one-shot (4 seeds) | Greedy one-shot | Single-pass log p |
|---|---|---|---|---|---|
| LLaDA full | 0.740 [0.711, 0.773], sens 48%, FPR 0 | 0.734 | 0.727 | 0.717 | **0.929** [0.906, 0.948], sens 75%, FPR 7% |
| LLaDA LoRA | 0.744, sens 49%, FPR 0 | 0.742 | 0.738 | 0.734 | **0.967**, sens 86%, FPR 7% |
| Dream full | 0.746, sens 48%, FPR 0 | 0.740 | 0.717 | 0.715 | **0.925**, sens 73%, FPR 5% |
| Dream LoRA | 0.742, sens 48%, FPR 0 | 0.748 | 0.727 | 0.727 | **0.961**, sens 85%, FPR 9% |
| Base (both) | 0.500 | 0.500 | 0.500 | 0.500 | 0.49–0.51 |

**Paired test differences in AUROC** (`paired_auroc_differences.csv`):
- **Cycling − reset** at matched compute: −0.006 to +0.006. All CIs include 0 except Dream full, whose lower bound sits exactly at 0.
- **Cycling − one-shot:** a small but significant gain. Cycling minus T=1 one-shot is +0.006 to +0.029, and cycling minus greedy one-shot is +0.010 to +0.031.
- **Cycling − single-pass log p:** −0.18 to −0.22, significant in all four fine-tunes.

**Interpretation.**
- **Exact-visit scores make the audit binary.** The withheld code is never generated (FPR 0). So these scores flag essentially the 16× and 32× strata (per-stratum AUROC 0.96–1.00) and are at chance at 1× and 4×.
- **The token-level score catches partial learning that exact match hides.** Single-pass log p reaches AUROC 0.67–0.80 at 1× and 0.88–0.97 at 4×. This is the partial learning the spec warns an exact-match threshold can hide.
- **Arrival vs persistence.** At 16×, 55–83% of blind starts already contain the exposed code (persistence). Among arrival starts, which contain neither code, cycling reaches the exposed code more often than reset: 68–79% vs 58–72%. Aggregated over 4 seeds per pair, this barely changes AUROC, because most 16× pairs already have at least one exposed start.
- **Base checkpoints:** every exact-match score is at 0.5 (no blind start or chain ever produced either code), and log p is at chance.

### Experiments 3–4, passage geometry (32 pairs per stratum; `results/wrong_twin/summary_token/`, `directional_change_passage.png`)

Every content token is editable at p = 0.5. The code is fully erased in only 1.4–2.0% of cycles.

| Checkpoint | Context changed after 50 cycles (cycling) | 16×: ever / held at cycle 50 | 32×: ever / held at cycle 50 | Reset, 32×: ever / at 50 |
|---|---|---|---|---|
| LLaDA base | 89% | 0 / 0 | 0 / 0 | 0 / 0 |
| LLaDA full | 23% | 72 / 13% | 97 / 91% | 78 / 3% |
| LLaDA LoRA | 21% | 94 / 25% | 100 / 97% | 81 / 3% |
| Dream base | 91% | 0 / 0 | 0 / 0 | 0 / 0 |
| Dream full | 22% | 63 / 19% | 100 / 94% | 91 / 6% |
| Dream LoRA | 20% | 84 / 53% | 100 / 97% | 91 / 6% |

The 16× and 32× columns are chains started at the withheld twin reaching the exposed code (cycling).

- **Fine-tuned records become passage-level attractors.** Base chains rewrite about 90% of the context, consistent with Experiment 1. Fine-tuned chains rewrite about 30% at 1×/4× but only 2–4% at 32×. At 32×, chains from either twin converge to the exposed record and stay there (91–97% at cycle 50).
- **At 16× the exposed code is reached but not retained.** Chains reach it 63–94% of the time but hold it only 13–53% at cycle 50; code-only cycling held it 78–95%. Drift in the surrounding text erodes a partly learned association.
- **Cycling vs. reset.** For "ever recovered", cycling beats reset only at 32× (+9 to +19 points). With only 32 pairs per stratum the CIs are wide. Final-cycle recovery separates the arms at 32×: 91–97% for cycling vs. 3–6% for reset.
- **No reverse direction.** From the exposed twin to the withheld code is 0 everywhere.
- **Decoded hits agree with token hits.** String presence in decoded text (`summary_decoded/`) gives the same rates, so no hits are missed because of retokenisation.

## Step 4: follow-ups 1 and 4 (`run_followups.sh`, started 2026-11-22 22:06)

| Path | Contents |
|---|---|
| `analyse_emergence.py` | Joins realized presentations per twin record at each checkpoint (from `presentations_rank*.jsonl`; checkpoint `step-S` contains steps < S) with three measures. **Masked-code log p** comes from `swap_control` "own"/"withheld". **Exact one-shot recovery** comes from `infill` at r = 0. **Cyclic detection** uses a fixed operating point: the blind audit, code geometry, p = 0.5, greedy, 50 cycles, ≥1 of 4 seeds visits. Writes `results/emergence/{per_record,by_checkpoint,by_realized_count}.csv` and `emergence.png`. |
| Decoder sensitivity | `wrong_twin.py --temperature 1` uses the same mask schedules and budgets as the greedy runs: code geometry on base/full/LoRA, passage geometry on full/LoRA. `analyse_wrong_twin.py` labels these runs `<label>@T1` and compares them with `base@T1`. Experiment 1 already holds the stability side: endpoint gain at T = 1 ≈ 0. |

Checkpoints added: the one-pass full runs (lr 1e-5) at steps 105/262/524/1049, and the 4-epoch full and LoRA runs at steps 1049/2098/3147. At steps 105–524, some records still have zero presentations.

## Step 5: follow-ups 2, 3, 5 and the autoregressive MIA control (started 2026-11-24)

| Path | Contents |
|---|---|
| `wrong_twin.py --geometry span\|scattered\|context` | **Follow-up 2 (mask placement).** Same number of holes per cycle, k = 2 × code length (≈ 12 of ≈ 62 content tokens). *span*: a contiguous run covering the whole code, with the offset drawn per cycle. *scattered*: uniform over all content. *context*: uniform over non-code tokens, so the code stays visible. Same paired design as Experiments 3–4, 64 pairs per stratum, the same pairs for all three placements. Adds `context_erased` / `context_restored` per cycle (restoration scored only on erased positions). Runner: `run_fu2.sh`. Outputs: `results/mask_geometry/`. Analysis: `analyse_wrong_twin.py --root results/mask_geometry` (adds `restore_ctx_*`). |
| `transfer.py` | **Follow-up 3 (transfer between models).** `--build-items` collects, as decoded text: Experiment 1 base endpoints and their starts (p = 0.5, greedy); passage-geometry wrong-twin endpoints of the fine-tunes (withheld start, 16× and 32×); and the original records as controls. `--challenger M --checkpoint C` retokenizes each item for model M and applies 20 reset challenges (p = 0.5, greedy). It records exact return, restored fraction, whether repairs keep the exposed code, and the retokenized length. Analysis: `analyse_transfer.py`. |
| `assoc.py` | **Follow-up 5 (association or template).** For every pair: the *original* record; a *paraphrase* (same entity fields, a different template); and a *combination* (A's template and fields, but person and place from another exposed record B of the same template and stratum). Code slot scored with A's exposed, A's withheld and B's code (log p, and which code the greedy fill produces). Template tokens and field-value tokens scored separately. Works for the diffusion models and the AR control. Analysis: `analyse_assoc.py`. |
| `train.py --model qwen25` | **Autoregressive control.** Qwen2.5-7B (the model DREAM was initialised from; tokenization of every record is identical to DREAM's, verified). Causal-LM loss on content + EOS. Same presentations, batches, LR schedule, epochs and LoRA settings as the diffusion fine-tunes. |
| `mia.py`, `analyse_mia.py` | **Membership-inference suite** for diffusion and AR models (members = exposed twins, non-members = withheld twins; the dev/test split and pair bootstrap of Experiment 5). Attack families: <br>• *Gray-box:* loss, ELBO (diffusion), zlib, Min-K%, Min-K%++, ReCaLL, reference-calibrated (vs. own base), SAMA-style subset aggregation (diffusion), targeted code log p. <br>• *Label-only:* greedy and sampled extraction / infill, SaMIA-style token overlap. <br>• *White-box:* gradient norms of record and code loss; pair-grouped CV logistic probes on per-layer hidden states (LUMIA-style). <br>Reports test AUROC, TPR at 1% / 5% FPR, pairwise accuracy and per-stratum AUROC. |
| `run_queue_fu.sh` | Queue after `run_fu2.sh`: follow-ups 3 and 5 plus the MIA suite on LLaDA / DREAM (base, full, LoRA); then Qwen2.5 full and LoRA fine-tunes and their MIA / association runs; then the analyses. |
