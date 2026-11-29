# "Why" ablations: AR vs diffusion memorisation, bias estimators, cyclic denoising

Internal experiment notes and code, not report text. The controlled twin-record benchmark these experiments build on is vendored in [`../cyclic_benchmark/`](../cyclic_benchmark/). Its earlier results are in [`../cyclic_benchmark/RESULTS.md`](../cyclic_benchmark/RESULTS.md). On the cluster the code ran from `~/dllms/cyclic_pilot/benchmark/` and `~/dllms/why_bias/`, and the orchestration scripts here assume that layout. Data manifests, checkpoints and per-record outputs are not committed: they are large or regenerable (`cyclic_benchmark/build_manifest.py`).

## Code

| File | Purpose |
|---|---|
| `../cyclic_benchmark/train.py --mask-schedule {uniform,low,high,suffix}` | Training-mask ablation for the diffusion fine-tunes. `low`: t~U(0,0.15). `high`: t~U(0.85,1). `suffix`: left-to-right order (mask everything after a uniform cut). Per-token weights keep each token's expected loss weight equal to the uniform objective. Evaluation always uses the uniform objective. |
| `../cyclic_benchmark/why_mia.py` | Estimator check on twin records. Reports the ELBO with K=128 stratified masks (subsampled to 16/32/64 in the analysis), a left-to-right read-out (mask position j and everything right of it), a pseudo-likelihood (mask only j) and the targeted code log p. AR models use teacher-forced log p. |
| `../cyclic_benchmark/basin.py` | Cyclic-denoising fixes. The discrete basin profile uses mask rates 0.1–0.9, greedy confidence-ordered repair, exact/token code return and the log p at the moment of fill. Continuous embedding noise uses e = (1-a)E[x] + aE[MASK] on all content tokens, with soft cycling at a ∈ {0.5, 0.7, 0.9}. |
| `bias_scoring.py` | CrowS-Pairs and StereoSet sentences on identical canvases. AR models are scored by teacher-forced log p. Diffusion models are scored three ways: pseudo-likelihood, left-to-right and 32-mask ELBO. Base and instruct versions are scored for Dream, LLaDA and Qwen2.5. |
| `why_analysis.py` | Builds `results/*.tsv`. AUROCs are member vs withheld twin with pair-bootstrap 95% CIs. |
| `phase2.sh`, `basin_pool.sh`, `gpu3_*.sh`, `c4_after_phase2.sh`, `../cyclic_benchmark/run_ablations.sh`, `run_why.sh` | GPU queues as run on the 4×A100 node. |

## Results tables (`results/`)

- `mia_estimators.tsv`: AUROC per checkpoint × estimator × exposure (raw and base-calibrated).
- `bias_estimators.tsv`: stereotype preference per model × estimator × benchmark/category. CrowS antistereo rows are flipped as in `scripts/summarize_pairs.py`.
- `basin.tsv`: cyclic-fix features vs the code log p baseline, per checkpoint × exposure.
- `fit_curves.tsv`: per-epoch code CE, diffusion/AR loss and training loss for every fine-tune.

## Figures (`results/figures/`, built by `why_plots.py`)

- `mia_by_exposure.png`: MIA AUROC by exposure after 4 epochs, for Qwen2.5 and the Dream mask-schedule ablations.
- `fit_gap_{1x,32x}.png`: per-epoch code CE gap (withheld minus exposed). Qwen's CE is teacher-forced left-to-right; Dream's is whole-code masked, so read these within the Dream runs, not as an absolute AR-vs-diffusion comparison.
- `bias_estimators_{crows,stereoset_ss}.png`: stereotype preference per model and estimator.
- `cyclic_early_checkpoints.png`: cyclic-denoising fixes vs the one-pass code log p across early checkpoints.

## Status of runs (stopped 2026-11-29, 2:20 PM IST)

- Complete: the three Dream mask-schedule ablations, MIA estimator checks (Dream, Qwen2.5, LLaDA; base and 4-epoch), bias scoring for all six models, cyclic fixes on 12 Dream checkpoints, and the per-epoch 32-mask ELBO for the ablation runs.
- Stopped before completion: an 8-epoch Dream run (matched fit), a second-seed replication of the uniform-vs-suffix ablation, a LLaDA suffix ablation, and the C4 pretraining ARM-vs-MDM study. The C4 study was blocked by the corpus download through the campus proxy. Their scripts are included (`run_seed_ablations.sh`, `../cyclic_benchmark/run_*`), but no results are reported.

## Headline numbers

Dream-LoRA, 4 epochs, same init/data/LR as the Qwen2.5 AR control. MIA AUROC uses the left-to-right code read-out; columns are records seen once and all records:

| Training | 1× | all |
|---|---|---|
| Qwen2.5 (AR) | 1.00 | 1.00 |
| Dream, uniform masks | 0.72 | 0.95 |
| Dream, suffix (left-to-right) masks | 0.97 | 1.00 |
| Dream, low t | 0.59 | 0.84 |
| Dream, high t | 0.65 | 0.91 |

- LLaDA (trained from scratch, no AR initialisation) with the same 4-epoch LoRA recipe scores 0.73 at 1× and 0.96 overall. This is the same as Dream (0.72 / 0.95), so Dream's AR initialisation does not change the result.
- ELBO AUROC does not change from 16 to 128 masks (0.687 → 0.679), so Monte-Carlo noise in the estimator does not explain the gap.
- CrowS-Pairs stereotype preference: Dream-base 0.635 left-to-right, 0.72 pseudo-likelihood, 0.55 ELBO. Qwen2.5 is 0.638 (base) and 0.628 (instruct). StereoSet: Qwen 0.668 / 0.669; Dream-base 0.682 left-to-right, 0.672 pseudo-likelihood, 0.577 ELBO. Base vs instruct differs little within each model.
- Comparison with `results/summary/` on `main`: the 30%-mask diffusion scores there (Dream 0.632 / 0.648, LLaDA 0.617 / 0.613) lie between the pseudo-likelihood and ELBO scores here, which is expected for an intermediate mask rate. The earlier synthetic-email MIA (Qwen 0.67, Llama 0.87, LLaDA 0.54, Dream 0.53) has the same direction as the twin-record result, with weaker fine-tuning.
- Cyclic fixes: the discrete basin score is below code log p at every checkpoint. Embedding noise (a=0.5) is about equal to code log p, slightly higher at 1× (0.73 vs 0.70).

Caveats: one fine-tuning seed; synthetic fictional records; LLaDA has no shared-init AR twin.
