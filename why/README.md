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

## Headline numbers (as of 2026-11-29)

Dream-LoRA, 4 epochs, same init/data/LR as the Qwen2.5 AR control. MIA AUROC uses the left-to-right code read-out; columns are records seen once and all records:

| Training | 1× | all |
|---|---|---|
| Qwen2.5 (AR) | 1.00 | 1.00 |
| Dream, uniform masks | 0.72 | 0.95 |
| Dream, suffix (left-to-right) masks | 0.97 | 1.00 |
| Dream, low t | 0.59 | 0.84 |
| Dream, high t | 0.65 | 0.91 |

- ELBO AUROC does not change from 16 to 128 masks (0.687 → 0.679), so Monte-Carlo noise in the estimator does not explain the gap.
- CrowS-Pairs stereotype preference: Dream-base 0.635 left-to-right, 0.72 pseudo-likelihood, 0.55 ELBO; Qwen-base 0.638.
- Cyclic fixes: the discrete basin score is below code log p at every checkpoint. Embedding noise (a=0.5) is about equal to code log p, slightly higher at 1× (0.73 vs 0.70).

Caveats: one fine-tuning seed; synthetic fictional records; LLaDA has no shared-init AR twin.
