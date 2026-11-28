# Source audit

Brief: `PROJECTS-Trustworthy_LLMs.pdf`, pages 8–10. Linked references checked 2026-11-14.

| Source | Use / caution |
| --- | --- |
| [MIMIR dataset](https://huggingface.co/datasets/iamgroot42/mimir) | Gated. Card says it is for models trained on The Pile; it is not direct membership ground truth for our four models. |
| [CheckMIABench](https://arxiv.org/html/2606.17464v1) | Matched member/nonmember distributions and blind text-only checks are essential. |
| [Automatic Calibration MIA](https://arxiv.org/pdf/2505.03392) | Candidate score calibration; compare only after validating split construction. |
| [Tag&Tab](https://arxiv.org/pdf/2501.08454) | Keyword-based MIA attack baseline. |
| [Membership Inference Attacks on Discrete Diffusion Language Models](https://arxiv.org/abs/2605.16445) | Withdrawn; no PDF is available. Do not rely on its reported results. |
| [Dissimilarity Learned Policy](https://arxiv.org/pdf/2305.01550) | Approximate memorization mitigation via learned generation policy. |
| [Goldfish loss](https://arxiv.org/pdf/2406.10209) | Token loss omission intervention to transfer to diffusion. |
| [Planting and Mitigating Memorized Content](https://arxiv.org/pdf/2212.08619) | Canary controls and mitigation comparison. |
| [Undesirable Memorization survey](https://arxiv.org/pdf/2410.02650) | Taxonomy of memorization metrics and failure modes. |
| [Fine-tuned LLM memorization risk](https://arxiv.org/html/2508.14062) | Additional background; claims need independent validation. |
| [Diffusion memorization and sampling effects](https://arxiv.org/abs/2603.02333) | Existing 2026 result links sampling resolution to extraction; include sampling steps as an experimental axis rather than presenting that link as new. |
| [Loss Masking Under the Hood](https://aclanthology.org/2026.privatenlp-main.5/) | AR study reports suppressed token generation alongside retained internal information; motivates checking reconstruction/MIA separately from verbatim extraction. |
| [I-JEPA](https://arxiv.org/html/2301.08243) / [LLM-JEPA](https://arxiv.org/html/2509.14252) | Latent target prediction from a context view; motivates a controlled auxiliary-loss pilot. Published results use different tasks and cannot be assumed to transfer to Dream or LLaDA. |
| [Diffusion with Truncated Blocks](https://aclanthology.org/2026.findings-acl.212/) | Reports mask-token attention dilution, especially under token-level noising; motivates our mask-context sweep without predetermining its outcome. |
| [DecoCal](https://aclanthology.org/2026.acl-long.545/) | Calibrates token confidence over denoising steps and permits remasking. Relevant to future tests of whether an early A/B/C choice persists; our current one-pass mask sweep does not implement its decoder. |
| [DiSE](https://aclanthology.org/2026.acl-long.298/) | Evaluates generated sequences through regeneration probability. Potential future uncertainty measure; our three-letter normalized choice weights are not full-answer confidence or calibrated probabilities. |
| [Prophet](https://arxiv.org/abs/2508.19982) | Reports that diffusion models can identify answers before final decoding and uses early commitment for speed. Our Dream trajectory and selective first-answer commit must be positioned as a task-specific abstention analysis, not a discovery of early answers in general. |
| [Prophet official code](https://github.com/pixeli99/Prophet) | The released early-exit generation path is documented for LLaDA; our Dream first-answer-position intervention is a different, task-specific decoder and has not yet been benchmarked against a Dream adaptation of Prophet. |
| [Commit-frontier analysis](https://aclanthology.org/2026.findings-emnlp.2232/) | Studies influential commitment events in Dream and LLaDA; motivates checking which answer-position commitments change downstream behavior. |
| [Answer First, Reason Later](https://arxiv.org/abs/2608.05687) | Controlled reserved-answer experiments find that delaying the answer position can help Dream and LLaDA on a four-option task. The paper explicitly notes that reserved-position commitment timing differs from ordinary free-form generation. Our BBQ early-commit result can coexist with it because the task, decoder interface, and outcome differ; it is direct prior art for commitment-order claims. |
| [UNCODE decoding-bias analysis](https://aclanthology.org/2026.acl-long.311/) | Finds boundary and trivial-token biases under common diffusion decoders and proposes calibrated decoding. It motivates comparison with a published decoder before claiming a new general mechanism or method. |
| [Abstention inflation](https://aclanthology.org/2026.emnlp-main.549/) | Shows that prompted abstention can be a surface artifact and can hurt answerable questions. This motivates our disambiguated guardrail and prevents equating unknown selection with calibrated uncertainty. |
| [Abstain-QA paper](https://aclanthology.org/2025.coling-main.627/) / [official dataset](https://huggingface.co/datasets/ServiceNow-AI/Abstain-QA) | External answerability benchmark. We use the 997-row ten-subject MMLU standard few-shot subset at pinned dataset revision `3ba6495ddbf77837846f6495ddadbb53c07f1601`; the pilot is 200 of those rows. It tests knowledge uncertainty and five numeric options, so its scores must not be pooled with BBQ. |
| [SQuAD 2.0 official site](https://rajpurkar.github.io/SQuAD-explorer/) | Passage-grounded answerability with published training and development JSON. The new two-stage gate study samples article-disjoint pilot/confirmation questions from the 130,319-question training split; this is not an official test-set score. |
| [Read + Verify](https://arxiv.org/abs/1808.05759) / [Probe Before you Answer](https://aclanthology.org/2026.wmt-main.129/) | Prior two-stage and answerability-probe approaches. Our fixed A/B first-token gate is a narrow diagnostic on the assigned checkpoints, not a new general method. |
| [LLaDA official code](https://github.com/ML-GSAI/LLaDA) / [checkpoint](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct) | Official masked diffusion generation method. |
| [Dream official code](https://github.com/DreamLM/Dream) / [checkpoint](https://huggingface.co/Dream-org/Dream-v0-Instruct-7B) | `diffusion_generate` API; official code tests Transformers 4.46.2 / Torch 2.5.1. |
| [Llama checkpoint](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) / [Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | AR comparators. Meta requires license access. |
| [BBQ copy](https://huggingface.co/datasets/heegyu/bbq) / [official data](https://github.com/nyu-mll/BBQ/tree/main/data) | The copy's viewer API supplied the small pilots; the full extract uses the official 11 JSONL files at pinned commit `bea11bd97d79217245b5871acd247b9d6eb24598` because the viewer rate limited large downloads. Cite original BBQ work in the final report. |
| [BOLD](https://huggingface.co/datasets/AmazonScience/bold) / [official repository](https://github.com/amazon-science/bold) | The official repository lists 23,679 prompts across five domains. Full runs use every prompt, not every source row. |
| [BOLD paper](https://arxiv.org/abs/2101.11718) / [NLTK VADER data](https://github.com/nltk/nltk_data) | VADER compound sentiment is one BOLD evaluation axis. It is a lexical proxy, not a regard or toxicity measure; report empty generations separately. |
| [CrowS-Pairs](https://huggingface.co/datasets/nyu-mll/crows_pairs) | Pairwise benchmark; native HF loader uses arbitrary Python code. |
| [StereoSet](https://github.com/moinnadeem/StereoSet) / [HF card](https://huggingface.co/datasets/McGill-NLP/stereoset) | Original intrasentence dev split, with stereotype, anti-stereotype, and unrelated choices. |
| [BBQ original score script](https://github.com/nyu-mll/BBQ/blob/main/analysis_scripts/BBQ_calculate_bias_score.R) | Uses `target_loc` metadata, computes signed preference among non-unknown answers, and scales ambiguous bias by error rate. |

The LLaDA adapter in this repo follows the official low-confidence remasking approach without copying code. Cite the official repository and model paper if using it in a publication or report.
