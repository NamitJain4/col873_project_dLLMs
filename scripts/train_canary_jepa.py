#!/usr/bin/env python3
"""Matched CE versus JEPA-augmented LoRA training on fictional email records.

The frozen base model supplies response-view targets. The predictor is used
only in training; saved LoRA adapters use the unchanged evaluation pipeline.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dllm_eval.models import MODELS
from dllm_eval.scoring import masked_prediction_positions
from train_canary import encode, source_pair


def record_seed(seed, row_id, occurrence):
    data = f"jepa-mask-v1:{seed}:{row_id}:{occurrence}".encode()
    return int(hashlib.sha256(data).hexdigest()[:16], 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("dream", "llada"), default="dream")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed/synthetic_mia"))
    ap.add_argument("--max-examples", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accumulation", type=int, default=8)
    ap.add_argument("--jepa-weight", type=float, choices=(0.0, 1.0), required=True)
    ap.add_argument("--predictor-width", type=int, default=256)
    args = ap.parse_args()
    if (args.max_examples < 0 or args.rank < 1 or args.lr <= 0 or
            args.accumulation < 1 or args.predictor_width < 1):
        ap.error("invalid training hyperparameters")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite adapter: {args.output}")

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    repo, kind, revision = MODELS[args.model]
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=True)
    candidates = {r["id"]: r for r in (json.loads(s) for s in
                  (args.data_dir / "candidates.jsonl").read_bytes().splitlines() if s)}
    train_blob = (args.data_dir / "train.jsonl").read_bytes()
    train = [json.loads(s) for s in train_blob.splitlines() if s]
    if args.max_examples:
        train = train[:args.max_examples]
    encoded = []
    for row in train:
        tokens, prompt_len = encode(tokenizer, *source_pair(row, candidates))
        encoded.append((row["id"], tokens, prompt_len))
    if not encoded:
        raise ValueError("empty training corpus")

    model = AutoModel.from_pretrained(repo, revision=revision, trust_remote_code=True,
                                      torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    mask_id = getattr(model.config, "mask_token_id", None)
    if mask_id is None:
        raise ValueError("diffusion model has no mask token")
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank,
                                            target_modules=["q_proj", "v_proj"], lora_dropout=0.0))
    model.train()
    lora_parameters = [p for p in model.parameters() if p.requires_grad]
    if not lora_parameters:
        raise RuntimeError("no trainable LoRA parameters")
    predictor = None
    parameters = list(lora_parameters)
    if args.jepa_weight:
        hidden_size = model.config.hidden_size
        # Do not perturb the model initialization RNG used by the matched CE arm.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(args.seed + 701)
            predictor = torch.nn.Sequential(
                torch.nn.Linear(hidden_size, args.predictor_width), torch.nn.GELU(),
                torch.nn.Linear(args.predictor_width, hidden_size)).to("cuda")
        parameters.extend(predictor.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.0)
    token_losses, jepa_losses = [], []
    occurrences = {}
    optimizer.zero_grad(set_to_none=True)
    optimizer_steps = 0
    for index, (row_id, tokens, prompt_len) in enumerate(encoded, 1):
        occurrence = occurrences.get(row_id, 0)
        occurrences[row_id] = occurrence + 1
        ids = torch.tensor([tokens], dtype=torch.long, device="cuda")
        positions_all = torch.arange(prompt_len, ids.shape[1], device="cuda")
        if not len(positions_all):
            raise ValueError("empty response")
        rng = torch.Generator(device="cuda").manual_seed(record_seed(args.seed, row_id, occurrence))
        p_mask = 0.05 + 0.9 * torch.rand((), device="cuda", generator=rng)
        selected = torch.rand(len(positions_all), device="cuda", generator=rng) < p_mask
        if not selected.any():
            chosen = torch.randint(len(positions_all), (1,), device="cuda", generator=rng)
            selected[chosen] = True
        positions = positions_all[selected]
        noisy = ids.clone()
        noisy[0, positions] = mask_id
        output = model(input_ids=noisy, output_hidden_states=bool(args.jepa_weight))
        predicted = masked_prediction_positions(kind, positions)
        logits = output.logits[0, predicted].float()
        token_loss = F.cross_entropy(logits, ids[0, positions], reduction="sum") / (
            p_mask * len(positions_all))
        loss = token_loss
        jepa_loss = None
        if args.jepa_weight:
            student = output.hidden_states[-1][0, positions].float().mean(dim=0)
            # Adapter-disabled base is a fixed teacher. The teacher's target
            # view contains true response tokens; no gradient crosses it.
            with torch.no_grad(), model.disable_adapter():
                target = model(input_ids=ids, output_hidden_states=True)
                teacher = target.hidden_states[-1][0, positions].float().mean(dim=0).detach()
            projection = predictor(student)
            jepa_loss = 1 - F.cosine_similarity(projection[None], teacher[None]).mean()
            loss = token_loss + args.jepa_weight * jepa_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at example {index}")
        (loss / args.accumulation).backward()
        token_losses.append(token_loss.detach().item())
        if jepa_loss is not None:
            jepa_losses.append(jepa_loss.detach().item())
        if index % args.accumulation == 0 or index == len(encoded):
            lora_gradients = [p.grad for p in lora_parameters if p.grad is not None]
            if (not lora_gradients or any(not torch.isfinite(g).all() for g in lora_gradients) or
                    not any(g.abs().sum() > 0 for g in lora_gradients)):
                raise FloatingPointError("missing or invalid LoRA gradient")
            if predictor is not None:
                predictor_gradients = [p.grad for p in predictor.parameters() if p.grad is not None]
                if (not predictor_gradients or
                        any(not torch.isfinite(g).all() for g in predictor_gradients) or
                        not any(g.abs().sum() > 0 for g in predictor_gradients)):
                    raise FloatingPointError("missing or invalid predictor gradient")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1
        if index % 50 == 0 or index == len(encoded):
            print(f"{index}/{len(encoded)} token_loss={sum(token_losses[-50:])/len(token_losses[-50:]):.4f} "
                  f"jepa_loss={(sum(jepa_losses[-50:])/len(jepa_losses[-50:])) if jepa_losses else 0:.4f}",
                  flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output)
    if predictor is not None:
        torch.save(predictor.cpu().state_dict(), args.output / "predictor_state.pt")
    manifest = {"model": args.model, "model_revision": revision,
                "train_sha256": hashlib.sha256(train_blob).hexdigest(),
                "examples": len(encoded), "seed": args.seed, "rank": args.rank,
                "lr": args.lr, "accumulation": args.accumulation,
                "optimizer_steps": optimizer_steps, "jepa_weight": args.jepa_weight,
                "predictor_width": args.predictor_width if predictor else None,
                "mean_token_loss": sum(token_losses) / len(token_losses),
                "mean_jepa_loss": sum(jepa_losses) / len(jepa_losses) if jepa_losses else None,
                "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                "objective": ("response masked-token CE plus frozen-base latent cosine prediction"
                              if args.jepa_weight else "response masked-token CE control"),
                "mask_seed_scheme": "sha256(jepa-mask-v1:seed:row_id:occurrence)"}
    (args.output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
