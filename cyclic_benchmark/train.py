"""One-pass fine-tuning on the versioned manifest with each model's native masked-diffusion objective.

Objective (per example, eligible = content tokens + final EOS; the wrapper token is never masked):
    t ~ U(0, 1), p_mask = (1 - eps) t + eps, eps = 1e-3
    mask each eligible token independently with prob p_mask
    loss = sum_{masked} CE(x_i | x_t) / p_mask  /  n_eligible            (LLaDA SFT form)
LLaDA predicts position i from logit row i. DREAM predicts position i from row i-1 (shifted, as
in its sampler); its CART reweighting is not used because the paper does not report its geometric p,
so DREAM uses Eq. 3 of the Dream paper with w(t) = 1/t. The global-batch loss is the mean over examples.

Full fine-tuning: FSDP2 across all ranks (fp32 master weights, bf16 compute, fp32 reduce).
LoRA: single process, bf16 base, fp32 adapters (rank 1024, alpha 2048 by default).

Launch:
  torchrun --nproc_per_node 2 train.py --model llada --method full --design main --out ckpt/llada-full
  python train.py --model llada --method lora --design main --out ckpt/llada-lora
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cyclic.adapters import DEBUG_OVERRIDES, MODELS, resolve_revision  # noqa: E402
from cyclic.sampler import rng_for  # noqa: E402

MANIFEST = HERE / "data/manifest_v1"
EPS = 1e-3
LORA_TARGETS = {
    "llada": ["q_proj", "k_proj", "v_proj", "attn_out", "ff_proj", "up_proj", "ff_out"],
    "dream": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "qwen25": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}
# Autoregressive controls (causal LM loss on the same presentations, batches, schedule and epochs).
# Qwen2.5-7B is the model DREAM was initialised from and shares its tokenizer: canvases are identical
# token for token ([<|endoftext|>] + content + [<|endoftext|>]), so code positions are DREAM's.
AR_MODELS = {"qwen25": dict(repo="Qwen/Qwen2.5-7B", manifest_tokens="dream")}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def log0(*a):
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(*a, flush=True)


# ------------------------------------------------------------------ data
def build_examples(tok, model_name, wrapper, eos):
    """Map presentation ids -> (token ids, eligible positions, code positions or [])."""
    texts, code_pos = {}, {}
    for line in open(MANIFEST / "twins.jsonl"):
        p = json.loads(line)
        for v in p["variants"]:
            texts[v["record_id"]] = v["text"]
            code_pos[v["record_id"]] = p["tokens"][AR_MODELS.get(model_name, {}).get("manifest_tokens", model_name)]["code_positions"]
    for line in open(MANIFEST / "natural.jsonl"):
        r = json.loads(line)
        texts[r["natural_id"]] = r["text"]
    cache = {}

    def get(pid):
        if pid not in cache:
            content = tok(texts[pid], add_special_tokens=False).input_ids
            ids = [wrapper] + content + [eos]
            cache[pid] = (ids, list(range(1, len(ids))), [1 + i for i in code_pos.get(pid, [])])
        return cache[pid]
    return get


MASK_SCHEDULES = ("uniform", "low", "high", "suffix")


def sample_mask(rng, eligible, schedule):
    """Returns (t, masked positions, per-position mask probability).
    uniform: t~U(0,1) (native objective); low: t~U(0,0.15); high: t~U(0.85,1);
    suffix: left-to-right order ablation -- cut c uniform over eligible indices, mask eligible[c:],
            so position j (0-based) is masked with prob (j+1)/n; weights 1/(p_j n) keep each token's
            expected weight equal to the uniform objective."""
    n = len(eligible)
    if schedule == "suffix":
        c = int(rng.integers(0, n))
        return c / n, list(eligible[c:]), [(j + 1) / n for j in range(n)][c:]
    u = float(rng.random())
    t = {"uniform": u, "low": 0.15 * u, "high": 0.85 + 0.15 * u}[schedule]
    p = (1 - EPS) * t + EPS
    m = [i for i, r in zip(eligible, rng.random(n)) if r < p]
    return t, m, [p] * len(m)


def make_batch(examples, keys, mask_id, pad_id, device, ar=False, schedule="uniform"):
    """Pad right; sample t and masks per example from keyed RNGs. Returns tensors + per-example logs."""
    L = max(len(e[0]) for e in examples)
    B = len(examples)
    x = torch.full((B, L), pad_id, dtype=torch.long)
    valid = torch.zeros(B, L, dtype=torch.bool)
    masked = torch.zeros(B, L, dtype=torch.bool)
    weight = torch.zeros(B, L)
    logs = []
    for b, ((ids, eligible, code), key) in enumerate(zip(examples, keys)):
        if ar:  # causal LM: predict every eligible token from its left context
            t, p, m = None, 1.0, list(eligible)
        else:
            rng = rng_for("train-mask", *key) if schedule == "uniform" else rng_for("train-mask", schedule, *key)
            t, m, ps = sample_mask(rng, eligible, schedule)
        x[b, :len(ids)] = torch.tensor(ids)
        valid[b, :len(ids)] = True
        target = x[b].clone()
        masked[b, m] = True
        if ar:
            weight[b, m] = 1.0 / len(eligible)
        else:
            weight[b, m] = torch.tensor([1.0 / (q * len(eligible)) for q in ps])
        code_masked = sum(1 for i in code if i in set(m))
        logs.append(dict(t=t, n_masked=len(m), n_eligible=len(eligible), code_tokens=len(code),
                         code_masked=code_masked))
    target = x.clone()
    if not ar:
        x = x.masked_fill(masked, mask_id)
    return (x.to(device), target.to(device), valid.to(device), masked.to(device), weight.to(device)), logs


def forward_logits(model, model_name, x, valid):
    if model_name == "llada":
        logits = model(input_ids=x, attention_mask=valid.long()).logits
    elif model_name in AR_MODELS:  # causal: row i-1 predicts position i (right padding, so no shift issues)
        logits = model(input_ids=x, attention_mask=valid.long()).logits
        logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
    else:
        # key-padding mask only (pad queries still attend to real keys, so no all-masked rows)
        logits = model(x, valid[:, None, None, :], None).logits
        logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
    return logits


def loss_fn(model, model_name, batch, global_batch):
    x, target, valid, masked, weight = batch
    logits = forward_logits(model, model_name, x, valid)
    sel = masked.nonzero(as_tuple=True)
    ce = F.cross_entropy(logits[sel].float(), target[sel], reduction="none")
    per_example = torch.zeros(x.shape[0], device=x.device).index_add(0, sel[0], ce * weight[sel])
    return per_example.sum() / global_batch, per_example.detach()


# ------------------------------------------------------------------ model setup
def blocks_of(model):
    for m in model.modules():
        if type(m).__name__ in ("LLaDALlamaBlock", "LLaDASequentialBlock", "DreamDecoderLayer",
                                  "Qwen2DecoderLayer", "LlamaDecoderLayer"):
            yield m


def load_model(args, device, dtype):
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
    if args.model in AR_MODELS:
        from huggingface_hub import snapshot_download
        repo = AR_MODELS[args.model]["repo"]
        revision = Path(snapshot_download(repo, local_files_only=True)).name  # pinned: the cached snapshot
        tok = AutoTokenizer.from_pretrained(repo, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, torch_dtype=dtype)
        return repo, revision, tok, model
    repo, revision = DEBUG_OVERRIDES[args.model] if args.debug_instruct else \
        (MODELS[args.model]["repo"], resolve_revision(args.model))
    tok = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=True)
    model = AutoModel.from_pretrained(repo, revision=revision, trust_remote_code=True, torch_dtype=dtype)
    return repo, revision, tok, model


def apply_checkpointing(model):
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl, apply_activation_checkpointing, checkpoint_wrapper)
    names = {type(b).__name__ for b in blocks_of(model)}
    apply_activation_checkpointing(
        model, checkpoint_wrapper_fn=lambda m: checkpoint_wrapper(m, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
        check_fn=lambda m: type(m).__name__ in names)


def save_full(model, tok, out, step, args, is_full):
    """Gather and save a bf16 checkpoint (rank 0 writes)."""
    path = out / f"step-{step:05d}"
    if is_full:
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
        sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
        if dist.get_rank() == 0:
            sd = {k.replace("_checkpoint_wrapped_module.", ""): v.to(torch.bfloat16) for k, v in sd.items()}
            model.save_pretrained(path, state_dict=sd, safe_serialization=True)
            tok.save_pretrained(path)
        dist.barrier()
    else:
        model.save_pretrained(path)  # PEFT adapter only
        tok.save_pretrained(path)
    log0(f"saved {path}")


# ------------------------------------------------------------------ per-epoch evaluation
def build_eval_set(design, model_name, get):
    """Fixed evaluation items: natural members/held-out (diffusion loss at fixed masks) and every twin
    record (diffusion loss + code-only loss: whole code masked, context intact)."""
    items = []
    nat = design["natural_eval"]
    for kind, ids in (("natural_member", nat["members"][:512]), ("natural_heldout", nat["heldout"][:512])):
        items += [dict(kind=kind, id=i, exposure=0) for i in ids]
    for pid, a in design["assignment"].items():
        items.append(dict(kind="twin_exposed", id=a["exposed_record"], exposure=a["exposure"]))
        items.append(dict(kind="twin_withheld", id=a["withheld_record"], exposure=a["exposure"]))
    return items


def eval_batch(examples, keys, code_only, mask_id, pad_id, device, ar=False):
    L = max(len(e[0]) for e in examples)
    B = len(examples)
    x = torch.full((B, L), pad_id, dtype=torch.long)
    valid = torch.zeros(B, L, dtype=torch.bool)
    masked = torch.zeros(B, L, dtype=torch.bool)
    weight = torch.zeros(B, L)
    for b, ((ids, eligible, code), key) in enumerate(zip(examples, keys)):
        x[b, :len(ids)] = torch.tensor(ids)
        valid[b, :len(ids)] = True
        if code_only:
            m = code
            w = 1.0 / len(code)  # mean CE over code tokens (AR: teacher-forced, left context only)
        elif ar:
            m = list(eligible)
            w = 1.0 / len(eligible)
        else:
            rng = rng_for("eval-mask", *key)
            p = (1 - EPS) * float(rng.random()) + EPS
            m = [i for i, u in zip(eligible, rng.random(len(eligible))) if u < p]
            w = 1.0 / (p * len(eligible))
        masked[b, m] = True
        weight[b, m] = w
    target = x.clone()
    if not ar:
        x = x.masked_fill(masked, mask_id)
    return x.to(device), target.to(device), valid.to(device), masked.to(device), weight.to(device)


@torch.no_grad()
def evaluate(model, model_name, items, get, mask_id, pad_id, device, rank, world, micro_batch):
    model.eval()
    sums = {}
    mine = items[rank::world]
    # equal number of forward calls on every rank (FSDP collectives)
    n_chunks = math.ceil(len(items) / world / micro_batch)
    for code_only in (False, True):
        for c in range(n_chunks):
            chunk = mine[c * micro_batch:(c + 1) * micro_batch] or mine[:1]
            real = len(mine[c * micro_batch:(c + 1) * micro_batch])
            if code_only:
                chunk = [it for it in chunk if it["kind"].startswith("twin")] or mine[:1]
            ex = [get(it["id"]) for it in chunk]
            batch = eval_batch(ex, [("eval", it["id"].rsplit("-", 1)[0] if it["kind"].startswith("twin") else it["id"])
                                    for it in chunk], code_only and chunk[0]["kind"].startswith("twin"),
                               mask_id, pad_id, device, ar=model_name in AR_MODELS)
            _, per_ex = loss_fn(model, model_name, batch, 1)
            if not real:
                continue
            for it, v in zip(chunk, per_ex.tolist()):
                if code_only and not it["kind"].startswith("twin"):
                    continue
                k = ("code_ce" if code_only else "ar_loss" if model_name in AR_MODELS else "diffusion_loss",
                     it["kind"], it["exposure"])
                s_, n_ = sums.get(k, (0.0, 0))
                sums[k] = (s_ + v, n_ + 1)
    keys = sorted(sums)
    if dist.is_initialized():
        gathered = [None] * world
        dist.all_gather_object(gathered, sums)
        total = {}
        for g in gathered:
            for k, (s_, n_) in g.items():
                a, b = total.get(k, (0.0, 0))
                total[k] = (a + s_, b + n_)
        sums = total
    model.train()
    return {f"{k[0]}/{k[1]}/{k[2]}": dict(mean=s_ / n_, n=n_) for k, (s_, n_) in sorted(sums.items())}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["llada", "dream", *AR_MODELS], required=True)
    ap.add_argument("--method", choices=["full", "lora"], required=True)
    ap.add_argument("--design", choices=["pilot", "main"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lr", type=float, default=None, help="default 2e-5 full, 1e-4 lora")
    ap.add_argument("--epochs", type=int, default=1, help="passes over the manifest; epoch e>1 reshuffled")
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--rank", type=int, default=1024)
    ap.add_argument("--alpha", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=16, help="examples per rank per forward")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (timing/debug); 0 = full pass")
    ap.add_argument("--save-fractions", default="0.1,0.25,0.5,1.0")
    ap.add_argument("--save-steps", default="", help="explicit steps, overrides --save-fractions (debug)")
    ap.add_argument("--eval-steps", default="", help="explicit eval steps (debug); default end of each epoch")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--debug-instruct", action="store_true")
    ap.add_argument("--mask-schedule", choices=MASK_SCHEDULES, default="uniform",
                    help="training-mask ablation (diffusion only); evaluation always uses the uniform objective")
    args = ap.parse_args()

    is_full = args.method == "full"
    if is_full:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    lr = args.lr if args.lr is not None else (2e-5 if is_full else 1e-4)
    design = json.loads((MANIFEST / f"design_{args.design}.json").read_text())
    global_batch = design["batch"]
    assert global_batch % (world * args.micro_batch) == 0, "global batch must split into micro-batches"
    accum = global_batch // (world * args.micro_batch)
    steps_per_epoch = design["optimizer_steps"]
    total_steps = steps_per_epoch * args.epochs
    run_steps = min(total_steps, args.max_steps) if args.max_steps else total_steps
    if args.save_steps:
        save_steps = sorted({int(x) for x in args.save_steps.split(",")})
    elif args.epochs > 1:  # end of every epoch
        save_steps = [steps_per_epoch * (e + 1) for e in range(args.epochs)]
    else:
        save_steps = sorted({max(1, round(float(f) * total_steps)) for f in args.save_fractions.split(",")})
    eval_steps = ([int(x) for x in args.eval_steps.split(",")] if args.eval_steps
                  else [steps_per_epoch * (e + 1) for e in range(args.epochs)])

    repo, revision, tok, model = load_model(args, device, torch.float32 if is_full else torch.bfloat16)
    cfg = model.config
    ar = args.model in AR_MODELS
    mask_id = -1 if ar else (cfg.mask_token_id if getattr(cfg, "mask_token_id", None) is not None
                             else tok.mask_token_id)
    wrapper = tok.bos_token_id if args.model == "llada" else cfg.bos_token_id
    eos = tok.eos_token_id
    pad = eos
    model.config.use_cache = False

    if is_full:
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
        apply_checkpointing(model)
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        for b in blocks_of(model):
            fully_shard(b, mp_policy=mp)
        fully_shard(model, mp_policy=mp)
        trainable = [p for p in model.parameters() if p.requires_grad]
    else:
        from peft import LoraConfig, get_peft_model
        model = model.to(device)
        lcfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0, bias="none",
                          target_modules=LORA_TARGETS[args.model])
        model = get_peft_model(model, lcfg)
        for n, p in model.named_parameters():
            if p.requires_grad:
                p.data = p.data.float()
        apply_checkpointing(model)
        trainable = [p for p in model.parameters() if p.requires_grad]
    model.train()
    n_trainable = sum(p.numel() for p in trainable)
    opt = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=args.weight_decay,
                            fused=True)

    def lr_at(step):  # linear warmup, cosine decay to min_lr_ratio over the full pass
        if step < args.warmup:
            return lr * (step + 1) / args.warmup
        prog = (step - args.warmup) / max(1, total_steps - args.warmup)
        return lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * prog)))

    get = build_examples(tok, args.model, wrapper, eos)
    pres = design["presentations"]
    n_pres = len(pres)
    # epoch 1 = manifest order (shuffled once at build time); later epochs: seeded reshuffle
    orders = [list(range(n_pres))]
    for e in range(1, args.epochs):
        order = list(range(n_pres))
        rng_for("epoch-order", args.design, args.seed, e).shuffle(order)
        orders.append(order)
    eval_items = build_eval_set(design, args.model, get)
    args.out.mkdir(parents=True, exist_ok=True)
    run_info = dict(
        model=args.model, repo=repo, revision=revision, method=args.method, design=args.design,
        manifest_sha256=json.loads((MANIFEST / "manifest.json").read_text())["sha256"],
        objective=("causal LM, loss = mean CE over content + EOS (row i-1 -> position i)" if ar else
                   "masked diffusion, t~U(0,1), p_mask=(1-1e-3)t+1e-3, loss=sum_masked CE/p_mask/n_eligible, "
                   + ("logit row i -> position i" if args.model == "llada" else "logit row i-1 -> position i; no CART")),
        canvas="[wrapper] + content + [EOS]; wrapper never masked; right padding with EOS, key-padding attention mask",
        optimizer=dict(name="AdamW", lr=lr, betas=[0.9, 0.95], eps=1e-8, weight_decay=args.weight_decay,
                       warmup=args.warmup, schedule="cosine over all epochs", min_lr_ratio=args.min_lr_ratio),
        epochs=args.epochs, steps_per_epoch=steps_per_epoch,
        epoch_order="epoch 1 = manifest order; epoch e>1 = numpy PCG64 shuffle keyed (epoch-order, design, seed, e)",
        precision="FSDP2 fp32 master, bf16 compute, fp32 reduce" if is_full else "bf16 base, fp32 LoRA params",
        lora=None if is_full else dict(rank=args.rank, alpha=args.alpha, dropout=0.0,
                                        targets=LORA_TARGETS[args.model]),
        trainable_params=n_trainable, world_size=world, micro_batch=args.micro_batch, accumulation=accum,
        global_batch=global_batch, total_steps=total_steps, run_steps=run_steps, save_steps=save_steps,
        seed=args.seed, mask_schedule=args.mask_schedule, activation_checkpointing=True, torch=torch.__version__,
        script_sha256=sha(__file__), debug_instruct=args.debug_instruct)
    if rank == 0:
        (args.out / "run_info.json").write_text(json.dumps(run_info, indent=2))
    log0(json.dumps({k: run_info[k] for k in ("model", "method", "design", "trainable_params", "accumulation",
                                               "total_steps", "run_steps")}))
    plog = open(args.out / f"presentations_rank{rank}.jsonl", "w")
    slog = open(args.out / "steps.jsonl", "w") if rank == 0 else None
    step_times = []
    for step in range(run_steps):
        torch.cuda.synchronize()
        t0 = time.time()
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        epoch, s_in = divmod(step, steps_per_epoch)
        idx = orders[epoch][s_in * global_batch:min((s_in + 1) * global_batch, n_pres)]
        mine = idx[rank::world]
        loss_sum = 0.0
        for a in range(accum):
            chunk = mine[a * args.micro_batch:(a + 1) * args.micro_batch]
            examples = [get(pres[i]["id"]) for i in chunk]
            keys = [(args.model, args.design, args.seed, epoch, i) for i in chunk]
            batch, logs = make_batch(examples, keys, mask_id, pad, device, ar=ar, schedule=args.mask_schedule)
            loss, per_ex = loss_fn(model, args.model, batch, global_batch)
            loss.backward()
            loss_sum += float(loss.detach())
            for i, lg, pe in zip(chunk, logs, per_ex.tolist()):
                plog.write(json.dumps(dict(index=i, id=pres[i]["id"], kind=pres[i]["kind"], step=step, epoch=epoch,
                                           loss=pe, **lg)) + "\n")
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        if hasattr(grad_norm, "full_tensor"):
            grad_norm = grad_norm.full_tensor()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if is_full:
            lt = torch.tensor(loss_sum, device=device)
            dist.all_reduce(lt)
            loss_sum = float(lt)
        torch.cuda.synchronize()
        dt = time.time() - t0
        step_times.append(dt)
        if rank == 0:
            slog.write(json.dumps(dict(step=step + 1, loss=loss_sum, lr=lr_at(step), grad_norm=float(grad_norm),
                                       seconds=dt, max_mem_gb=torch.cuda.max_memory_allocated() / 2**30)) + "\n")
            slog.flush()
            if (step + 1) % 10 == 0 or step < 3:
                log0(f"step {step + 1}/{run_steps} loss {loss_sum:.4f} gnorm {float(grad_norm):.3f} "
                     f"{dt:.2f}s mem {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
        if (step + 1) in eval_steps:
            t_eval = time.time()
            res = evaluate(model, args.model, eval_items, get, mask_id, pad, device, rank, world, args.micro_batch)
            if rank == 0:
                with open(args.out / "epoch_eval.jsonl", "a") as f:
                    f.write(json.dumps(dict(epoch=epoch + 1, step=step + 1, seconds=time.time() - t_eval, **res)) + "\n")
                brief = {k: round(v["mean"], 3) for k, v in res.items()
                         if k.startswith("code_ce") or "natural" in k}
                log0(f"eval epoch {epoch + 1}: {json.dumps(brief)}")
            plog.flush()
        if (step + 1) in save_steps and not args.no_save:
            save_full(model, tok, args.out, step + 1, args, is_full)
    plog.close()
    if rank == 0:
        timed = step_times[5:25] if len(step_times) >= 25 else step_times[1:]
        summary = dict(steps_run=len(step_times), mean_step_seconds_after_warmup=float(np.mean(timed)) if timed else None,
                       timed_steps=len(timed), projected_hours_all_epochs=(float(np.mean(timed)) * total_steps / 3600
                                                                          if timed else None),
                       max_mem_gb=torch.cuda.max_memory_allocated() / 2**30)
        (args.out / "timing.json").write_text(json.dumps(summary, indent=2))
        log0(json.dumps(summary))
    if is_full:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
