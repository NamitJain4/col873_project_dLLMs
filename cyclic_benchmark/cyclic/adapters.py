"""Model-specific prediction adapters for the shared cyclic sampler.

Each adapter exposes ``aligned_logits(x)``: row i of the result is the model's
prediction for canvas position i. LLaDA predicts position i at raw row i.
DREAM's reference sampler shifts raw logits right by one
(``torch.cat([logits[:, :1], logits[:, :-1]], 1)``), so position i > 0 uses raw
row i - 1. Every canvas starts with one fixed wrapper token (position 0) that is
never editable, so editable DREAM positions never depend on the raw-row-0 special case.
"""
import os
from dataclasses import dataclass

import torch

# Pinned checkpoint revisions (resolved from the Hub on 2026-11-20).
MODELS = {
    "llada": dict(repo="GSAI-ML/LLaDA-8B-Base", revision="0f2787f2d87eac5eed8a087d5ecd24277e6255b2", shift=0),
    "dream": dict(repo="Dream-org/Dream-v0-Base-7B", revision=None, shift=1),
}
REVISION_FILE = os.path.join(os.path.dirname(__file__), "revisions.json")


def resolve_revision(name):
    import json
    spec = MODELS[name]
    if spec["revision"]:
        return spec["revision"]
    with open(REVISION_FILE) as f:
        return json.load(f)[name]


@dataclass
class Adapter:
    name: str
    repo: str
    revision: str
    model: torch.nn.Module
    tokenizer: object
    mask_id: int
    wrapper_id: int
    shift: int
    allowed: torch.Tensor  # bool [V_logits]: tokens permitted as content predictions

    @property
    def device(self):
        return next(self.model.parameters()).device

    @torch.inference_mode()
    def raw_logits(self, x):
        if self.name == "dream":  # mirror the reference: attention_mask="full", tok_idx=None
            return self.model(x, "full", None).logits
        return self.model(x).logits

    @torch.inference_mode()
    def aligned_logits(self, x):
        logits = self.raw_logits(x)
        if self.shift:
            logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
        return logits

    def encode(self, text):
        return self.tokenizer(text, add_special_tokens=False).input_ids

    def decode(self, ids):
        return self.tokenizer.decode(ids, clean_up_tokenization_spaces=False)

    def canvas(self, content_ids):
        """Fixed wrapper token followed by the editable content."""
        return [self.wrapper_id] + list(content_ids)


def content_vocabulary(tokenizer, vocab_size, mask_id):
    special = set(tokenizer.all_special_ids)
    special.update(i for i, tok in tokenizer.added_tokens_decoder.items() if tok.special)
    special.add(mask_id)
    allowed = torch.zeros(vocab_size, dtype=torch.bool)
    allowed[:len(tokenizer)] = True
    allowed[sorted(i for i in special if i < vocab_size)] = False
    return allowed


# Cached instruct checkpoints, used only to debug code paths while base weights download.
DEBUG_OVERRIDES = {
    "llada": ("GSAI-ML/LLaDA-8B-Instruct", "08b83a6feb34df1a6011b80c3c00c7563e963b07"),
    "dream": ("Dream-org/Dream-v0-Instruct-7B", "05334cb9faaf763692dcf9d8737c642be2b2a6ae"),
}


def load(name, device="cuda", dtype=torch.bfloat16, debug_instruct=False, checkpoint=None):
    """Load a base model, or a fine-tuned checkpoint: a full checkpoint directory (config.json) or a
    PEFT adapter directory (adapter_config.json) applied to the pinned base."""
    from transformers import AutoModel, AutoTokenizer
    spec = MODELS[name]
    repo, revision = DEBUG_OVERRIDES[name] if debug_instruct else (spec["repo"], resolve_revision(name))
    opts = dict(revision=revision, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(repo, **opts)
    ckpt = os.fspath(checkpoint) if checkpoint else None
    if ckpt and os.path.exists(os.path.join(ckpt, "config.json")):
        # full fine-tune: base architecture/code from the pinned repo, weights from the checkpoint
        # Resolve the model class from the pinned repo revision (the saved auto_map points at the Hub).
        from transformers import AutoConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        config = AutoConfig.from_pretrained(repo, **opts)
        cls = get_class_from_dynamic_module(config.auto_map["AutoModel"], repo, revision=revision)
        model = cls.from_pretrained(ckpt, config=config, torch_dtype=dtype)
        revision = f"{revision}+{ckpt}"
    else:
        model = AutoModel.from_pretrained(repo, torch_dtype=dtype, **opts)
        if ckpt:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, ckpt).merge_and_unload()
            revision = f"{revision}+lora:{ckpt}"
    model = model.to(device).eval()
    config = model.config
    mask_id = getattr(config, "mask_token_id", None)
    if mask_id is None:
        mask_id = tokenizer.mask_token_id
    if name == "llada":
        wrapper = tokenizer.bos_token_id  # <|startoftext|>
    else:
        wrapper = getattr(config, "bos_token_id", None)
        if wrapper is None:
            wrapper = tokenizer.bos_token_id
    if mask_id is None or wrapper is None:
        raise ValueError(f"{name}: missing mask ({mask_id}) or wrapper ({wrapper}) token")
    with torch.inference_mode():
        vocab = model(torch.tensor([[wrapper, mask_id]], device=device)).logits.shape[-1]
    allowed = content_vocabulary(tokenizer, vocab, mask_id).to(device)
    return Adapter(name=name, repo=repo, revision=revision, model=model, tokenizer=tokenizer,
                   mask_id=int(mask_id), wrapper_id=int(wrapper), shift=spec["shift"], allowed=allowed)
