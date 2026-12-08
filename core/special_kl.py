import torch
from auto_chasm import JointLoss
from auto_chasm.trainers.loss import _call_model, _length_mask

class Recorder:
    def __init__(self, model):
        self.model = model
        self.out = None

    def __call__(self, inputs, mask=None):
        self.out = _call_model(self.model, inputs, mask)
        return self.out

    def __getattr__(self, name):
        return getattr(self.model, name)


def special_tokens(tokenizer):
    ids = set(tokenizer.all_special_ids)
    ids |= {i for i, token in tokenizer.added_tokens_decoder.items() if token.special}
    return sorted(ids)


def collapsed(logits, ids):
    logits = logits.float()
    total = torch.logsumexp(logits, dim=-1, keepdim=True)
    others = logits.index_fill(-1, torch.tensor(ids, device=logits.device), float("-inf"))
    rest = torch.logsumexp(others, dim=-1, keepdim=True)
    return torch.cat([logits[:, ids], rest], dim=-1) - total


def token_weights(labels, batch):
    weights = labels.get("lm_head") if isinstance(labels, dict) else None
    if weights is None:
        return torch.ones_like(batch[:, 1:], dtype=torch.float32)
    weights = weights[:, 1:].float()
    return torch.where(weights == -100, torch.ones_like(weights), weights)


class SpecialKLLoss(JointLoss):
    def __init__(self, peft_model, tokenizer, **kwargs):
        super().__init__(**kwargs)
        if not hasattr(peft_model, "disable_adapter"):
            raise Exception(f"the special-token KL needs a PEFT model to switch the LoRA off, got {type(peft_model)}")
        if self.lm_weight_normalization != "tokens":
            raise Exception("the special-token KL is normalised like the LM loss with lm_weight_normalization='tokens'")
        self.peft_model = peft_model
        self.ids = special_tokens(tokenizer)
        print(f"special-token KL on {len(self.ids)} tokens: {tokenizer.convert_ids_to_tokens(self.ids)}")

    def __call__(self, model, batch, labels, lengths):
        recorder = Recorder(model)
        total, ntoks, components = super().__call__(recorder, batch, labels, lengths)
        if recorder.out is None:
            return total, ntoks, components
        weights = token_weights(labels, batch)
        mask = _length_mask(batch[:, 1:], lengths) & (weights != 0)
        with torch.no_grad(), self.peft_model.disable_adapter():
            base = self.peft_model(batch[:, :-1]).logits[mask]
        base = collapsed(base, self.ids)
        tuned = collapsed(recorder.out[0][mask], self.ids)
        kl = (base.exp() * (base - tuned)).sum(-1)
        kl = (weights[mask].abs() * kl).sum() / mask.sum().clamp(min=1)
        components["special_kl"] = kl
        return total + kl, ntoks, components
