"""Minimal LoRA and variational LoRA (VI LoRA) for Whisper linear layers.

Standard LoRA:  W x + (alpha/r) * B A x            A, B trained, W frozen.

VI LoRA (after Pokel et al. 2025, arXiv:2509.20397): A and B are Gaussian with a
learned mean and std per element (Bayes-by-backprop). Training samples them each
forward pass and adds a KL term that pulls them towards a prior. The prior std for
each layer is taken from the std of that layer's pretrained weight, which keeps the
adapter small where the base model is "tight" and limits forgetting. At inference
(and when merging) only the means are used.
Simplification vs. the paper: one prior per layer instead of their two-cluster prior.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=32, alpha=64, dropout=0.05, variational=False,
                 prior_scale=1.0, init_log_sigma=-9.0, sigma_frac=None):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r, self.scale = r, alpha / r
        self.variational = variational
        self.dropout = nn.Dropout(dropout)
        din, dout = base.in_features, base.out_features
        dev = base.weight.device

        self.A = nn.Parameter(torch.empty(r, din, device=dev, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(dout, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        if variational:
            prior = float(base.weight.float().std()) * prior_scale
            # rho -> sigma = softplus(rho). The first version started at softplus(-9) = 1.2e-4, far below
            # the prior (~0.02); with lr 1e-4 sigma never moved, so the "variational" part was inactive.
            # sigma_frac starts sigma at a fraction of the prior instead.
            if sigma_frac is not None:
                init_log_sigma = math.log(math.expm1(prior * sigma_frac))
            self.A_rho = nn.Parameter(torch.full_like(self.A, init_log_sigma))
            self.B_rho = nn.Parameter(torch.full_like(self.B, init_log_sigma))
            self.register_buffer("prior_sigma", torch.tensor(prior, device=dev))

    def _sample(self, mu, rho):
        if not (self.variational and self.training):
            return mu
        return mu + F.softplus(rho) * torch.randn_like(mu)

    def forward(self, x):
        out = self.base(x)
        A = self._sample(self.A, getattr(self, "A_rho", None))
        B = self._sample(self.B, getattr(self, "B_rho", None))
        h = self.dropout(x).to(A.dtype) @ A.t() @ B.t()
        return out + (h * self.scale).to(out.dtype)

    def kl(self):
        """Mean per-element KL(q || N(0, prior_sigma^2)) over A and B."""
        total, n = 0.0, 0
        for mu, rho in ((self.A, self.A_rho), (self.B, self.B_rho)):
            sigma = F.softplus(rho)
            p = self.prior_sigma
            kl = torch.log(p / sigma) + (sigma ** 2 + mu ** 2) / (2 * p ** 2) - 0.5
            total = total + kl.sum()
            n += mu.numel()
        return total / n

    @torch.no_grad()
    def merged_weight(self):
        delta = (self.B @ self.A) * self.scale
        return (self.base.weight.float() + delta).to(self.base.weight.dtype)


def inject_lora(model, part="encoder", targets=("q_proj", "k_proj", "v_proj", "out_proj"), **kw):
    """Replace target nn.Linear layers inside model.model.<part> with LoRALinear. Returns the wrappers."""
    root = getattr(model.model, part)
    wrapped = []
    for name, module in list(root.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in targets:
                lora = LoRALinear(child, **kw)
                setattr(module, child_name, lora)
                wrapped.append(lora)
    return wrapped


def kl_loss(wrapped):
    vs = [m.kl() for m in wrapped if m.variational]
    return torch.stack(vs).mean() if vs else None


def adapter_state(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items()
            if k.endswith((".A", ".B", ".A_rho", ".B_rho"))}


def trainable_state(model, dtype=None):
    """Everything that is trained: LoRA A/B (+ rho) or, for full fine-tuning, the unfrozen weights."""
    return {k: (v.detach().to("cpu", dtype) if dtype else v.detach().cpu())
            for k, v in model.named_parameters() if v.requires_grad}


def sigma_ratio(wrapped):
    """Median sigma / prior over all variational LoRA layers (is the variational part alive?)."""
    vals = [torch.median(F.softplus(m.A_rho.detach()).flatten()) / m.prior_sigma for m in wrapped if m.variational]
    return float(torch.stack(vals).median()) if vals else None


@torch.no_grad()
def merge_lora(model):
    """Fold every LoRALinear back into a plain nn.Linear (means only). Model is then a stock Whisper."""
    for module in list(model.modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                lin = child.base
                lin.weight.copy_(child.merged_weight())
                setattr(module, child_name, lin)
    return model
