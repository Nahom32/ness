"""The networks: LoRA adapters, composite models over GPT-2, and the Expert (a learner with its optimizer)."""

import math
import copy
import contextlib
import torch
import torch.nn as nn
from . import config
from .config import _ac


class LoraLinear(nn.Module):
    """Wraps one of GPT-2's linear layers (y = x W + b). With an expert's adapter switched in it adds (x A) B * scale;
    with none it is the layer itself, so GPT-2 and every expert share the same layers."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.active = None

    def forward(self, x):
        y = self.base(x)
        if self.active is not None:
            A, B, sc = self.active
            y = y + ((x @ A) @ B) * sc
        return y


LORA_TARGETS = ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")


def wrap_lora(trunk):
    layers = []
    for b in trunk.h:
        for name in LORA_TARGETS:
            parent, attr = name.split(".")
            mod = getattr(getattr(b, parent), attr)
            if (
                type(mod).__name__ != "LoraLinear"
            ):  # also a wrapper made before the module was reloaded
                mod = LoraLinear(mod)
                setattr(getattr(b, parent), attr, mod)
            layers.append(mod)
    trunk._lora_layers = layers
    return layers


def _dims(base):
    if isinstance(base, nn.Linear):
        return base.in_features, base.out_features
    return tuple(base.weight.shape)


def new_lora(trunk, rank, seed):
    g = torch.Generator().manual_seed(int(seed))
    ps = nn.ParameterList()
    for w in trunk._lora_layers:
        din, dout = _dims(w.base)
        ps.append(nn.Parameter(torch.randn(din, rank, generator=g) / math.sqrt(din)))
        ps.append(nn.Parameter(torch.zeros(rank, dout)))
    return ps.to(config.DEV)


def composite(trunk, cap_blocks):
    from transformers import GPT2Model

    cfg = copy.deepcopy(trunk.config)
    cfg.n_layer = 0
    m = GPT2Model(cfg)
    m.wte, m.wpe, m.drop, m.ln_f = trunk.wte, trunk.wpe, trunk.drop, trunk.ln_f
    m.h = nn.ModuleList(list(trunk.h) + list(cap_blocks))
    m.config.n_layer = len(m.h)
    return m.to(config.DEV).eval()


def composite_upper(base, cut, top):
    """GPT-2 with the embeddings and the first `cut` blocks of `base` (GPT-2 itself or another composite, so shared and
    frozen) and above them the blocks in `top` (an nn.ModuleList of the upper blocks followed by the final layer norm).
    The upper blocks keep their positions (layer indices), so the key-value cache works as in GPT-2."""
    from transformers import GPT2Model

    cfg = copy.deepcopy(base.config)
    cfg.n_layer = 0
    m = GPT2Model(cfg)
    m.wte, m.wpe, m.drop = base.wte, base.wpe, base.drop
    m.h = nn.ModuleList(list(base.h)[:cut] + list(top)[:-1])
    m.ln_f = top[-1]
    m.config.n_layer = len(m.h)
    return m.to(config.DEV).eval()


def _opt_state(opt, half=False):
    """Adam's state for a checkpoint, on the CPU; half: its moments in bfloat16 (cast back to 32 bits on loading)."""
    sd = opt.state_dict()
    out = dict(param_groups=copy.deepcopy(sd["param_groups"]), state={})
    for i, s in sd["state"].items():
        out["state"][i] = {
            k: (
                v.detach().to(
                    "cpu",
                    torch.bfloat16
                    if (half and k != "step" and v.is_floating_point())
                    else v.dtype,
                )
                if torch.is_tensor(v)
                else v
            )
            for k, v in s.items()
        }
    return out


class Expert:
    """One expert: GPT-2 itself (frozen), GPT-2 with this expert's LoRA adapters switched in, (full) its own copy of the
    whole of GPT-2, or (upper) its own copies of GPT-2's blocks from `cut` up and of the final layer norm (`top`), over
    GPT-2's embeddings and lower blocks, which every such expert shares and none trains."""

    def __init__(
        self,
        model,
        full=False,
        frozen=False,
        lora=None,
        layers=None,
        scale=1.0,
        top=None,
        cut=None,
    ):
        self.model, self.full, self.frozen = model, full, frozen
        self.lora, self.layers, self.scale = lora, layers, scale
        self.top, self.cut = top, cut
        self.opt = None
        self.base_lr = 0.0
        self.nights = 0  # nights this expert has learned on

    def is_original(self):
        return self.frozen and not self.full and self.lora is None and self.top is None

    def params(self):
        if self.frozen:
            return []
        if self.full:
            return list(self.model.parameters())
        if self.top is not None:
            return list(self.top.parameters())
        return list(self.lora)

    @contextlib.contextmanager
    def _adapters(self):
        if self.lora is None:
            yield
            return
        for i, w in enumerate(self.layers):
            w.active = (self.lora[2 * i], self.lora[2 * i + 1], self.scale)
        try:
            yield
        finally:
            for w in self.layers:
                w.active = None

    def make_opt(self, lr):
        if not self.frozen:
            self.opt = torch.optim.Adam(self.params(), lr=lr)
            self.base_lr = lr
        return self

    def set_lr(self, lr):
        if self.opt is not None:
            for pg in self.opt.param_groups:
                pg["lr"] = lr

    def lr(self):
        return self.opt.param_groups[0]["lr"] if self.opt is not None else 0.0

    def logits(self, ids, past=None, cache=False, last=False):
        with _ac(), self._adapters():
            out = self.model(
                input_ids=ids, past_key_values=past, use_cache=cache or past is not None
            )
            h = out.last_hidden_state
            if last:
                h = h[:, -1:]
            lg = h @ self.model.wte.weight.t()
        return lg.float(), (
            out.past_key_values if (cache or past is not None) else None
        )

    def snapshot(self, trunk):
        """A frozen copy (the bedtime teacher)."""
        if self.frozen:
            return self
        if self.full:
            m = copy.deepcopy(self.model).eval()
            m.requires_grad_(False)
            return Expert(m, full=True, frozen=True)
        if self.top is not None:
            top = copy.deepcopy(self.top).eval()
            top.requires_grad_(False)
            return Expert(
                composite_upper(self.model, self.cut, top),
                frozen=True,
                top=top,
                cut=self.cut,
            )
        lo = copy.deepcopy(self.lora)
        lo.requires_grad_(False)
        return Expert(
            self.model, frozen=True, lora=lo, layers=self.layers, scale=self.scale
        )

    def lora_norm(self):
        """Frobenius norm of the adapters' total update, sum over layers of ||A B|| * scale (LoRA experts only)."""
        if self.lora is None:
            return None
        with torch.no_grad():
            return float(
                sum(
                    (
                        (self.lora[2 * i].float() @ self.lora[2 * i + 1].float())
                        * self.scale
                    ).norm()
                    for i in range(len(self.layers))
                )
            )

    def state(self):
        if self.frozen:
            return dict(frozen=True)
        st = dict(
            opt=_opt_state(
                self.opt, half=config.CKPT_HALF and (self.full or self.top is not None)
            )
            if self.opt is not None
            else None,
            lr=self.lr(),
            base_lr=self.base_lr,
            nights=self.nights,
        )
        if self.full:
            st["full"] = {
                k: v.detach().cpu() for k, v in self.model.state_dict().items()
            }
        elif self.top is not None:
            st["upper"] = {
                k: v.detach().cpu() for k, v in self.top.state_dict().items()
            }
            st["cut"] = self.cut
        else:
            st["lora"] = {
                k: v.detach().cpu() for k, v in self.lora.state_dict().items()
            }
        return st


def original_expert(trunk):
    return Expert(composite(trunk, []), frozen=True)


def arm_lr(arm, A):
    if arm.get("lr") is not None:
        return float(arm["lr"])
    base = A["ft_lr"] if arm["kind"] in ("full", "upper") else A["lora_lr"]
    return base * arm.get("lr_mult", 1.0)


def arm_rank(arm, A):
    return int(arm.get("rank", A["rank"]))


def arm_scale(arm, A):
    """The adapters' scale: lora_alpha / rank at the default rank, rank-stabilized (1/sqrt(rank)) away from it, so a
    rank-256 adapter takes steps of about the size a rank-64 one does."""
    return (A["lora_alpha"] / A["rank"]) * math.sqrt(A["rank"] / arm_rank(arm, A))


def arm_cut(arm, trunk):
    """For upper experts: the first trained block (blocks below it, and the embeddings, stay GPT-2's, frozen)."""
    cut = int(arm.get("cut", 6))
    assert 0 < cut < len(trunk.h), (
        f"cut {cut} must leave blocks on both sides of GPT-2's {len(trunk.h)}"
    )
    return cut


def make_expert(trunk, arm, A, seed=0):
    if arm["kind"] == "full":
        m = copy.deepcopy(trunk).to(config.DEV).eval()
        m.requires_grad_(True)
        return Expert(m, full=True).make_opt(arm_lr(arm, A))
    if arm["kind"] == "upper":
        cut = arm_cut(arm, trunk)
        top = (
            nn.ModuleList(
                [copy.deepcopy(b) for b in list(trunk.h)[cut:]]
                + [copy.deepcopy(trunk.ln_f)]
            )
            .to(config.DEV)
            .eval()
        )
        top.requires_grad_(True)
        return Expert(composite_upper(trunk, cut, top), top=top, cut=cut).make_opt(
            arm_lr(arm, A)
        )
    if not hasattr(trunk, "_lora_layers"):
        wrap_lora(trunk)
    lo = new_lora(trunk, arm_rank(arm, A), 1_000_000 + seed)
    return Expert(
        composite(trunk, []),
        lora=lo,
        layers=trunk._lora_layers,
        scale=arm_scale(arm, A),
    ).make_opt(arm_lr(arm, A))


def bud_from(parent, trunk, arm, A, seed=0):
    if parent.frozen:
        return make_expert(trunk, arm, A, seed)
    if parent.full:
        e = Expert(copy.deepcopy(parent.model), full=True)
    elif parent.top is not None:
        top = copy.deepcopy(parent.top)
        top.requires_grad_(True)
        e = Expert(
            composite_upper(parent.model, parent.cut, top), top=top, cut=parent.cut
        )
    else:
        e = Expert(
            parent.model,
            lora=copy.deepcopy(parent.lora),
            layers=parent.layers,
            scale=parent.scale,
        )
    e.make_opt(arm_lr(arm, A))
    e.opt.load_state_dict(
        copy.deepcopy(parent.opt.state_dict())
    )  # a copy: load_state_dict can alias the moments
    e.set_lr(arm_lr(arm, A))
    return e


def load_expert(trunk, arm, A, st):
    if st.get("frozen"):
        return original_expert(trunk)
    e = make_expert(trunk, arm, A)
    if e.full:
        e.model.load_state_dict(st["full"])
    elif e.top is not None:
        assert int(st.get("cut", e.cut)) == e.cut, (
            "the checkpoint's upper experts start at another block"
        )
        e.top.load_state_dict(st["upper"])
    else:
        e.lora.load_state_dict(st["lora"])
    e.make_opt(st.get("base_lr") or arm_lr(arm, A))
    if st.get("opt") is not None:
        e.opt.load_state_dict(st["opt"])
    e.nights = int(st.get("nights", 0))
    return e
