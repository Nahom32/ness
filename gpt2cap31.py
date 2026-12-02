"""Run 31: bunched or shuffled repeats by day, on GPT-2 medium (355M), over the same 38-day stream and text as runs
23b-30.

Run 30 found that on GPT-2 medium the designs that learn by day keep general English nearly as well as learning at night,
but learn much less: the evening design 0.16 nats less than the night (0.03 on GPT-2), the moving average 0.30 (0.05). The
losses show on held-out text, on familiar domains and at the end of the day, which looks like overfitting: by day each
batch of the same 16 windows is learned three times within four arrivals, and the day ends with a burst of repeats of its
last batches, while at night the repeats are a whole pass apart.

Run 31 changes the day's repeats. Per arm (the defaults reproduce runs 26-30):
  repeats="shuffled"   every repeat is a fresh batch drawn at random from the windows that have arrived so far today
                       (all of the day's windows after the last arrival): the same number of text steps at the same
                       times, but no batch is learned twice and the day does not end with repeats of its last batches;
  evening_passes=k     (with microsleeps="evening" and day_repeats=0) each window is learned once as it arrives, and the
                       day's text k more times in shuffled passes in the evening, each text step followed by a dream
                       step as by day, before the evening block.
The draws come from their own generator, so the dreams and the dream batches are those of the same plan with bunched
repeats.

Experts: lora (rank-r adapters on the four linear layers of every GPT-2 block, B zero at the start; scale 1 at rank 64,
rank-stabilized 1/sqrt(r) away from it), full (a copy of GPT-2) or upper (trainable copies of the blocks from `cut` up
and of the final layer norm, over GPT-2's own embeddings and lower blocks, frozen and shared). GPT-2 is expert 0 of
every routed arm and never learns; the mixture over experts is Bayesian with a uniform prior, which can cost at most
ln K / T nats per token over the best expert on a T-token window.
"""

import os, json, time, math, copy, contextlib
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = "cuda" if torch.cuda.is_available() else "cpu"
AUTOCAST = DEV == "cuda"
KV_CACHE = True
CKPT_HALF = False  # checkpoints keep Adam's moments in 32 bits, so a resumed arm repeats an uninterrupted one
# exactly; True: in bfloat16 as in runs 24-26 (half the size; over a whole stream a resumed arm
# can end 1e-5 nats or more away from an uninterrupted one)
_FROZEN_LP = {}
POS_BUCKETS = ((0, 16), (16, 32), (32, 64), (64, 128), (128, 100000))


def now():
    if DEV == "cuda":
        torch.cuda.synchronize()
    return time.time()


def _ac():
    return (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (AUTOCAST and DEV == "cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )


# ----------------------------------------------------------------------------------------------- the networks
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
    return ps.to(DEV)


def composite(trunk, cap_blocks):
    from transformers import GPT2Model

    cfg = copy.deepcopy(trunk.config)
    cfg.n_layer = 0
    m = GPT2Model(cfg)
    m.wte, m.wpe, m.drop, m.ln_f = trunk.wte, trunk.wpe, trunk.drop, trunk.ln_f
    m.h = nn.ModuleList(list(trunk.h) + list(cap_blocks))
    m.config.n_layer = len(m.h)
    return m.to(DEV).eval()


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
    return m.to(DEV).eval()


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
                self.opt, half=CKPT_HALF and (self.full or self.top is not None)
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
        m = copy.deepcopy(trunk).to(DEV).eval()
        m.requires_grad_(True)
        return Expert(m, full=True).make_opt(arm_lr(arm, A))
    if arm["kind"] == "upper":
        cut = arm_cut(arm, trunk)
        top = (
            nn.ModuleList(
                [copy.deepcopy(b) for b in list(trunk.h)[cut:]]
                + [copy.deepcopy(trunk.ln_f)]
            )
            .to(DEV)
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


# ----------------------------------------------------------------------------------------------- dreams and targets
@torch.no_grad()
def write_dreams(expert, n, length, burn, vocab, gen, chunk=512, prefixes=None):
    """n windows of `length` tokens sampled from `expert`, from a random first token with `burn` tokens dropped, or
    continued from prefixes (n, c) (kept)."""
    out = []
    for i in range(0, n, chunk):
        b = min(chunk, n - i)
        if prefixes is not None:
            x = prefixes[i : i + b].to(DEV)
            steps, drop = length - x.size(1), 0
        else:
            x = torch.randint(0, vocab, (b, 1), generator=gen, device=DEV)
            steps, drop = length + burn - 1, burn
        toks = [x]
        lg, past = expert.logits(x, cache=KV_CACHE, last=True)
        for t in range(steps):
            p = F.softmax(lg[:, -1].float(), -1)
            nxt = torch.multinomial(p, 1, generator=gen)
            toks.append(nxt)
            if t < steps - 1:
                if KV_CACHE:
                    lg, past = expert.logits(nxt, past=past, last=True)
                else:
                    lg, _ = expert.logits(torch.cat(toks, 1), last=True)
        del past
        out.append(torch.cat(toks, 1)[:, drop:])
    return torch.cat(out).cpu()


def cache_lengths(past):
    try:
        if hasattr(past, "self_attention_cache"):
            past = past.self_attention_cache
        if isinstance(past, (tuple, list)):
            return [int(p[0].shape[-2]) for p in past]
        if hasattr(past, "layers"):
            return [
                int(l.keys.shape[-2])
                if getattr(l, "keys", None) is not None and l.keys.dim() > 1
                else 0
                for l in past.layers
            ]
        if hasattr(past, "key_cache"):
            return [int(k.shape[-2]) for k in past.key_cache]
    except Exception:
        pass
    return None


@torch.no_grad()
def cache_check(expert, x):
    L = x.size(1)
    h = L // 2
    x = x.to(DEV)
    full, _ = expert.logits(x)
    lg, past = expert.logits(x[:, :h], cache=True)
    lens = cache_lengths(past)
    st = [lg[:, -1]]
    for t in range(h, L - 1):
        lg, past = expert.logits(x[:, t : t + 1], past=past)
        st.append(lg[:, -1])
    inc, ref = torch.stack(st, 1), full[:, h - 1 : L - 1]
    tv = 0.5 * (F.softmax(inc, -1) - F.softmax(ref, -1)).abs().sum(-1)
    layers_ok = lens is None or (
        len(lens) == len(expert.model.h) and all(n == h for n in lens)
    )
    return dict(
        max_logit=float((inc - ref).abs().max()),
        max_tv=float(tv.max()),
        mean_tv=float(tv.mean()),
        top1=float((inc.argmax(-1) == ref.argmax(-1)).float().mean()),
        lengths=lens,
        prefix=h,
        layers_ok=layers_ok,
    )


def dream_target(lp, teacher_lg, mode, top=None):
    """The target distribution for a distillation batch: the teacher's distribution (soft), or its K most likely tokens
    with their probabilities and the rest of its mass spread in the learner's own proportions (topK). top: the teacher's
    K most likely tokens and their probabilities (v, i), computed beforehand (run 29's dawn targets), in place of
    teacher_lg."""
    if top is None:
        tp = F.softmax(teacher_lg.float(), -1)
        if mode == "soft":
            return tp
        K = int(mode[3:])
        v, i = tp.topk(K, -1)
    else:
        v, i = top
    q = lp.detach().exp()
    qk = q.gather(-1, i)
    c = (1.0 - v.sum(-1, keepdim=True)).clamp_min(0.0) / (
        1.0 - qk.sum(-1, keepdim=True)
    ).clamp_min(1e-6)
    return (q * c).scatter_(-1, i, v)


def learn(
    expert,
    x,
    rows_total,
    clip,
    teacher=None,
    mode="text",
    unlike=0.1,
    shrink=0.0,
    skip=0,
    top=None,
):
    """One step on windows x (b, L); skip: positions at the start left out of the loss (a cued dream's cue).
    text: cross-entropy on the next tokens.
    distill (mode "soft"/"topK"): the distillation loss against the teacher's targets on the windows (dreams, stored
          windows, or the night's own text).
    unlike: the unlikelihood loss on the dreams' own tokens, weight `unlike` (lowers their probability).
    shrink > 0 (LoRA experts): after the step the adapters decay toward zero by lr * shrink.
    top: for a topK distillation step, the teacher's targets computed beforehand (see teacher_top); no teacher needed."""
    inp, tgt = x[:, :-1].to(DEV), x[:, 1:].to(DEV)
    lg, _ = expert.logits(inp)
    lp = F.log_softmax(lg, -1)
    tok_lp = lp.gather(-1, tgt[..., None])[..., 0]
    if mode == "text":
        rows = -tok_lp
    elif mode == "unlike":
        rows = -unlike * torch.log1p(-tok_lp.exp().clamp(max=0.999))
    else:
        tl = None
        if top is None:
            with torch.no_grad():
                tl, _ = teacher.logits(inp)
        y = dream_target(lp, tl, mode, top)
        rows = -(y * lp).sum(-1)
    if skip:
        rows = rows[:, skip:]
    loss = rows.sum() / (rows_total * rows.size(1))
    expert.opt.zero_grad(set_to_none=True)
    loss.backward()
    if clip:
        torch.nn.utils.clip_grad_norm_(expert.params(), clip)
    expert.opt.step()
    if shrink > 0 and expert.lora is not None:
        with torch.no_grad():
            f = 1.0 - expert.lr() * shrink
            for p in expert.lora:
                p.mul_(f)
    return float(rows.detach().mean())


@torch.no_grad()
def teacher_top(teacher, pool, mode, bs):
    """The teacher's K most likely next tokens and their probabilities at every position of a pool of dreams (mode
    "topK"), computed in batches of bs exactly as a dream step computes them, so that a step given these targets is the
    step the teacher would have made (run 29's dawn targets). Returns (v, i) on the CPU, each (n, L - 1, K)."""
    assert mode.startswith("top"), "targets computed beforehand need a topK mode"
    K = int(mode[3:])
    vs, ids = [], []
    for j in range(0, pool.size(0), bs):
        tl, _ = teacher.logits(pool[j : j + bs, :-1].to(DEV))
        v, i = F.softmax(tl.float(), -1).topk(K, -1)
        vs.append(v.cpu())
        ids.append(i.cpu())
    return torch.cat(vs), torch.cat(ids)


@torch.no_grad()
def dream_stats(teacher, dreams, bs):
    """Per dream, under the teacher that wrote it: mean entropy of its predictions, mean surprisal of the tokens it
    wrote, typicality (mean |surprisal - entropy|), and the share of distinct tokens. Returns a dict of tensors (n,)."""
    H, S, TY = [], [], []
    for i in range(0, dreams.size(0), bs):
        b = dreams[i : i + bs].to(DEV)
        lg, _ = teacher.logits(b[:, :-1])
        lp = F.log_softmax(lg, -1)
        h = -(lp.exp() * lp).sum(-1)
        s = -lp.gather(-1, b[:, 1:, None])[..., 0]
        H.append(h.mean(1).cpu())
        S.append(s.mean(1).cpu())
        TY.append((s - h).abs().mean(1).cpu())
    uniq = torch.tensor([len(set(d.tolist())) / d.numel() for d in dreams])
    return dict(
        entropy=torch.cat(H),
        surprisal=torch.cat(S),
        typicality=torch.cat(TY),
        unique=uniq,
    )


# ----------------------------------------------------------------------------------------------- measurement
@torch.no_grad()
def token_lp(expert, x, bs):
    out = []
    for i in range(0, x.size(0), bs):
        b = x[i : i + bs].to(DEV)
        lg, _ = expert.logits(b[:, :-1])
        out.append(F.log_softmax(lg, -1).gather(-1, b[:, 1:, None])[..., 0].cpu())
    return torch.cat(out)


def mixture_lp(lps):
    """The Bayesian mixture of the experts (uniform prior). lps: (K, N, T)."""
    if lps.size(0) == 1:
        return lps[0]
    prev = torch.cat([torch.zeros_like(lps[..., :1]), lps.cumsum(-1)[..., :-1]], -1)
    post = prev - torch.logsumexp(prev, 0, keepdim=True)
    return torch.logsumexp(post + lps, 0)


def _lp_cached(e, key, x, bs):
    if not e.is_original():
        return token_lp(e, x, bs)
    k = (key, id(e.model.wte), x.data_ptr(), tuple(x.shape))
    if k not in _FROZEN_LP:
        _FROZEN_LP[k] = token_lp(e, x, bs)
    return _FROZEN_LP[k]


def by_position(lp):
    """Mean CE of token log-probabilities lp (N, T) in the position buckets."""
    T = lp.size(1)
    return [
        round(float(-lp[:, a : min(b, T)].mean()), 4) for a, b in POS_BUCKETS if a < T
    ]


def _eval_one(lps):
    mix = mixture_lp(lps)
    return dict(
        ce=float(-mix.mean()),
        experts=[round(float(-l.mean()), 4) for l in lps],
        pos=by_position(mix),
        pos_experts=[by_position(l) for l in lps],
    )


@torch.no_grad()
def evaluate(experts, sets, bs, original=None):
    """CE of the system (the mixture) and of each expert on each evaluation set, and by token position. With
    `original` (arms whose experts do not include GPT-2), also the system with GPT-2 added to the mixture, from the
    same predictions; then returns (alone, mixed)."""
    out, mixed = {}, {}
    for key, x in sets.items():
        lps = torch.stack([_lp_cached(e, key, x, bs) for e in experts])
        out[key] = _eval_one(lps)
        if original is not None:
            mixed[key] = _eval_one(
                torch.cat([_lp_cached(original, key, x, bs)[None], lps])
            )
    return (out, mixed) if original is not None else out


def _mix_dist(lks, tgt):
    """The Bayesian mixture's predicted distribution (log) at every position, from each expert's (log) predictions
    and the tokens seen so far."""
    if len(lks) == 1:
        return lks[0]
    lp = torch.stack([l.gather(-1, tgt[..., None])[..., 0] for l in lks])
    prev = torch.cat([torch.zeros_like(lp[..., :1]), lp.cumsum(-1)[..., :-1]], -1)
    post = prev - torch.logsumexp(prev, 0, keepdim=True)
    return torch.logsumexp(post[..., None] + torch.stack(lks), 0)


@torch.no_grad()
def drift_kl(experts, original, samples, bs, with_original=False):
    """KL per token from GPT-2 to the system on GPT-2's own samples; with_original: also to the system with GPT-2
    added to the mixture, from the same predictions. Returns (alone, mixed)."""
    tot, tot_m, n = 0.0, 0.0, 0
    for i in range(0, samples.size(0), bs):
        b = samples[i : i + bs].to(DEV)
        inp, tgt = b[:, :-1], b[:, 1:]
        l0 = F.log_softmax(original.logits(inp)[0], -1)
        lks = [F.log_softmax(e.logits(inp)[0], -1) for e in experts]
        p0 = l0.exp()
        tot += float((p0 * (l0 - _mix_dist(lks, tgt))).sum())
        if with_original:
            tot_m += float((p0 * (l0 - _mix_dist([l0] + lks, tgt))).sum())
        n += inp.numel()
    return tot / n, (tot_m / n if with_original else tot / n)


@torch.no_grad()
def kl_from(teacher, student, x, bs):
    tot, n = 0.0, 0
    for i in range(0, x.size(0), bs):
        b = x[i : i + bs].to(DEV)[:, :-1]
        lt = F.log_softmax(teacher.logits(b)[0], -1)
        ls = F.log_softmax(student.logits(b)[0], -1)
        tot += float((lt.exp() * (lt - ls)).sum())
        n += b.numel()
    return tot / n


def unigram_tables(groups, vocab, alpha=0.5):
    names = list(groups)
    rows = []
    for nm in names:
        cnt = torch.bincount(groups[nm].reshape(-1).long(), minlength=vocab).double()
        rows.append(((cnt + alpha) / (cnt.sum() + alpha * vocab)).log().float())
    return names, torch.stack(rows).to(DEV)


@torch.no_grad()
def classify_each(tokens, uni):
    """The most likely unigram model of each window of `tokens` (n, L): class indices (n,)."""
    names, lp = uni
    return lp[:, tokens.to(lp.device).long()].sum(-1).argmax(0).cpu()


@torch.no_grad()
def classify(tokens, uni):
    """How many of the windows are most likely under each unigram model."""
    names, lp = uni
    if tokens is None or tokens.numel() == 0:
        return {}
    k = classify_each(tokens, uni)
    return {names[i]: int((k == i).sum()) for i in range(len(names))}


@torch.no_grad()
def blended(tokens, uni, seg=32, margin=3.0):
    """Which windows mix domains: the window's segments of `seg` tokens are classified separately, a segment counts
    only when its best class beats the second by `margin` nats, and a window is a blend if its confident segments fall
    in two or more different domain classes (the general class does not count)."""
    names, lp = uni
    n, L = tokens.shape
    m = (L // seg) * seg
    if m == 0 or n == 0:
        return torch.zeros(n, dtype=torch.bool)
    sc = lp[:, tokens[:, :m].reshape(n * (m // seg), seg).to(lp.device).long()].sum(
        -1
    )  # (C, n * segs)
    top = sc.topk(2, 0)
    k = top.indices[0].cpu().view(n, m // seg)
    sure = ((top.values[0] - top.values[1]) >= margin).cpu().view(n, m // seg)
    gen = names.index("general") if "general" in names else -1
    out = torch.zeros(n, dtype=torch.bool)
    for i in range(n):
        cls = set(k[i][sure[i]].tolist()) - {gen}
        out[i] = len(cls) >= 2
    return out


# ----------------------------------------------------------------------------------------------- the stores
class Store:
    """Windows of past text (episodes) with their owner, domain, night, CE under the owner when stored (ce0) and under
    GPT-2 (ce_orig); measured each bedtime under the owner (fade = CE now - ce0). Full: the episode fading least (older
    than `protect` nights) leaves. The same class holds the reference windows (never trained on)."""

    def __init__(self, capacity, protect=2, temp=0.25, fifo=False):
        self.cap, self.protect, self.temp, self.fifo = capacity, protect, temp, fifo
        self.win = None
        self.meta = []

    def __len__(self):
        return 0 if self.win is None else self.win.size(0)

    def measure(self, experts, bs):
        if not len(self):
            return {}
        for k in sorted(set(m["owner"] for m in self.meta)):
            idx = [i for i, m in enumerate(self.meta) if m["owner"] == k]
            ce = -token_lp(experts[k], self.win[idx], bs).mean(1)
            for j, i in enumerate(idx):
                self.meta[i]["ce_now"] = float(ce[j])
                self.meta[i]["fade"] = float(ce[j]) - self.meta[i]["ce0"]
        by = {}
        for m in self.meta:
            by.setdefault(m["dom"], []).append(m["fade"])
        return {d: round(sum(v) / len(v), 4) for d, v in by.items()}

    def own_gain(self, k):
        v = [
            m["ce_orig"] - m.get("ce_now", m["ce0"])
            for m in self.meta
            if m["owner"] == k
        ]
        return sum(v) / len(v) if v else None

    def add(self, win, owners, dom, night, ce0, ce_orig):
        for j in range(win.size(0)):
            if len(self) >= self.cap:
                if self.fifo:
                    i = 0
                else:
                    old = [
                        i
                        for i, m in enumerate(self.meta)
                        if night - m["night"] > self.protect
                    ]
                    if not old:
                        return
                    i = min(old, key=lambda i: self.meta[i]["fade"])
                keep = [t for t in range(len(self)) if t != i]
                self.win = self.win[keep]
                self.meta.pop(i)
            w = win[j : j + 1].cpu()
            self.win = w if self.win is None else torch.cat([self.win, w])
            self.meta.append(
                dict(
                    owner=int(owners[j]),
                    dom=dom,
                    night=night,
                    ce0=float(ce0[j]),
                    ce_orig=float(ce_orig[j]),
                    fade=0.0,
                )
            )

    def cues(self, n, length, owner, gen):
        """n cues of `length` tokens: the first tokens of stored episodes of `owner` (all if None), drawn with
        probability rising with how much they have faded (softmax of fade / temp). Returns (cues, domains drawn)."""
        idx = [
            i for i, m in enumerate(self.meta) if owner is None or m["owner"] == owner
        ]
        if not idx or n <= 0:
            return None, {}
        w = torch.tensor([self.meta[i]["fade"] / self.temp for i in idx]).softmax(0)
        pick = torch.multinomial(w, n, replacement=True, generator=gen)
        chosen = [idx[int(p)] for p in pick]
        by = {}
        for i in chosen:
            by[self.meta[i]["dom"]] = by.get(self.meta[i]["dom"], 0) + 1
        return self.win[chosen, :length], by

    def sample(self, n, owner, gen):
        """n whole episodes of `owner` (all owners if None), uniformly with replacement, or None."""
        idx = [
            i for i, m in enumerate(self.meta) if owner is None or m["owner"] == owner
        ]
        if not idx or n <= 0:
            return None
        pick = torch.randint(0, len(idx), (n,), generator=gen)
        return self.win[[idx[int(p)] for p in pick]]

    def state(self):
        return dict(win=self.win, meta=self.meta)

    def load(self, st):
        self.win, self.meta = st["win"], st["meta"]


def replay_cap(arm, A):
    """Windows a replay arm keeps: A['replay_store'] or the arm's own; "all": room for every window of the stream."""
    v = arm.get("replay_store", A["replay_store"])
    return A["day"] * (len(A["schedule_of"]) - 1) if v == "all" else int(v)


class ReplayStore:
    """Real windows of past text for the replay reference arms: a uniform sample of every window admitted so far
    (reservoir sampling, up to `cap` windows; with room for all, simply all of them), each with its owner; drawn as
    random crops of a given length."""

    def __init__(self, cap, seed=0):
        self.cap, self.n, self.seen = cap, 0, 0
        self.win, self.owner = None, []
        self.g = torch.Generator().manual_seed(77_003 * (seed + 1))

    def __len__(self):
        return self.n

    def count(self, owner=None):
        return self.n if owner is None else sum(1 for o in self.owner if o == owner)

    def add(self, win, owners):
        if win.size(0) == 0:
            return
        if self.win is None:
            self.win = torch.zeros(self.cap, win.size(1), dtype=win.dtype)
        for j in range(win.size(0)):
            self.seen += 1
            if self.n < self.cap:
                i = self.n
                self.n += 1
                self.owner.append(int(owners[j]))
            else:
                i = int(torch.randint(0, self.seen, (1,), generator=self.g))
                if i >= self.cap:
                    continue
                self.owner[i] = int(owners[j])
            self.win[i] = win[j].cpu()

    def sample(self, n, owner, length, gen):
        """n random crops of `length` tokens from stored windows of `owner` (all owners if None), or None."""
        if (
            owner is None
        ):  # the same draws as below, without listing every stored window
            if self.n == 0 or n <= 0:
                return None
            rows = self.win[torch.randint(0, self.n, (n,), generator=gen)]
        else:
            idx = [i for i in range(self.n) if self.owner[i] == owner]
            if not idx or n <= 0:
                return None
            rows = self.win[
                torch.tensor(
                    [
                        idx[int(p)]
                        for p in torch.randint(0, len(idx), (n,), generator=gen)
                    ]
                )
            ]
        L = rows.size(1)
        if length >= L:
            return rows
        off = torch.randint(0, L - length + 1, (n,), generator=gen)
        return torch.stack(
            [rows[i, int(off[i]) : int(off[i]) + length] for i in range(n)]
        )

    def state(self):
        return dict(
            win=None if self.win is None else self.win[: self.n].clone(),
            owner=list(self.owner),
            seen=self.seen,
            g=self.g.get_state(),
        )

    def load(self, st):
        if st.get("win") is not None:
            self.win = torch.zeros(self.cap, st["win"].size(1), dtype=st["win"].dtype)
            self.win[: st["win"].size(0)] = st["win"]
            self.n = st["win"].size(0)
        self.owner, self.seen = list(st["owner"]), int(st["seen"])
        self.g.set_state(st["g"])


# ----------------------------------------------------------------------------------------------- the arms
ARMS = dict(
    finetune_free=dict(kind="full", routed=False, dreams=True),
    finetune_nodream=dict(kind="full", routed=False, dreams=False),
    finetune_free_lo=dict(kind="full", routed=False, dreams=True, lr=1e-5),
    finetune_nodream_lo=dict(kind="full", routed=False, dreams=False, lr=1e-5),
    finetune_free_hi=dict(kind="full", routed=False, dreams=True, lr=1e-4),
    finetune_nodream_hi=dict(kind="full", routed=False, dreams=False, lr=1e-4),
    finetune_basedreams=dict(kind="full", routed=False, dreams=True, writer="base"),
    finetune_replay=dict(kind="full", routed=False, dreams=False, replay="text"),
    finetune_replay_self=dict(kind="full", routed=False, dreams=False, replay="self"),
    finetune_cued=dict(kind="full", routed=False, dreams=True, cue=0.5),
    shared_r64=dict(kind="lora", routed=False, dreams=True, rank=64),
    shared_r256=dict(kind="lora", routed=False, dreams=True, rank=256),
    routed_full=dict(kind="full", routed=True, dreams=True),
    routed_free=dict(kind="lora", routed=True, dreams=True),
    finetune_free_decay=dict(
        kind="full", routed=False, dreams=True, decay=2, decay_reset=True
    ),
    # new in run 25
    shared_r64_lr1e4=dict(kind="lora", routed=False, dreams=True, rank=64, lr=1e-4),
    shared_r64_lr2e4=dict(kind="lora", routed=False, dreams=True, rank=64, lr=2e-4),
    routed_r256=dict(kind="lora", routed=True, dreams=True, rank=256),
    routed_upper=dict(kind="upper", routed=True, dreams=True, cut=6),
    finetune_upper=dict(kind="upper", routed=False, dreams=True, cut=6),
    finetune_replay_all=dict(
        kind="full",
        routed=False,
        dreams=False,
        replay="text",
        replay_store="all",
        replay_admit="all",
        replay_epochs=1,
    ),
    finetune_nodream_steps=dict(kind="full", routed=False, dreams=False, passes=10),
    # new in run 26: learning by day with microsleeps (day: what learns by day; night: what happens at night)
    day_cap=dict(kind="full", routed=False, dreams=True, day="cap", cut=6, night=None),
    day_cap_night=dict(
        kind="full", routed=False, dreams=True, day="cap", cut=6, night="deep"
    ),
    day_fast_dreamnight=dict(
        kind="full", routed=False, dreams=True, day="fast", cut=6, night="dreams"
    ),
    day_whole=dict(kind="full", routed=False, dreams=True, day="whole", night=None),
    # new in run 27: run 26's day with the anchor fixed (teacher: whom the day's dreams are distilled toward; writer: who
    # writes them; night_teacher: who teaches and writes the deep night's dreams; see day_roles)
    day_cap_morning=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="cap",
        cut=6,
        night=None,
        teacher="morning",
        writer="morning",
    ),
    day_whole_morning=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="whole",
        night=None,
        teacher="morning",
        writer="morning",
    ),
    day_cap_morning_deep=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="cap",
        cut=6,
        night="deep",
        teacher="morning",
        writer="morning",
        night_teacher="morning",
    ),
    day_cap_teacher_only=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="cap",
        cut=6,
        night=None,
        teacher="morning",
        writer="stretch",
    ),
    day_cap_writer_only=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="cap",
        cut=6,
        night=None,
        teacher="stretch",
        writer="morning",
    ),
    day_cap_ema=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="cap",
        cut=6,
        night=None,
        teacher="ema",
        writer="ema",
    ),
    # new in run 28: the moving average on the whole network and at other time constants; the day's microsleep steps in
    # one block at the end of the day (microsleeps="evening"); repeats spread through the day (day_gap)
    day_whole_ema=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="whole",
        night=None,
        teacher="ema",
        writer="ema",
    ),
    day_cap_ema_half=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="cap",
        cut=6,
        night=None,
        teacher="ema",
        writer="ema",
        ema_tau=194,
    ),
    day_cap_ema_2day=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="cap",
        cut=6,
        night=None,
        teacher="ema",
        writer="ema",
        ema_tau=776,
    ),
    day_cap_morning_evening=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="cap",
        cut=6,
        night=None,
        teacher="morning",
        writer="morning",
        microsleeps="evening",
    ),
    day_whole_morning_evening=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="whole",
        night=None,
        teacher="morning",
        writer="morning",
        microsleeps="evening",
    ),
    day_whole_morning_spaced=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="whole",
        night=None,
        teacher="morning",
        writer="morning",
        day_gap=12,
    ),
    # new in run 29: the whole-network moving average at longer time constants, the upper half at four days, and the
    # evening design with its targets computed at dawn
    day_whole_ema_2day=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="whole",
        night=None,
        teacher="ema",
        writer="ema",
        ema_tau=776,
    ),
    day_whole_ema_4day=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="whole",
        night=None,
        teacher="ema",
        writer="ema",
        ema_tau=1552,
    ),
    day_cap_ema_4day=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="cap",
        cut=6,
        night=None,
        teacher="ema",
        writer="ema",
        ema_tau=1552,
    ),
    day_whole_morning_evening_dawn=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="whole",
        night=None,
        teacher="morning",
        writer="morning",
        microsleeps="evening",
        dawn_targets=True,
    ),
    # new in run 31: the day's repeats as fresh batches of what has arrived, or as shuffled passes in the evening
    day_whole_morning_evening_shuffled=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="whole",
        night=None,
        teacher="morning",
        writer="morning",
        microsleeps="evening",
        dawn_targets=True,
        repeats="shuffled",
    ),
    day_whole_ema_2day_shuffled=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="whole",
        night=None,
        teacher="ema",
        writer="ema",
        ema_tau=776,
        repeats="shuffled",
    ),
    day_whole_morning_evening_once=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="whole",
        night=None,
        teacher="morning",
        writer="morning",
        microsleeps="evening",
        dawn_targets=True,
        day_repeats=0,
        evening_passes=2,
    ),
    # defined but off by default
    finetune_anchor_base=dict(kind="full", routed=False, dreams=True, orig=1.0),
    finetune_free_decay_global=dict(kind="full", routed=False, dreams=True, decay=6),
    finetune_cued_all=dict(kind="full", routed=False, dreams=True, cue=1.0),
    shared_r512=dict(kind="lora", routed=False, dreams=True, rank=512),
    shared_r256_nodream=dict(kind="lora", routed=False, dreams=False, rank=256),
    routed_full_nodream=dict(kind="full", routed=True, dreams=False),
    routed_nodream=dict(kind="lora", routed=True, dreams=False),
    routed_nodream_tuned=dict(kind="lora", routed=True, dreams=False, tuned=True),
    routed_replay=dict(kind="lora", routed=True, dreams=False, replay="text"),
    routed_triage=dict(kind="lora", routed=True, dreams=True, triage=True),
    routed_select=dict(kind="lora", routed=True, dreams=True, select=0.25),
    routed_select_rand=dict(
        kind="lora", routed=True, dreams=True, select=0.25, select_random=True
    ),
    routed_shrink=dict(kind="lora", routed=True, dreams=True, shrink=0.5),
    finetune_kltext=dict(kind="full", routed=False, dreams=False, kl_text=True),
    routed_kltext=dict(kind="lora", routed=True, dreams=False, kl_text=True),
)
ARM_TEXT = dict(
    finetune_free="all of GPT-2 fine-tuned (Adam 3e-5), self-written dreams taught by the bedtime self; scored alone and with GPT-2 in the mixture",
    finetune_nodream="all of GPT-2 fine-tuned (Adam 3e-5), no dreams",
    finetune_free_lo="as finetune_free at learning rate 1e-5",
    finetune_nodream_lo="as finetune_nodream at learning rate 1e-5",
    finetune_free_hi="as finetune_free at learning rate 1e-4",
    finetune_nodream_hi="as finetune_nodream at learning rate 1e-4",
    finetune_basedreams="all of GPT-2 fine-tuned; the dreams are written by GPT-2 (once, reused every night) and taught by the bedtime self",
    finetune_replay="all of GPT-2 fine-tuned, no dreams; stored real windows replayed in the dreams' place with their real next tokens (dosed: at most 3 presentations per stored window a night)",
    finetune_replay_self="all of GPT-2 fine-tuned, no dreams; stored real windows replayed in the dreams' place, taught by the bedtime self",
    finetune_cued="all of GPT-2 fine-tuned; half the dreams start from 16-token cues from stored episodes, drawn by how much they have faded",
    shared_r64="one rank-64 LoRA adapter learning everything (9.4M weights), self-written dreams; scored alone and with GPT-2 mixed",
    shared_r256="one rank-256 LoRA adapter learning everything (38M weights), self-written dreams; scored alone and with GPT-2 mixed",
    routed_full="routed experts that are full copies of GPT-2 (Adam 3e-5), GPT-2 frozen in the mixture, self-written dreams",
    routed_free="routed rank-64 LoRA experts, GPT-2 frozen in the mixture, self-written dreams (run 23b's design)",
    finetune_free_decay="as finetune_free, the learning rate falling as 1/sqrt(nights) through each familiar stretch and restored when the familiarity signal says the text is new",
    shared_r64_lr1e4="as shared_r64 (one rank-64 LoRA adapter learning everything, self-written dreams) at learning rate 1e-4",
    shared_r64_lr2e4="as shared_r64 (one rank-64 LoRA adapter learning everything, self-written dreams) at learning rate 2e-4",
    routed_r256="routed rank-256 LoRA experts (38M weights each), GPT-2 frozen in the mixture, self-written dreams",
    routed_upper="routed experts that are trainable copies of GPT-2's upper half (blocks 6-11 and the final layer norm, 43M weights each, Adam 3e-5) over GPT-2's frozen lower half and embeddings, which they share; GPT-2 frozen in the mixture; self-written dreams",
    finetune_upper="GPT-2's upper half fine-tuned (blocks 6-11 and the final layer norm, Adam 3e-5), its lower half and embeddings frozen; self-written dreams",
    finetune_replay_all="all of GPT-2 fine-tuned, no dreams; every training window stored and replayed in the dreams' place with its real next tokens, at most one presentation per stored window a night",
    finetune_nodream_steps="all of GPT-2 fine-tuned, no dreams, ten passes over the night's text (as many steps a night as the dreaming arms take)",
    day_cap="by day the upper half (blocks 6-11, final layer norm) learns each batch as it arrives, with microsleeps; nothing at night",
    day_cap_night="by day as day_cap; at night run 25's deep night: the whole network, three passes over the day's text with dreams",
    day_fast_dreamnight="by day a separate fast copy of the upper half learns, with microsleeps; at night, with no text, the whole slow network is distilled on dreams toward the evening's system, then the fast copy is reset to it",
    day_whole="by day the whole network learns each batch as it arrives, with microsleeps; nothing at night",
    day_cap_morning="by day the upper half learns each batch as it arrives, with microsleeps whose dreams the morning self writes and teaches all day; nothing at night",
    day_whole_morning="by day the whole network learns each batch as it arrives, with microsleeps whose dreams the morning self writes and teaches all day; nothing at night",
    day_cap_morning_deep="by day as day_cap_morning; at night run 25's deep night (the whole network, three passes over the day's text with dreams), its dreams also written and taught by the morning self",
    day_cap_teacher_only="by day as day_cap, but the morning self teaches every microsleep (the dreams are still written by the self at the start of each stretch); nothing at night",
    day_cap_writer_only="by day as day_cap, but the morning self writes every microsleep's dreams (they are still taught by the self at the start of each stretch); nothing at night",
    day_cap_ema="by day as day_cap, with a moving average of the learner (time constant one day's steps) writing and teaching the dreams; no day boundary; nothing at night",
    day_whole_ema="by day the whole network learns each batch as it arrives, with a moving average of the learner (time constant one day's steps) writing and teaching the dreams; no day boundary; nothing at night",
    day_cap_ema_half="as day_cap_ema, with the moving average's time constant half a day's steps (194)",
    day_cap_ema_2day="as day_cap_ema, with the moving average's time constant two days' steps (776)",
    day_cap_morning_evening="as day_cap_morning, with all 160 microsleep steps in one block at the end of the day, just before the anchor moves (the morning self writes all the day's dreams at dawn)",
    day_whole_morning_evening="as day_whole_morning, with all 160 microsleep steps in one block at the end of the day, just before the anchor moves (the morning self writes all the day's dreams at dawn)",
    day_whole_morning_spaced="as day_whole_morning, with each batch learned again a third and two thirds of a day later (12 and 24 arrivals) instead of 2 and 4",
    day_whole_ema_2day="as day_whole_ema, with the moving average's time constant two days' steps (776)",
    day_whole_ema_4day="as day_whole_ema, with the moving average's time constant four days' steps (1552)",
    day_cap_ema_4day="as day_cap_ema, with the moving average's time constant four days' steps (1552)",
    day_whole_morning_evening_dawn="as day_whole_morning_evening, with the morning self's top-32 targets for all the day's dreams computed at dawn; it then waits in CPU memory, unconsulted, until the evening",
    day_whole_morning_evening_shuffled="as day_whole_morning_evening_dawn, with every repeat a fresh batch drawn from the windows that have arrived so far today",
    day_whole_ema_2day_shuffled="as day_whole_ema_2day, with every repeat a fresh batch drawn from the windows that have arrived so far today",
    day_whole_morning_evening_once="as day_whole_morning_evening_dawn, with each window learned once as it arrives and the day's text twice more in shuffled passes in the evening, before the evening block",
    finetune_free_decay_global="as finetune_free, the learning rate falling as 1/sqrt(nights trained) after six nights, never restored",
    finetune_anchor_base="all of GPT-2 fine-tuned; dreams written and taught by GPT-2 (a pull toward GPT-2)",
    finetune_cued_all="all of GPT-2 fine-tuned; every dream starts from a cue from a stored episode",
    shared_r512="one rank-512 LoRA adapter learning everything (75M weights), self-written dreams",
    shared_r256_nodream="one rank-256 LoRA adapter learning everything, no dreams",
    routed_full_nodream="routed full-copy experts, no dreams",
    routed_nodream="routed LoRA experts, no dreams, run 22b's learning rate and passes",
    routed_nodream_tuned="routed LoRA experts, no dreams, learning rate and passes chosen on the first domain at stage 0",
    routed_replay="routed LoRA experts, no dreams; each expert's stored real windows replayed (dosed as finetune_replay)",
    routed_triage="routed LoRA experts; degenerate dreams dropped, blended dreams unlearned (unlikelihood), the rest distilled",
    routed_select="routed LoRA experts; a quarter of the dreams kept, the most typical under the bedtime self, and a quarter of the dream batches",
    routed_select_rand="routed LoRA experts; a random quarter of the dreams kept, and a quarter of the dream batches",
    routed_shrink="routed LoRA experts, free dreams; during REM the adapters decay toward zero while held to the bedtime self",
    finetune_kltext="all of GPT-2 fine-tuned, no dreams; distillation toward the bedtime self on the night's own text in the dreams' place (the LwF-style anchor)",
    routed_kltext="routed LoRA experts, no dreams; distillation toward the bedtime self on the night's own text (run 23b's anchor, which cancels learning)",
)
STYLE = dict(
    finetune_free=("#e07b28", "-"),
    finetune_nodream=("#e07b28", ":"),
    finetune_free_lo=("#f2b880", "-"),
    finetune_nodream_lo=("#f2b880", ":"),
    finetune_free_hi=("#8c3b0c", "-"),
    finetune_nodream_hi=("#8c3b0c", ":"),
    finetune_basedreams=("#8a5cc7", "--"),
    finetune_anchor_base=("#b39ddb", "--"),
    finetune_replay=("#1f5f3a", "-."),
    finetune_replay_self=("#4caf7a", "-."),
    finetune_cued=("#d9534f", "-"),
    finetune_cued_all=("#f08080", "-"),
    shared_r64=("#3b6db3", "-"),
    shared_r256=("#1c3f7a", "--"),
    shared_r512=("#0b1f45", "--"),
    shared_r256_nodream=("#1c3f7a", ":"),
    routed_full=("#3fb6c4", "-"),
    routed_full_nodream=("#3fb6c4", ":"),
    routed_free=("#2e8b57", "-"),
    routed_nodream=("#9ccc9c", ":"),
    routed_nodream_tuned=("#2e8b57", ":"),
    routed_replay=("#1f5f3a", ":"),
    routed_triage=("#6a8fd9", "-"),
    routed_select=("#6a8fd9", "--"),
    routed_select_rand=("#6a8fd9", ":"),
    routed_shrink=("#8a5cc7", "-"),
    finetune_free_decay=("#b35c8a", "-"),
    finetune_free_decay_global=("#b35c8a", ":"),
    finetune_kltext=("#999999", "--"),
    routed_kltext=("#999999", ":"),
    shared_r64_lr1e4=("#a9c8f0", "-"),
    shared_r64_lr2e4=("#6f9ee0", "-"),
    routed_r256=("#2e8b57", "--"),
    routed_upper=("#3fb6c4", "--"),
    finetune_upper=("#e07b28", "--"),
    finetune_replay_all=("#1f5f3a", "-"),
    finetune_nodream_steps=("#e07b28", "-."),
    # run 26's day arms keep their colours, dashed: in run 27 they are references, as are run 25's (orange)
    day_cap=("#7b3fb3", "--"),
    day_cap_night=("#b3203f", "--"),
    day_fast_dreamnight=("#1f8a8a", "--"),
    day_whole=("#8a6d1f", "-"),
    # run 27's arms keep their colours; those that are run 28's references are dashed
    day_cap_morning=("#1f77b4", "--"),
    day_whole_morning=("#2ca02c", "-"),
    day_cap_morning_deep=("#e377c2", "--"),
    day_cap_teacher_only=("#4fa3e0", "-."),
    day_cap_writer_only=("#0b2e6b", ":"),
    day_cap_ema=("#111111", "--"),
    # run 28's arms keep their colours; those that are run 29's references are dashed
    day_whole_ema=("#d62728", "--"),
    day_cap_ema_half=("#9467bd", "-"),
    day_cap_ema_2day=("#8c564b", "--"),
    day_cap_morning_evening=("#17becf", "--"),
    day_whole_morning_evening=("#bcbd22", "--"),
    day_whole_morning_spaced=("#ff7f0e", "-."),
    # run 29's arms; those that are run 31's references are dashed
    day_whole_ema_2day=("#e7298a", "--"),
    day_whole_ema_4day=("#7570b3", "-"),
    day_cap_ema_4day=("#1b9e77", "-"),
    day_whole_morning_evening_dawn=("#e6ab02", "--"),
    # run 31's arms: new colours, solid
    day_whole_morning_evening_shuffled=("#1f78b4", "-"),
    day_whole_ema_2day_shuffled=("#6a3d9a", "-"),
    day_whole_morning_evening_once=("#33a02c", "-"),
)
PALETTE = [
    "#b3b3b3",
    "#5b8fd9",
    "#d9534f",
    "#4caf7a",
    "#e3a857",
    "#8a5cc7",
    "#3fb6c4",
    "#b35c8a",
]
FRONTIER = dict(
    dreams=["finetune_free_lo", "finetune_free", "finetune_free_hi"],
    no_dreams=["finetune_nodream_lo", "finetune_nodream", "finetune_nodream_hi"],
)


def class_colors(names):
    cols = {}
    for i, nm in enumerate(names):
        cols[nm] = (
            "#b3b3b3" if nm == "general" else PALETTE[1 + (i % (len(PALETTE) - 1))]
        )
    return cols


def spec_name(spec):
    """A short name for a night's text: the domain, or 'german75+dutch25' for a mixture."""
    if spec is None:
        return None
    if isinstance(spec, str):
        return spec
    return "+".join(f"{d}{int(round(100 * f))}" for d, f in spec.items())


def spec_dict(spec):
    return {spec: 1.0} if isinstance(spec, str) else dict(spec)


def expand_schedule(schedule):
    """SCHEDULE entries (spec, nights, kind) -> (schedule_of, kind_of), each with None at index 0."""
    so, ko = [None], [None]
    for entry in schedule:
        spec, n = entry[0], entry[1]
        seen = set(d for s_ in so[1:] for d in spec_dict(s_))
        kind = (
            entry[2]
            if len(entry) > 2
            else ("new" if any(d not in seen for d in spec_dict(spec)) else "return")
        )
        for _ in range(n):
            so.append(spec)
            ko.append(kind)
    return so, ko


def is_switch(A, n):
    """Whether night n is the first night of a phase marked new (where a routed expert buds by schedule)."""
    so, ko = A["schedule_of"], A["kind_of"]
    return ko[n] == "new" and (
        n == 1 or spec_name(so[n]) != spec_name(so[n - 1]) or ko[n - 1] != "new"
    )


def route(ce, learnable, share):
    """Each window to the learning expert that predicts it best (ce: (K, D)); an expert with less than `share` of the
    windows gives them to the experts at or above that share (if none is, all go to the one with most)."""
    L = torch.tensor(learnable)
    own = L[ce[L].argmin(0)]
    sh = {k: float((own == k).float().mean()) for k in learnable}
    keep = [k for k in learnable if sh[k] >= share] or [
        max(learnable, key=lambda k: sh[k])
    ]
    K = torch.tensor(keep)
    return K[ce[K].argmin(0)]


def _r(v, d=4):
    return None if v is None or not math.isfinite(v) else round(float(v), d)


def _ratio(gain, own):
    return {
        k: (gain[k] / own[k]) if own.get(k) is not None and own[k] > 0.05 else None
        for k in gain
    }


def _spread(n_steps, n_items):
    """Which of n_steps steps (1-based) carry one of n_items events, spread evenly: a set of step numbers."""
    if n_items <= 0 or n_steps <= 0:
        return set()
    n_items = min(n_items, n_steps)
    return set(
        i
        for i in range(1, n_steps + 1)
        if (i * n_items) // n_steps > ((i - 1) * n_items) // n_steps
    )


def night(
    experts,
    born,
    store,
    refs,
    replay,
    trunk,
    original,
    arm,
    A,
    day,
    spec,
    kind,
    n,
    seed,
    uni=None,
    base_pool=None,
    teachers=None,
):
    """One night for one arm. day: (D, T+1) windows of tonight's text. teachers: {learner: frozen expert} to teach and
    write tonight's dreams (and the held-out dreams of the KL measure) instead of the bedtime selves (run 27's deep
    night with the morning self). Returns the night's record."""
    dom = spec_name(spec)
    c = dict(night=n, domain=dom, kind=kind)
    if DEV == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = now()
    g = torch.Generator().manual_seed(1_000_003 * (seed + 1) + 7919 * n)
    gd = torch.Generator(device=DEV).manual_seed(2_000_029 * (seed + 1) + 104_729 * n)
    bs = A["batch"]
    learnable = [k for k, e in enumerate(experts) if not e.frozen]
    # bedtime: every expert's CE on tonight's windows, GPT-2's, the stores' fading, the familiarity signals
    ce = torch.stack([-token_lp(e, day, bs).mean(1) for e in experts])
    ce_orig = (
        ce[0] if experts[0].is_original() else -token_lp(original, day, bs).mean(1)
    )
    c["fade"] = store.measure(experts, bs) if len(store) else {}
    refs.measure(experts, bs)
    best_all = int(ce.mean(1).argmin())
    gain = {k: float((ce_orig - ce[k]).mean()) for k in learnable}
    own = {k: store.own_gain(k) for k in learnable}
    ref = {k: refs.own_gain(k) for k in learnable}
    ratio, ratio_ref = _ratio(gain, own), _ratio(gain, ref)
    rv, rr = (
        [v for v in ratio.values() if v is not None],
        [v for v in ratio_ref.values() if v is not None],
    )
    best_ratio, best_ratio_ref = (max(rv) if rv else None), (max(rr) if rr else None)
    c["nov"] = dict(
        gain={str(k): _r(v) for k, v in gain.items()},
        own={str(k): _r(v) for k, v in own.items()},
        ref={str(k): _r(v) for k, v in ref.items()},
        ratio={str(k): _r(v) for k, v in ratio.items()},
        ratio_ref={str(k): _r(v) for k, v in ratio_ref.items()},
        best_ratio=_r(best_ratio),
        best_ratio_ref=_r(best_ratio_ref),
    )
    c["ce_day"] = dict(
        gpt2=_r(float(ce_orig.mean())), experts=[_r(float(v)) for v in ce.mean(1)]
    )
    # budding (routed arms): by the schedule's kind, or by a familiarity signal
    policy = arm.get("bud", A["bud"])
    if policy == "schedule":
        want = is_switch(A, n)
    elif policy == "ratio":
        want = best_ratio is None or best_ratio < A["rho"]
    else:
        want = best_ratio_ref is None or best_ratio_ref < A["rho"]
    bud = arm["routed"] and len(experts) < A["k_max"] and (want or not learnable)
    if bud:
        experts.append(bud_from(experts[best_all], trunk, arm, A, 1000 * seed + n))
        born.append(n)
        ce = torch.cat(
            [ce, ce[best_all : best_all + 1]]
        )  # the bud predicts as its parent tonight
        owners = torch.full((day.size(0),), len(experts) - 1, dtype=torch.long)
        c["bud"] = dict(
            parent=best_all,
            policy=policy,
            familiarity=_r(best_ratio),
            familiarity_ref=_r(best_ratio_ref),
        )
    elif arm["routed"]:
        owners = route(ce, learnable, A["learn_share"])
    else:
        owners = torch.zeros(day.size(0), dtype=torch.long)
    learners = sorted(set(owners.tolist()))
    c["K"] = len(experts)
    c["text_share"] = [
        round(float((owners == k).float().mean()), 4) for k in range(len(experts))
    ]
    c["learners"] = learners
    # the reference windows: held out of tonight's training, kept with their would-be owner
    nref = min(A.get("ref", 0), day.size(0) // 4)
    perm = torch.randperm(day.size(0), generator=g)
    ref_idx, tr_idx = perm[:nref], perm[nref:]
    if nref:
        ro = owners[ref_idx]
        ce_ref = torch.stack([ce[k, i] for k, i in zip(ro.tolist(), ref_idx.tolist())])
        refs.add(
            day[ref_idx],
            ro.tolist(),
            dom,
            n,
            ce_ref.tolist(),
            ce_orig[ref_idx].tolist(),
        )
    day_tr, own_tr = day[tr_idx], owners[tr_idx]
    own_idx = {k: torch.nonzero(own_tr == k)[:, 0] for k in learners}
    share = {k: own_idx[k].numel() / max(1, day_tr.size(0)) for k in learners}
    # tonight's learning rates: the base rate, or (decay = n0) the base rate times min(1, sqrt(n0 / nights)), counting
    # the nights the learner has trained; with decay_reset the count starts again when the reference familiarity signal
    # says tonight's text is new (below rho), so the rate falls through a familiar stretch and is restored for new text
    if (
        arm.get("decay")
        and arm.get("decay_reset")
        and (best_ratio_ref is None or best_ratio_ref < A["rho"])
    ):
        for k in learners:
            experts[k].nights = 0
        c["lr_reset"] = True
    for k in learners:
        e = experts[k]
        e.set_lr(
            e.base_lr
            * (
                min(1.0, math.sqrt(arm["decay"] / (e.nights + 1)))
                if arm.get("decay")
                else 1.0
            )
        )
    c["lr"] = {str(k): float(experts[k].lr()) for k in learners}
    c["t_bed"] = round(now() - t0, 2)
    # bedtime selves of every learner (teachers for dreams and for stored windows, the KL measure)
    t1 = now()
    L1, V, ch = A["dream_len"] + 1, A["vocab"], A.get("gen_chunk", 512)
    if teachers is None:
        teachers = {k: experts[k].snapshot(trunk) for k in learners}
    else:
        assert all(k in teachers and teachers[k].frozen for k in learners), (
            "a teacher for every learner, frozen"
        )
        teachers = {k: teachers[k] for k in learners}
    nhold = max(1, A["hold"] // max(1, len(learners)))
    holds = {
        k: write_dreams(teachers[k], nhold, L1, A["burn"], V, gd, ch) for k in learners
    }
    dreamers = learners if arm["dreams"] else []
    c["dreamers"] = dreamers
    writer = arm.get("writer", "self")
    pools, kinds, kept, stats, triage, select, cues = {}, {}, {}, {}, {}, {}, {}
    for k in dreamers:
        npool = max(1, A["pool"] // len(dreamers))
        ncue = int(round(npool * arm.get("cue", 0.0)))
        norig = int(round(npool * arm.get("orig", 0.0)))
        nself = npool - ncue - norig
        free = None
        if nself > 0:
            if writer == "base":
                free = base_pool[torch.randperm(base_pool.size(0), generator=g)[:nself]]
            else:
                free = write_dreams(teachers[k], nself, L1, A["burn"], V, gd, ch)
        od = (
            write_dreams(original, norig, L1, A["burn"], V, gd, ch)
            if norig > 0
            else None
        )
        cd = None
        if ncue:
            pre, by = store.cues(ncue, A["cue_len"], k, g)
            if pre is not None:
                cd = write_dreams(teachers[k], ncue, L1, 0, V, gd, ch, prefixes=pre)
                cues[str(k)] = by
            else:
                extra = write_dreams(teachers[k], ncue, L1, A["burn"], V, gd, ch)
                free = extra if free is None else torch.cat([free, extra])
        parts_ = [p for p in (free, cd) if p is not None]
        selfd = torch.cat(parts_) if parts_ else None
        types = torch.zeros(0, dtype=torch.long)
        if selfd is not None:
            # what the dreams are like under the bedtime self
            st = dream_stats(teachers[k], selfd, bs)
            bl = (
                blended(selfd[:, 1:], uni, margin=A.get("blend_margin", 3.0))
                if uni is not None
                else torch.zeros(selfd.size(0), dtype=torch.bool)
            )
            degenerate = (st["unique"] < A.get("degen_unique", 0.3)) | (
                st["entropy"] > A.get("degen_entropy", 6.0)
            )
            stats[str(k)] = dict(
                entropy=_r(float(st["entropy"].mean())),
                surprisal=_r(float(st["surprisal"].mean())),
                typicality=_r(float(st["typicality"].mean())),
                unique=_r(float(st["unique"].mean())),
                degenerate=_r(float(degenerate.float().mean())),
                blend=_r(float(bl.float().mean())),
            )
            types = torch.zeros(
                selfd.size(0), dtype=torch.long
            )  # 0 distill from the bedtime self
            if cd is not None:
                types[selfd.size(0) - cd.size(0) :] = (
                    3  # 3 the same, cue positions left out
                )
            keep = torch.ones(selfd.size(0), dtype=torch.bool)
            if arm.get("triage"):
                keep = ~degenerate
                types[bl & keep] = 2  # 2 unlikelihood
                triage[str(k)] = dict(
                    dropped=int((~keep).sum()),
                    unlearned=int((bl & keep).sum()),
                    distilled=int((keep & ~bl).sum()),
                )
            if arm.get("select"):
                nk = max(1, int(round(selfd.size(0) * arm["select"])))
                cand = (
                    torch.nonzero(~degenerate)[:, 0]
                    if int((~degenerate).sum()) >= nk
                    else torch.arange(selfd.size(0))
                )
                if arm.get("select_random"):
                    pick = cand[torch.randperm(cand.numel(), generator=g)[:nk]]
                else:
                    pick = cand[st["typicality"][cand].argsort()[:nk]]
                keep = torch.zeros(selfd.size(0), dtype=torch.bool)
                keep[pick] = True
                select[str(k)] = dict(
                    kept=int(nk),
                    of=int(selfd.size(0)),
                    typicality_kept=_r(float(st["typicality"][pick].mean())),
                    entropy_kept=_r(float(st["entropy"][pick].mean())),
                )
            parts = [(selfd[keep], types[keep])]
        else:
            parts = []
        if od is not None:
            parts.append(
                (od, torch.ones(od.size(0), dtype=torch.long))
            )  # 1 distill from GPT-2
        pools[k] = (torch.cat([p for p, _ in parts]), torch.cat([t for _, t in parts]))
        if uni is not None:
            kinds[str(k)] = {
                ("base" if writer == "base" else "free"): classify(free, uni),
                "cued": classify(
                    cd[:, A["cue_len"] :] if cd is not None else None, uni
                ),
                "orig": classify(od, uni),
            }
        kept[str(k)] = {
            ("base" if writer == "base" else "free"): free[:2, :64].tolist()
            if free is not None
            else [],
            "cued": cd[:2, :64].tolist() if cd is not None else [],
        }
        if selfd is not None and stats.get(str(k)):
            kept[str(k)].update(
                blend=selfd[bl][:2, :64].tolist() if int(bl.sum()) else [],
                degenerate=selfd[degenerate][:1, :64].tolist()
                if int(degenerate.sum())
                else [],
            )
    for key, val in (
        ("dream_kinds", kinds),
        ("dream_ids", kept),
        ("dream_stats", stats),
        ("triage", triage),
        ("select", select),
        ("cues", cues),
    ):
        if val:
            c[key] = val
    c["t_gen"] = round(now() - t1, 2)

    # what fills the dreams' place: dreams, stored windows (replay), the night's own text (anchor), or nothing
    mode = (
        "dreams"
        if dreamers
        else (
            "replay"
            if arm.get("replay")
            else ("anchor" if arm.get("kl_text") else None)
        )
    )
    passes = int(arm.get("passes", A["passes"]))
    sel = arm.get("select")
    every = int(arm.get("dream_every", round(1.0 / sel) if sel else 1))
    tb = {
        k: passes * math.ceil(own_idx[k].numel() / bs) for k in learners
    }  # text steps of each learner
    plan = {}
    for k in learners:
        n_inter = tb[k] // every if mode else 0
        n_rem = int(round(A["rem"] * (sel if sel else 1.0) * share[k])) if mode else 0
        if mode == "replay":
            cnt = replay.count(k if arm["routed"] else None)
            budget = min(
                n_inter + n_rem,
                int(arm.get("replay_epochs", A["replay_epochs"]) * cnt) // bs,
            )
            ni = int(round(budget * n_inter / max(1, n_inter + n_rem)))
            n_inter, n_rem = ni, budget - ni
            c.setdefault("replay", {})[str(k)] = dict(
                stored=cnt,
                batches=budget,
                per_window=round(budget * bs / cnt, 2) if cnt else 0.0,
            )
        plan[k] = (_spread(tb[k], n_inter), n_rem)
    tm = dict(text=0.0, dreams=0.0)
    nb = dict(text=0, dreams=0, rem=0)
    shrink = float(arm.get("shrink", 0.0))

    def rehearse(k):
        ta = now()
        if mode == "dreams":
            P, T_ = pools[k]
            idx = torch.randperm(P.size(0), generator=g)[:bs]
            x, t = P[idx], T_[idx]
            for tt in t.unique().tolist():
                m = t == tt
                if tt == 2:
                    learn(
                        experts[k],
                        x[m],
                        bs,
                        A["clip"],
                        mode="unlike",
                        unlike=A.get("unlike", 0.1),
                    )
                else:
                    learn(
                        experts[k],
                        x[m],
                        bs,
                        A["clip"],
                        original if tt == 1 else teachers[k],
                        A["targets"],
                        shrink=shrink,
                        skip=A["cue_len"] - 1 if tt == 3 else 0,
                    )
        elif mode == "replay":
            x = replay.sample(bs, k if arm["routed"] else None, L1, g)
            if x is not None:
                if arm["replay"] == "self":
                    learn(experts[k], x, bs, A["clip"], teachers[k], A["targets"])
                else:
                    learn(experts[k], x, bs, A["clip"])
        elif mode == "anchor":
            ii = own_idx[k][torch.randperm(own_idx[k].numel(), generator=g)[:bs]]
            learn(experts[k], day_tr[ii], bs, A["clip"], teachers[k], A["targets"])
        tm["dreams"] += now() - ta

    # the passes over tonight's text: each learner steps on full batches of its own windows, the learners in turn;
    # after a learner's text step comes one of its rehearsal steps, spread evenly over its text steps
    step = {k: 0 for k in learners}
    for p in range(passes):
        queues = {}
        for k in learners:
            o = own_idx[k][torch.randperm(own_idx[k].numel(), generator=g)]
            queues[k] = [o[i : i + bs] for i in range(0, o.numel(), bs)]
        for i in range(max(len(q) for q in queues.values())):
            for k in learners:
                if i >= len(queues[k]):
                    continue
                ii = queues[k][i]
                ta = now()
                learn(experts[k], day_tr[ii], ii.numel(), A["clip"])
                tm["text"] += now() - ta
                nb["text"] += 1
                step[k] += 1
                if step[k] in plan[k][0]:
                    rehearse(k)
                    nb["dreams"] += 1
    for k in learners:
        for _ in range(plan[k][1]):
            rehearse(k)
            nb["rem"] += 1
        experts[k].nights += 1
        experts[k].opt.zero_grad(set_to_none=True)
    c.update(
        text_batches=nb["text"],
        dream_batches=nb["dreams"],
        rem_batches=nb["rem"],
        t_text=round(tm["text"], 2),
        t_dreams=round(tm["dreams"], 2),
        passes=passes,
        share={str(k): round(v, 4) for k, v in share.items()},
    )
    # after the night: KL from bedtime for every learner, the adapters' norm, the stores
    t2 = now()
    c["kl_bed"] = {
        str(k): round(kl_from(teachers[k], experts[k], holds[k], bs), 6)
        for k in learners
    }
    c["lora_norm"] = {
        str(k): _r(experts[k].lora_norm(), 3)
        for k in learners
        if experts[k].lora is not None
    }
    pick = torch.randperm(day_tr.size(0), generator=g)[: A["admit"]]
    po = own_tr[pick]
    ce0 = torch.zeros(pick.numel())
    for k in po.unique().tolist():
        m = po == k
        ce0[m] = -token_lp(experts[k], day_tr[pick[m]], bs).mean(1)
    co = -token_lp(original, day_tr[pick], bs).mean(1)
    store.add(day_tr[pick], po.tolist(), dom, n, ce0.tolist(), co.tolist())
    if replay is not None:
        na = arm.get("replay_admit", A["replay_admit"])
        rp = torch.randperm(day_tr.size(0), generator=g)[
            : day_tr.size(0) if na == "all" else int(na)
        ]
        replay.add(day_tr[rp], own_tr[rp].tolist())
    c["t_after"] = round(now() - t2, 2)
    c["seconds"] = round(now() - t0, 2)
    if DEV == "cuda":
        c["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    del teachers
    return c


def _pct(d):
    t = sum(d.values())
    return (
        " ".join(
            f"{k} {100 * v / t:.0f}%"
            for k, v in sorted(d.items(), key=lambda kv: -kv[1])
            if v
        )
        if t
        else ""
    )


def night_windows(data, A, n):
    """Tonight's windows: for each domain in the night's spec, its share of A['day'] windows, taken from that domain's
    training stream after the windows its earlier nights used (so no window is seen twice)."""
    spec = spec_dict(A["schedule_of"][n])
    D = A["day"]
    parts = []
    for d, f in spec.items():
        used = sum(
            int(round(spec_dict(A["schedule_of"][m]).get(d, 0.0) * D))
            for m in range(1, n)
        )
        cnt = int(round(f * D))
        tr = data["train"][d]
        s0 = used % tr.size(0)
        w = tr[s0 : s0 + cnt]
        if (
            w.size(0) < cnt
        ):  # wrap (only if the stream has fewer windows than the schedule needs)
            w = torch.cat([w, tr[: cnt - w.size(0)]])
        parts.append(w)
    return torch.cat(parts)


def _evaluate_arm(arm, experts, original, data, A, samples):
    """The night's evaluation: (eval, eval_mix, drift, drift_mix). Routed arms already have GPT-2 among the experts."""
    if arm["routed"]:
        ev = evaluate(experts, data["val"], A["batch"])
        dr, _ = drift_kl(experts, original, samples, max(1, A["batch"] // 2))
        return ev, ev, dr, dr
    ev, evm = evaluate(experts, data["val"], A["batch"], original=original)
    dr, drm = drift_kl(
        experts, original, samples, max(1, A["batch"] // 2), with_original=True
    )
    return ev, evm, dr, drm


def run_arm(
    arm_name,
    seed,
    trunk,
    data,
    A,
    out_dir,
    log=print,
    ckpt_every=1,
    stop_after=None,
    arm=None,
    trace=None,
):
    """The whole stream for one (arm, seed), resumable. data: dict(train={dom: (N, T+1)}, val={key: (M, T+1)},
    samples=GPT-2's own samples, uni=unigram models or None). trace: a list for stage 0's checks of a day arm (see
    day_and_night)."""
    arm = dict(ARMS[arm_name]) if arm is None else arm
    if arm.get("day"):
        return run_day_arm(
            arm_name,
            seed,
            trunk,
            data,
            A,
            out_dir,
            log,
            ckpt_every,
            stop_after,
            arm,
            trace,
        )
    tag = f"{arm_name}_s{seed}"
    cp = os.path.join(out_dir, f"ckpt_{tag}.pt")
    _FROZEN_LP.clear()
    original = original_expert(trunk)
    store = Store(A["store"], A.get("protect", 2), A.get("cue_temp", 0.25))
    refs = Store(A.get("ref_store", A["store"]), fifo=True)
    replay = ReplayStore(replay_cap(arm, A), seed) if arm.get("replay") else None
    base_pool = None
    if (
        arm.get("writer") == "base"
    ):  # GPT-2's dreams, written once (the same for every resume of this seed)
        gb = torch.Generator(device=DEV).manual_seed(3_000_017 * (seed + 1))
        base_pool = write_dreams(
            original,
            A["base_pool"],
            A["dream_len"] + 1,
            A["burn"],
            A["vocab"],
            gb,
            A.get("gen_chunk", 512),
        )
    uni = data.get("uni")
    samples = data["samples"][: A["n_drift"]]
    last = len(A["schedule_of"]) - 1
    if ckpt_every and os.path.exists(cp):
        st = torch.load(cp, map_location="cpu", weights_only=False)
        experts = [
            original if e.get("frozen") else load_expert(trunk, arm, A, e)
            for e in st["experts"]
        ]
        born, recs = st["born"], st["records"]
        store.load(st["store"])
        refs.load(st["refs"])
        if replay is not None and st.get("replay") is not None:
            replay.load(st["replay"])
        log(f"  [{tag}] resumed from the checkpoint of night {recs[-1]['night']}")
    else:
        torch.manual_seed(seed)
        experts = [original] if arm["routed"] else [make_expert(trunk, arm, A, seed)]
        born = [0]
        ev, evm, _, _ = _evaluate_arm(arm, experts, original, data, A, samples[:1])
        recs = [
            dict(
                night=0,
                domain=None,
                kind=None,
                eval=ev,
                eval_mix=evm,
                drift=0.0,
                drift_mix=0.0,
                K=1,
            )
        ]
        log(
            f"  [{tag}] night  0: "
            + " ".join(f"{k} {v['ce']:.3f}" for k, v in ev.items())
        )
    for n in range(recs[-1]["night"] + 1, last + 1):
        spec, kind = A["schedule_of"][n], A["kind_of"][n]
        day = night_windows(data, A, n)
        c = night(
            experts,
            born,
            store,
            refs,
            replay,
            trunk,
            original,
            arm,
            A,
            day,
            spec,
            kind,
            n,
            seed,
            uni,
            base_pool,
        )
        te = now()
        ev, evm, dr, drm = _evaluate_arm(arm, experts, original, data, A, samples)
        c.update(
            eval=ev,
            drift=round(dr, 5),
            eval_mix=evm,
            drift_mix=round(drm, 5),
            t_eval=round(now() - te, 2),
        )
        recs.append(c)
        ds = c.get("dream_stats") or {}
        dsx = (
            " | dreams "
            + "; ".join(
                f"e{k}: H {v['entropy']:.2f} typ {v['typicality']:.2f} degen {100 * v['degenerate']:.0f}% blend {100 * v['blend']:.0f}%"
                for k, v in ds.items()
            )
            if ds
            else ""
        )
        rpx = (
            " | replay "
            + "; ".join(
                f"e{k}: {v['batches']} batches from {v['stored']} windows ({v['per_window']} each)"
                for k, v in c["replay"].items()
            )
            if c.get("replay")
            else ""
        )
        cux = (
            " | cues " + "; ".join(f"e{k}: {_pct(v)}" for k, v in c["cues"].items())
            if c.get("cues")
            else ""
        )
        g = A["general"]
        log(
            f"  [{tag}] night {n:2d} [{c['domain']} {kind}] "
            + " ".join(f"{k} {v['ce']:.3f}" for k, v in ev.items())
            + f" | drift {dr:.4f}"
            + (
                ""
                if arm["routed"]
                else f" | mixed: {g} {evm[g]['ce']:.3f} drift {drm:.4f}"
            )
            + f" | K {c['K']}"
            + (f" (bud from e{c['bud']['parent']})" if c.get("bud") else "")
            + f" | learners {c['learners']} lr {c['lr']}"
            + f" | KL bed {c['kl_bed']}"
            + (
                f" | fam {c['nov']['best_ratio']} ref {c['nov']['best_ratio_ref']}"
                if c["nov"]["best_ratio"] is not None
                or c["nov"]["best_ratio_ref"] is not None
                else ""
            )
            + dsx
            + rpx
            + cux
            + (f" | triage {c['triage']}" if c.get("triage") else "")
            + f" | {c['seconds'] + c['t_eval']:.0f}s"
        )
        if ckpt_every and n % ckpt_every == 0 and n < last:
            tmp = cp + ".tmp"
            torch.save(
                dict(
                    experts=[e.state() for e in experts],
                    born=born,
                    records=recs,
                    store=store.state(),
                    refs=refs.state(),
                    replay=replay.state() if replay is not None else None,
                ),
                tmp,
            )
            os.replace(tmp, cp)
        if stop_after is not None and n >= stop_after:
            raise KeyboardInterrupt(f"stopped after night {n} (test)")
    return recs


def finish_arm(out_dir, arm_name, seed):
    cp = os.path.join(out_dir, f"ckpt_{arm_name}_s{seed}.pt")
    if os.path.exists(cp):
        os.remove(cp)


def sweep_dreamless(trunk, data, A, grid, nights, out_dir, log=print, key=None):
    """The stage-0 sweep for the tuned dreamless expert (only when routed_nodream_tuned is run): routed, no dreams,
    over the first `nights` nights of the stream for each (lr_mult, passes) in grid; the setting with the lowest
    held-out CE on the first domain wins. Returns (best setting, table)."""
    key = key or spec_name(A["schedule_of"][1])
    A1 = dict(
        A,
        schedule_of=A["schedule_of"][: nights + 1],
        kind_of=A["kind_of"][: nights + 1],
    )
    rows = []
    for lr_mult, passes in grid:
        arm = dict(ARMS["routed_nodream"], lr_mult=lr_mult, passes=passes)
        r = run_arm(
            "routed_nodream",
            0,
            trunk,
            data,
            A1,
            out_dir,
            log=lambda s: None,
            ckpt_every=0,
            arm=arm,
        )
        ce = r[-1]["eval"][key]["ce"]
        rows.append(
            dict(
                lr_mult=lr_mult,
                passes=passes,
                ce=round(ce, 4),
                kl_bed=r[-1]["kl_bed"],
                seconds=round(r[-1]["seconds"], 1),
            )
        )
        log(
            f"    lr x{lr_mult} passes {passes}: {key} {ce:.3f} after {nights} nights ({r[-1]['seconds']:.0f}s a night)"
        )
        if DEV == "cuda":
            torch.cuda.empty_cache()
    best = min(rows, key=lambda d: d["ce"])
    return best, rows


# ----------------------------------------------------------------------------------------------- figure and reports
def _phases(A):
    """Contiguous phases of the stream: (name, first night, last night)."""
    so = A["schedule_of"]
    out = []
    for n in range(1, len(so)):
        nm = spec_name(so[n])
        if out and out[-1][0] == nm:
            out[-1] = (nm, out[-1][1], n)
        else:
            out.append((nm, n, n))
    return out


def _nights_of_kind(A, kind):
    return [n for n in range(1, len(A["kind_of"])) if A["kind_of"][n] == kind]


def _domains(A):
    """The plain domains in order of first appearance."""
    out = []
    for s in A["schedule_of"][1:]:
        for d in spec_dict(s):
            if d not in out:
                out.append(d)
    return out


def _end1(A):
    """For each plain domain, the last night of its first phase of its own (None if it never has one)."""
    out = {}
    for d in _domains(A):
        first = [en for nm, st, en in _phases(A) if nm == d]
        out[d] = first[0] if first else None
    return out


def _probes(A):
    """The held-out sets that are not stream domains, in the order general, second general, mixed."""
    doms = set(_domains(A))
    named = [
        k for k in (A.get("general"), A.get("general2"), A.get("mixed_probe")) if k
    ]
    rest = [k for k in A["eval_names"] if k not in doms and k not in named]
    return [k for k in named + rest if k in A["eval_names"]]


def _composition(results, arm, n, kind="free"):
    tot = {}
    for r in results[arm].values():
        if len(r) > n:
            for v in (r[n].get("dream_kinds") or {}).values():
                for cl, m in (v.get(kind) or {}).items():
                    tot[cl] = tot.get(cl, 0) + m
    return tot


def _cue_composition(results, arm, n):
    tot = {}
    for r in results[arm].values():
        if len(r) > n:
            for v in (r[n].get("cues") or {}).values():
                for d, m in v.items():
                    tot[d] = tot.get(d, 0) + m
    return tot


def _mean_curve(runs, f):
    import numpy as np

    n = min(len(r) for r in runs)
    v = np.array([[f(r[i]) for i in range(n)] for r in runs], float)
    return np.arange(n), np.nanmean(v, 0)


def _runs(results, a, last):
    return [r for r in results[a].values() if len(r) == last + 1]


def _learn_keep(runs, A):
    """Per run: (learned, end, own CE on each probe at the end, drift): learned is the mean over the plain domains of CE
    at the end of each one's first phase, end the same at the end of the stream. 'Own' is the learner alone for
    single-learner arms (the routed arms' system always includes GPT-2)."""
    e1 = {d: n for d, n in _end1(A).items() if n}
    out = []
    for r in runs:
        lrn = sum(r[n]["eval"][d]["ce"] for d, n in e1.items()) / len(e1)
        end = sum(r[-1]["eval"][d]["ce"] for d in e1) / len(e1)
        pr = {p: r[-1]["eval"][p]["ce"] for p in _probes(A) if p in r[-1]["eval"]}
        out.append((lrn, end, pr, r[-1].get("drift", 0.0)))
    return out


def plot(results, A, path=None, title=""):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    import numpy as np
    import warnings

    warnings.simplefilter("ignore", RuntimeWarning)
    doms = [d for d in _domains(A) if d in A["eval_names"]]
    probes = _probes(A)
    arms = list(results)
    last = len(A["schedule_of"]) - 1
    marks = [st - 0.5 for d, st, en in _phases(A)[1:]]
    fig, ax = plt.subplots(4, 4, figsize=(26, 21))
    curve_panels = {}
    for pi, k in enumerate(doms[:5] + probes[:3]):
        curve_panels[k] = ax[pi // 4, pi % 4]
    for pi in range(len(curve_panels), 8):
        ax[pi // 4, pi % 4].axis("off")
    for a in arms:
        runs = list(results[a].values())
        col, ls = STYLE.get(a, ("#555555", "-"))
        for k, axx in curve_panels.items():
            mixed = k in probes
            x, y = _mean_curve(
                runs,
                lambda r: r.get("eval_mix", r["eval"])[k]["ce"]
                if mixed
                else r["eval"][k]["ce"],
            )
            axx.plot(x, y, color=col, ls=ls, lw=1.8, label=a)
        x, y = _mean_curve(runs, lambda r: r.get("drift", 0))
        ax[2, 0].plot(x, y, color=col, ls=ls, lw=1.8, label=a)
        x, y = _mean_curve(
            runs,
            lambda r: np.nan
            if not r.get("kl_bed")
            else np.mean(list(r["kl_bed"].values())),
        )
        if np.isfinite(y).any():
            ax[2, 3].plot(x, y, color=col, ls=ls, lw=1.8, label=a)
        x, y = _mean_curve(
            runs,
            lambda r: np.nan
            if r.get("night", 0) == 0
            else r.get("dream_batches", 0) + r.get("rem_batches", 0),
        )
        ax[3, 3].plot(x, y, color=col, ls=ls, lw=1.8, label=a)
    for k, axx in curve_panels.items():
        axx.set_title(
            f"{A['eval_names'][k]}"
            + (
                ",\nwith GPT-2 in the mixture"
                if k in probes
                else ": cross-entropy (nats per token)"
            ),
            fontsize=10,
        )
    if doms:
        curve_panels[doms[0]].legend(fontsize=6, ncol=2)
    ax[2, 0].set_title(
        "Drift from GPT-2 (learner alone): KL per token on GPT-2's own samples"
    )
    ax[2, 3].set_title(
        "KL from the bedtime self after the night\n(on its own dreams; mean over learners)",
        fontsize=10,
    )
    ax[3, 3].set_title(
        "Rehearsal steps a night (dreams, replay or anchor, all learners)"
    )
    for axx in list(curve_panels.values()) + [ax[2, 0], ax[2, 3], ax[3, 3]]:
        for m in marks:
            axx.axvline(m, color="#999999", lw=0.8, ls=":")
        axx.set_xlabel("night")
        axx.xaxis.set_major_locator(MaxNLocator(integer=True))
    # the frontier panels: learning against keeping (domains), and against general English (the learner alone)
    g = A.get("general")
    gpt2_g = None
    for a in arms:
        runs = _runs(results, a, last)
        if not runs:
            continue
        lk = _learn_keep(runs, A)
        lrn = float(np.mean([v[0] for v in lk]))
        end = float(np.mean([v[1] for v in lk]))
        gen = float(np.mean([v[2].get(g, np.nan) for v in lk]))
        gpt2_g = (
            runs[0][0]["eval"][g]["experts"][0] if (g and gpt2_g is None) else gpt2_g
        )
        col, ls = STYLE.get(a, ("#555555", "-"))
        mk = (
            "o"
            if ARMS.get(a, {}).get("dreams")
            else ("s" if not ARMS.get(a, {}).get("replay") else "D")
        )
        for axx, yv in ((ax[2, 1], end), (ax[2, 2], gen)):
            axx.scatter(
                [lrn],
                [yv],
                color=col,
                marker=mk,
                s=60,
                zorder=3,
                edgecolor="#333333",
                linewidth=0.6,
            )
            axx.annotate(
                a, (lrn, yv), fontsize=6, xytext=(4, 3), textcoords="offset points"
            )
    for name, series in FRONTIER.items():
        pts = []
        for a in series:
            runs = _runs(results, a, last) if a in results else []
            if runs:
                lk = _learn_keep(runs, A)
                pts.append(
                    (
                        float(np.mean([v[0] for v in lk])),
                        float(np.mean([v[1] for v in lk])),
                        float(np.mean([v[2].get(g, np.nan) for v in lk])),
                    )
                )
        if len(pts) >= 2:
            col = "#e07b28" if name == "dreams" else "#8c8c8c"
            ax[2, 1].plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                color=col,
                lw=1.2,
                ls="-" if name == "dreams" else ":",
                zorder=2,
                label=f"fine-tune, {name.replace('_', ' ')}: lr 1e-5, 3e-5, 1e-4",
            )
            ax[2, 2].plot(
                [p[0] for p in pts],
                [p[2] for p in pts],
                color=col,
                lw=1.2,
                ls="-" if name == "dreams" else ":",
                zorder=2,
            )
    lo, hi = ax[2, 1].get_xlim()
    ax[2, 1].plot([lo, hi], [lo, hi], color="#bbbbbb", lw=0.8, ls="--", zorder=1)
    ax[2, 1].set_xlabel("learned: mean CE at the end of each domain's first phase")
    ax[2, 1].set_ylabel("end: mean CE at the end of the stream")
    ax[2, 1].set_title(
        "Learning against keeping (dashed: nothing lost net)\ncircles: dreams; squares: none; diamonds: replay",
        fontsize=10,
    )
    ax[2, 1].legend(fontsize=7, loc="upper left")
    if gpt2_g is not None:
        ax[2, 2].axhline(gpt2_g, color="#222222", lw=0.8, ls="--")
    ax[2, 2].set_xlabel("learned: as on the left")
    ax[2, 2].set_ylabel(f"{g} at the end, learner alone")
    ax[2, 2].set_title(
        f"Learning against general English ({A['eval_names'].get(g, g)})\nkept by the learner itself (GPT-2: dashed)",
        fontsize=10,
    )
    # dream composition: the first two dreaming arms of these, and what the cues were about
    show = [
        a
        for a in ("finetune_free", "finetune_cued", "shared_r256", "routed_free")
        if a in results
        and any(x.get("dream_kinds") for r in results[a].values() for x in r[1:])
    ][:2]
    names = sorted(
        set(
            cl
            for a in show
            for r in results[a].values()
            for x in r[1:]
            for v in (x.get("dream_kinds") or {}).values()
            for kk in ("free", "cued")
            for cl in (v.get(kk) or {})
        )
    )
    names = (["general"] if "general" in names else []) + [
        nm for nm in names if nm != "general"
    ]
    cols = class_colors(names)
    for pi, a in enumerate(show):
        axx = ax[3, pi]
        n = min(len(r) for r in results[a].values())
        fr = np.zeros((len(names), n))
        for i in range(1, n):
            d = _composition(results, a, i, "free")
            for kk, v in _composition(results, a, i, "cued").items():
                d[kk] = d.get(kk, 0) + v
            t = sum(d.values())
            if t:
                fr[:, i] = [d.get(nm, 0) / t for nm in names]
        axx.stackplot(
            range(1, n),
            fr[:, 1:],
            labels=names,
            colors=[cols[nm] for nm in names],
            alpha=0.9,
        )
        cue = [(i, _cue_composition(results, a, i)) for i in range(1, n)]
        if any(v for _, v in cue):
            for dname in [d for d in doms if any(v.get(d) for _, v in cue)]:
                yy = [v.get(dname, 0) / max(1, sum(v.values())) for _, v in cue]
                axx.plot(
                    range(1, n), yy, color=cols.get(dname, "#000000"), lw=1.2, ls="--"
                )
            axx.set_title(
                f"{a}: what its dreams are about (fraction)\ndashed: share of the cues taken from each domain",
                fontsize=10,
            )
        else:
            axx.set_title(f"{a}: what its dreams are about (fraction)")
        for m in marks:
            axx.axvline(m, color="#333333", lw=0.8, ls=":")
        axx.set_ylim(0, 1)
        axx.set_xlabel("night")
        axx.xaxis.set_major_locator(MaxNLocator(integer=True))
        axx.legend(fontsize=7, loc="upper left")
    for pi in range(len(show), 2):
        ax[3, pi].axis("off")
    parts = ("t_bed", "t_gen", "t_text", "t_dreams", "t_after", "t_eval")
    pnames = (
        "bedtime",
        "making dreams",
        "learning text",
        "learning dreams, replay or anchor",
        "after",
        "evaluation",
    )
    pcols = ("#6c8ebf", "#e3a857", "#7fb77e", "#d97b6c", "#a58cc7", "#9aa0a6")
    bottom = np.zeros(len(arms))
    for p, nm, cc in zip(parts, pnames, pcols):
        v = np.array(
            [
                np.mean(
                    [x.get(p, 0) for r in results[a].values() for x in r[1:]] or [0]
                )
                for a in arms
            ]
        )
        ax[3, 2].bar(
            range(len(arms)),
            v,
            bottom=bottom,
            label=nm,
            color=cc,
            edgecolor="white",
            linewidth=0.8,
        )
        bottom += v
    ax[3, 2].set_xticks(range(len(arms)))
    ax[3, 2].set_xticklabels(arms, rotation=45, ha="right", fontsize=7)
    ax[3, 2].set_title("Seconds a night by part (mean)")
    ax[3, 2].legend(fontsize=7)
    fig.suptitle(
        title or "Run 25: what the dreaming learner needs, on GPT-2", fontsize=15
    )
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    if path:
        fig.savefig(path, dpi=80)
    return fig


def summary(results, A):
    """The main table: for each plain domain, CE at the end of its first phase, at the last night before its first
    return (if it returns) and what was lost between, and at the end of the stream; the probes at the end (learner
    alone / with GPT-2 mixed in); drift; mean seconds a night; mean KL from bedtime."""
    import numpy as np

    doms = _domains(A)
    ph = _phases(A)
    so = A["schedule_of"]
    last = len(so) - 1
    probes = _probes(A)
    end1, before_ret = {}, {}
    for d in doms:
        first = [en for nm, st, en in ph if nm == d]
        end1[d] = first[0] if first else None
        later = [
            n
            for n in range(1, last + 1)
            if d in spec_dict(so[n]) and end1[d] is not None and n > end1[d]
        ]
        before_ret[d] = later[0] - 1 if later else None
    lines = [
        "Cross-entropy (nats per token) of the system, mean over seeds. For each domain: CE at the end of its first "
        "phase, at the night before it first comes back (any form), lost = the difference, and at the end of the stream"
        f" (night {last}). Probes at the end: learner alone / with GPT-2 in the mixture (routed arms already have it): "
        + ", ".join(f"{p} = {A['eval_names'].get(p, p)}" for p in probes)
        + "."
        " Drift: KL per token from GPT-2 on its own samples (learner alone / mixed). KL bed: mean KL from the bedtime"
        " self after a night, over learners and nights. ln K / T for K experts on 256-token windows: K=2 0.0027, K=3 0.0043, K=4 0.0054, K=5 0.0063.",
        f"{'arm':21s} "
        + " ".join(
            f"{d[:6]:>6s}@{end1[d]:<2d} {('@' + str(before_ret[d])) if before_ret[d] else '-':>9s} {'lost':>6s} {d[:6]:>6s}@{last:<2d}"
            for d in doms
            if end1[d]
        )
        + "".join(f" {p[:5]:>5s}@{last:<2d}     " for p in probes)
        + " drift  mix-drift  KL-bed s/night seeds",
    ]
    for a in results:
        runs = _runs(results, a, last)
        if not runs:
            continue

        def m(n, k, key="eval"):
            return float(np.mean([r[n].get(key, r[n]["eval"])[k]["ce"] for r in runs]))

        row = f"{a:21s} "
        for d in doms:
            if not end1[d]:
                continue
            e1 = m(end1[d], d)
            if before_ret[d]:
                br = m(before_ret[d], d)
                row += f"{e1:9.3f} {br:9.3f} {br - e1:+6.3f} {m(last, d):9.3f} "
            else:
                row += f"{e1:9.3f} {'':9s} {'':6s} {m(last, d):9.3f} "
        for p in probes:
            row += (
                f" {m(last, p):6.3f}/{m(last, p, 'eval_mix'):5.3f}"
                if p in runs[0][-1]["eval"]
                else "      -     "
            )
        klb = float(
            np.mean(
                [
                    np.mean(list(x["kl_bed"].values()))
                    for r in runs
                    for x in r[1:]
                    if x.get("kl_bed")
                ]
                or [np.nan]
            )
        )
        sec = float(
            np.mean([x["seconds"] + x.get("t_eval", 0) for r in runs for x in r[1:]])
        )
        row += (
            f" {np.mean([r[-1]['drift'] for r in runs]):6.4f} {np.mean([r[-1].get('drift_mix', r[-1]['drift']) for r in runs]):9.4f}"
            f" {klb:7.4f} {sec:7.1f} {len(runs):5d}"
        )
        lines.append(row)
    return "\n".join(lines)


def frontier_report(results, A):
    """Learning against keeping for every arm (the numbers behind the frontier panels), mean (sd) over seeds."""
    import numpy as np

    last = len(A["schedule_of"]) - 1
    probes = _probes(A)
    lines = [
        "Learning against keeping, mean (sd over seeds). learned: mean over the domains of CE at the end of each one's"
        " first phase; end: the same at the end of the stream; end - learned: lost, net of relearning on returns;"
        " then the learner's own CE at the end on the probes (alone, without GPT-2; routed arms always include it)"
        " and its drift from GPT-2.",
        f"{'arm':21s} {'lr':>7s} {'learned':>14s} {'end':>14s} {'end-learned':>14s} "
        + " ".join(f"{p:>14s}" for p in probes)
        + f" {'drift':>14s}",
    ]

    def f(v):
        v = [x for x in v if x is not None and np.isfinite(x)]
        if not v:
            return f"{'-':>14s}"
        return f"{np.mean(v):7.3f} ({np.std(v, ddof=1) if len(v) > 1 else 0.0:.3f})"

    for a in results:
        runs = _runs(results, a, last)
        if not runs:
            continue
        lk = _learn_keep(runs, A)
        arm = ARMS.get(a, {})
        lr = f"{arm_lr(arm, A):.0e}" if arm else "-"
        lines.append(
            f"{a:21s} {lr:>7s} {f([v[0] for v in lk])} {f([v[1] for v in lk])} {f([v[1] - v[0] for v in lk])} "
            + " ".join(f([v[2].get(p) for v in lk]) for p in probes)
            + f" {f([v[3] for v in lk])}"
        )
    return "\n".join(lines)


def kind_report(results, A):
    """What happened to the domains an existing learner was retrained on. For each return, near and mixed phase: the
    CE of the domains involved at the night before the phase, at its end, and the change."""
    import numpy as np

    so, ko = A["schedule_of"], A["kind_of"]
    last = len(so) - 1
    phases = []
    n = 1
    while n <= last:
        m = n
        while (
            m + 1 <= last
            and ko[m + 1] == ko[n]
            and not (ko[n] == "return" and spec_name(so[m + 1]) != spec_name(so[m]))
        ):
            m += 1
        if ko[n] in ("return", "near", "mixed"):
            phases.append((ko[n], n, m))
        n = m + 1
    lines = [
        "Phases that retrain an existing expert (routed arms) or the one learner (others): CE of each domain at the"
        " night before the phase -> at its end (change), mean over seeds. 'near' = German sliding into Dutch with"
        " no new expert; a learner that keeps what it has should hold German while taking Dutch."
    ]
    for kind, st, en in phases:
        watch = sorted(set(d for n in range(st, en + 1) for d in spec_dict(so[n])))
        lines.append(
            f"  {kind} nights {st}-{en} [{', '.join(spec_name(so[n]) for n in range(st, en + 1) if n == st or spec_name(so[n]) != spec_name(so[n - 1]))}]:"
        )
        for a in results:
            runs = _runs(results, a, last)
            if not runs:
                continue
            parts = []
            for d in watch:
                b = float(np.mean([r[st - 1]["eval"][d]["ce"] for r in runs]))
                e = float(np.mean([r[en]["eval"][d]["ce"] for r in runs]))
                parts.append(f"{d} {b:.3f} -> {e:.3f} ({e - b:+.3f})")
            if ARMS.get(a, {}).get("routed"):
                lr = sorted(
                    set(
                        k
                        for r in runs
                        for n in range(st, en + 1)
                        for k in r[n]["learners"]
                    )
                )
                buds = [
                    (r[n]["night"], r[n]["bud"]["parent"])
                    for r in runs
                    for n in range(st, en + 1)
                    if r[n].get("bud")
                ]
                parts.append(f"learners {lr}" + (f" buds {buds}" if buds else ""))
            lines.append(f"    {a:21s} " + "; ".join(parts))
    return "\n".join(lines)


def _auc(pos, neg):
    if not pos or not neg:
        return None
    wins = sum((p < q) + 0.5 * (p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


def familiarity_report(results, A):
    """Both familiarity signals against the schedule, mean over seeds: on the nights a new domain starts (should be
    low), the lowest and median value on the other nights from night 2 on, the AUC (a new-domain night scoring below
    another night counts as a win), and the values on the near nights."""
    import numpy as np

    sw = set(n for n in range(2, len(A["kind_of"])) if is_switch(A, n))
    near = _nights_of_kind(A, "near")
    lines = [
        "Familiarity signals (best learnable expert's gain over GPT-2 on tonight's text as a fraction of its gain on"
        " its own stored episodes [old], or on reference windows it never trained on [ref]), mean over seeds: on the"
        " nights a new domain starts; the lowest and median value on the other nights; AUC; the near nights."
    ]
    for a, seeds in results.items():
        for key, tag in (("best_ratio", "old"), ("best_ratio_ref", "ref")):
            ons, mins, meds, aucs, nears = [], [], [], [], []
            for s, r in sorted(seeds.items()):
                fam = {x["night"]: x["nov"].get(key) for x in r[1:] if x.get("nov")}
                onv = [fam.get(n) for n in sorted(sw)]
                off = [
                    v for n, v in fam.items() if n not in sw and n > 1 and v is not None
                ]
                ons.append(onv)
                if off:
                    mins.append(min(off))
                    meds.append(float(np.median(off)))
                a_ = _auc([v for v in onv if v is not None], off)
                if a_ is not None:
                    aucs.append(a_)
                nears.append([fam.get(n) for n in near])

            def mean_list(rows):
                out = []
                for col in zip(*rows):
                    v = [x for x in col if x is not None]
                    out.append(round(float(np.mean(v)), 3) if v else None)
                return out

            lines.append(
                f"  {a:21s} [{tag}] new-domain nights {list(zip(sorted(sw), mean_list(ons)))}; other nights min "
                f"{np.mean(mins) if mins else float('nan'):.2f} median {np.mean(meds) if meds else float('nan'):.2f}; "
                f"AUC {np.mean(aucs) if aucs else float('nan'):.3f}; near nights {mean_list(nears)}"
            )
    return "\n".join(lines)


def position_report(results, A, keys=None):
    """CE by token position at the end of the stream, system and GPT-2, mean over seeds, on a few held-out sets."""
    import numpy as np

    last = len(A["schedule_of"]) - 1
    keys = keys or [
        k
        for k in (A.get("general"), A.get("general2"), "code", "german")
        if k and k in A["eval_names"]
    ]
    labels = [f"{a}-{min(b, A.get('T', 256))}" for a, b in POS_BUCKETS]
    lines = [
        "CE by token position at the end of the stream (single-learner arms with GPT-2 mixed in; a Bayesian mixture"
        f" pays for its routing on a window's first tokens): buckets {labels}; the system, and in brackets GPT-2 alone."
    ]
    for k in keys:
        lines.append(f"  {A['eval_names'][k]}:")
        for a in results:
            runs = _runs(results, a, last)
            if not runs or k not in runs[0][-1]["eval"]:
                continue
            pos = np.mean(
                [r[-1].get("eval_mix", r[-1]["eval"])[k]["pos"] for r in runs], 0
            )
            gp = runs[0][0]["eval"][k]["pos_experts"][0]
            lines.append(
                f"    {a:21s} "
                + " ".join(f"{v:.3f}" for v in pos)
                + "   [GPT-2 "
                + " ".join(f"{v:.3f}" for v in gp)
                + "]"
            )
    return "\n".join(lines)


def dream_economy_report(results, A):
    """Dreams per night, their quality, what triage, selection, replay and cueing did, and the time."""
    import numpy as np

    last = len(A["schedule_of"]) - 1
    lines = [
        "Rehearsal economy: mean over nights and seeds of the dreams' entropy, typicality, distinct-token share, blend"
        " and degenerate shares (before triage or selection), what triage and selection did, replay (windows stored,"
        " batches a night, presentations per stored window), cues by domain, seconds for dreams or replay"
        " (writing + learning) of all seconds, rehearsal steps a night, KL from bedtime."
    ]
    for a in results:
        runs = _runs(results, a, last)
        if not runs:
            continue
        xs = [x for r in runs for x in r[1:]]
        ds = [v for x in xs for v in (x.get("dream_stats") or {}).values()]
        row = f"  {a:21s} "
        if ds:
            row += (
                f"H {np.mean([v['entropy'] for v in ds]):.2f} typ {np.mean([v['typicality'] for v in ds]):.2f} "
                f"uniq {np.mean([v['unique'] for v in ds]):.2f} blend {100 * np.mean([v['blend'] for v in ds]):.0f}% "
                f"degen {100 * np.mean([v['degenerate'] for v in ds]):.0f}% | "
            )
        tr = [v for x in xs for v in (x.get("triage") or {}).values()]
        if tr:
            row += f"triage dropped {np.mean([v['dropped'] for v in tr]):.0f} unlearned {np.mean([v['unlearned'] for v in tr]):.0f} distilled {np.mean([v['distilled'] for v in tr]):.0f} | "
        se = [v for x in xs for v in (x.get("select") or {}).values()]
        if se:
            row += f"kept {np.mean([v['kept'] for v in se]):.0f} of {np.mean([v['of'] for v in se]):.0f} (typ {np.mean([v['typicality_kept'] for v in se]):.2f}) | "
        rp = [v for x in xs for v in (x.get("replay") or {}).values()]
        if rp:
            row += (
                f"replay {np.mean([v['stored'] for v in rp]):.0f} windows stored, {np.mean([v['batches'] for v in rp]):.0f} batches, "
                f"{np.mean([v['per_window'] for v in rp]):.2f} presentations each | "
            )
        cu = {}
        for x in xs:
            for v in (x.get("cues") or {}).values():
                for d, m in v.items():
                    cu[d] = cu.get(d, 0) + m
        if cu:
            row += f"cues {_pct(cu)} | "
        kl = [np.mean(list(x["kl_bed"].values())) for x in xs if x.get("kl_bed")]
        row += (
            f"rehearsal s {np.mean([x.get('t_gen', 0) + x.get('t_dreams', 0) for x in xs]):.1f} of {np.mean([x['seconds'] for x in xs]):.1f}, "
            f"{np.mean([x.get('dream_batches', 0) + x.get('rem_batches', 0) for x in xs]):.0f} steps | KL bed {np.mean(kl) if kl else float('nan'):.4f}"
        )
        lines.append(row)
    return "\n".join(lines)


def dream_report(results, A):
    """What the dreams are about at the start and end of each phase (seeds and dreamers pooled), and for cued arms what
    the cues were taken from."""
    nights = sorted(set(n for d, st, en in _phases(A) for n in (st, en)))
    lines = [
        "What the dreams are about (each classified by unigram models of the domains), pooled over seeds and dreamers;"
        " for cued arms, the domains of the episodes the cues came from:"
    ]
    for a in results:
        if not any(x.get("dream_kinds") for r in results[a].values() for x in r[1:]):
            continue
        for kind in ("free", "cued", "base"):
            parts = [
                f"n{n}: {_pct(_composition(results, a, n, kind))}"
                for n in nights
                if _composition(results, a, n, kind)
            ]
            if parts:
                lines.append(f"  {a:21s} {kind:5s} " + " | ".join(parts))
        parts = [
            f"n{n}: {_pct(_cue_composition(results, a, n))}"
            for n in nights
            if _cue_composition(results, a, n)
        ]
        if parts:
            lines.append(f"  {a:21s} cues  " + " | ".join(parts))
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------- run 25's questions
def arm_weights(arm, trunk, A):
    """Weights one learner of the arm trains: all of GPT-2 (full), its upper blocks and final layer norm (upper), or
    one adapter (lora)."""
    if arm["kind"] == "upper" or arm.get("day") in (
        "cap",
        "fast",
    ):  # day arms: the weights that learn by day
        cut = arm_cut(arm, trunk)
        return sum(
            p.numel() for b in list(trunk.h)[cut:] for p in b.parameters()
        ) + sum(p.numel() for p in trunk.ln_f.parameters())
    if arm["kind"] == "full":
        return sum(p.numel() for p in trunk.parameters())
    if not hasattr(trunk, "_lora_layers"):
        wrap_lora(trunk)
    r = arm_rank(arm, A)
    return sum(
        din * r + r * dout for din, dout in (_dims(w.base) for w in trunk._lora_layers)
    )


QUESTIONS = [
    (
        "Adapter step size: one LoRA adapter learning everything, with dreams (run 24's rate was 4e-4)",
        [
            "shared_r64_lr1e4",
            "shared_r64_lr2e4",
            "shared_r64",
            "shared_r256",
            "finetune_free",
        ],
    ),
    (
        "Capacity per routed expert: rank-64 LoRA, rank-256 LoRA, copies of the upper half, full copies",
        ["routed_free", "routed_r256", "routed_upper", "routed_full", "finetune_free"],
    ),
    (
        "Freezing GPT-2's lower half with one learner",
        ["finetune_free", "finetune_upper", "finetune_nodream"],
    ),
    (
        "What the bedtime self is asked about: its own dreams, GPT-2's dreams, stored windows, tonight's text, cued dreams; or nothing",
        [
            "finetune_free",
            "finetune_basedreams",
            "finetune_replay_self",
            "finetune_kltext",
            "finetune_cued",
            "finetune_nodream",
        ],
    ),
    (
        "Replay with real next tokens (references): a 4096-window sample at up to 3 a night; everything at up to 1 a night",
        [
            "finetune_replay",
            "finetune_replay_all",
            "finetune_replay_self",
            "finetune_nodream",
            "finetune_free",
        ],
    ),
    (
        "Steps a night: no dreams with three passes and with ten, against dreams",
        ["finetune_nodream", "finetune_nodream_steps", "finetune_free"],
    ),
    (
        "Learning rate: dreams and none at 1e-5, 3e-5 and 1e-4",
        [
            "finetune_free_lo",
            "finetune_free",
            "finetune_free_hi",
            "finetune_nodream_lo",
            "finetune_nodream",
            "finetune_nodream_hi",
        ],
    ),
]


def arm_stats(runs, A):
    """Per-run numbers for the question tables: learned, lost (end - learned), end, the general probes alone, drift,
    each domain's own loss (end minus the end of its first phase), KL from bedtime, steps and seconds a night, peak
    memory, experts at the end, and for replay arms the passes over the store."""
    import numpy as np

    lk = _learn_keep(runs, A)
    e1 = {d: n for d, n in _end1(A).items() if n}
    g, g2 = A.get("general"), A.get("general2")
    out = dict(
        n=len(runs),
        learned=[v[0] for v in lk],
        lost=[v[1] - v[0] for v in lk],
        end=[v[1] for v in lk],
        gen=[v[2].get(g) for v in lk],
        gen2=[v[2].get(g2) for v in lk],
        drift=[v[3] for v in lk],
    )
    out["dom_lost"] = {
        d: [r[-1]["eval"][d]["ce"] - r[n]["eval"][d]["ce"] for r in runs]
        for d, n in e1.items()
    }
    xs = [x for r in runs for x in r[1:]]
    kl = [np.mean(list(x["kl_bed"].values())) for x in xs if x.get("kl_bed")]
    out["kl_bed"] = float(np.mean(kl)) if kl else None
    out["steps"] = float(
        np.mean(
            [
                x.get("text_batches", 0)
                + x.get("dream_batches", 0)
                + x.get("rem_batches", 0)
                for x in xs
            ]
        )
    )
    out["sec"] = float(np.mean([x["seconds"] + x.get("t_eval", 0) for x in xs]))
    out["peak"] = max([x.get("peak_mem_gb", 0) or 0 for x in xs] or [0])
    out["K"] = float(np.mean([r[-1].get("K", 1) for r in runs]))
    passes, per = [], []
    for r in runs:
        rp = [v for x in r[1:] for v in (x.get("replay") or {}).values()]
        if rp:
            crops = sum(v["batches"] for v in rp) * A["batch"]
            mx = max(v["stored"] for v in rp)
            passes.append(crops * A["dream_len"] / max(1, mx * A["T"]))
            per.append(crops / max(1, mx))
    out["replay_passes"] = float(np.mean(passes)) if passes else None
    out["replay_per_window"] = float(np.mean(per)) if per else None
    return out


def _ms(v, w=7, sd=True):
    import numpy as np

    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return f"{'-':>{w + (8 if sd else 0)}s}"
    s = f"{np.mean(v):{w}.3f}"
    if sd:
        s += f" ({np.std(v, ddof=1) if len(v) > 1 else 0.0:.3f})"
    return s


def questions_report(results, A, weights=None, questions=None, intro=None):
    """Run 25's questions, one table each: for every arm in the question, mean (sd over seeds) of learned and lost,
    then the end, the general probes kept by the learner alone, drift, the loss on the two domains that are most at
    risk (Dutch, learned in a slide out of German, and French, learned in one night), KL from bedtime, steps and seconds
    a night, peak memory, experts at the end, weights each learner trains, and for replay arms the passes over the store."""
    import numpy as np

    last = len(A["schedule_of"]) - 1
    g, g2 = A.get("general"), A.get("general2")
    risk = [d for d in ("dutch", "french") if d in _end1(A) and _end1(A)[d]]
    head = (
        f"  {'arm':23s} {'seeds':>5s} {'learned (sd)':>15s} {'lost (sd)':>15s} {'end':>7s} {(g or '-')[:7]:>7s} {(g2 or '-')[:7]:>7s}"
        f" {'drift':>6s} "
        + " ".join(f"{d[:6] + ' lost':>11s}" for d in risk)
        + f" {'KL-bed':>7s} {'steps':>6s} {'s/night':>7s} {'GB':>5s} {'K':>4s} {'weights':>8s}  other"
    )
    lines = [
        (intro or "Run 25's questions.")
        + " learned: mean over the domains of CE at the end of each one's first phase; lost: the same"
        " at the end of the stream minus learned (net of relearning on returns); end: the mean at the end. "
        f"{g} and {g2}: general English kept by the learner alone (routed arms always include GPT-2). Dutch and "
        "French lost: each one's CE at the end minus at the end of its first phase. weights: weights each learner"
        " trains. Means (sd) over the seeds finished; a question's rows appear as their arms finish."
    ]
    for title, arms in questions or QUESTIONS:
        rows = []
        for a in arms:
            runs = _runs(results, a, last) if a in results else []
            if not runs:
                continue
            s = arm_stats(runs, A)
            w = (weights or {}).get(a)
            other = []
            if s["replay_passes"] is not None:
                other.append(
                    f"replay {s['replay_passes']:.1f} passes over the store, {s['replay_per_window']:.1f} crops per stored window"
                )
            rows.append(
                f"  {a:23s} {s['n']:5d} {_ms(s['learned'])} {_ms(s['lost'])} {_ms(s['end'], sd=False)} "
                f"{_ms(s['gen'], sd=False)} {_ms(s['gen2'], sd=False)} {np.mean(s['drift']):6.3f} "
                + " ".join(f"{_ms(s['dom_lost'][d], w=11, sd=False)}" for d in risk)
                + f" {s['kl_bed'] if s['kl_bed'] is not None else float('nan'):7.4f} {s['steps']:6.0f} {s['sec']:7.1f}"
                f" {s['peak']:5.1f} {s['K']:4.1f} {(('%.1fM' % (w / 1e6)) if w and w >= 1e5 else (('%.0fk' % (w / 1e3)) if w else '-')):>8s}  "
                + "; ".join(other)
            )
        if rows:
            lines += ["", title, head] + rows
    return "\n".join(lines)


def questions_plot(results, A, path=None, title=""):
    """One panel per question: learned (x) against lost (y), mean and sd over seeds, each point labelled with the
    learner's own general-English CE at the end; the last panel: lost against general English for every arm."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import textwrap

    last = len(A["schedule_of"]) - 1
    g = A.get("general")
    fig, ax = plt.subplots(2, 4, figsize=(26, 12))
    gpt2_g = None
    for qi, (qt, arms) in enumerate(QUESTIONS[:7]):
        axx = ax[qi // 4, qi % 4]
        for a in arms:
            runs = _runs(results, a, last) if a in results else []
            if not runs:
                continue
            s = arm_stats(runs, A)
            col, ls = STYLE.get(a, ("#555555", "-"))
            mk = (
                "o"
                if ARMS.get(a, {}).get("dreams")
                else ("s" if not ARMS.get(a, {}).get("replay") else "D")
            )
            x, y = float(np.mean(s["learned"])), float(np.mean(s["lost"]))
            xe = float(np.std(s["learned"], ddof=1)) if len(runs) > 1 else 0.0
            ye = float(np.std(s["lost"], ddof=1)) if len(runs) > 1 else 0.0
            axx.errorbar(
                [x],
                [y],
                xerr=[xe],
                yerr=[ye],
                fmt=mk,
                color=col,
                ms=8,
                mec="#333333",
                mew=0.6,
                capsize=3,
            )
            gv = [v for v in s["gen"] if v is not None]
            axx.annotate(
                f"{a} ({len(runs)})" + (f"\n{g} {np.mean(gv):.3f}" if gv else ""),
                (x, y),
                fontsize=7,
                xytext=(5, 4),
                textcoords="offset points",
            )
        axx.axhline(0.0, color="#bbbbbb", lw=0.8, ls="--")
        axx.set_title("\n".join(textwrap.wrap(qt, 70)), fontsize=9)
        axx.set_xlabel("learned: mean CE at the end of each domain's first phase")
        axx.set_ylabel("lost: end minus learned")
    axx = ax[1, 3]
    for a in results:
        runs = _runs(results, a, last)
        if not runs:
            continue
        s = arm_stats(runs, A)
        gv = [v for v in s["gen"] if v is not None]
        if not gv:
            continue
        gpt2_g = runs[0][0]["eval"][g]["experts"][0] if gpt2_g is None else gpt2_g
        col, ls = STYLE.get(a, ("#555555", "-"))
        mk = (
            "o"
            if ARMS.get(a, {}).get("dreams")
            else ("s" if not ARMS.get(a, {}).get("replay") else "D")
        )
        axx.scatter(
            [np.mean(gv)],
            [np.mean(s["lost"])],
            color=col,
            marker=mk,
            s=60,
            edgecolor="#333333",
            linewidth=0.6,
        )
        axx.annotate(
            a,
            (np.mean(gv), np.mean(s["lost"])),
            fontsize=6,
            xytext=(4, 3),
            textcoords="offset points",
        )
    if gpt2_g is not None:
        axx.axvline(gpt2_g, color="#222222", lw=0.8, ls="--")
    axx.axhline(0.0, color="#bbbbbb", lw=0.8, ls="--")
    axx.set_xlabel(f"{g} at the end, learner alone (GPT-2: dashed)")
    axx.set_ylabel("lost: end minus learned")
    axx.set_title(
        "Every arm: keeping the domains against keeping general English", fontsize=9
    )
    fig.suptitle(title or "Run 25: the questions", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    if path:
        fig.savefig(path, dpi=80)
    return fig


# ----------------------------------------------------------------------------------------------- reusing run 24
def _norm(x):
    return json.loads(json.dumps(x))


def setup_differences(old, now):
    """The settings recorded by an earlier run (its settings JSON) that this run sets differently."""
    out = [
        k
        for k in ("SCHEDULE", "GPT2_NAME", "T", "N_VAL", "N_GENERAL", "N_SAMPLES")
        if _norm(old.get(k)) != _norm(now.get(k))
    ]
    out += [
        f"A[{k}]"
        for k, v in old.get("A", {}).items()
        if _norm(v) != _norm(now["A"].get(k))
    ]
    return out


def record_difference(new, old):
    """The largest |CE difference| of the system on any evaluation set, over the nights both lists of records hold."""
    d = 0.0
    for a, b in zip(new, old):
        assert a["night"] == b["night"], (a["night"], b["night"])
        for k, v in a["eval"].items():
            if k in b["eval"]:
                d = max(d, abs(v["ce"] - b["eval"][k]["ce"]))
    return d


# ----------------------------------------------------------------------------------------------- run 27: the anchor
DAY_ANCHORS = ("stretch", "morning", "ema")
NIGHT_TEACHERS = ("bedtime", "morning")


def day_roles(arm):
    """A day arm's teacher (whom the day's dreams are distilled toward) and writer (who writes them), each "stretch"
    (run 26's: a snapshot of the learner at the start of each stretch, the morning self for the first), "morning" (the
    morning self, all day) or "ema" (the moving average of the learner); and its deep night's teacher and writer,
    "bedtime" (run 26's: the evening self) or "morning". The defaults reproduce run 26."""
    t, w = arm.get("teacher", "stretch"), arm.get("writer", "stretch")
    nt = arm.get("night_teacher", "bedtime")
    assert t in DAY_ANCHORS and w in DAY_ANCHORS, (
        f"teacher {t!r} and writer {w!r} must each be one of {DAY_ANCHORS}"
    )
    assert nt in NIGHT_TEACHERS, f"night_teacher {nt!r} must be one of {NIGHT_TEACHERS}"
    assert "ema" not in (t, w) or arm["day"] in ("cap", "whole"), (
        "the moving average needs day 'cap' or 'whole'"
    )
    return t, w, nt


def ema_tau(arm, A):
    """The moving average's time constant in optimizer steps: the arm's, else A's, else one day's steps (388)."""
    return float(arm.get("ema_tau", A.get("ema_tau", 388)))


def day_cut(arm, trunk):
    """The first block that learns by day; None when the whole network does."""
    return arm_cut(arm, trunk) if arm["day"] in ("cap", "fast") else None


def day_names(model, cut):
    """Names of the weights that learn by day: the blocks from `cut` up and the final layer norm (all with cut None),
    as set_day_mode chooses them."""
    out = []
    for name, _ in model.named_parameters():
        if (
            cut is None
            or name.startswith("ln_f.")
            or (name.startswith("h.") and int(name.split(".")[1]) >= cut)
        ):
            out.append(name)
    return out


def make_ema(trunk):
    """The moving average: a frozen full copy of GPT-2, made at the start of the stream."""
    m = copy.deepcopy(trunk).to(DEV).eval()
    m.requires_grad_(False)
    return Expert(m, full=True, frozen=True)


@torch.no_grad()
def ema_update(E, Y, cut, tau):
    """One step of the moving average E after one optimizer step of the learner Y: theta_E <- theta_E + (theta_Y -
    theta_E) / tau, over the weights that learn by day (the blocks from `cut` up and the final layer norm; all with cut
    None). E's other weights never move."""
    held = getattr(E, "_ema_for", None)
    if held is None or held[0] is not Y.model or held[1] != cut:
        ey, ee = dict(Y.model.named_parameters()), dict(E.model.named_parameters())
        names = day_names(E.model, cut)
        E._ema_for = (Y.model, cut, [ee[k] for k in names], [ey[k] for k in names])
    _, _, pe, py = E._ema_for
    if hasattr(torch, "_foreach_lerp_"):
        torch._foreach_lerp_(pe, py, 1.0 / tau)
    else:
        for p, q in zip(pe, py):
            p.lerp_(q, 1.0 / tau)


def ema_state(E, cut):
    """For a checkpoint: the moving average's weights that move (the rest is GPT-2's), in 32 bits."""
    names = set(day_names(E.model, cut))
    return {
        k: v.detach().cpu().clone() for k, v in E.model.named_parameters() if k in names
    }


def load_ema(trunk, st):
    """The moving average from a checkpoint: GPT-2 with the saved weights in place."""
    E = make_ema(trunk)
    ps = dict(E.model.named_parameters())
    unknown = [k for k in st if k not in ps]
    assert not unknown, (
        f"the checkpoint's moving average has weights the model has not: {unknown[:3]}"
    )
    with torch.no_grad():
        for k, v in st.items():
            ps[k].copy_(v)
    return E


@torch.no_grad()
def ema_check(trunk, cut, tau, k=10, offset=0.01):
    """Stage 0's check of the moving average on known weights: a stand-in learner, GPT-2 with every weight moved by a
    fixed random offset, is held still while the average takes k steps toward it. The weights that learn by day must
    cover 1 - (1 - 1/tau)^k of the gap and the others must not move. Returns (largest error against that, relative to
    the gap; largest move of the others; the fraction covered, mean over the weights that learn by day)."""
    E, Y = make_ema(trunk), make_ema(trunk)
    gen = torch.Generator().manual_seed(0)
    for p in Y.model.parameters():
        p.add_(offset * torch.randn(p.shape, generator=gen).to(p.device))
    e0 = {n: p.detach().clone() for n, p in E.model.named_parameters()}
    y = {n: p.detach().clone() for n, p in Y.model.named_parameters()}
    for _ in range(k):
        ema_update(E, Y, cut, tau)
    f = 1.0 - (1.0 - 1.0 / tau) ** k
    dn = set(day_names(E.model, cut))
    err, rest, cov, cnt = 0.0, 0.0, 0.0, 0
    for n, p in E.model.named_parameters():
        gap = y[n] - e0[n]
        if n in dn:
            err = max(
                err,
                float((p - e0[n] - f * gap).abs().max())
                / max(1e-12, float(gap.abs().max())),
            )
            cov += (
                float(((p - e0[n]) * gap).sum() / (gap * gap).sum().clamp_min(1e-30))
                * gap.numel()
            )
            cnt += gap.numel()
        else:
            rest = max(rest, float((p - e0[n]).abs().max()))
    return err, rest, cov / max(1, cnt)


def _digest(x):
    """A short digest of a tensor's values (stage 0: are two pools of dreams the same?)."""
    import hashlib

    return (
        None
        if x is None
        else hashlib.sha1(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[
            :16
        ]
    )


def _weights(model, names=None):
    return [
        p.detach().clone()
        for k, p in model.named_parameters()
        if names is None or k in names
    ]


def _same(model, ref, names=None):
    ps = [
        p.detach() for k, p in model.named_parameters() if names is None or k in names
    ]
    return len(ps) == len(ref) and all(
        torch.equal(p.to(q.device), q) for p, q in zip(ps, ref)
    )


def _moved(model, ref, names=None):
    ps = [
        p.detach() for k, p in model.named_parameters() if names is None or k in names
    ]
    return max(
        (float((p.to(q.device) - q).abs().max()) for p, q in zip(ps, ref)), default=0.0
    )


def anchor_checks(arm, trace):
    """Stage 0's checks on the traced days of one day arm (see day_and_night): the teacher and writer of every stretch
    are the morning self with its weights unmoved at the stretch's end (morning roles), or move with the learner (the
    stretch snapshot after the first stretch, the moving average); by day the cap moves no lower block or embedding but
    moves its upper half; the deep night moves the lower blocks and embeddings, and leaves a morning teacher unmoved;
    the moving average's lower half never moves and its upper half does. Returns (all passed, {check: passed})."""
    t, w, nt = day_roles(arm)
    ck = {}

    def add(name, ok):
        ck[name] = ck.get(name, True) and bool(ok)

    for tr in trace:
        st = tr["stretches"]
        for role, key, who in (
            (t, "teacher_morning", "teacher"),
            (w, "writer_morning", "writer"),
        ):
            if role == "morning":
                add(
                    f"the {who} is the morning self, unmoved at the end of every stretch",
                    all(x[key] for x in st),
                )
            elif role == "stretch":
                add(
                    f"the {who} is the morning self in the first stretch and a newer self in each later one",
                    st[0][key] and not any(x[key] for x in st[1:]),
                )
            else:
                add(
                    f"the {who} (the moving average) moves during the day",
                    not any(x[key] for x in st),
                )
        if arm["day"] == "cap":
            add(
                "by day the cap moves no lower block or embedding, and moves its upper half",
                tr["rest_moved"] == 0.0 and tr["day_moved"] > 0.0,
            )
        else:
            add("by day the learner moves", tr["day_moved"] > 0.0)
        if arm.get("night") == "deep":
            add(
                "the deep night moves the lower blocks and embeddings",
                tr["rest_moved_night"] > 0.0,
            )
            if nt == "morning":
                add(
                    "the deep night's teacher (the morning self) is unmoved after the night",
                    tr["morning_kept"],
                )
        if "ema" in (t, w):
            if arm["day"] == "cap":
                add(
                    "the moving average's lower half does not move, its upper half does",
                    tr["ema_rest_moved"] == 0.0 and tr["ema_day_moved"] > 0.0,
                )
            else:
                add(
                    "the moving average moves, all of it, as the whole network learns",
                    tr["ema_day_moved"] > 0.0,
                )
        if arm.get("dawn_targets"):
            add(
                "every dream step used the morning self's targets, computed when the dreams were written",
                all(x.get("dawn") for x in st),
            )
            if len(st) == 1 and DEV == "cuda":
                add(
                    "the morning self sat in CPU memory through the day, so it could not be consulted",
                    st[0].get("morning_device") == "cpu",
                )
    return all(ck.values()), ck


def record_gap(new, old):
    """The largest |difference| between two records of the same day of one arm, over the same-day probes and the
    system's CE on every evaluation set (stage 0: does run 27 reproduce run 26?). A value old has and new lacks counts
    as an infinite difference."""
    d = 0.0
    for q, v in (old.get("sameday") or {}).items():
        for k, x in v.items():
            y = (new.get("sameday") or {}).get(q, {}).get(k)
            if x is not None:
                d = max(d, abs(x - y) if y is not None else float("inf"))
    for k, v in old["eval"].items():
        d = max(
            d, abs(v["ce"] - new["eval"][k]["ce"]) if k in new["eval"] else float("inf")
        )
    return d


# ----------------------------------------------------------------------------------------------- learning by day (runs 26-27)
def set_day_mode(expert, mode, cut=None):
    """Which weights of a full expert learn: "all"; "cap" (the blocks from `cut` up and the final layer norm; the
    embeddings, which are also GPT-2's output layer, and the blocks below stay as they are); or "none". Weights that
    do not learn get no gradients, so Adam leaves them (and their moments) alone."""
    m = expert.model
    m.requires_grad_(mode == "all")
    if mode == "cap":
        for b in list(m.h)[cut:]:
            b.requires_grad_(True)
        m.ln_f.requires_grad_(True)


def system_copy(S, top, cut):
    """A frozen full copy of S with its blocks from `cut` up and its final layer norm replaced by copies of top's:
    the system of the slow network and a fast upper half, as one independent model."""
    m = copy.deepcopy(S.model).eval()
    for i, b in enumerate(list(top)[:-1]):
        m.h[cut + i] = copy.deepcopy(b)
    m.ln_f = copy.deepcopy(top[-1])
    m.requires_grad_(False)
    return Expert(m, full=True, frozen=True)


def fast_system(S, cut, lr, st=None):
    """The slow network S's lower half (shared) under a fast copy of its upper half, which alone learns by day."""
    top = (
        nn.ModuleList(
            [copy.deepcopy(b) for b in list(S.model.h)[cut:]]
            + [copy.deepcopy(S.model.ln_f)]
        )
        .to(DEV)
        .eval()
    )
    if st is not None:
        top.load_state_dict(st["upper"])
    top.requires_grad_(True)
    Y = Expert(composite_upper(S.model, cut, top), top=top, cut=cut).make_opt(lr)
    if st is not None and st.get("opt") is not None:
        Y.opt.load_state_dict(st["opt"])
    return Y


def reset_fast(Y, S, lr):
    """After a night: the fast copy becomes the slow network's upper half again, with a fresh optimizer."""
    Y.top.load_state_dict(
        nn.ModuleList(list(S.model.h)[Y.cut :] + [S.model.ln_f]).state_dict()
    )
    Y.make_opt(lr)


def _shares(total, weights):
    """total split over parts in proportion to weights by cumulative rounding, so the parts add up to total."""
    out, acc, cum, W = [], 0.0, 0, float(sum(weights)) or 1.0
    for w in weights:
        acc += w
        v = int(round(total * acc / W)) - cum
        out.append(v)
        cum += v
    return out


def day_plan(n_win, A, arm):
    """The day's text steps. Windows arrive in batches of A['batch']; each batch is learned on arrival and again
    `day_repeats` times, `day_gap` arrivals apart (repeats due after the last arrival come at the end of the day).
    Returns (cycles, B, marks): cycles[j] is a list of time steps, each a list of (batch, exposure) text steps, and a
    microsleep ends every cycle, which spans `ms_every` arrivals (with microsleeps="evening", all B of them: one
    stretch, whose microsleep is a single block at the end of the day); B arrivals in all; marks: the arrival counts at
    which the same-day probes are taken (a quarter, half and three quarters of the day's text). day_repeats, day_gap,
    ms_every and microsleeps can each be set per arm, else A's."""
    bs = A["batch"]
    B = math.ceil(n_win / bs)
    reps = int(arm.get("day_repeats", A.get("day_repeats", A["passes"] - 1)))
    gap = int(arm.get("day_gap", A.get("day_gap", 2)))
    M = (
        B
        if arm.get("microsleeps") == "evening"
        else int(arm.get("ms_every", A.get("ms_every", 4)))
    )
    times = {}
    for b in range(B):
        for r in range(reps + 1):
            times.setdefault(b + r * gap, []).append((b, r))
    J = math.ceil(B / M)
    cycles = [[] for _ in range(J)]
    for t in sorted(times):
        cycles[min(t // M, J - 1)].append((t, sorted(times[t], key=lambda br: br[1])))
    marks = {
        q: max(1, math.ceil(f * B))
        for q, f in (("0.25", 0.25), ("0.5", 0.5), ("0.75", 0.75))
    }
    return cycles, B, marks


def shuffled_batch(day_tr, t, B, bs, gen):
    """A repeat drawn as a fresh batch (run 31): bs windows at random from those that have arrived by time t (batches
    0..t; all the day's windows after the last arrival). Returns the batch and its lead, how far the highest window
    drawn lies beyond the windows that have arrived (never above 0)."""
    n_arr = min((min(t, B - 1) + 1) * bs, day_tr.size(0))
    idx = torch.randperm(n_arr, generator=gen)[:bs]
    return day_tr[idx], int(idx.max()) + 1 - n_arr


def live_day(
    Y,
    morning,
    arm,
    A,
    day_tr,
    doms,
    data,
    uni,
    g,
    gd,
    trunk,
    E=None,
    trace=None,
    gr=None,
):
    """One day of learning as the text arrives (see day_plan), for the system Y (the full network, or the slow lower
    half under a fast upper half). Each stretch's dreams are written by the arm's writer and distilled toward its
    teacher (day_roles): the self at the stretch's start ("stretch", run 26's; the morning self for the first stretch),
    the morning self ("morning"), or the moving average E ("ema": it writes each stretch's pool at the stretch's start,
    teaches as it moves, and moves after every optimizer step of the learner, text and dreams alike). The random
    generators are used in the same order whoever teaches and writes, so the first stretch of day 1 is the same in every
    arm. Returns the day's record (steps, dreams, same-day probes). trace (stage 0's checks): a dict holding the morning
    self's weights ("morning0"); each stretch appends to trace["stretches"] its roles, a digest of its dreams, and
    whether its teacher and writer still have the morning self's weights at its end."""
    bs, L1, V, ch = A["batch"], A["dream_len"] + 1, A["vocab"], A.get("gen_chunk", 512)
    t_role, w_role, _ = day_roles(arm)
    ema = "ema" in (t_role, w_role)
    assert E is not None or not ema, (
        "an arm taught or dreamed by the moving average needs it (E)"
    )
    ecut, tau = (day_cut(arm, trunk), ema_tau(arm, A)) if ema else (None, None)
    cycles, B, marks = day_plan(day_tr.size(0), A, arm)
    steps = [sum(len(s) for _, s in cy) for cy in cycles]
    pool_n, rem_n = _shares(A["pool"], steps), _shares(A["rem"], steps)
    tm = dict(text=0.0, dreams=0.0, gen=0.0, probe=0.0)
    nb = dict(text=0, dreams=0, rem=0)
    # run 29: targets computed when a pool is written (dawn, for one stretch), and with one stretch the morning self is
    # moved to the CPU until the evening, so that it cannot be consulted by day
    dawn = bool(arm.get("dawn_targets"))
    assert not dawn or t_role == "morning", (
        "targets computed at dawn need the morning self as teacher"
    )
    offload = dawn and len(cycles) == 1 and DEV == "cuda"
    # run 31: repeats as fresh batches of the windows that have arrived (repeats="shuffled"); the day's text again in
    # shuffled passes in the evening (evening_passes); both drawn from their own generator, gr
    shuffled = arm.get("repeats", "bunched") == "shuffled"
    assert arm.get("repeats", "bunched") in ("bunched", "shuffled"), (
        f"repeats {arm.get('repeats')!r}"
    )
    ev_passes = int(arm.get("evening_passes", 0))
    assert not ev_passes or len(cycles) == 1, (
        "evening passes need the whole day in one stretch (microsleeps='evening')"
    )
    assert gr is not None or not (shuffled or ev_passes), (
        "shuffled repeats and evening passes need their generator, gr"
    )
    max_lead = None
    gen = A.get("general") if A.get("probe_general") else None
    midday = {}

    def probe(q):
        ta = now()
        out = {d: _r(float(-token_lp(Y, data["val"][d], bs).mean())) for d in doms}
        if (
            gen is not None
        ):  # run 29: general English too, at the same points of the day
            midday[q] = {gen: _r(float(-token_lp(Y, data["val"][gen], bs).mean()))}
        tm["probe"] += now() - ta
        return out

    sameday = {"0": probe("0")}
    first, dreams_all = None, []
    for j, cy in enumerate(cycles):
        # the stretch's teacher and writer; a snapshot of the learner only when a "stretch" role needs one after the
        # first stretch (it is freed at the stretch's end)
        snap = Y.snapshot(trunk) if (j > 0 and "stretch" in (t_role, w_role)) else None
        who = dict(stretch=morning if snap is None else snap, morning=morning, ema=E)
        teacher, writer = who[t_role], who[w_role]
        ta = now()
        pool = (
            write_dreams(writer, pool_n[j], L1, A["burn"], V, gd, ch)
            if pool_n[j] > 0
            else None
        )
        top = None
        if dawn and pool is not None:
            top = teacher_top(teacher, pool, A["targets"], bs)
            if offload:
                morning.model.to("cpu")
        tm["gen"] += now() - ta
        if pool is not None:
            dreams_all.append(pool)
            if first is None:
                first = pool

        def rehearse():
            if pool is None:
                return False
            ta = now()
            idx = torch.randperm(pool.size(0), generator=g)[:bs]
            if top is None:
                learn(Y, pool[idx], bs, A["clip"], teacher, A["targets"])
            else:
                learn(
                    Y,
                    pool[idx],
                    bs,
                    A["clip"],
                    None,
                    A["targets"],
                    top=(top[0][idx].to(DEV), top[1][idx].to(DEV)),
                )
            if ema:
                ema_update(E, Y, ecut, tau)
            tm["dreams"] += now() - ta
            return True

        for t, tsteps in cy:
            for b, r in tsteps:
                if shuffled and r > 0:
                    x, lead = shuffled_batch(day_tr, t, B, bs, gr)
                    max_lead = lead if max_lead is None else max(max_lead, lead)
                else:
                    x = day_tr[b * bs : (b + 1) * bs]
                ta = now()
                learn(Y, x, x.size(0), A["clip"])
                if ema:
                    ema_update(E, Y, ecut, tau)
                tm["text"] += now() - ta
                nb["text"] += 1
                nb["dreams"] += int(rehearse())
            for q, m in marks.items():
                if t + 1 == m and q not in sameday:
                    sameday[q] = probe(q)
        if (
            ev_passes and j == len(cycles) - 1
        ):  # run 31: the day's text again, shuffled, before the evening block
            for _ in range(ev_passes):
                perm = torch.randperm(day_tr.size(0), generator=gr)
                for k in range(0, day_tr.size(0), bs):
                    x = day_tr[perm[k : k + bs]]
                    ta = now()
                    learn(Y, x, x.size(0), A["clip"])
                    if ema:
                        ema_update(E, Y, ecut, tau)
                    tm["text"] += now() - ta
                    nb["text"] += 1
                    nb["dreams"] += int(rehearse())
        for _ in range(rem_n[j]):
            nb["rem"] += int(rehearse())
        if trace is not None:
            m0 = trace["morning0"]
            trace["stretches"].append(
                dict(
                    stretch=j,
                    teacher=t_role,
                    writer=w_role,
                    dreams=int(pool_n[j]),
                    pool=_digest(pool),
                    teacher_morning=_same(teacher.model, m0),
                    writer_morning=_same(writer.model, m0),
                    dawn=top is not None,
                    morning_device=next(morning.model.parameters()).device.type,
                )
            )
        snap = teacher = writer = None
    if offload:
        morning.model.to(DEV)
    sameday["1"] = probe("1")
    Y.opt.zero_grad(set_to_none=True)
    c = dict(
        sameday=sameday,
        day=dict(
            text=nb["text"],
            dreams=nb["dreams"],
            rem=nb["rem"],
            cycles=len(cycles),
            arrivals=B,
            pools=pool_n,
            rems=rem_n,
            t_text=round(tm["text"], 2),
            t_dreams=round(tm["dreams"], 2),
            t_gen=round(tm["gen"], 2),
            t_probe=round(tm["probe"], 2),
        ),
    )
    if shuffled or ev_passes:
        c["day"].update(
            repeats="shuffled" if shuffled else "bunched",
            evening_passes=ev_passes,
            max_lead=max_lead,
        )
    if midday:
        c["midday"] = midday
    if first is not None:
        st = dream_stats(morning, first, bs)
        bl = (
            blended(first[:, 1:], uni, margin=A.get("blend_margin", 3.0))
            if uni is not None
            else torch.zeros(first.size(0), dtype=torch.bool)
        )
        degenerate = (st["unique"] < A.get("degen_unique", 0.3)) | (
            st["entropy"] > A.get("degen_entropy", 6.0)
        )
        c["dream_stats"] = {
            "0": dict(
                entropy=_r(float(st["entropy"].mean())),
                surprisal=_r(float(st["surprisal"].mean())),
                typicality=_r(float(st["typicality"].mean())),
                unique=_r(float(st["unique"].mean())),
                degenerate=_r(float(degenerate.float().mean())),
                blend=_r(float(bl.float().mean())),
            )
        }
        alld = torch.cat(dreams_all)
        if uni is not None:
            c["dream_kinds"] = {"0": {"free": classify(alld, uni)}}
        c["dream_ids"] = {"0": {"free": alld[:2, :64].tolist()}}
    return c


def dream_night(S, evening, arm, A, n, seed, n_tr, uni):
    """The night with no text: the whole slow network S learns on dreams written by the evening's system, toward its
    predictions; as many dream batches as a night of runs 24-25 has in all (interleaved and after)."""
    bs, L1, V, ch = A["batch"], A["dream_len"] + 1, A["vocab"], A.get("gen_chunk", 512)
    g = torch.Generator().manual_seed(7_000_003 * (seed + 1) + 7919 * n)
    gd = torch.Generator(device=DEV).manual_seed(8_000_009 * (seed + 1) + 104_729 * n)
    t0 = now()
    pool = write_dreams(evening, A["pool"], L1, A["burn"], V, gd, ch)
    held = write_dreams(evening, A["hold"], L1, A["burn"], V, gd, ch)
    t_gen = now() - t0
    steps = int(arm.get("night_steps", A["passes"] * math.ceil(n_tr / bs) + A["rem"]))
    for _ in range(steps):
        idx = torch.randperm(pool.size(0), generator=g)[:bs]
        learn(S, pool[idx], bs, A["clip"], evening, A["targets"])
    S.opt.zero_grad(set_to_none=True)
    S.nights += 1
    c = dict(
        rem_batches=steps,
        text_batches=0,
        dream_batches=0,
        t_gen=round(t_gen, 2),
        kl_evening=round(kl_from(evening, S, held, bs), 6),
        seconds=round(now() - t0, 2),
    )
    if uni is not None:
        c["dream_kinds"] = {"0": {"free": classify(pool, uni)}}
    return c


def day_and_night(
    S,
    Y,
    store,
    refs,
    trunk,
    original,
    arm,
    A,
    day,
    spec,
    kind,
    n,
    seed,
    data,
    uni,
    E=None,
    trace=None,
):
    """One day (text arriving, learned with microsleeps) and the night after it, for one day arm. E: the moving average
    (arms it teaches or dreams for). Returns the record. trace (a list, for stage 0's checks): the day appends what
    anchor_checks reads: per stretch (live_day), and how far the weights that learn by day and the rest (embeddings and
    lower blocks) moved by day and at night, and the moving average's."""
    dom = spec_name(spec)
    c = dict(night=n, domain=dom, kind=kind, K=1, learners=[0])
    if DEV == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = now()
    bs = A["batch"]
    mode, night_mode = arm["day"], arm.get("night")
    t_role, w_role, nt_role = day_roles(arm)
    cut = day_cut(arm, trunk)
    lr = arm_lr(arm, A)
    # today's windows: the training windows a nightly arm learns tonight, arriving in the order its reference split leaves them
    gs = torch.Generator().manual_seed(1_000_003 * (seed + 1) + 7919 * n)
    nref = min(A.get("ref", 0), day.size(0) // 4)
    day_tr = day[torch.randperm(day.size(0), generator=gs)[nref:]]
    doms = list(spec_dict(spec))
    set_day_mode(S, {"cap": "cap", "whole": "all", "fast": "none"}[mode], cut)
    Y.set_lr(lr)
    c["lr"] = {"0": float(Y.lr())}
    if any(
        k in arm for k in ("teacher", "writer", "night_teacher", "ema_tau")
    ):  # run 27's arms say who anchors them
        c["anchor"] = dict(
            teacher=t_role,
            writer=w_role,
            night_teacher=nt_role if night_mode == "deep" else None,
            ema_tau=ema_tau(arm, A) if "ema" in (t_role, w_role) else None,
        )
    morning = system_copy(S, Y.top, cut) if mode == "fast" else S.snapshot(trunk)
    g = torch.Generator().manual_seed(5_000_011 * (seed + 1) + 7919 * n)
    gd = torch.Generator(device=DEV).manual_seed(6_000_007 * (seed + 1) + 104_729 * n)
    gr = torch.Generator().manual_seed(
        9_000_011 * (seed + 1) + 7919 * n
    )  # run 31's shuffled text draws
    holds = write_dreams(
        morning,
        A["hold"],
        A["dream_len"] + 1,
        A["burn"],
        A["vocab"],
        gd,
        A.get("gen_chunk", 512),
    )
    c["t_bed"] = round(now() - t0, 2)
    tr = None
    if trace is not None:
        dn = set(day_names(S.model, cut))
        rest = set(k for k, _ in S.model.named_parameters()) - dn
        tr = dict(night=n, stretches=[], morning0=_weights(morning.model))
        w_day, w_rest = _weights(S.model, dn), _weights(S.model, rest)
        if E is not None:
            e_day, e_rest = _weights(E.model, dn), _weights(E.model, rest)
    c.update(
        live_day(
            Y,
            morning,
            arm,
            A,
            day_tr,
            doms,
            data,
            uni,
            g,
            gd,
            trunk,
            E=E,
            trace=tr,
            gr=gr,
        )
    )
    if tr is not None:
        tr.update(
            day_moved=_moved(S.model, w_day, dn),
            rest_moved=_moved(S.model, w_rest, rest),
        )
        if E is not None:
            tr.update(
                ema_day_moved=_moved(E.model, e_day, dn),
                ema_rest_moved=_moved(E.model, e_rest, rest),
            )
        w_rest = _weights(S.model, rest)
    d = c["day"]
    tot = dict(text=d["text"], dreams=d["dreams"], rem=d["rem"])
    c["t_day"] = round(now() - t0, 2)
    if night_mode:
        c["kl_day"] = {"0": round(kl_from(morning, Y, holds, bs), 6)}
        t1 = now()
        if night_mode == "deep":
            set_day_mode(S, "all")
            cn = night(
                [S],
                [0],
                store,
                refs,
                None,
                trunk,
                original,
                dict(kind="full", routed=False, dreams=True),
                A,
                day,
                spec,
                kind,
                n,
                seed,
                uni,
                None,
                teachers={0: morning} if nt_role == "morning" else None,
            )
            c["night_rec"] = {
                k: cn[k]
                for k in (
                    "text_batches",
                    "dream_batches",
                    "rem_batches",
                    "seconds",
                    "kl_bed",
                    "dream_kinds",
                    "dream_stats",
                )
                if k in cn
            }
        elif night_mode == "dreams":
            set_day_mode(S, "all")
            evening = system_copy(S, Y.top, cut)
            cn = dream_night(S, evening, arm, A, n, seed, day_tr.size(0), uni)
            del evening
            reset_fast(Y, S, lr)
            c["night_rec"] = cn
        else:
            raise ValueError(f"unknown night {night_mode}")
        for k, key in (
            ("text", "text_batches"),
            ("dreams", "dream_batches"),
            ("rem", "rem_batches"),
        ):
            tot[k] += int(cn.get(key, 0))
        c["t_night"] = round(now() - t1, 2)
        if tr is not None:
            tr.update(
                rest_moved_night=_moved(S.model, w_rest, rest),
                morning_kept=_same(morning.model, tr["morning0"]),
            )
    c.update(
        text_batches=tot["text"], dream_batches=tot["dreams"], rem_batches=tot["rem"]
    )
    c["kl_bed"] = {"0": round(kl_from(morning, Y, holds, bs), 6)}
    if tr is not None:
        del tr["morning0"]
        trace.append(tr)
    del morning
    c["seconds"] = round(now() - t0, 2)
    if DEV == "cuda":
        c["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    return c


def run_day_arm(
    arm_name,
    seed,
    trunk,
    data,
    A,
    out_dir,
    log=print,
    ckpt_every=1,
    stop_after=None,
    arm=None,
    trace=None,
):
    """The whole stream for one (day arm, seed), resumable; records as run_arm's, with the day's own fields. An arm
    taught or dreamed by the moving average keeps it (E, started from GPT-2) through the stream and in its checkpoint."""
    arm = dict(ARMS[arm_name]) if arm is None else arm
    tag = f"{arm_name}_s{seed}"
    cp = os.path.join(out_dir, f"ckpt_{tag}.pt")
    _FROZEN_LP.clear()
    original = original_expert(trunk)
    store = Store(A["store"], A.get("protect", 2), A.get("cue_temp", 0.25))
    refs = Store(A.get("ref_store", A["store"]), fifo=True)
    uni = data.get("uni")
    samples = data["samples"][: A["n_drift"]]
    last = len(A["schedule_of"]) - 1
    full_arm = dict(kind="full", routed=False, dreams=True)
    fast = arm["day"] == "fast"
    cut = day_cut(arm, trunk)
    lr = arm_lr(arm, A)
    uses_ema = "ema" in day_roles(arm)[:2]
    if ckpt_every and os.path.exists(cp):
        st = torch.load(cp, map_location="cpu", weights_only=False)
        S = load_expert(trunk, full_arm, A, st["S"])
        Y = fast_system(S, cut, lr, st.get("Y")) if fast else S
        E = None
        if uses_ema:
            assert st.get("E") is not None, (
                f"the checkpoint {cp} holds no moving average"
            )
            E = load_ema(trunk, st["E"])
        recs = st["records"]
        store.load(st["store"])
        refs.load(st["refs"])
        log(f"  [{tag}] resumed from the checkpoint of night {recs[-1]['night']}")
    else:
        torch.manual_seed(seed)
        S = make_expert(trunk, full_arm, A, seed)
        Y = fast_system(S, cut, lr) if fast else S
        E = make_ema(trunk) if uses_ema else None
        ev, evm, _, _ = _evaluate_arm(full_arm, [Y], original, data, A, samples[:1])
        recs = [
            dict(
                night=0,
                domain=None,
                kind=None,
                eval=ev,
                eval_mix=evm,
                drift=0.0,
                drift_mix=0.0,
                K=1,
            )
        ]
        log(
            f"  [{tag}] night  0: "
            + " ".join(f"{k} {v['ce']:.3f}" for k, v in ev.items())
        )
    for n in range(recs[-1]["night"] + 1, last + 1):
        spec, kind = A["schedule_of"][n], A["kind_of"][n]
        day = night_windows(data, A, n)
        c = day_and_night(
            S,
            Y,
            store,
            refs,
            trunk,
            original,
            arm,
            A,
            day,
            spec,
            kind,
            n,
            seed,
            data,
            uni,
            E=E,
            trace=trace,
        )
        te = now()
        ev, evm, dr, drm = _evaluate_arm(full_arm, [Y], original, data, A, samples)
        c.update(
            eval=ev,
            drift=round(dr, 5),
            eval_mix=evm,
            drift_mix=round(drm, 5),
            t_eval=round(now() - te, 2),
        )
        recs.append(c)
        g = A["general"]
        sd = c["sameday"]
        d0 = list(sd["0"])[0]
        same = " -> ".join(
            f"{sd[q][d0]:.3f}" for q in ("0", "0.25", "0.5", "0.75", "1") if q in sd
        )
        log(
            f"  [{tag}] day {n:2d} [{c['domain']} {kind}] "
            + " ".join(f"{k} {v['ce']:.3f}" for k, v in ev.items())
            + f" | drift {dr:.4f} | mixed: {g} {evm[g]['ce']:.3f} drift {drm:.4f}"
            + f" | same day {d0}: {same}"
            + (f", after the night {ev[d0]['ce']:.3f}" if arm.get("night") else "")
            + f" | KL bed {c['kl_bed']['0']}"
            + (f" (after the day {c['kl_day']['0']})" if c.get("kl_day") else "")
            + f" | steps: day {c['day']['text']} text, {c['day']['dreams']} + {c['day']['rem']} dreams in {c['day']['cycles']} stretches"
            + (
                f"; night {c['night_rec'].get('text_batches', 0)} text, {c['night_rec'].get('dream_batches', 0)} + {c['night_rec'].get('rem_batches', 0)} dreams"
                if c.get("night_rec")
                else ""
            )
            + (
                f" (KL from the evening system after the night {c['night_rec']['kl_evening']})"
                if c.get("night_rec", {}).get("kl_evening") is not None
                else ""
            )
            + f" | {c['seconds'] + c['t_eval']:.0f}s"
        )
        if ckpt_every and n % ckpt_every == 0 and n < last:
            tmp = cp + ".tmp"
            torch.save(
                dict(
                    S=S.state(),
                    Y=Y.state() if fast else None,
                    E=ema_state(E, cut) if E is not None else None,
                    records=recs,
                    store=store.state(),
                    refs=refs.state(),
                ),
                tmp,
            )
            os.replace(tmp, cp)
        if stop_after is not None and n >= stop_after:
            raise KeyboardInterrupt(f"stopped after night {n} (test)")
    return recs


# ----------------------------------------------------------------------------------------------- run 26's reports
DAY_QUESTIONS = [
    (
        "Learning as the text arrives, with microsleeps, against learning it at night (run 25's arms as references)",
        ["finetune_free", "day_whole", "day_cap", "finetune_upper", "finetune_nodream"],
    ),
    (
        "What the night adds to the upper half's day: nothing, run 25's deep night, or a night of dreams with no text",
        ["day_cap", "day_cap_night", "day_fast_dreamnight", "finetune_free"],
    ),
]
MARKS = ("0.25", "0.5", "0.75", "1")


def _start_of_day(r, n, d):
    sd = r[n].get("sameday")
    return sd["0"][d] if sd and d in sd["0"] else r[n - 1]["eval"][d]["ce"]


def sameday_gains(runs, A, nights):
    """Per run: the drop in CE on the day's domain(s) (held-out windows) from the start of the day, at each mark of the
    day and after the night (the record's evaluation), averaged over the given days, a mixed day's domains weighted by
    their share. Arms that learn only at night gain nothing by day (their marks equal the start of the day)."""
    out = []
    for r in runs:
        per = {q: [] for q in MARKS + ("night",)}
        for n in nights:
            sd = r[n].get("sameday")
            for d, f in spec_dict(A["schedule_of"][n]).items():
                s0 = _start_of_day(r, n, d)
                for q in MARKS:
                    v = sd[q].get(d, s0) if sd and q in sd else s0
                    per[q].append((f, s0 - v))
                per["night"].append((f, s0 - r[n]["eval"][d]["ce"]))
        out.append(
            {
                q: sum(f * v for f, v in xs) / max(1e-9, sum(f for f, _ in xs))
                for q, xs in per.items()
            }
        )
    return out


def _day_groups(A):
    last = len(A["schedule_of"]) - 1
    return [
        (
            "first day of each new domain",
            [n for n in range(1, last + 1) if is_switch(A, n)],
        ),
        ("return days", [n for n in range(1, last + 1) if A["kind_of"][n] == "return"]),
        ("all days", list(range(1, last + 1))),
    ]


def sameday_report(results, A):
    """The same-day benefit: how much of a day's learning the system can use later the same day."""
    import numpy as np

    last = len(A["schedule_of"]) - 1
    lines = [
        "The same-day benefit: the drop in CE on held-out windows of the day's domain from the start of the day, at a"
        " quarter, half and three quarters of the day's text, at the end of the day, and after the night (nats; mean"
        " (sd) over seeds). Arms that learn only at night gain nothing by day. 'by day': the end-of-day gain as a"
        " share of the gain after the night."
    ]
    for gname, nights in _day_groups(A):
        if not nights:
            continue
        lines += [
            "",
            f"{gname} (nights {nights[0]}-{nights[-1]}, {len(nights)} days)"
            if len(nights) > 6
            else f"{gname} (nights {nights})",
            f"  {'arm':23s} {'seeds':>5s} "
            + " ".join(f"{'at ' + q:>13s}" for q in ("1/4", "1/2", "3/4"))
            + f" {'end of day':>13s} {'after night':>13s} {'by day':>7s}",
        ]
        for a in results:
            runs = _runs(results, a, last)
            if not runs:
                continue
            gs = sameday_gains(runs, A, nights)
            cols = []
            for q in MARKS + ("night",):
                v = [x[q] for x in gs]
                cols.append(
                    f"{np.mean(v):7.3f} ({np.std(v, ddof=1) if len(v) > 1 else 0.0:.3f})"
                )
            share = np.mean([x["1"] for x in gs]) / max(
                1e-9, np.mean([x["night"] for x in gs])
            )
            lines.append(
                f"  {a:23s} {len(runs):5d} " + " ".join(cols) + f" {share:7.2f}"
            )
    return "\n".join(lines)


def content_report(results, A, arms=None):
    """Each domain's CE at the end of its first phase (the 'learned' measure, per domain), and GPT-2's: whether learning
    in the upper half alone falls short on new form (the languages, code) but not on new content in a familiar form
    (PubMed), and whether the night closes the gap."""
    import numpy as np

    last = len(A["schedule_of"]) - 1
    e1 = {d: n for d, n in _end1(A).items() if n}
    arms = [
        a for a in (arms or list(results)) if a in results and _runs(results, a, last)
    ]
    lines = [
        "Content against form: each domain's CE at the end of its first phase (mean over seeds), and its mean.",
        f"  {'arm':23s} {'seeds':>5s} "
        + " ".join(f"{d[:8]:>8s}" for d in e1)
        + f" {'mean':>8s}",
    ]
    g = None
    for a in arms:
        runs = _runs(results, a, last)
        v = {
            d: float(np.mean([r[n]["eval"][d]["ce"] for r in runs]))
            for d, n in e1.items()
        }
        g = g or {d: runs[0][0]["eval"][d]["ce"] for d in e1}
        lines.append(
            f"  {a:23s} {len(runs):5d} "
            + " ".join(f"{v[d]:8.3f}" for d in e1)
            + f" {np.mean(list(v.values())):8.3f}"
        )
    if g:
        lines.append(
            f"  {'GPT-2':23s} {'':5s} "
            + " ".join(f"{g[d]:8.3f}" for d in e1)
            + f" {np.mean(list(g.values())):8.3f}"
        )
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------- run 27's reports
RUN27_QUESTIONS = [
    (
        "(a) The anchor fixed, upper half: the morning self writes and teaches the day's dreams, against run 26's moving"
        " anchor and against learning at night",
        ["day_cap_morning", "day_cap", "finetune_upper"],
    ),
    (
        "(b) The anchor fixed, whole network",
        ["day_whole_morning", "day_whole", "finetune_free", "finetune_nodream"],
    ),
    (
        "(c) Teacher or writer: which of the two moving with the learner did the damage",
        ["day_cap_morning", "day_cap_teacher_only", "day_cap_writer_only", "day_cap"],
    ),
    (
        "(d) Surface by day, deep at night: the deep night anchored on the morning self, against run 26's on the evening self",
        ["day_cap_morning_deep", "day_cap_night", "finetune_free"],
    ),
    (
        "(e) No day boundary: a moving average of the learner (one day's time constant) as the anchor",
        ["day_cap_ema", "day_cap_morning", "finetune_upper"],
    ),
]
RUN28_QUESTIONS = [
    (
        "(a) The moving average on the whole network: an always-on learner that can learn new forms. Does it keep general"
        " English as learning at night does?",
        ["day_whole_ema", "day_whole_morning", "day_cap_ema", "finetune_free"],
    ),
    (
        "(b) The moving average's time constant: half a day, one day (run 27), two days",
        ["day_cap_ema_half", "day_cap_ema", "day_cap_ema_2day", "finetune_upper"],
    ),
    (
        "(c) Is drift locked in when the anchor moves? The upper half with every microsleep step in one block at the end"
        " of the day, just before the anchor moves",
        ["day_cap_morning_evening", "day_cap_morning", "finetune_upper"],
    ),
    (
        "(d) The same for the whole network",
        ["day_whole_morning_evening", "day_whole_morning", "finetune_free"],
    ),
    (
        "(e) Massed or spaced repeats: the whole network learning each batch again a third and two thirds of a day later",
        [
            "day_whole_morning_spaced",
            "day_whole_morning",
            "day_whole_morning_evening",
            "finetune_free",
        ],
    ),
]
RUN29_QUESTIONS = [
    (
        "(a) The whole-network moving average at longer time constants: one day (run 28), two days, four days. Does an"
        " always-on whole network keep general English as learning at night does?",
        [
            "day_whole_ema",
            "day_whole_ema_2day",
            "day_whole_ema_4day",
            "day_whole_morning_evening",
            "finetune_free",
        ],
    ),
    (
        "(b) The upper half at four days: does the trend continue, or does learning start to pay?",
        ["day_cap_ema", "day_cap_ema_2day", "day_cap_ema_4day", "finetune_upper"],
    ),
    (
        "(c) The evening design with the morning self's targets computed at dawn (it waits, unconsulted, in CPU memory"
        " until the evening)",
        [
            "day_whole_morning_evening_dawn",
            "day_whole_morning_evening",
            "finetune_free",
        ],
    ),
]
RUN30_QUESTIONS = [
    (
        "(a) Dreams at 355M: each day's text learned at night, with dreams and without",
        ["finetune_free", "finetune_nodream"],
    ),
    (
        "(b) Locked-in drift at 355M: the morning anchor with the microsleeps spread through the day, against all of them in"
        " one evening block (its targets computed at dawn), and against learning at night",
        ["day_whole_morning", "day_whole_morning_evening_dawn", "finetune_free"],
    ),
    (
        "(c) The always-on moving average (two days) at 355M, against the evening design and the night",
        ["day_whole_ema_2day", "day_whole_morning_evening_dawn", "finetune_free"],
    ),
    (
        "(d) Run 26's moving anchor at 355M, if it was run",
        ["day_whole", "day_whole_morning", "finetune_free"],
    ),
]
RUN31_QUESTIONS = [
    (
        "(a) Bunched or shuffled repeats, the evening design at 355M: each repeat a fresh batch of the windows that have"
        " arrived, instead of the same 16 windows again two and four batches later",
        [
            "day_whole_morning_evening_shuffled",
            "day_whole_morning_evening_dawn",
            "finetune_free",
            "finetune_nodream",
        ],
    ),
    (
        "(b) The same for the always-on moving average (two days)",
        ["day_whole_ema_2day_shuffled", "day_whole_ema_2day", "finetune_free"],
    ),
    (
        "(c) Each window once as it arrives, and its other two exposures as shuffled passes in the evening",
        [
            "day_whole_morning_evening_once",
            "day_whole_morning_evening_shuffled",
            "day_whole_morning_evening_dawn",
            "finetune_free",
        ],
    ),
]
HEALTH_NIGHTS = (1, 6, 12, 20, 26, 30, 35, 38)


def phase_report(results, A):
    """How much each plain domain's first phase taught: held-out CE on the domain at the end of its first phase minus
    the night before the domain first appears (mean over seeds). A phase that teaches less, or leaves the domain worse,
    shows here before any later forgetting."""
    import numpy as np

    last = len(A["schedule_of"]) - 1
    so = A["schedule_of"]
    e1 = {d: n for d, n in _end1(A).items() if n}
    first = {
        d: min(
            n for n in range(1, last + 1) if so[n] is not None and d in spec_dict(so[n])
        )
        for d in e1
    }
    lines = [
        "What each domain's first phase taught: held-out CE on the domain at the end of its first phase minus the"
        " night before the domain first appears (mean over seeds; negative is learning). "
        + ", ".join(f"{d}: nights {first[d]}-{e1[d]}" for d in e1)
        + ".",
        f"  {'arm':32s} {'seeds':>5s} "
        + " ".join(f"{d:>9s}" for d in e1)
        + f" {'mean':>9s}",
    ]
    for a in results:
        runs = _runs(results, a, last)
        if not runs:
            continue
        ch = {
            d: float(
                np.mean(
                    [
                        r[e1[d]]["eval"][d]["ce"] - r[first[d] - 1]["eval"][d]["ce"]
                        for r in runs
                    ]
                )
            )
            for d in e1
        }
        lines.append(
            f"  {a:32s} {len(runs):5d} "
            + " ".join(f"{ch[d]:+9.3f}" for d in e1)
            + f" {np.mean(list(ch.values())):+9.3f}"
        )
    return "\n".join(lines)


def scale_report(small, large, A, names=("GPT-2 124M", "GPT-2 medium 355M")):
    """The same arms at two model sizes (small: the earlier runs' results for them): learned, lost, general English at
    the end and its rise from the model's own score before any learning, drift, and the gain on the first day of each
    new domain by the end of that day and after the night (means over seeds)."""
    import numpy as np

    last = len(A["schedule_of"]) - 1
    g = A.get("general")
    nights = [n for n in range(1, last + 1) if is_switch(A, n)]
    lines = [
        f"The same arms at two sizes. learned and lost as in the questions below; {g} end: general English at the end"
        f" of the stream; {g} rise: the same minus the model's own score before any learning (each size starts from"
        " its own); drift: KL from the model's own start on its own samples; first-day gain: the drop in CE on a new"
        " domain's first day, by the end of that day (none for the nightly arms) and after the night. Means over the"
        " seeds each run finished.",
        "",
        f"  {'arm':31s} {'model':>17s} {'seeds':>5s} {'learned':>8s} {'lost':>7s} {g + ' end':>8s} {g + ' rise':>8s}"
        f" {'drift':>7s} {'first-day gain':>16s}",
    ]
    for a in large:
        for label, res in ((names[0], small), (names[1], large)):
            runs = _runs(res, a, last) if a in res else []
            if not runs:
                continue
            lk = _learn_keep(runs, A)
            gs = sameday_gains(runs, A, nights) if nights else []
            web0 = float(np.mean([r[0]["eval"][g]["ce"] for r in runs]))
            web = float(np.mean([v[2][g] for v in lk]))
            gain = (
                f"{np.mean([x['1'] for x in gs]):.3f} / {np.mean([x['night'] for x in gs]):.3f}"
                if gs
                else "-"
            )
            lines.append(
                f"  {a:31s} {label:>17s} {len(runs):5d} {np.mean([v[0] for v in lk]):8.3f}"
                f" {np.mean([v[1] - v[0] for v in lk]):7.3f} {web:8.3f} {web - web0:+8.3f}"
                f" {np.mean([v[3] for v in lk]):7.3f} {gain:>16s}"
            )
    return "\n".join(lines)


def midday_shifts(runs, A, nights):
    """Per run: general English (A['general'] CE) at each mark of the day and after the night, minus at the start of the
    day, averaged over the given days, and 'worst', the mean over the days of the day's highest point. An arm that learns
    only at night does not move during the day. None for a day arm run without mid-day probes."""
    g = A["general"]
    out = []
    for r in runs:
        per = {q: [] for q in MARKS + ("night", "worst")}
        for n in nights:
            md = r[n].get("midday")
            if md is None and r[n].get("day") is not None:
                return None
            w0 = md["0"][g] if md else r[n - 1]["eval"][g]["ce"]
            ws = [(md[q][g] if md and q in md else w0) - w0 for q in MARKS]
            for q, w in zip(MARKS, ws):
                per[q].append(w)
            per["night"].append(r[n]["eval"][g]["ce"] - w0)
            per["worst"].append(max([0.0] + ws))
        out.append({q: sum(v) / len(v) for q, v in per.items()})
    return out


def midday_report(results, A):
    """General English during the day: what an always-on learner would show between consolidations."""
    import numpy as np

    last = len(A["schedule_of"]) - 1
    g = A.get("general")
    lines = [
        f"General English during the day: {g} CE at a quarter, half and three quarters of the day's text, at the end"
        " of the day and after the night, minus its value at the start of the day (nats; mean (sd) over seeds;"
        " positive is worse). 'worst': the mean over days of the day's highest point. An arm that learns only at"
        " night does not move during the day; a day arm run without mid-day probes is left out."
    ]
    for gname, nights in _day_groups(A):
        if not nights:
            continue
        lines += [
            "",
            f"{gname} (nights {nights[0]}-{nights[-1]}, {len(nights)} days)"
            if len(nights) > 6
            else f"{gname} (nights {nights})",
            f"  {'arm':32s} {'seeds':>5s} "
            + " ".join(f"{'at ' + q:>16s}" for q in ("1/4", "1/2", "3/4"))
            + f" {'end of day':>16s} {'after night':>16s} {'worst':>16s}",
        ]
        for a in results:
            runs = _runs(results, a, last)
            if not runs:
                continue
            sh = midday_shifts(runs, A, nights)
            if sh is None:
                continue
            cols = []
            for q in MARKS + ("night", "worst"):
                v = [x[q] for x in sh]
                cols.append(
                    f"{np.mean(v):+8.4f} ({np.std(v, ddof=1) if len(v) > 1 else 0.0:.4f})"
                )
            lines.append(f"  {a:32s} {len(runs):5d} " + " ".join(cols))
    return "\n".join(lines)


def dream_share(rec, cls="general", night=False):
    """The share of class `cls` among a record's self-written dreams (counts in dream_kinds): all of a day arm's day,
    or a nightly arm's night; with night=True, a day arm's own night (the deep night, or day_fast_dreamnight's night of
    dreams). None if the record has none."""
    src = (rec.get("night_rec") or {}) if night else rec
    tot = {}
    for v in (src.get("dream_kinds") or {}).values():
        for kind in ("free", "cued"):
            for k, m in (v.get(kind) or {}).items():
                tot[k] = tot.get(k, 0) + m
    t = sum(tot.values())
    return tot.get(cls, 0) / t if t else None


def pool_stat(rec, key, night=False):
    """A statistic of a record's first pool of dreams (dream_stats: a day arm's first stretch, a nightly arm's night),
    with night=True of a day arm's own night; the mean over dreamers, or None."""
    src = (rec.get("night_rec") or {}) if night else rec
    v = [
        x[key]
        for x in (src.get("dream_stats") or {}).values()
        if x.get(key) is not None
    ]
    return sum(v) / len(v) if v else None


def _night_mean(runs, n, f):
    v = [f(r[n]) for r in runs if len(r) > n]
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def dream_health_report(results, A, nights=HEALTH_NIGHTS):
    """Whether the dreams stay healthy, night by night (mean over seeds): the share of general English in them, and the
    share of degenerate dreams and the mean entropy of the first pool. A day arm with a night of its own (the deep
    night, or day_fast_dreamnight's night of dreams) has a second row for that night's dreams."""
    last = len(A["schedule_of"]) - 1
    ns = [n for n in nights if 1 <= n <= last]
    lines = [
        "Dream health, night by night (mean over seeds). General English: the share of the dreams the classifier"
        " calls general English (all of a day arm's day; a nightly arm's night). Degenerate and entropy: the first"
        " pool (a day arm's first stretch, scored by the morning self; a nightly arm's night, by the bedtime self):"
        f" degenerate when under {A.get('degen_unique', 0.3)} of its tokens are distinct or its entropy is above"
        f" {A.get('degen_entropy', 6.0)}; entropy of the predictions along the dreams. 'night': the dreams of a day"
        " arm's own night (the deep night, scored by its teacher; or day_fast_dreamnight's night of dreams)."
    ]
    if not ns:
        return "\n".join(lines + ["  (no nights to show yet)"])
    head = f"  {'arm':33s} {'seeds':>5s} " + " ".join(f"{'n' + str(n):>6s}" for n in ns)
    measures = (
        (
            "general English in the dreams (%)",
            lambda r, nt: dream_share(r, night=nt),
            100.0,
            "{:6.1f}",
        ),
        (
            "degenerate dreams in the first pool (%)",
            lambda r, nt: pool_stat(r, "degenerate", nt),
            100.0,
            "{:6.1f}",
        ),
        (
            "mean entropy of the first pool (nats)",
            lambda r, nt: pool_stat(r, "entropy", nt),
            1.0,
            "{:6.2f}",
        ),
    )
    for title, f, scale, fmt in measures:
        rows = []
        for a in results:
            runs = _runs(results, a, last)
            if not runs:
                continue
            for nt in (False, True):
                vals = [_night_mean(runs, n, lambda r: f(r, nt)) for n in ns]
                if all(v is None for v in vals):
                    continue
                label = a + (", night" if nt else "")
                rows.append(
                    f"  {label:33s} {len(runs):5d} "
                    + " ".join(
                        fmt.format(scale * v) if v is not None else f"{'-':>6s}"
                        for v in vals
                    )
                )
        if rows:
            lines += ["", title, head] + rows
    return "\n".join(lines)


def _by_night(runs, f, last):
    """Mean over runs of f(record) for nights 1..last (None ignored; nan where every run has None)."""
    import numpy as np

    return np.arange(1, last + 1), np.array(
        [
            np.nan if v is None else v
            for v in (_night_mean(runs, n, f) for n in range(1, last + 1))
        ],
        float,
    )


def day_plot(results, A, path=None, title="", refs=()):
    """Run 26's figure with run 27's panels: (a) the same-day curve on the first day of each new domain; (b) learned
    against lost; (c) general English kept by the learner alone, night by night; (d) each domain's CE at the end of its
    first phase; (e) the share of general English in the dreams, night by night; (f) the share of degenerate dreams in
    the first pool. Arms in `refs` (earlier runs' references) are drawn lighter, with hollow markers; a day arm's own
    night is drawn dotted in (e) and (f)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    import numpy as np

    last = len(A["schedule_of"]) - 1
    g = A.get("general")
    arms = [a for a in results if _runs(results, a, last)]
    refs = set(refs)
    marks = [st - 0.5 for d, st, en in _phases(A)[1:]]
    fig, ax = plt.subplots(2, 3, figsize=(27, 13))

    def kw(a):
        return dict(lw=1.3, alpha=0.55) if a in refs else dict(lw=2.0, alpha=1.0)

    xs = [0.0, 0.25, 0.5, 0.75, 1.0, 1.35]
    nights = [n for n in range(1, last + 1) if is_switch(A, n)]
    for a in arms:
        runs = _runs(results, a, last)
        col, ls = STYLE.get(a, ("#555555", "-"))
        gs = sameday_gains(runs, A, nights)
        ys = [0.0] + [float(np.mean([x[q] for x in gs])) for q in MARKS + ("night",)]
        ax[0, 0].plot(
            xs,
            ys,
            ls,
            color=col,
            marker="o",
            mfc="none" if a in refs else col,
            label=f"{a} ({len(runs)})",
            **kw(a),
        )
    ax[0, 0].set_xticks(xs)
    ax[0, 0].set_xticklabels(
        ["start", "1/4", "1/2", "3/4", "end of day", "after night"]
    )
    ax[0, 0].set_ylabel(
        "drop in CE on the day's domain since the start of the day (nats)"
    )
    ax[0, 0].set_title(
        "(a) The same-day benefit, first day of each new domain", fontsize=10
    )
    ax[0, 0].legend(fontsize=7)
    for a in arms:
        runs = _runs(results, a, last)
        col, ls = STYLE.get(a, ("#555555", "-"))
        lk = _learn_keep(runs, A)
        x, y = (
            float(np.mean([v[0] for v in lk])),
            float(np.mean([v[1] - v[0] for v in lk])),
        )
        if a in refs:
            ax[0, 1].scatter(
                [x], [y], s=70, facecolors="none", edgecolors=col, linewidths=1.6
            )
        else:
            ax[0, 1].scatter(
                [x], [y], color=col, s=80, edgecolor="#333333", linewidth=0.6
            )
        ax[0, 1].annotate(
            f"{a}\n{g} {np.mean([v[2].get(g, np.nan) for v in lk]):.3f}",
            (x, y),
            fontsize=7,
            xytext=(5, 4),
            textcoords="offset points",
            alpha=0.7 if a in refs else 1.0,
        )
    ax[0, 1].axhline(0.0, color="#bbbbbb", lw=0.8, ls="--")
    ax[0, 1].set_xlabel("learned: mean CE at the end of each domain's first phase")
    ax[0, 1].set_ylabel("lost: end minus learned")
    ax[0, 1].set_title("(b) Learning against keeping (hollow: references)", fontsize=10)
    for a in arms:
        runs = _runs(results, a, last)
        col, ls = STYLE.get(a, ("#555555", "-"))
        ys = np.mean(
            [[r[n]["eval"][g]["ce"] for n in range(last + 1)] for r in runs], 0
        )
        ax[0, 2].plot(range(last + 1), ys, ls, color=col, label=a, **kw(a))
    ax[0, 2].set_ylabel(f"{g} CE, learner alone")
    ax[0, 2].set_title(
        f"(c) General English ({g}) kept by the learner alone", fontsize=10
    )
    ax[0, 2].legend(fontsize=7)
    e1 = {d: n for d, n in _end1(A).items() if n}
    w = 0.8 / max(1, len(arms))
    hatch = {"-": "", "--": "//", ":": "..", "-.": "xx"}
    for i, a in enumerate(arms):
        runs = _runs(results, a, last)
        col, ls = STYLE.get(a, ("#555555", "-"))
        v = [
            float(np.mean([r[n]["eval"][d]["ce"] for r in runs])) for d, n in e1.items()
        ]
        ax[1, 0].bar(
            np.arange(len(e1)) + i * w - 0.4 + w / 2,
            v,
            w,
            color=col,
            label=a,
            hatch=hatch.get(ls, ""),
            edgecolor="#ffffff",
            linewidth=0.5,
            alpha=0.5 if a in refs else 1.0,
        )
    ax[1, 0].set_xticks(range(len(e1)))
    ax[1, 0].set_xticklabels(list(e1))
    if e1 and arms:
        lo = min(
            r[n]["eval"][d]["ce"]
            for a in arms
            for r in _runs(results, a, last)
            for d, n in e1.items()
        )
        ax[1, 0].set_ylim(lo - 0.3, None)
    ax[1, 0].set_ylabel("CE at the end of the domain's first phase")
    ax[1, 0].set_title(
        "(d) Content against form: each domain as first learned", fontsize=10
    )
    ax[1, 0].legend(fontsize=7)
    has_mid = any(
        r[n].get("midday")
        for a in arms
        for r in _runs(results, a, last)
        for n in range(1, last + 1)
    )
    panels = [
        (
            ax[1, 1],
            lambda r, nt: dream_share(r, night=nt),
            100.0,
            "(e) General English in the dreams (%), night by night\n(all of a day arm's day; a nightly arm's night; dotted: a day arm's night)",
        )
    ]
    if not has_mid:
        panels.append(
            (
                ax[1, 2],
                lambda r, nt: pool_stat(r, "degenerate", nt),
                100.0,
                "(f) Degenerate dreams in the first pool (%), night by night\n(a day arm's first stretch; a nightly arm's night; dotted: a day arm's night)",
            )
        )
    for axx, f, scale, ttl in panels:
        for a in arms:
            runs = _runs(results, a, last)
            col, ls = STYLE.get(a, ("#555555", "-"))
            for nt in (False, True):
                x, y = _by_night(runs, lambda r: f(r, nt), last)
                if not np.isfinite(y).any():
                    continue
                if nt:
                    axx.plot(
                        x,
                        scale * y,
                        ":",
                        color=col,
                        marker=".",
                        ms=3,
                        lw=1.0,
                        alpha=kw(a)["alpha"],
                        label=f"{a}, night",
                    )
                else:
                    axx.plot(x, scale * y, ls, color=col, label=a, **kw(a))
        axx.set_ylim(-2, 102)
        axx.set_title(ttl, fontsize=10)
        axx.legend(fontsize=6, ncol=2)
    if has_mid:  # run 29: (f) general English during the day
        xs6 = [0.0, 0.25, 0.5, 0.75, 1.0, 1.35]
        all_days = list(range(1, last + 1))
        for a in arms:
            sh = midday_shifts(_runs(results, a, last), A, all_days)
            if sh is None:
                continue
            col, ls = STYLE.get(a, ("#555555", "-"))
            ys = [0.0] + [
                float(np.mean([x[q] for x in sh])) for q in MARKS + ("night",)
            ]
            ax[1, 2].plot(
                xs6,
                ys,
                ls,
                color=col,
                marker="o",
                mfc="none" if a in refs else col,
                label=a,
                **kw(a),
            )
        ax[1, 2].axhline(0.0, color="#bbbbbb", lw=0.8, ls="--")
        ax[1, 2].set_xticks(xs6)
        ax[1, 2].set_xticklabels(
            ["start", "1/4", "1/2", "3/4", "end of day", "after night"]
        )
        ax[1, 2].set_ylabel(f"{g} CE minus at the start of the day (nats)")
        ax[1, 2].set_title(
            f"(f) General English during the day ({g}; mean over all days; up is worse)",
            fontsize=10,
        )
        ax[1, 2].legend(fontsize=7)
    for axx in (ax[0, 2], ax[1, 1]) + (() if has_mid else (ax[1, 2],)):
        for m in marks:
            axx.axvline(m, color="#999999", lw=0.8, ls=":")
        axx.set_xlabel("night")
        axx.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle(
        title or "Run 31: bunched or shuffled repeats by day, on GPT-2 medium (355M)",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    if path:
        fig.savefig(path, dpi=80)
    return fig
