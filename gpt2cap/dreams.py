"""Writing dreams, the distillation targets, and the learning step."""

import torch
import torch.nn.functional as F
from . import config


@torch.no_grad()
def write_dreams(expert, n, length, burn, vocab, gen, chunk=512, prefixes=None):
    """n windows of `length` tokens sampled from `expert`, from a random first token with `burn` tokens dropped, or
    continued from prefixes (n, c) (kept)."""
    out = []
    for i in range(0, n, chunk):
        b = min(chunk, n - i)
        if prefixes is not None:
            x = prefixes[i : i + b].to(config.DEV)
            steps, drop = length - x.size(1), 0
        else:
            x = torch.randint(0, vocab, (b, 1), generator=gen, device=config.DEV)
            steps, drop = length + burn - 1, burn
        toks = [x]
        lg, past = expert.logits(x, cache=config.KV_CACHE, last=True)
        for t in range(steps):
            p = F.softmax(lg[:, -1].float(), -1)
            nxt = torch.multinomial(p, 1, generator=gen)
            toks.append(nxt)
            if t < steps - 1:
                if config.KV_CACHE:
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
    x = x.to(config.DEV)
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
    inp, tgt = x[:, :-1].to(config.DEV), x[:, 1:].to(config.DEV)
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
        tl, _ = teacher.logits(pool[j : j + bs, :-1].to(config.DEV))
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
        b = dreams[i : i + bs].to(config.DEV)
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
