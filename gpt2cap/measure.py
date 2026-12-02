"""Measurement: token log-probabilities, the Bayesian mixture, evaluation, drift and the unigram classifiers."""

import torch
import torch.nn.functional as F
from . import config


# exactly; True: in bfloat16 as in runs 24-26 (half the size; over a whole stream a resumed arm
# can end 1e-5 nats or more away from an uninterrupted one)
_FROZEN_LP = {}
POS_BUCKETS = ((0, 16), (16, 32), (32, 64), (64, 128), (128, 100000))


@torch.no_grad()
def token_lp(expert, x, bs):
    out = []
    for i in range(0, x.size(0), bs):
        b = x[i : i + bs].to(config.DEV)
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
        b = samples[i : i + bs].to(config.DEV)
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
        b = x[i : i + bs].to(config.DEV)[:, :-1]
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
    return names, torch.stack(rows).to(config.DEV)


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
