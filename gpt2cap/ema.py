"""The day's anchors (runs 27+): the moving average of the learner and the checks that weights stayed put."""

import copy
import torch
from . import config
from .models import Expert, arm_cut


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
    m = copy.deepcopy(trunk).to(config.DEV).eval()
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
            if len(st) == 1 and config.DEV == "cuda":
                add(
                    "the morning self sat in CPU memory through the day, so it could not be consulted",
                    st[0].get("morning_device") == "cpu",
                )
    return all(ck.values()), ck
