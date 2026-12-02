"""Learning by day (runs 26+): the day's plan, the live day with microsleeps, the night after, run_day_arm."""

import os
import math
import copy
import torch
import torch.nn as nn
from . import config
from .config import now
from .models import Expert, arm_lr, composite_upper, load_expert, make_expert, original_expert
from .dreams import dream_stats, learn, teacher_top, write_dreams
from .measure import _FROZEN_LP, blended, classify, kl_from, token_lp
from .stores import Store
from .arms import ARMS, _r, spec_dict, spec_name
from .night import _evaluate_arm, night, night_windows
from .ema import _digest, _moved, _same, _weights, day_cut, day_names, day_roles, ema_state, ema_tau, ema_update, load_ema, make_ema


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
        .to(config.DEV)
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
    offload = dawn and len(cycles) == 1 and config.DEV == "cuda"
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
                    top=(top[0][idx].to(config.DEV), top[1][idx].to(config.DEV)),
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
        morning.model.to(config.DEV)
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
    gd = torch.Generator(device=config.DEV).manual_seed(8_000_009 * (seed + 1) + 104_729 * n)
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
    if config.DEV == "cuda":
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
    gd = torch.Generator(device=config.DEV).manual_seed(6_000_007 * (seed + 1) + 104_729 * n)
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
    if config.DEV == "cuda":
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
