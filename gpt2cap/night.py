"""Learning at night: one night, the whole stream for an arm (run_arm), and the dreamless sweep."""

import os
import math
import torch
from . import config
from .config import now
from .models import bud_from, load_expert, make_expert, original_expert
from .dreams import dream_stats, learn, write_dreams
from .measure import _FROZEN_LP, blended, classify, drift_kl, evaluate, kl_from, token_lp
from .stores import ReplayStore, Store, replay_cap
from .arms import ARMS, _r, _ratio, _spread, is_switch, route, spec_dict, spec_name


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
    if config.DEV == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = now()
    g = torch.Generator().manual_seed(1_000_003 * (seed + 1) + 7919 * n)
    gd = torch.Generator(device=config.DEV).manual_seed(2_000_029 * (seed + 1) + 104_729 * n)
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
    if config.DEV == "cuda":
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
        from .day import run_day_arm  # imported here: day.py imports this module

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
        gb = torch.Generator(device=config.DEV).manual_seed(3_000_017 * (seed + 1))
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
        if config.DEV == "cuda":
            torch.cuda.empty_cache()
    best = min(rows, key=lambda d: d["ce"])
    return best, rows
