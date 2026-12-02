"""The figures: plot (nightly arms), questions_plot, day_plot."""

from .arms import ARMS, is_switch
from .style import FRONTIER, STYLE, class_colors
from .reports import QUESTIONS, _composition, _cue_composition, _domains, _end1, _learn_keep, _mean_curve, _phases, _probes, _runs, arm_stats
from .day_reports import MARKS, _by_night, dream_share, midday_shifts, pool_stat, sameday_gains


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
