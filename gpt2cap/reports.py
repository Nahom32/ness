"""Text reports and the helpers behind them for the nightly arms (runs 23b-25)."""

from .models import _dims, arm_cut, arm_lr, arm_rank, wrap_lora
from .measure import POS_BUCKETS
from .arms import ARMS, is_switch, spec_dict, spec_name
from .night import _pct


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
