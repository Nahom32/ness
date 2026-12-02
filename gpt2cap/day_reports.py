"""Text reports for the day arms (runs 26-31)."""

from .arms import is_switch, spec_dict
from .reports import _end1, _learn_keep, _runs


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
