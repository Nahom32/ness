"""Comparing a run's setup and records with an earlier run's."""

import json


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
