"""Split a gpt2capNN.py file into the gpt2cap package, moving every top-level statement verbatim.

Usage (from the project folder):
    python3 tools/split.py gpt2cap31.py /path/to/new/gpt2cap
    python3 tools/verify.py gpt2cap31.py /path/to/new        # the folder that holds gpt2cap/

Write to a new folder, verify, then replace ./gpt2cap with it.

PLAN says which module each top-level name goes to. A new run file that adds functions or tables stops with
"unplaced: <name>": add the name to the right module's list in PLAN (in the original file's order). The only
hand edits the script makes are the config.<switch> reads and the local import of run_day_arm in run_arm.
"""
import ast, io, os, sys, tokenize, builtins

SRC, OUT = sys.argv[1], sys.argv[2]
src = open(SRC).read()
lines = src.splitlines(keepends=True)
tree = ast.parse(src)

FLAGS = ("DEV", "AUTOCAST", "KV_CACHE", "CKPT_HALF")


def node_name(n):
    if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
        return n.name
    if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
        return n.targets[0].id
    return None


# module per top-level name; order inside each module follows the original file
PLAN = {
    "config": "DEV AUTOCAST KV_CACHE CKPT_HALF now _ac",
    "models": "LoraLinear LORA_TARGETS wrap_lora _dims new_lora composite composite_upper _opt_state Expert "
    "original_expert arm_lr arm_rank arm_scale arm_cut make_expert bud_from load_expert",
    "dreams": "write_dreams cache_lengths cache_check dream_target learn teacher_top dream_stats",
    "measure": "_FROZEN_LP POS_BUCKETS token_lp mixture_lp _lp_cached by_position _eval_one evaluate _mix_dist "
    "drift_kl kl_from unigram_tables classify_each classify blended",
    "stores": "Store replay_cap ReplayStore",
    "arms": "ARMS ARM_TEXT spec_name spec_dict expand_schedule is_switch route _r _ratio _spread",
    "style": "STYLE PALETTE FRONTIER class_colors",
    "night": "night _pct night_windows _evaluate_arm run_arm finish_arm sweep_dreamless",
    "reports": "_phases _nights_of_kind _domains _end1 _probes _composition _cue_composition _mean_curve _runs "
    "_learn_keep summary frontier_report kind_report _auc familiarity_report position_report "
    "dream_economy_report dream_report arm_weights QUESTIONS arm_stats _ms questions_report",
    "compare": "_norm setup_differences record_difference record_gap",
    "ema": "DAY_ANCHORS NIGHT_TEACHERS day_roles ema_tau day_cut day_names make_ema ema_update ema_state load_ema "
    "ema_check _digest _weights _same _moved anchor_checks",
    "day": "set_day_mode system_copy fast_system reset_fast _shares day_plan shuffled_batch live_day dream_night "
    "day_and_night run_day_arm",
    "day_reports": "DAY_QUESTIONS MARKS _start_of_day sameday_gains _day_groups sameday_report content_report "
    "RUN27_QUESTIONS RUN28_QUESTIONS RUN29_QUESTIONS RUN30_QUESTIONS RUN31_QUESTIONS HEALTH_NIGHTS phase_report "
    "scale_report midday_shifts midday_report dream_share pool_stat _night_mean dream_health_report _by_night",
    "plots": "plot questions_plot day_plot",
}
DOCS = {
    "config": "Device and run-wide switches. Set them as `config.KV_CACHE = False` etc.; every module reads them from here.",
    "models": "The networks: LoRA adapters, composite models over GPT-2, and the Expert (a learner with its optimizer).",
    "dreams": "Writing dreams, the distillation targets, and the learning step.",
    "measure": "Measurement: token log-probabilities, the Bayesian mixture, evaluation, drift and the unigram classifiers.",
    "stores": "The stores of past windows: the dream-cue Store and the ReplayStore of real text.",
    "arms": "The arms (every run's experimental conditions), their descriptions, and the schedule helpers.",
    "style": "Colours and line styles of the arms in the figures.",
    "night": "Learning at night: one night, the whole stream for an arm (run_arm), and the dreamless sweep.",
    "reports": "Text reports and the helpers behind them for the nightly arms (runs 23b-25).",
    "compare": "Comparing a run's setup and records with an earlier run's.",
    "ema": "The day's anchors (runs 27+): the moving average of the learner and the checks that weights stayed put.",
    "day": "Learning by day (runs 26+): the day's plan, the live day with microsleeps, the night after, run_day_arm.",
    "day_reports": "Text reports for the day arms (runs 26-31).",
    "plots": "The figures: plot (nightly arms), questions_plot, day_plot.",
}
STDLIB = {
    "os": "import os", "json": "import json", "time": "import time", "math": "import math",
    "copy": "import copy", "contextlib": "import contextlib", "torch": "import torch",
    "nn": "import torch.nn as nn", "F": "import torch.nn.functional as F",
}

where = {nm: mod for mod, s in PLAN.items() for nm in s.split()}
segments = {mod: [] for mod in PLAN}
prev_end = 0
seen = set()
for n in tree.body:
    nm = node_name(n)
    if nm is None:  # docstring and imports: handled by hand
        prev_end = n.end_lineno
        continue
    assert nm in where, f"unplaced: {nm}"
    assert nm not in seen, f"defined twice: {nm}"
    seen.add(nm)
    chunk = lines[prev_end : n.end_lineno]
    chunk = [l for l in chunk if not l.startswith("# -----")]  # section markers: replaced by module docstrings
    end = n.end_lineno
    # a statement ending in an inline comment keeps the comment lines that continue it (no blank line between)
    if "#" in lines[end - 1]:
        while end < len(lines) and lines[end].lstrip().startswith("#") and not lines[end].startswith("# -----"):
            chunk.append(lines[end])
            end += 1
    segments[where[nm]].append(("".join(chunk), n, nm))
    prev_end = end
missing = set(where) - seen
assert not missing, f"planned but not found: {missing}"


import symtable


def used_names(nodes):
    """Names each statement really looks up in the module's globals (locals and parameters excluded)."""
    out = set()
    for n in nodes:
        code = ast.unparse(n) if hasattr(ast, "unparse") else ast.get_source_segment(src, n)
        top = symtable.symtable(code, "<seg>", "exec")
        todo = [top]
        while todo:
            t = todo.pop()
            for sym in t.get_symbols():
                if not sym.is_referenced():
                    continue
                if t is top:
                    if not sym.is_assigned() and not sym.is_imported():
                        out.add(sym.get_name())
                    elif sym.get_name() not in (node_name(n),):
                        out.add(sym.get_name())
                elif sym.is_global() and not sym.is_declared_global():
                    out.add(sym.get_name())
            todo.extend(t.get_children())
    return out


def flag_to_config(text):
    """Rewrite bare loads of the run-wide switches as config.<name>, so changing config.<name> reaches every module
    (as setting gpt2cap31.<name> did)."""
    toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
    rows = text.splitlines(keepends=True)
    edits = []
    for i, t in enumerate(toks):
        if t.type == tokenize.NAME and t.string in FLAGS:
            prev = toks[i - 1].string if i else ""
            nxt = toks[i + 1].string if i + 1 < len(toks) else ""
            if prev == "." or nxt == "=" and prev in ("(", ","):  # attribute or keyword argument
                continue
            edits.append(t.start)
    for (r, c) in sorted(edits, reverse=True):
        row = rows[r - 1]
        rows[r - 1] = row[:c] + "config." + row[c:]
    return "".join(rows), len(edits)


os.makedirs(OUT, exist_ok=True)
builtin = set(dir(builtins))
report = {}
for mod, segs in segments.items():
    nodes = [n for _, n, _ in segs]
    names = used_names(nodes)
    own = {nm for _, _, nm in segs}
    body = "".join(t for t, _, _ in segs).lstrip("\n")
    nflag = 0
    if mod != "config":
        body, nflag = flag_to_config(body)
    head = [f'"""{DOCS[mod]}"""', ""]
    std = [STDLIB[k] for k in STDLIB if k in names]
    head += std
    if nflag:
        head.append("from . import config")
    deps = {}
    for nm in sorted(names - own - builtin):
        if nm in FLAGS and mod != "config":
            continue
        if nm in where:
            deps.setdefault(where[nm], []).append(nm)
        elif nm not in STDLIB:
            deps.setdefault("?", []).append(nm)
    for d in [m for m in PLAN if m in deps]:
        head.append(f"from .{d} import {', '.join(deps[d])}")
    unresolved = deps.get("?", [])
    report[mod] = (len(segs), sorted(deps), unresolved, nflag)
    open(os.path.join(OUT, f"{mod}.py"), "w").write("\n".join(head) + "\n\n\n" + body)

for mod, (k, d, u, f) in report.items():
    print(f"{mod:12s} {k:3d} defs  deps={','.join(m for m in d if m != '?')}  flags->config={f}  free(not top-level)={u}")

# night.run_arm hands day arms to day.run_day_arm, and day.py builds on night.py: import it where it is used
p = os.path.join(OUT, "night.py")
t = open(p).read()
t = t.replace("from .day import run_day_arm\n", "", 1)
old = '    if arm.get("day"):\n        return run_day_arm(\n'
new = ('    if arm.get("day"):\n'
       '        from .day import run_day_arm  # imported here: day.py imports this module\n\n'
       '        return run_day_arm(\n')
assert t.count(old) == 1
open(p, "w").write(t.replace(old, new))

# __init__: the package's guide, the original run docstring, and every name re-exported
orig_doc = ast.get_docstring(tree, clean=False)
guide = """The GPT-2 continual-learning experiments (runs 23b-31), split out of gpt2cap31.py.

Modules, in dependency order:
""" + "\n".join(f"  {m:12s} {DOCS[m]}" for m in PLAN) + """

Every name is re-exported here, so `import gpt2cap as m` works where `import gpt2cap31 as m` did. The run-wide
switches are the one exception: change them on gpt2cap.config (`gpt2cap.config.KV_CACHE = False`), since setting
`gpt2cap.KV_CACHE` would only rebind the copy in this namespace.

------------------------------------------------------------------------------------------------------------------
""" + orig_doc
init = ['"""' + guide + '"""', ""]
for mod, segs in segments.items():
    init.append(f"from .{mod} import {', '.join(nm for _, _, nm in segs)}")
init.append("from . import config")
open(os.path.join(OUT, "__init__.py"), "w").write("\n".join(init) + "\n")
