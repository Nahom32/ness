"""Check a gpt2cap package against the single file it was split from: the same definitions (by syntax tree), every
global lookup resolving to the same object, equal data tables, and every module importable on its own.

Usage: python3 tools/verify.py gpt2cap31.py <folder that holds gpt2cap/>   (exit code 1 on any difference)
"""
import ast, importlib, importlib.util, os, sys, symtable, builtins

ORIG, PKG_PARENT = sys.argv[1], sys.argv[2]
FLAGS = {"DEV", "AUTOCAST", "KV_CACHE", "CKPT_HALF"}


class Norm(ast.NodeTransformer):
    def visit_Attribute(self, n):  # config.X -> X
        self.generic_visit(n)
        if isinstance(n.value, ast.Name) and n.value.id == "config" and n.attr in FLAGS:
            return ast.copy_location(ast.Name(id=n.attr, ctx=n.ctx), n)
        return n

    def visit_ImportFrom(self, n):  # the one local import in run_arm
        if n.module == "day" and n.level == 1:
            return None
        return n


def defs(path):
    t = ast.parse(open(path).read())
    out = {}
    for n in t.body:
        nm = getattr(n, "name", None)
        if nm is None and isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
            nm = n.targets[0].id
        if nm:
            out[nm] = ast.dump(Norm().visit(n))
    return out


orig = defs(ORIG)
pkg_dir = os.path.join(PKG_PARENT, "gpt2cap")
new, home = {}, {}
for f in sorted(os.listdir(pkg_dir)):
    if f.endswith(".py") and f != "__init__.py":
        for nm, d in defs(os.path.join(pkg_dir, f)).items():
            assert nm not in new, f"{nm} defined twice"
            new[nm], home[nm] = d, f[:-3]
errors = []
if set(orig) != set(new):
    errors.append(f"names differ: only original {set(orig) - set(new)}, only package {set(new) - set(orig)}")
for nm in orig:
    if nm in new and orig[nm] != new[nm]:
        errors.append(f"definition differs: {nm}")
print(f"[1] {len(orig)} top-level definitions compared by AST: {'all identical' if not errors else 'DIFFERENCES'}")

# import both and check every global lookup resolves to the counterpart of the original's object
spec = importlib.util.spec_from_file_location("gpt2cap31", ORIG)
O = importlib.util.module_from_spec(spec)
spec.loader.exec_module(O)
sys.path.insert(0, PKG_PARENT)
P = importlib.import_module("gpt2cap")
mods = {m: importlib.import_module(f"gpt2cap.{m}") for m in set(home.values())}


def global_refs(src):
    out, todo = set(), [symtable.symtable(src, "<m>", "exec")]
    top = todo[0]
    while todo:
        t = todo.pop()
        for s in t.get_symbols():
            if s.is_referenced() and (t is top and not s.is_assigned() and not s.is_imported()
                                      or t is not top and s.is_global()):
                out.add(s.get_name())
        todo.extend(t.get_children())
    return out


nres = 0
for m, mod in mods.items():
    refs = global_refs(open(mod.__file__).read())
    for g in sorted(refs):
        if g in FLAGS or g == "config":
            continue
        nres += 1
        if g in mod.__dict__:
            a, b = mod.__dict__[g], getattr(O, g, None)
            if hasattr(a, "__module__") and getattr(a, "__module__", "").startswith("gpt2cap."):
                if a.__qualname__ != getattr(b, "__qualname__", None):
                    errors.append(f"{m}: {g} resolves to the wrong object")
            elif callable(a) or isinstance(a, type(os)):
                if a is not b:
                    errors.append(f"{m}: {g} is a different library object")
            elif a is not b and a != b:
                errors.append(f"{m}: {g} value differs")
        elif not hasattr(builtins, g) and g not in ("run_day_arm",) and g not in {
            # names imported inside functions in the original too
            "np", "plt", "matplotlib", "MaxNLocator", "warnings", "textwrap", "hashlib", "GPT2Model"}:
            errors.append(f"{m}: global {g} does not resolve")
print(f"[2] {nres} module-global lookups checked across {len(mods)} modules")

for nm in ("ARMS", "ARM_TEXT", "STYLE", "PALETTE", "FRONTIER", "QUESTIONS", "DAY_QUESTIONS", "RUN31_QUESTIONS",
           "HEALTH_NIGHTS", "POS_BUCKETS", "LORA_TARGETS", "DEV", "AUTOCAST", "KV_CACHE", "CKPT_HALF"):
    if getattr(P, nm) != getattr(O, nm):
        errors.append(f"data differs: {nm}")
missing = [n for n in orig if not hasattr(P, n)]
if missing:
    errors.append(f"not re-exported: {missing}")
print(f"[3] data tables equal; all {len(orig)} names re-exported by the package")

# each module imports on its own, in a fresh interpreter (catches import cycles hidden by import order)
import subprocess
for m in sorted(mods):
    r = subprocess.run([sys.executable, "-c", f"import gpt2cap.{m}"], cwd=PKG_PARENT, capture_output=True, text=True)
    if r.returncode:
        errors.append(f"import gpt2cap.{m} alone fails: {r.stderr.strip().splitlines()[-1]}")
print(f"[4] each of {len(mods)} modules imported on its own in a fresh interpreter")

# the switch still reaches the code that reads it
mods["config"].KV_CACHE = False
src = open(mods["dreams"].__file__).read()
assert "config.KV_CACHE" in src and mods["dreams"].config.KV_CACHE is False

# comments: every two adjacent non-blank lines of the original (after its imports) are adjacent in some module, so
# no comment was separated from the code it belongs to (the syntax-tree check above cannot see comments)
import re


def norm_line(l):
    return re.sub(r"\bconfig\.(" + "|".join(FLAGS) + r")\b", r"\1", l.rstrip())


def pairs(text_lines):
    out = set()
    for a, b in zip(text_lines, text_lines[1:]):
        if a.strip() and b.strip():
            out.add((norm_line(a), norm_line(b)))
    return out


orig_lines = open(ORIG).read().splitlines()
body = [n for n in ast.parse("\n".join(orig_lines)).body if not isinstance(n, (ast.Expr, ast.Import, ast.ImportFrom))]
# the split points: between one top-level statement (with any comment lines continuing its inline comment) and the
# next (with the comment lines directly above it); lines are 1-based
cuts = set()
for prev, n in zip(body, body[1:]):
    end = prev.end_lineno
    if "#" in orig_lines[end - 1]:
        while end < n.lineno - 1 and orig_lines[end].lstrip().startswith("#"):
            end += 1
    cuts.add(end)  # the pair (end, end + 1) may be split
want = set()
for i in range(body[0].lineno - 1, len(orig_lines) - 1):
    a, b = orig_lines[i], orig_lines[i + 1]
    if a.strip() and b.strip() and (i + 1) not in cuts and not (a.startswith("# -----") or b.startswith("# -----")):
        want.add((norm_line(a), norm_line(b)))
have = set()
for f in os.listdir(pkg_dir):
    if f.endswith(".py"):
        t = open(os.path.join(pkg_dir, f)).read()
        t = re.sub(r"\n *from \.day import run_day_arm[^\n]*\n\n", "\n", t)  # the one inserted line
        have |= pairs(t.splitlines())
lost = sorted(want - have)
for a, b in lost[:10]:
    errors.append(f"lines no longer adjacent: {a.strip()[:60]!r} / {b.strip()[:60]!r}")
print(f"[5] {len(want)} pairs of adjacent lines (comments included) kept together: "
      f"{'all' if not lost else f'{len(lost)} separated'}")

print("\nERRORS:\n  " + "\n  ".join(errors) if errors else "\nOK: no differences")
sys.exit(1 if errors else 0)
