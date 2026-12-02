# GPT-2 continual learning: learning by day, dreaming at night

Experiments on teaching GPT-2 a 38-day stream of text without forgetting general English. Each design under test is
an **arm**. Some arms learn at night from the day's text plus *dreams* (text the model writes itself, which it then
learns from). Others learn by day as the text arrives, with short *microsleeps* of dreaming. Every arm is scored on
how much of each new domain it learns and how much general English it keeps.

The current run is **Run 31**, on GPT-2 medium (355M). It tests whether the day arms lose ground because each batch
is repeated too closely in time. See [docs/run31.md](docs/run31.md).

## Layout

```
gpt2cap31.py        the original single-file version of run 31 (kept as the reference; not edited)
gpt2cap/            the same code split into a package
docs/               these docs (three pages are generated from the code)
tools/              scripts to split a run file, verify the split, and regenerate the docs
```

The modules of `gpt2cap/`, each depending only on those above it:

| Module | Contents |
|---|---|
| `config.py` | Device and run-wide switches (`DEV`, `AUTOCAST`, `KV_CACHE`, `CKPT_HALF`), `now()` |
| `models.py` | LoRA adapters, composite models over GPT-2, `Expert` (a learner with its optimizer), `make_expert` |
| `dreams.py` | Writing dreams, distillation targets, `learn` (one training step) |
| `measure.py` | Token log-probabilities, the Bayesian mixture over experts, `evaluate`, drift, unigram classifiers |
| `stores.py` | `Store` (dream cues) and `ReplayStore` (past real text) |
| `arms.py` | `ARMS` and `ARM_TEXT` (every arm and its description), schedule helpers |
| `style.py` | Colours and line styles of the arms in the figures |
| `night.py` | `night()` (one night of learning), `run_arm` (a whole stream for one arm) |
| `ema.py` | The moving average of the learner and the checks that frozen weights stayed put |
| `day.py` | Learning by day: `live_day`, `day_and_night`, `run_day_arm` |
| `compare.py` | Comparing a run's setup and records with an earlier run's |
| `reports.py` | Text reports for the nightly arms |
| `day_reports.py` | Text reports for the day arms |
| `plots.py` | The figures: `plot`, `questions_plot`, `day_plot` |

## Using it

The package holds the experiment's machinery. The driver script isn't in this folder: it loads GPT-2, builds the data
and the run config `A`, and calls the run functions. Every name is re-exported at the top level, so a driver written
for the single file only needs its import changed:

```python
import gpt2cap as m          # was: import gpt2cap31 as m

m.config.KV_CACHE = False    # switches live on m.config (setting m.KV_CACHE would not reach the code)

recs = m.run_arm("day_whole_morning_evening_shuffled", seed, trunk, data, A, out_dir)
```

- `trunk`: GPT-2's transformer, a Hugging Face `GPT2Model` (for example `GPT2Model.from_pretrained("gpt2-medium")`).
- `data`: `dict(train={domain: (N, T+1) token tensor}, val={key: (M, T+1)}, samples=GPT-2's own samples,
  uni=unigram models or None)`.
- `A`: the run's settings. [docs/config-keys.md](docs/config-keys.md) lists every key the code reads.
- `run_arm` returns one record per night and hands day arms to `run_day_arm` itself. It checkpoints to
  `out_dir/ckpt_<arm>_s<seed>.pt` and resumes from there. `finish_arm` deletes the checkpoint.

Reports such as `summary`, `day_plot` and `dream_health_report` take `results = {arm: [records of each seed]}` and `A`.

## Reference

- [docs/run31.md](docs/run31.md): what Run 31 tests and why
- [docs/arms.md](docs/arms.md): all 60 arms, the run that added each, their settings and descriptions *(generated)*
- [docs/questions.md](docs/questions.md): the comparisons each run's reports make *(generated)*
- [docs/config-keys.md](docs/config-keys.md): the keys of `A` and where they are read *(generated)*

## Resources

These are estimates from the code, not measurements. Each night's record holds the real figures: `peak_mem_gb` and
`seconds`.

- **GPU memory:** about 24 GB is the minimum for Run 31's arms, which fine-tune the whole 355M model by day. That
  covers the model, its gradients and Adam's state in 32 bits, plus a frozen GPT-2 and a teaching copy. 40 GB or
  more is comfortable. LoRA arms need far less.
- **Time:** 38 days of 388 steps each, plus dream steps, generation and nightly evaluation. Expect hours per arm and
  seed on one modern GPU, multiplied by the arms and seeds run. CPU is impractical.
- **Disk:** about 4-6 GB per checkpoint for a whole-model arm. `config.CKPT_HALF = True` halves that, but then a
  resumed arm no longer matches an uninterrupted one exactly.
- **Python packages:** `torch`, `transformers`, `numpy`, `matplotlib` (Python 3.9+). Install them and the package
  with `pip install -r requirements.txt`. On a GPU machine, install the torch build for your CUDA version first.

## Tools

```
python3 tools/split.py gpt2cap32.py /tmp/new/gpt2cap     # split a new single-file run into the package
python3 tools/verify.py gpt2cap32.py /tmp/new            # check it matches the file exactly (exit 1 if not)
python3 tools/make_docs.py                               # regenerate docs/arms.md, questions.md, config-keys.md
```

If `split.py` stops with `unplaced: <name>`, the new file added a function or table. Add the name to the right
module in the `PLAN` table at the top of `tools/split.py`, then run it again.
