"""The GPT-2 continual-learning experiments (runs 23b-31), split out of gpt2cap31.py.

Modules, in dependency order:
  config       Device and run-wide switches. Set them as `config.KV_CACHE = False` etc.; every module reads them from here.
  models       The networks: LoRA adapters, composite models over GPT-2, and the Expert (a learner with its optimizer).
  dreams       Writing dreams, the distillation targets, and the learning step.
  measure      Measurement: token log-probabilities, the Bayesian mixture, evaluation, drift and the unigram classifiers.
  stores       The stores of past windows: the dream-cue Store and the ReplayStore of real text.
  arms         The arms (every run's experimental conditions), their descriptions, and the schedule helpers.
  style        Colours and line styles of the arms in the figures.
  night        Learning at night: one night, the whole stream for an arm (run_arm), and the dreamless sweep.
  reports      Text reports and the helpers behind them for the nightly arms (runs 23b-25).
  compare      Comparing a run's setup and records with an earlier run's.
  ema          The day's anchors (runs 27+): the moving average of the learner and the checks that weights stayed put.
  day          Learning by day (runs 26+): the day's plan, the live day with microsleeps, the night after, run_day_arm.
  day_reports  Text reports for the day arms (runs 26-31).
  plots        The figures: plot (nightly arms), questions_plot, day_plot.

Every name is re-exported here, so `import gpt2cap as m` works where `import gpt2cap31 as m` did. The run-wide
switches are the one exception: change them on gpt2cap.config (`gpt2cap.config.KV_CACHE = False`), since setting
`gpt2cap.KV_CACHE` would only rebind the copy in this namespace.

------------------------------------------------------------------------------------------------------------------
Run 31: bunched or shuffled repeats by day, on GPT-2 medium (355M), over the same 38-day stream and text as runs
23b-30.

Run 30 found that on GPT-2 medium the designs that learn by day keep general English nearly as well as learning at night,
but learn much less: the evening design 0.16 nats less than the night (0.03 on GPT-2), the moving average 0.30 (0.05). The
losses show on held-out text, on familiar domains and at the end of the day, which looks like overfitting: by day each
batch of the same 16 windows is learned three times within four arrivals, and the day ends with a burst of repeats of its
last batches, while at night the repeats are a whole pass apart.

Run 31 changes the day's repeats. Per arm (the defaults reproduce runs 26-30):
  repeats="shuffled"   every repeat is a fresh batch drawn at random from the windows that have arrived so far today
                       (all of the day's windows after the last arrival): the same number of text steps at the same
                       times, but no batch is learned twice and the day does not end with repeats of its last batches;
  evening_passes=k     (with microsleeps="evening" and day_repeats=0) each window is learned once as it arrives, and the
                       day's text k more times in shuffled passes in the evening, each text step followed by a dream
                       step as by day, before the evening block.
The draws come from their own generator, so the dreams and the dream batches are those of the same plan with bunched
repeats.

Experts: lora (rank-r adapters on the four linear layers of every GPT-2 block, B zero at the start; scale 1 at rank 64,
rank-stabilized 1/sqrt(r) away from it), full (a copy of GPT-2) or upper (trainable copies of the blocks from `cut` up
and of the final layer norm, over GPT-2's own embeddings and lower blocks, frozen and shared). GPT-2 is expert 0 of
every routed arm and never learns; the mixture over experts is Bayesian with a uniform prior, which can cost at most
ln K / T nats per token over the best expert on a T-token window.
"""

from .config import DEV, AUTOCAST, KV_CACHE, CKPT_HALF, now, _ac
from .models import LoraLinear, LORA_TARGETS, wrap_lora, _dims, new_lora, composite, composite_upper, _opt_state, Expert, original_expert, arm_lr, arm_rank, arm_scale, arm_cut, make_expert, bud_from, load_expert
from .dreams import write_dreams, cache_lengths, cache_check, dream_target, learn, teacher_top, dream_stats
from .measure import _FROZEN_LP, POS_BUCKETS, token_lp, mixture_lp, _lp_cached, by_position, _eval_one, evaluate, _mix_dist, drift_kl, kl_from, unigram_tables, classify_each, classify, blended
from .stores import Store, replay_cap, ReplayStore
from .arms import ARMS, ARM_TEXT, spec_name, spec_dict, expand_schedule, is_switch, route, _r, _ratio, _spread
from .style import STYLE, PALETTE, FRONTIER, class_colors
from .night import night, _pct, night_windows, _evaluate_arm, run_arm, finish_arm, sweep_dreamless
from .reports import _phases, _nights_of_kind, _domains, _end1, _probes, _composition, _cue_composition, _mean_curve, _runs, _learn_keep, summary, frontier_report, kind_report, _auc, familiarity_report, position_report, dream_economy_report, dream_report, arm_weights, QUESTIONS, arm_stats, _ms, questions_report
from .compare import _norm, setup_differences, record_difference, record_gap
from .ema import DAY_ANCHORS, NIGHT_TEACHERS, day_roles, ema_tau, day_cut, day_names, make_ema, ema_update, ema_state, load_ema, ema_check, _digest, _weights, _same, _moved, anchor_checks
from .day import set_day_mode, system_copy, fast_system, reset_fast, _shares, day_plan, shuffled_batch, live_day, dream_night, day_and_night, run_day_arm
from .day_reports import DAY_QUESTIONS, MARKS, _start_of_day, sameday_gains, _day_groups, sameday_report, content_report, RUN27_QUESTIONS, RUN28_QUESTIONS, RUN29_QUESTIONS, RUN30_QUESTIONS, RUN31_QUESTIONS, HEALTH_NIGHTS, phase_report, scale_report, midday_shifts, midday_report, dream_share, pool_stat, _night_mean, dream_health_report, _by_night
from .plots import plot, questions_plot, day_plot
from . import config
