# Run 31: bunched or shuffled repeats by day

On GPT-2 medium (355M), over the same 38-day stream and text as runs 23b-30.

## Why

Run 30 found that on GPT-2 medium the designs that learn by day keep general English nearly as well as learning at
night, but they learn much less:

| Design | Learned less than learning at night, GPT-2 medium (355M) | On GPT-2 (124M) |
|---|---|---|
| Evening design | 0.16 nats | 0.03 nats |
| Moving average | 0.30 nats | 0.05 nats |

The losses show on held-out text, on familiar domains and at the end of the day, which looks like **overfitting**.
By day, each batch of the same 16 windows is learned three times within four arrivals, and the day ends with a burst
of repeats of its last batches. At night, the repeats are a whole pass apart.

## What changes

Run 31 changes how the day's repeats are scheduled. Each arm can set:

- **`repeats="shuffled"`**: every repeat is a fresh batch drawn at random from the windows that have arrived so far
  that day (all of the day's windows after the last arrival). The text steps keep the same number and the same times,
  but no batch is learned twice and the day doesn't end with repeats of its last batches.
- **`evening_passes=k`** (with `microsleeps="evening"` and `day_repeats=0`): each window is learned once as it arrives.
  In the evening, before the evening block, the day's text is learned k more times in shuffled passes, each text step
  followed by a dream step as by day.

The defaults reproduce runs 26-30. The shuffled draws come from their own random generator, so the dreams and dream
batches are the same as in the matching plan with bunched repeats. Only the repeats differ.

## The new arms

| Arm | Description |
|---|---|
| `day_whole_morning_evening_shuffled` | The evening design (`day_whole_morning_evening_dawn`), with every repeat a fresh batch of the windows that have arrived so far today |
| `day_whole_ema_2day_shuffled` | The two-day moving average (`day_whole_ema_2day`), with every repeat a fresh batch of the windows that have arrived so far today |
| `day_whole_morning_evening_once` | The evening design with each window learned once as it arrives, then two shuffled passes over the day's text in the evening |

Full settings are in [arms.md](arms.md#run-31). The comparisons the reports make are listed under
[Run 31 in questions.md](questions.md#run-31-run31_questions).

## Experts

The arms are built from these kinds of expert:

- **lora**: rank-r adapters on the four linear layers of every GPT-2 block, with B zero at the start. The scale is 1
  at rank 64 and rank-stabilized, 1/sqrt(r), away from it.
- **full**: a copy of the whole of GPT-2.
- **upper**: trainable copies of the blocks from `cut` up and of the final layer norm, over GPT-2's own embeddings
  and lower blocks, which are frozen and shared.

GPT-2 itself is expert 0 of every routed arm and never learns. The mixture over experts is Bayesian with a uniform
prior, which can cost at most ln K / T nats per token over the best expert on a T-token window.
