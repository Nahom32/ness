"""The arms (every run's experimental conditions), their descriptions, and the schedule helpers."""

import math
import torch


ARMS = dict(
    finetune_free=dict(kind="full", routed=False, dreams=True),
    finetune_nodream=dict(kind="full", routed=False, dreams=False),
    finetune_free_lo=dict(kind="full", routed=False, dreams=True, lr=1e-5),
    finetune_nodream_lo=dict(kind="full", routed=False, dreams=False, lr=1e-5),
    finetune_free_hi=dict(kind="full", routed=False, dreams=True, lr=1e-4),
    finetune_nodream_hi=dict(kind="full", routed=False, dreams=False, lr=1e-4),
    finetune_basedreams=dict(kind="full", routed=False, dreams=True, writer="base"),
    finetune_replay=dict(kind="full", routed=False, dreams=False, replay="text"),
    finetune_replay_self=dict(kind="full", routed=False, dreams=False, replay="self"),
    finetune_cued=dict(kind="full", routed=False, dreams=True, cue=0.5),
    shared_r64=dict(kind="lora", routed=False, dreams=True, rank=64),
    shared_r256=dict(kind="lora", routed=False, dreams=True, rank=256),
    routed_full=dict(kind="full", routed=True, dreams=True),
    routed_free=dict(kind="lora", routed=True, dreams=True),
    finetune_free_decay=dict(
        kind="full", routed=False, dreams=True, decay=2, decay_reset=True
    ),
    # new in run 25
    shared_r64_lr1e4=dict(kind="lora", routed=False, dreams=True, rank=64, lr=1e-4),
    shared_r64_lr2e4=dict(kind="lora", routed=False, dreams=True, rank=64, lr=2e-4),
    routed_r256=dict(kind="lora", routed=True, dreams=True, rank=256),
    routed_upper=dict(kind="upper", routed=True, dreams=True, cut=6),
    finetune_upper=dict(kind="upper", routed=False, dreams=True, cut=6),
    finetune_replay_all=dict(
        kind="full",
        routed=False,
        dreams=False,
        replay="text",
        replay_store="all",
        replay_admit="all",
        replay_epochs=1,
    ),
    finetune_nodream_steps=dict(kind="full", routed=False, dreams=False, passes=10),
    # new in run 26: learning by day with microsleeps (day: what learns by day; night: what happens at night)
    day_cap=dict(kind="full", routed=False, dreams=True, day="cap", cut=6, night=None),
    day_cap_night=dict(
        kind="full", routed=False, dreams=True, day="cap", cut=6, night="deep"
    ),
    day_fast_dreamnight=dict(
        kind="full", routed=False, dreams=True, day="fast", cut=6, night="dreams"
    ),
    day_whole=dict(kind="full", routed=False, dreams=True, day="whole", night=None),
    # new in run 27: run 26's day with the anchor fixed (teacher: whom the day's dreams are distilled toward; writer: who
    # writes them; night_teacher: who teaches and writes the deep night's dreams; see day_roles)
    day_cap_morning=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="cap",
        cut=6,
        night=None,
        teacher="morning",
        writer="morning",
    ),
    day_whole_morning=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="whole",
        night=None,
        teacher="morning",
        writer="morning",
    ),
    day_cap_morning_deep=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="cap",
        cut=6,
        night="deep",
        teacher="morning",
        writer="morning",
        night_teacher="morning",
    ),
    day_cap_teacher_only=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="cap",
        cut=6,
        night=None,
        teacher="morning",
        writer="stretch",
    ),
    day_cap_writer_only=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="cap",
        cut=6,
        night=None,
        teacher="stretch",
        writer="morning",
    ),
    day_cap_ema=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="cap",
        cut=6,
        night=None,
        teacher="ema",
        writer="ema",
    ),
    # new in run 28: the moving average on the whole network and at other time constants; the day's microsleep steps in
    # one block at the end of the day (microsleeps="evening"); repeats spread through the day (day_gap)
    day_whole_ema=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="whole",
        night=None,
        teacher="ema",
        writer="ema",
    ),
    day_cap_ema_half=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="cap",
        cut=6,
        night=None,
        teacher="ema",
        writer="ema",
        ema_tau=194,
    ),
    day_cap_ema_2day=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="cap",
        cut=6,
        night=None,
        teacher="ema",
        writer="ema",
        ema_tau=776,
    ),
    day_cap_morning_evening=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="cap",
        cut=6,
        night=None,
        teacher="morning",
        writer="morning",
        microsleeps="evening",
    ),
    day_whole_morning_evening=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="whole",
        night=None,
        teacher="morning",
        writer="morning",
        microsleeps="evening",
    ),
    day_whole_morning_spaced=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="whole",
        night=None,
        teacher="morning",
        writer="morning",
        day_gap=12,
    ),
    # new in run 29: the whole-network moving average at longer time constants, the upper half at four days, and the
    # evening design with its targets computed at dawn
    day_whole_ema_2day=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="whole",
        night=None,
        teacher="ema",
        writer="ema",
        ema_tau=776,
    ),
    day_whole_ema_4day=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="whole",
        night=None,
        teacher="ema",
        writer="ema",
        ema_tau=1552,
    ),
    day_cap_ema_4day=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="cap",
        cut=6,
        night=None,
        teacher="ema",
        writer="ema",
        ema_tau=1552,
    ),
    day_whole_morning_evening_dawn=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="whole",
        night=None,
        teacher="morning",
        writer="morning",
        microsleeps="evening",
        dawn_targets=True,
    ),
    # new in run 31: the day's repeats as fresh batches of what has arrived, or as shuffled passes in the evening
    day_whole_morning_evening_shuffled=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="whole",
        night=None,
        teacher="morning",
        writer="morning",
        microsleeps="evening",
        dawn_targets=True,
        repeats="shuffled",
    ),
    day_whole_ema_2day_shuffled=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="whole",
        night=None,
        teacher="ema",
        writer="ema",
        ema_tau=776,
        repeats="shuffled",
    ),
    day_whole_morning_evening_once=dict(
        kind="full",
        routed=False,
        dreams=True,
        day="whole",
        night=None,
        teacher="morning",
        writer="morning",
        microsleeps="evening",
        dawn_targets=True,
        day_repeats=0,
        evening_passes=2,
    ),
    # defined but off by default
    finetune_anchor_base=dict(kind="full", routed=False, dreams=True, orig=1.0),
    finetune_free_decay_global=dict(kind="full", routed=False, dreams=True, decay=6),
    finetune_cued_all=dict(kind="full", routed=False, dreams=True, cue=1.0),
    shared_r512=dict(kind="lora", routed=False, dreams=True, rank=512),
    shared_r256_nodream=dict(kind="lora", routed=False, dreams=False, rank=256),
    routed_full_nodream=dict(kind="full", routed=True, dreams=False),
    routed_nodream=dict(kind="lora", routed=True, dreams=False),
    routed_nodream_tuned=dict(kind="lora", routed=True, dreams=False, tuned=True),
    routed_replay=dict(kind="lora", routed=True, dreams=False, replay="text"),
    routed_triage=dict(kind="lora", routed=True, dreams=True, triage=True),
    routed_select=dict(kind="lora", routed=True, dreams=True, select=0.25),
    routed_select_rand=dict(
        kind="lora", routed=True, dreams=True, select=0.25, select_random=True
    ),
    routed_shrink=dict(kind="lora", routed=True, dreams=True, shrink=0.5),
    finetune_kltext=dict(kind="full", routed=False, dreams=False, kl_text=True),
    routed_kltext=dict(kind="lora", routed=True, dreams=False, kl_text=True),
)
ARM_TEXT = dict(
    finetune_free="all of GPT-2 fine-tuned (Adam 3e-5), self-written dreams taught by the bedtime self; scored alone and with GPT-2 in the mixture",
    finetune_nodream="all of GPT-2 fine-tuned (Adam 3e-5), no dreams",
    finetune_free_lo="as finetune_free at learning rate 1e-5",
    finetune_nodream_lo="as finetune_nodream at learning rate 1e-5",
    finetune_free_hi="as finetune_free at learning rate 1e-4",
    finetune_nodream_hi="as finetune_nodream at learning rate 1e-4",
    finetune_basedreams="all of GPT-2 fine-tuned; the dreams are written by GPT-2 (once, reused every night) and taught by the bedtime self",
    finetune_replay="all of GPT-2 fine-tuned, no dreams; stored real windows replayed in the dreams' place with their real next tokens (dosed: at most 3 presentations per stored window a night)",
    finetune_replay_self="all of GPT-2 fine-tuned, no dreams; stored real windows replayed in the dreams' place, taught by the bedtime self",
    finetune_cued="all of GPT-2 fine-tuned; half the dreams start from 16-token cues from stored episodes, drawn by how much they have faded",
    shared_r64="one rank-64 LoRA adapter learning everything (9.4M weights), self-written dreams; scored alone and with GPT-2 mixed",
    shared_r256="one rank-256 LoRA adapter learning everything (38M weights), self-written dreams; scored alone and with GPT-2 mixed",
    routed_full="routed experts that are full copies of GPT-2 (Adam 3e-5), GPT-2 frozen in the mixture, self-written dreams",
    routed_free="routed rank-64 LoRA experts, GPT-2 frozen in the mixture, self-written dreams (run 23b's design)",
    finetune_free_decay="as finetune_free, the learning rate falling as 1/sqrt(nights) through each familiar stretch and restored when the familiarity signal says the text is new",
    shared_r64_lr1e4="as shared_r64 (one rank-64 LoRA adapter learning everything, self-written dreams) at learning rate 1e-4",
    shared_r64_lr2e4="as shared_r64 (one rank-64 LoRA adapter learning everything, self-written dreams) at learning rate 2e-4",
    routed_r256="routed rank-256 LoRA experts (38M weights each), GPT-2 frozen in the mixture, self-written dreams",
    routed_upper="routed experts that are trainable copies of GPT-2's upper half (blocks 6-11 and the final layer norm, 43M weights each, Adam 3e-5) over GPT-2's frozen lower half and embeddings, which they share; GPT-2 frozen in the mixture; self-written dreams",
    finetune_upper="GPT-2's upper half fine-tuned (blocks 6-11 and the final layer norm, Adam 3e-5), its lower half and embeddings frozen; self-written dreams",
    finetune_replay_all="all of GPT-2 fine-tuned, no dreams; every training window stored and replayed in the dreams' place with its real next tokens, at most one presentation per stored window a night",
    finetune_nodream_steps="all of GPT-2 fine-tuned, no dreams, ten passes over the night's text (as many steps a night as the dreaming arms take)",
    day_cap="by day the upper half (blocks 6-11, final layer norm) learns each batch as it arrives, with microsleeps; nothing at night",
    day_cap_night="by day as day_cap; at night run 25's deep night: the whole network, three passes over the day's text with dreams",
    day_fast_dreamnight="by day a separate fast copy of the upper half learns, with microsleeps; at night, with no text, the whole slow network is distilled on dreams toward the evening's system, then the fast copy is reset to it",
    day_whole="by day the whole network learns each batch as it arrives, with microsleeps; nothing at night",
    day_cap_morning="by day the upper half learns each batch as it arrives, with microsleeps whose dreams the morning self writes and teaches all day; nothing at night",
    day_whole_morning="by day the whole network learns each batch as it arrives, with microsleeps whose dreams the morning self writes and teaches all day; nothing at night",
    day_cap_morning_deep="by day as day_cap_morning; at night run 25's deep night (the whole network, three passes over the day's text with dreams), its dreams also written and taught by the morning self",
    day_cap_teacher_only="by day as day_cap, but the morning self teaches every microsleep (the dreams are still written by the self at the start of each stretch); nothing at night",
    day_cap_writer_only="by day as day_cap, but the morning self writes every microsleep's dreams (they are still taught by the self at the start of each stretch); nothing at night",
    day_cap_ema="by day as day_cap, with a moving average of the learner (time constant one day's steps) writing and teaching the dreams; no day boundary; nothing at night",
    day_whole_ema="by day the whole network learns each batch as it arrives, with a moving average of the learner (time constant one day's steps) writing and teaching the dreams; no day boundary; nothing at night",
    day_cap_ema_half="as day_cap_ema, with the moving average's time constant half a day's steps (194)",
    day_cap_ema_2day="as day_cap_ema, with the moving average's time constant two days' steps (776)",
    day_cap_morning_evening="as day_cap_morning, with all 160 microsleep steps in one block at the end of the day, just before the anchor moves (the morning self writes all the day's dreams at dawn)",
    day_whole_morning_evening="as day_whole_morning, with all 160 microsleep steps in one block at the end of the day, just before the anchor moves (the morning self writes all the day's dreams at dawn)",
    day_whole_morning_spaced="as day_whole_morning, with each batch learned again a third and two thirds of a day later (12 and 24 arrivals) instead of 2 and 4",
    day_whole_ema_2day="as day_whole_ema, with the moving average's time constant two days' steps (776)",
    day_whole_ema_4day="as day_whole_ema, with the moving average's time constant four days' steps (1552)",
    day_cap_ema_4day="as day_cap_ema, with the moving average's time constant four days' steps (1552)",
    day_whole_morning_evening_dawn="as day_whole_morning_evening, with the morning self's top-32 targets for all the day's dreams computed at dawn; it then waits in CPU memory, unconsulted, until the evening",
    day_whole_morning_evening_shuffled="as day_whole_morning_evening_dawn, with every repeat a fresh batch drawn from the windows that have arrived so far today",
    day_whole_ema_2day_shuffled="as day_whole_ema_2day, with every repeat a fresh batch drawn from the windows that have arrived so far today",
    day_whole_morning_evening_once="as day_whole_morning_evening_dawn, with each window learned once as it arrives and the day's text twice more in shuffled passes in the evening, before the evening block",
    finetune_free_decay_global="as finetune_free, the learning rate falling as 1/sqrt(nights trained) after six nights, never restored",
    finetune_anchor_base="all of GPT-2 fine-tuned; dreams written and taught by GPT-2 (a pull toward GPT-2)",
    finetune_cued_all="all of GPT-2 fine-tuned; every dream starts from a cue from a stored episode",
    shared_r512="one rank-512 LoRA adapter learning everything (75M weights), self-written dreams",
    shared_r256_nodream="one rank-256 LoRA adapter learning everything, no dreams",
    routed_full_nodream="routed full-copy experts, no dreams",
    routed_nodream="routed LoRA experts, no dreams, run 22b's learning rate and passes",
    routed_nodream_tuned="routed LoRA experts, no dreams, learning rate and passes chosen on the first domain at stage 0",
    routed_replay="routed LoRA experts, no dreams; each expert's stored real windows replayed (dosed as finetune_replay)",
    routed_triage="routed LoRA experts; degenerate dreams dropped, blended dreams unlearned (unlikelihood), the rest distilled",
    routed_select="routed LoRA experts; a quarter of the dreams kept, the most typical under the bedtime self, and a quarter of the dream batches",
    routed_select_rand="routed LoRA experts; a random quarter of the dreams kept, and a quarter of the dream batches",
    routed_shrink="routed LoRA experts, free dreams; during REM the adapters decay toward zero while held to the bedtime self",
    finetune_kltext="all of GPT-2 fine-tuned, no dreams; distillation toward the bedtime self on the night's own text in the dreams' place (the LwF-style anchor)",
    routed_kltext="routed LoRA experts, no dreams; distillation toward the bedtime self on the night's own text (run 23b's anchor, which cancels learning)",
)


def spec_name(spec):
    """A short name for a night's text: the domain, or 'german75+dutch25' for a mixture."""
    if spec is None:
        return None
    if isinstance(spec, str):
        return spec
    return "+".join(f"{d}{int(round(100 * f))}" for d, f in spec.items())


def spec_dict(spec):
    return {spec: 1.0} if isinstance(spec, str) else dict(spec)


def expand_schedule(schedule):
    """SCHEDULE entries (spec, nights, kind) -> (schedule_of, kind_of), each with None at index 0."""
    so, ko = [None], [None]
    for entry in schedule:
        spec, n = entry[0], entry[1]
        seen = set(d for s_ in so[1:] for d in spec_dict(s_))
        kind = (
            entry[2]
            if len(entry) > 2
            else ("new" if any(d not in seen for d in spec_dict(spec)) else "return")
        )
        for _ in range(n):
            so.append(spec)
            ko.append(kind)
    return so, ko


def is_switch(A, n):
    """Whether night n is the first night of a phase marked new (where a routed expert buds by schedule)."""
    so, ko = A["schedule_of"], A["kind_of"]
    return ko[n] == "new" and (
        n == 1 or spec_name(so[n]) != spec_name(so[n - 1]) or ko[n - 1] != "new"
    )


def route(ce, learnable, share):
    """Each window to the learning expert that predicts it best (ce: (K, D)); an expert with less than `share` of the
    windows gives them to the experts at or above that share (if none is, all go to the one with most)."""
    L = torch.tensor(learnable)
    own = L[ce[L].argmin(0)]
    sh = {k: float((own == k).float().mean()) for k in learnable}
    keep = [k for k in learnable if sh[k] >= share] or [
        max(learnable, key=lambda k: sh[k])
    ]
    K = torch.tensor(keep)
    return K[ce[K].argmin(0)]


def _r(v, d=4):
    return None if v is None or not math.isfinite(v) else round(float(v), d)


def _ratio(gain, own):
    return {
        k: (gain[k] / own[k]) if own.get(k) is not None and own[k] > 0.05 else None
        for k in gain
    }


def _spread(n_steps, n_items):
    """Which of n_steps steps (1-based) carry one of n_items events, spread evenly: a set of step numbers."""
    if n_items <= 0 or n_steps <= 0:
        return set()
    n_items = min(n_items, n_steps)
    return set(
        i
        for i in range(1, n_steps + 1)
        if (i * n_items) // n_steps > ((i - 1) * n_items) // n_steps
    )
