"""Colours and line styles of the arms in the figures."""



STYLE = dict(
    finetune_free=("#e07b28", "-"),
    finetune_nodream=("#e07b28", ":"),
    finetune_free_lo=("#f2b880", "-"),
    finetune_nodream_lo=("#f2b880", ":"),
    finetune_free_hi=("#8c3b0c", "-"),
    finetune_nodream_hi=("#8c3b0c", ":"),
    finetune_basedreams=("#8a5cc7", "--"),
    finetune_anchor_base=("#b39ddb", "--"),
    finetune_replay=("#1f5f3a", "-."),
    finetune_replay_self=("#4caf7a", "-."),
    finetune_cued=("#d9534f", "-"),
    finetune_cued_all=("#f08080", "-"),
    shared_r64=("#3b6db3", "-"),
    shared_r256=("#1c3f7a", "--"),
    shared_r512=("#0b1f45", "--"),
    shared_r256_nodream=("#1c3f7a", ":"),
    routed_full=("#3fb6c4", "-"),
    routed_full_nodream=("#3fb6c4", ":"),
    routed_free=("#2e8b57", "-"),
    routed_nodream=("#9ccc9c", ":"),
    routed_nodream_tuned=("#2e8b57", ":"),
    routed_replay=("#1f5f3a", ":"),
    routed_triage=("#6a8fd9", "-"),
    routed_select=("#6a8fd9", "--"),
    routed_select_rand=("#6a8fd9", ":"),
    routed_shrink=("#8a5cc7", "-"),
    finetune_free_decay=("#b35c8a", "-"),
    finetune_free_decay_global=("#b35c8a", ":"),
    finetune_kltext=("#999999", "--"),
    routed_kltext=("#999999", ":"),
    shared_r64_lr1e4=("#a9c8f0", "-"),
    shared_r64_lr2e4=("#6f9ee0", "-"),
    routed_r256=("#2e8b57", "--"),
    routed_upper=("#3fb6c4", "--"),
    finetune_upper=("#e07b28", "--"),
    finetune_replay_all=("#1f5f3a", "-"),
    finetune_nodream_steps=("#e07b28", "-."),
    # run 26's day arms keep their colours, dashed: in run 27 they are references, as are run 25's (orange)
    day_cap=("#7b3fb3", "--"),
    day_cap_night=("#b3203f", "--"),
    day_fast_dreamnight=("#1f8a8a", "--"),
    day_whole=("#8a6d1f", "-"),
    # run 27's arms keep their colours; those that are run 28's references are dashed
    day_cap_morning=("#1f77b4", "--"),
    day_whole_morning=("#2ca02c", "-"),
    day_cap_morning_deep=("#e377c2", "--"),
    day_cap_teacher_only=("#4fa3e0", "-."),
    day_cap_writer_only=("#0b2e6b", ":"),
    day_cap_ema=("#111111", "--"),
    # run 28's arms keep their colours; those that are run 29's references are dashed
    day_whole_ema=("#d62728", "--"),
    day_cap_ema_half=("#9467bd", "-"),
    day_cap_ema_2day=("#8c564b", "--"),
    day_cap_morning_evening=("#17becf", "--"),
    day_whole_morning_evening=("#bcbd22", "--"),
    day_whole_morning_spaced=("#ff7f0e", "-."),
    # run 29's arms; those that are run 31's references are dashed
    day_whole_ema_2day=("#e7298a", "--"),
    day_whole_ema_4day=("#7570b3", "-"),
    day_cap_ema_4day=("#1b9e77", "-"),
    day_whole_morning_evening_dawn=("#e6ab02", "--"),
    # run 31's arms: new colours, solid
    day_whole_morning_evening_shuffled=("#1f78b4", "-"),
    day_whole_ema_2day_shuffled=("#6a3d9a", "-"),
    day_whole_morning_evening_once=("#33a02c", "-"),
)
PALETTE = [
    "#b3b3b3",
    "#5b8fd9",
    "#d9534f",
    "#4caf7a",
    "#e3a857",
    "#8a5cc7",
    "#3fb6c4",
    "#b35c8a",
]
FRONTIER = dict(
    dreams=["finetune_free_lo", "finetune_free", "finetune_free_hi"],
    no_dreams=["finetune_nodream_lo", "finetune_nodream", "finetune_nodream_hi"],
)


def class_colors(names):
    cols = {}
    for i, nm in enumerate(names):
        cols[nm] = (
            "#b3b3b3" if nm == "general" else PALETTE[1 + (i % (len(PALETTE) - 1))]
        )
    return cols
