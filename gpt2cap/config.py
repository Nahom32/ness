"""Device and run-wide switches. Set them as `config.KV_CACHE = False` etc.; every module reads them from here."""

import time
import torch


DEV = "cuda" if torch.cuda.is_available() else "cpu"
AUTOCAST = DEV == "cuda"
KV_CACHE = True
CKPT_HALF = False  # checkpoints keep Adam's moments in 32 bits, so a resumed arm repeats an uninterrupted one
# exactly; True: in bfloat16 as in runs 24-26 (half the size; over a whole stream a resumed arm
# can end 1e-5 nats or more away from an uninterrupted one)


def now():
    if DEV == "cuda":
        torch.cuda.synchronize()
    return time.time()


def _ac():
    return (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (AUTOCAST and DEV == "cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )
