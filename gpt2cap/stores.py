"""The stores of past windows: the dream-cue Store and the ReplayStore of real text."""

import torch
from .measure import token_lp


class Store:
    """Windows of past text (episodes) with their owner, domain, night, CE under the owner when stored (ce0) and under
    GPT-2 (ce_orig); measured each bedtime under the owner (fade = CE now - ce0). Full: the episode fading least (older
    than `protect` nights) leaves. The same class holds the reference windows (never trained on)."""

    def __init__(self, capacity, protect=2, temp=0.25, fifo=False):
        self.cap, self.protect, self.temp, self.fifo = capacity, protect, temp, fifo
        self.win = None
        self.meta = []

    def __len__(self):
        return 0 if self.win is None else self.win.size(0)

    def measure(self, experts, bs):
        if not len(self):
            return {}
        for k in sorted(set(m["owner"] for m in self.meta)):
            idx = [i for i, m in enumerate(self.meta) if m["owner"] == k]
            ce = -token_lp(experts[k], self.win[idx], bs).mean(1)
            for j, i in enumerate(idx):
                self.meta[i]["ce_now"] = float(ce[j])
                self.meta[i]["fade"] = float(ce[j]) - self.meta[i]["ce0"]
        by = {}
        for m in self.meta:
            by.setdefault(m["dom"], []).append(m["fade"])
        return {d: round(sum(v) / len(v), 4) for d, v in by.items()}

    def own_gain(self, k):
        v = [
            m["ce_orig"] - m.get("ce_now", m["ce0"])
            for m in self.meta
            if m["owner"] == k
        ]
        return sum(v) / len(v) if v else None

    def add(self, win, owners, dom, night, ce0, ce_orig):
        for j in range(win.size(0)):
            if len(self) >= self.cap:
                if self.fifo:
                    i = 0
                else:
                    old = [
                        i
                        for i, m in enumerate(self.meta)
                        if night - m["night"] > self.protect
                    ]
                    if not old:
                        return
                    i = min(old, key=lambda i: self.meta[i]["fade"])
                keep = [t for t in range(len(self)) if t != i]
                self.win = self.win[keep]
                self.meta.pop(i)
            w = win[j : j + 1].cpu()
            self.win = w if self.win is None else torch.cat([self.win, w])
            self.meta.append(
                dict(
                    owner=int(owners[j]),
                    dom=dom,
                    night=night,
                    ce0=float(ce0[j]),
                    ce_orig=float(ce_orig[j]),
                    fade=0.0,
                )
            )

    def cues(self, n, length, owner, gen):
        """n cues of `length` tokens: the first tokens of stored episodes of `owner` (all if None), drawn with
        probability rising with how much they have faded (softmax of fade / temp). Returns (cues, domains drawn)."""
        idx = [
            i for i, m in enumerate(self.meta) if owner is None or m["owner"] == owner
        ]
        if not idx or n <= 0:
            return None, {}
        w = torch.tensor([self.meta[i]["fade"] / self.temp for i in idx]).softmax(0)
        pick = torch.multinomial(w, n, replacement=True, generator=gen)
        chosen = [idx[int(p)] for p in pick]
        by = {}
        for i in chosen:
            by[self.meta[i]["dom"]] = by.get(self.meta[i]["dom"], 0) + 1
        return self.win[chosen, :length], by

    def sample(self, n, owner, gen):
        """n whole episodes of `owner` (all owners if None), uniformly with replacement, or None."""
        idx = [
            i for i, m in enumerate(self.meta) if owner is None or m["owner"] == owner
        ]
        if not idx or n <= 0:
            return None
        pick = torch.randint(0, len(idx), (n,), generator=gen)
        return self.win[[idx[int(p)] for p in pick]]

    def state(self):
        return dict(win=self.win, meta=self.meta)

    def load(self, st):
        self.win, self.meta = st["win"], st["meta"]


def replay_cap(arm, A):
    """Windows a replay arm keeps: A['replay_store'] or the arm's own; "all": room for every window of the stream."""
    v = arm.get("replay_store", A["replay_store"])
    return A["day"] * (len(A["schedule_of"]) - 1) if v == "all" else int(v)


class ReplayStore:
    """Real windows of past text for the replay reference arms: a uniform sample of every window admitted so far
    (reservoir sampling, up to `cap` windows; with room for all, simply all of them), each with its owner; drawn as
    random crops of a given length."""

    def __init__(self, cap, seed=0):
        self.cap, self.n, self.seen = cap, 0, 0
        self.win, self.owner = None, []
        self.g = torch.Generator().manual_seed(77_003 * (seed + 1))

    def __len__(self):
        return self.n

    def count(self, owner=None):
        return self.n if owner is None else sum(1 for o in self.owner if o == owner)

    def add(self, win, owners):
        if win.size(0) == 0:
            return
        if self.win is None:
            self.win = torch.zeros(self.cap, win.size(1), dtype=win.dtype)
        for j in range(win.size(0)):
            self.seen += 1
            if self.n < self.cap:
                i = self.n
                self.n += 1
                self.owner.append(int(owners[j]))
            else:
                i = int(torch.randint(0, self.seen, (1,), generator=self.g))
                if i >= self.cap:
                    continue
                self.owner[i] = int(owners[j])
            self.win[i] = win[j].cpu()

    def sample(self, n, owner, length, gen):
        """n random crops of `length` tokens from stored windows of `owner` (all owners if None), or None."""
        if (
            owner is None
        ):  # the same draws as below, without listing every stored window
            if self.n == 0 or n <= 0:
                return None
            rows = self.win[torch.randint(0, self.n, (n,), generator=gen)]
        else:
            idx = [i for i in range(self.n) if self.owner[i] == owner]
            if not idx or n <= 0:
                return None
            rows = self.win[
                torch.tensor(
                    [
                        idx[int(p)]
                        for p in torch.randint(0, len(idx), (n,), generator=gen)
                    ]
                )
            ]
        L = rows.size(1)
        if length >= L:
            return rows
        off = torch.randint(0, L - length + 1, (n,), generator=gen)
        return torch.stack(
            [rows[i, int(off[i]) : int(off[i]) + length] for i in range(n)]
        )

    def state(self):
        return dict(
            win=None if self.win is None else self.win[: self.n].clone(),
            owner=list(self.owner),
            seen=self.seen,
            g=self.g.get_state(),
        )

    def load(self, st):
        if st.get("win") is not None:
            self.win = torch.zeros(self.cap, st["win"].size(1), dtype=st["win"].dtype)
            self.win[: st["win"].size(0)] = st["win"]
            self.n = st["win"].size(0)
        self.owner, self.seen = list(st["owner"]), int(st["seen"])
        self.g.set_state(st["g"])
