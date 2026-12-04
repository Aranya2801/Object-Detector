"""Counts tracked objects crossing a line (one count per track id per direction)."""
from __future__ import annotations

import numpy as np


def _side(p, a, b) -> float:
    return float(np.sign((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])))


class LineCounter:
    def __init__(self, a, b):
        self.a, self.b = tuple(a), tuple(b)
        self.last_side: dict[int, float] = {}
        self.counted: set[tuple[int, str]] = set()
        self.n_in = 0
        self.n_out = 0

    def update(self, track_ids, boxes):
        """boxes: (N,4) xyxy. Uses the bottom-centre of each box (feet/wheels)."""
        for tid, (x1, y1, x2, y2) in zip(track_ids, boxes):
            p = ((x1 + x2) / 2, y2)
            s = _side(p, self.a, self.b)
            prev = self.last_side.get(tid)
            if s != 0:
                self.last_side[tid] = s
            if prev is None or s == 0 or prev == s or not self._within(p):
                continue
            direction = "in" if s > 0 else "out"
            if (tid, direction) in self.counted:
                continue
            self.counted.add((tid, direction))
            if direction == "in":
                self.n_in += 1
            else:
                self.n_out += 1

    def _within(self, p) -> bool:
        # crossing has to happen between the two endpoints, not on the line's extension
        a, b = np.array(self.a, float), np.array(self.b, float)
        t = np.dot(np.array(p) - a, b - a) / max(np.dot(b - a, b - a), 1e-9)
        return 0.0 <= t <= 1.0
