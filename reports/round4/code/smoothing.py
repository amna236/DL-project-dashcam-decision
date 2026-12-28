"""Stop the advisory from flickering: quick to warn, slow to relax."""
from collections import deque

from rules import MAINTAIN, SLOW, SPEED, STOP, Decision

LEVEL = {SPEED: 0, MAINTAIN: 1, SLOW: 2, STOP: 3}


class Smoother:
    """Feed one raw decision per frame to `update` and show the decision it returns."""

    def __init__(self, stop_after=3, release_after=12, speed_after=30, window=9):
        self.stop_after, self.release_after, self.speed_after = stop_after, release_after, speed_after
        self.recent = deque(maxlen=window)
        self.shown = Decision(MAINTAIN, "starting")
        self.stop_run = self.calm_run = self.clear_run = 0

    def update(self, raw):
        self.recent.append(raw)
        self.stop_run = self.stop_run + 1 if raw.action == STOP else 0
        self.clear_run = self.clear_run + 1 if raw.action == SPEED else 0
        self.calm_run = self.calm_run + 1 if LEVEL[raw.action] < LEVEL[self.shown.action] else 0

        actions = [d.action for d in self.recent]
        vote = max(LEVEL, key=lambda a: (actions.count(a), LEVEL[a]))   # a tie goes to the safer action
        full = len(self.recent) == self.recent.maxlen

        if self.stop_run >= self.stop_after:                                   # the quick way to STOP
            self._show(STOP)
        elif full and LEVEL[vote] > LEVEL[self.shown.action]:                  # majority asks for more caution
            self._show(vote)
        elif self.clear_run >= self.speed_after:                               # road clear for a long time
            self._show(SPEED)
        elif self.calm_run >= self.release_after and LEVEL[self.shown.action] > LEVEL[MAINTAIN]:
            self._show(SLOW if self.shown.action == STOP else MAINTAIN)        # relax one step at a time
        elif raw.action == self.shown.action:
            self.shown = raw                                                   # same action, newest reason
        return self.shown

    def _show(self, action):
        if action != self.shown.action:
            self.calm_run = 0
        reason = next((d.reason for d in reversed(self.recent) if d.action == action), "hazard has passed, checking the road")
        self.shown = Decision(action, reason)
