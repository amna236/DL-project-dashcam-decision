"""The decision step tested in round 4: the team's written labelling guide as rules.

The four lines are checked from top to bottom, as in the guide the labellers use
(src/segments_round4.py), and the first one that fits gives the advisory and its
reason. They work on averages over the last second (src/features.py), so one missed
detection does not change the advice. The limits were chosen on the 100 segments of
round 3, replaying whole videos as the live system sees them (held-out accuracy
0.50 to 0.56), and frozen before any label of round 4 existed.
"""
import numpy as np

from features import BASE, FrameFeatures
from rules import MAINTAIN, SLOW, SPEED, STOP, Decision

# Heights are fractions of the frame height
CLOSE = 0.30           # a vehicle in our path this tall is right in front of us
MEDIUM = 0.16          # ... at medium distance
FAR = 0.035            # ... far ahead; smaller ones are too far away to matter
GROWING = 0.30         # its box grew by this share: we are getting closer
PERSON = 0.12          # a person this tall is close enough to matter
STILL = 0.15           # motion score under this: our own car is standing still
RED, YELLOW = 0.4, 0.3 # share of the last second with a red (yellow) light
DARK = 2.5             # log(1 + mean brightness) under this: hard to see
SWITCH = {STOP: 5, SLOW: 10, MAINTAIN: 15, SPEED: 30}      # frames a new advisory must lead before it is shown


def decide(v):
    """`v` holds the signals of features.BASE, averaged over the last second."""
    ahead = v["path_height"]
    if v["red"] > RED:
        return Decision(STOP, "red light ahead")
    if v["person_path"] > PERSON:
        return Decision(STOP, "pedestrian in our path")
    if ahead > CLOSE:
        return Decision(STOP, "vehicle right in front of us")
    if v["flow"] < STILL and ahead > FAR:
        return Decision(STOP, "standing behind a vehicle")
    if v["yellow"] > YELLOW:
        return Decision(SLOW, "yellow light ahead")
    if v["person_side"] > PERSON:
        return Decision(SLOW, "pedestrian near our path")
    if ahead > MEDIUM:
        return Decision(SLOW, "vehicle ahead at medium distance")
    if v["path_growth"] > GROWING and ahead > FAR:
        return Decision(SLOW, "getting closer to the vehicle ahead")
    if ahead > FAR:
        return Decision(MAINTAIN, "traffic far ahead in our path")
    if v["brightness"] < DARK:
        return Decision(MAINTAIN, "road is hard to see")
    return Decision(SPEED, "our path is clear")


class GuideRules:
    """Feed one frame at a time to `update`; it returns (decision of this frame, decision shown)."""

    def __init__(self, zones=None):
        self.zones = zones
        self.reset()

    def reset(self):
        self.features = FrameFeatures(self.zones)
        self.shown, self.lead, self.run = Decision(MAINTAIN, "starting"), None, 0

    def update(self, objects, brightness, motion):
        return self.step(self.features.update(objects, brightness, motion))

    def step(self, values):
        raw = decide(dict(zip(BASE, np.asarray(values)[:len(BASE)])))     # the first block is the 1-second average
        self.run = self.run + 1 if raw.action == self.lead else 1
        self.lead = raw.action
        if raw.action == self.shown.action or self.run >= SWITCH[raw.action] or self.shown.reason == "starting":
            self.shown = raw
        return raw, self.shown
