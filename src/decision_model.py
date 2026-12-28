"""The learned decision step: which advisory fits the last few seconds, and why.

A logistic regression (models/decision_model.json, trained by train_decision.py on
the 200 segments labelled in rounds 1 and 2) replaces the hand-set order of rules.
It stays readable: every advisory is a weighted sum of plain signals, and the
reason shown to the driver is the signal that pushed the chosen advisory most.
"""
import json
from pathlib import Path

import numpy as np

from features import BASE, NAMES, WINDOWS, FrameFeatures
from rules import MAINTAIN, SLOW, SPEED, STOP, Decision

ORDER = [STOP, SLOW, MAINTAIN, SPEED]
FILE = Path(__file__).resolve().parents[1] / "models" / "decision_model.json"
SWITCH = {STOP: 5, SLOW: 10, MAINTAIN: 15, SPEED: 30}      # frames a new advisory must lead before it is shown

# signal: (reason when the signal is high, reason when it is low)
WORDS = {
    "path_height": ("vehicle close ahead in our path", "nothing close in our path"),
    "path_bottom": ("vehicle close ahead in our path", "nothing close in our path"),
    "path_growth": ("getting closer to the vehicle ahead", None),
    "path_count": ("vehicles ahead in our path", "our path is clear"),
    "side_height": ("vehicle close at the side", "nothing close at the sides"),
    "side_count": ("road users close to our path", "nothing close at the sides"),
    "person_path": ("pedestrian in our path", None),
    "person_side": ("pedestrian near our path", None),
    "person_height": ("pedestrian close by", None),
    "person_to_path": ("pedestrian moving towards our path", None),
    "big": ("road users close to us", "nothing close to us"),
    "in_view": ("busy road", "few road users in view"),
    "mean_height": ("road users close to us", "traffic is far away"),
    "red": ("red light ahead", "no red light"),
    "yellow": ("yellow light ahead", None),
    "green": ("green light ahead", None),
    "flow": ("we are moving freely", "our car is standing still or very slow"),
}

CAREFUL = {"green", "flow"}                # high values of these never explain STOP or SLOW DOWN
FALLBACK = {STOP: "scene looks like one where drivers stop", SLOW: "scene calls for care", MAINTAIN: "nothing close ahead", SPEED: "road clear"}


class DecisionModel:
    """Feed one frame at a time to `update`; it returns (decision of this frame, decision shown)."""

    def __init__(self, zones=None, weights=None):
        w = weights or json.loads(FILE.read_text())
        assert w["features"] == NAMES, "models/decision_model.json does not match src/features.py"
        self.mean, self.scale, self.coef, self.bias = (np.array(w[k]) for k in ("mean", "scale", "coef", "bias"))
        self.zones = zones
        self.reset()

    def reset(self):
        self.features = FrameFeatures(self.zones)
        self.shown, self.lead, self.run = Decision(MAINTAIN, "starting"), None, 0

    def update(self, objects, brightness, motion):
        z = (self.features.update(objects, brightness, motion) - self.mean) / self.scale
        action = ORDER[int((self.coef @ z + self.bias).argmax())]
        raw = Decision(action, self.reason(action, z))
        self.run = self.run + 1 if action == self.lead else 1
        self.lead = action
        if action == self.shown.action or self.run >= SWITCH[action] or self.shown.reason == "starting":
            self.shown = raw
        return raw, self.shown

    def reason(self, action, z):
        """The signal that speaks most for this advisory, compared with the average of the others."""
        k = ORDER.index(action)
        push = (self.coef[k] - np.delete(self.coef, k, axis=0).mean(axis=0)) * z
        n = len(BASE)
        score = sum(push[i * n:(i + 1) * n] for i in range(len(WINDOWS)))
        level = sum(z[i * n:(i + 1) * n] for i in range(len(WINDOWS)))
        for i in np.argsort(-score):
            if score[i] <= 0:
                break
            high = level[i] > 0
            hazard = high != (BASE[i] in CAREFUL)      # something to be careful about, or a sign that all is well
            words = WORDS[BASE[i]][0 if high else 1] if BASE[i] in WORDS else None
            if words and hazard == (action in (STOP, SLOW)) and not (action == SLOW and BASE[i] == "flow"):
                return words
        return FALLBACK[action]
