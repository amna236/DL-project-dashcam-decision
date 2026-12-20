"""Run with: python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rules import MAINTAIN, SLOW, SPEED, STOP, Decision, TrackedObject, decide
from smoothing import Smoother
from traffic_light import light_color
from zones import Zones

ZONES = Zones()


def obj(name, bottom, height=0.10, x=0.5, frames=6, growth=0.0, conf=0.9, color=None, dx=0.0):
    """Object whose latest box has this bottom edge, height and centre."""
    history = []
    for i in range(frames):
        back = frames - 1 - i
        h, cx = height * (1 - growth * back / 5), x - dx * back
        history.append((cx - 0.03, bottom - h, cx + 0.03, bottom))
    return TrackedObject(name, conf, history, color)


def action(*objects, **kw):
    return decide(list(objects), ZONES, **kw).action


@pytest.mark.parametrize("expected, objects", [
    (STOP, [obj("person", 0.90)]),                              # pedestrian in path, near
    (STOP, [obj("person", 0.70)]),                              # pedestrian in path, mid
    (STOP, [obj("car", 0.85)]),                                 # car in path, near
    (STOP, [obj("car", 0.70, height=0.28)]),                    # large box also means near
    (STOP, [obj("car", 0.70, growth=0.3)]),                     # mid and approaching fast
    (STOP, [obj("traffic light", 0.30, 0.04, color="red")]),    # red light
    (SLOW, [obj("car", 0.70)]),                                 # car in path, mid
    (SLOW, [obj("truck", 0.62)]),                               # trucks react earlier
    (MAINTAIN, [obj("car", 0.62)]),                             # the same place is still far for a car
    (SLOW, [obj("car", 0.60, growth=0.3)]),                     # far but approaching fast
    (SLOW, [obj("person", 0.80, x=0.22)]),                      # pedestrian in side zone
    (SLOW, [obj("traffic light", 0.30, 0.04, color="yellow")]),
    (SLOW, [obj("car", 0.80, x=0.22) for _ in range(5)]),       # crowded scene
    (MAINTAIN, [obj("car", 0.58)]),                             # far and not approaching
    (SPEED, []),                                                # road clear
    (SPEED, [obj("car", 0.80, x=0.22)]),                        # car in the next lane
])
def test_rules(expected, objects):
    assert action(*objects) == expected


def test_highest_priority_wins():
    assert action(obj("car", 0.70), obj("person", 0.90)) == STOP


def test_safeguards():
    assert action(obj("person", 0.90, frames=2)) == SPEED                       # tracked for too few frames
    assert action(obj("person", 0.90, conf=0.3)) == SPEED                       # confidence too low
    assert action(obj("traffic light", 0.30, 0.04, x=0.95, color="red")) == SPEED   # light far to the side
    assert action(obj("traffic light", 0.30, 0.01, color="red")) == SPEED       # light too small
    assert action(brightness=20) == MAINTAIN                                    # dark frame never speeds up
    assert action(obj("car", 0.80, x=0.22, conf=0.45)) == MAINTAIN              # low average confidence
    assert action(obj("traffic light", 0.30, 0.04, color="green"), obj("car", 0.70)) == SLOW   # green forces nothing


def test_every_decision_has_a_reason():
    assert decide([obj("person", 0.90)], ZONES).reason == "pedestrian in path, near"
    assert decide([obj("person", 0.80, x=0.22, dx=0.01)], ZONES).reason == "pedestrian moving towards the path"


def test_zones(tmp_path):
    assert ZONES.locate((0.45, 0.6, 0.55, 0.9)) == "path"
    assert ZONES.locate((0.05, 0.6, 0.15, 0.9)) == "side"
    assert ZONES.locate((0.45, 0.1, 0.55, 0.3)) is None
    ZONES.save(tmp_path / "z.json")
    assert Zones.load(tmp_path / "z.json").locate((0.45, 0.6, 0.55, 0.9)) == "path"


def feed(smoother, action_name, frames):
    return [smoother.update(Decision(action_name, "test")).action for _ in range(frames)]


def test_stop_is_quick_and_release_is_slow():
    s = Smoother()
    assert feed(s, STOP, 3) == [MAINTAIN, MAINTAIN, STOP]
    shown = feed(s, SPEED, 30)
    assert shown[10] == STOP and shown[11] == SLOW        # 12 calm frames release STOP
    assert shown[28] != SPEED and shown[29] == SPEED      # 30 clear frames allow SPEED UP


def test_one_bad_frame_does_not_change_the_advisory():
    s = Smoother()
    feed(s, SPEED, 30)
    assert feed(s, STOP, 1) == [SPEED]
    assert feed(s, SPEED, 5) == [SPEED] * 5


@pytest.mark.parametrize("bgr, expected", [((0, 0, 255), "red"), ((60, 0, 255), "red"), ((0, 220, 255), "yellow"),
                                           ((120, 255, 0), "green"), ((40, 40, 40), None)])
def test_light_color(bgr, expected):
    crop = np.full((30, 12, 3), 30, np.uint8)
    crop[3:10, 2:10] = bgr
    assert light_color(crop) == expected
