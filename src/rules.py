"""Decision rules: turn tracked objects into STOP, SLOW DOWN, MAINTAIN or SPEED UP.

Rules are checked in priority order and the first match wins. Every decision has
a reason. Distances are estimates from the position and size of the box.
All box values are fractions of the frame (0 to 1).
"""
from dataclasses import dataclass, field

STOP, SLOW, MAINTAIN, SPEED = "STOP", "SLOW DOWN", "MAINTAIN", "SPEED UP"

MIN_CONFIDENCE = 0.4      # weaker detections are ignored
MIN_FRAMES = 3            # an object must be tracked this long before it can trigger a rule
GROWTH_FRAMES = 5         # approaching fast: box height grew more than 10% over the last 5 frames
GROWTH = 0.10
CROWD = 5                 # this many objects in the path and side zones is a crowded scene
DARK_FRAME = 40           # mean brightness (0 to 255) under this is low visibility
LOW_AVERAGE = 0.5         # average confidence under this is also low visibility


@dataclass
class TrackedObject:
    """One tracked object. `history` holds its latest boxes, oldest first."""
    name: str                       # person, car, truck or traffic light
    confidence: float
    history: list = field(default_factory=list)   # [(x1, y1, x2, y2), ...]
    color: str = None               # only for traffic lights: red, yellow, green or None

    @property
    def box(self):
        return self.history[-1]


@dataclass
class Decision:
    action: str
    reason: str


def distance(obj):
    """NEAR, MID or FAR, from the bottom edge and the height of the box."""
    _, y1, _, y2 = obj.box
    if y2 > 0.80 or y2 - y1 > (0.30 if obj.name == "person" else 0.25):
        return "NEAR"
    # Trucks need more room, so they count as MID a little earlier
    return "MID" if y2 >= (0.60 if obj.name == "truck" else 0.65) else "FAR"


def approaching_fast(obj):
    if len(obj.history) <= GROWTH_FRAMES:
        return False
    old, new = obj.history[-1 - GROWTH_FRAMES], obj.history[-1]
    return (new[3] - new[1]) > (1 + GROWTH) * (old[3] - old[1])


def moving_to_path(obj):
    """True if the object moves towards the middle of the frame."""
    if len(obj.history) <= GROWTH_FRAMES:
        return False
    offset = lambda b: abs((b[0] + b[2]) / 2 - 0.5)
    return offset(obj.history[-1 - GROWTH_FRAMES]) - offset(obj.history[-1]) > 0.01


def relevant_light(obj):
    """Ignore lights that are low in the frame, very small, or far to the left or right."""
    x1, y1, x2, y2 = obj.box
    return (y1 + y2) / 2 < 0.60 and y2 - y1 >= 0.02 and 0.25 <= (x1 + x2) / 2 <= 0.75


def decide(objects, zones, brightness=255):
    """Decision for one frame, before smoothing."""
    objects = [o for o in objects if o.confidence >= MIN_CONFIDENCE and len(o.history) >= MIN_FRAMES]
    lights = {o.color for o in objects if o.name == "traffic light" and relevant_light(o)}
    road = [(o, zones.locate(o.box), distance(o)) for o in objects if o.name != "traffic light"]
    path = [(o, d) for o, z, d in road if z == "path"]
    side = [(o, d) for o, z, d in road if z == "side"]
    label = lambda o: "pedestrian" if o.name == "person" else o.name

    # 1. STOP
    for o, d in path:
        if o.name == "person" and d in ("NEAR", "MID"):
            return Decision(STOP, f"pedestrian in path, {d.lower()}")
    for o, d in path:
        if o.name in ("car", "truck") and d == "NEAR":
            return Decision(STOP, f"{o.name} in path, near")
    for o, d in path:
        if d == "MID" and approaching_fast(o):
            return Decision(STOP, f"{label(o)} in path, approaching fast")
    if "red" in lights:
        return Decision(STOP, "red light ahead")

    # 2. SLOW DOWN
    for o, d in path:
        if d == "MID":
            return Decision(SLOW, f"{o.name} in path, medium distance")
    for o, d in path:
        if approaching_fast(o):
            return Decision(SLOW, f"{label(o)} far ahead, approaching fast")
    walkers = [o for o, d in side if o.name == "person" and d in ("NEAR", "MID")]
    if walkers:
        crossing = any(moving_to_path(o) for o in walkers)
        return Decision(SLOW, "pedestrian moving towards the path" if crossing else "pedestrian at the side")
    if "yellow" in lights:
        return Decision(SLOW, "yellow light ahead")
    if len(path) + len(side) >= CROWD:
        return Decision(SLOW, f"crowded scene, {len(path) + len(side)} objects")

    # 3. MAINTAIN
    if path:
        return Decision(MAINTAIN, f"{label(path[0][0])} far ahead")
    if any(o.name == "person" for o, _ in side):
        return Decision(MAINTAIN, "pedestrian far ahead at the side")
    unsure = objects and sum(o.confidence for o in objects) / len(objects) < LOW_AVERAGE
    if brightness < DARK_FRAME or unsure:
        return Decision(MAINTAIN, "path clear, but low visibility")

    # 4. SPEED UP. A green light is not needed and never forces this.
    return Decision(SPEED, "road clear")
