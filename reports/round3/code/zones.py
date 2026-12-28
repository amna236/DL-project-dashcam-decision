"""Path zone and side zones in front of the car.

All coordinates are fractions of the frame (0 to 1), so the same zones work for
any video size. Camera angles differ, so the corners can be changed per video:

    zones = Zones.load("my_video_zones.json")
"""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Zones:
    top: float = 0.50            # y of the far edge of all zones
    bottom: float = 1.00         # y of the near edge
    path_top: tuple = (0.45, 0.55)       # left and right x of the path at the far edge
    path_bottom: tuple = (0.20, 0.80)    # left and right x of the path at the near edge
    side_top: float = 0.10       # width of each side zone at the far edge
    side_bottom: float = 0.20    # width of each side zone at the near edge

    def polygons(self):
        """Corner points of the path, left side and right side zones."""
        (tl, tr), (bl, br) = self.path_top, self.path_bottom
        t, b = self.top, self.bottom
        return {"path": [(tl, t), (tr, t), (br, b), (bl, b)],
                "left": [(tl - self.side_top, t), (tl, t), (bl, b), (bl - self.side_bottom, b)],
                "right": [(tr, t), (tr + self.side_top, t), (br + self.side_bottom, b), (br, b)]}

    def locate(self, box):
        """Zone of a box (x1, y1, x2, y2): 'path', 'side' or None.

        The middle of the bottom edge is used, because that is where the object
        touches the road. A car in the next lane therefore counts only once its
        centre moves into the path (a cut-in).
        """
        point = ((box[0] + box[2]) / 2, min(box[3], self.bottom))
        for name, corners in self.polygons().items():
            if cv2.pointPolygonTest(np.array(corners, np.float32), point, False) >= 0:
                return "path" if name == "path" else "side"
        return None

    def save(self, file):
        Path(file).write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, file):
        return cls(**json.loads(Path(file).read_text()))
