"""Is our own car moving? Estimated from how the picture moves between frames.

Dense optical flow on a very small grey frame; the median over the picture is
used, so that a few moving vehicles or people do not count as our own movement.
The bonnet at the bottom and the sky at the top are left out.
"""
from collections import deque

import cv2
import numpy as np

SIZE = (160, 90)


class EgoMotion:
    """Feed one frame at a time; returns a smoothed motion score (pixels per frame at 160x90)."""

    def __init__(self, window=15):
        self.previous = None
        self.recent = deque(maxlen=window)

    def update(self, frame):
        grey = cv2.cvtColor(cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if self.previous is not None:
            flow = cv2.calcOpticalFlowFarneback(self.previous, grey, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            self.recent.append(float(np.median(np.linalg.norm(flow[25:75], axis=2))))
        self.previous = grey
        return float(np.median(self.recent)) if self.recent else 0.0
