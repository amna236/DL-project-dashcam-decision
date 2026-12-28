"""Draw the system's view on a frame and write browser-friendly H.264 video."""
import cv2
import numpy as np

from rules import MAINTAIN, SLOW, SPEED, STOP

# BGR colours
ACTION_COLOR = {STOP: (40, 40, 220), SLOW: (0, 165, 255), MAINTAIN: (200, 140, 30), SPEED: (60, 170, 60)}
CLASS_COLOR = {"person": (60, 60, 255), "car": (255, 180, 60), "truck": (200, 90, 200), "traffic light": (0, 220, 255)}
LIGHT_COLOR = {"red": (40, 40, 230), "yellow": (0, 200, 255), "green": (60, 200, 60)}
ZONE_COLOR = {"path": (0, 200, 255), "left": (200, 200, 200), "right": (200, 200, 200)}


def draw(frame, result, zones, fps=None):
    h, w = frame.shape[:2]
    out = frame.copy()
    s = h / 720                                   # scale text and lines with the video size

    # Zones, filled lightly
    layer = out.copy()
    for name, corners in zones.polygons().items():
        pts = np.array([(x * w, y * h) for x, y in corners], np.int32)
        cv2.fillPoly(layer, [pts], ZONE_COLOR[name])
    out = cv2.addWeighted(layer, 0.12, out, 0.88, 0)
    for name, corners in zones.polygons().items():
        pts = np.array([(x * w, y * h) for x, y in corners], np.int32)
        cv2.polylines(out, [pts], True, ZONE_COLOR[name], max(1, int(2 * s)), cv2.LINE_AA)

    # Objects
    for tid, obj, zone, dist in result.objects:
        x1, y1, x2, y2 = (int(v * d) for v, d in zip(obj.box, (w, h, w, h)))
        color = LIGHT_COLOR.get(obj.color, CLASS_COLOR[obj.name]) if obj.name == "traffic light" else CLASS_COLOR[obj.name]
        thick = max(1, int((3 if zone == "path" else 2) * s))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)
        if obj.name == "traffic light":
            label = f"#{tid} light {obj.color or '?'}"
        else:
            label = f"#{tid} {obj.name} {dist.lower()}" + (" IN PATH" if zone == "path" else "")
        size = 0.45 * s
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, size, 1)
        ty = max(y1, th + 4)
        cv2.rectangle(out, (x1, ty - th - 4), (x1 + tw + 4, ty), color, -1)
        cv2.putText(out, label, (x1 + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 1, cv2.LINE_AA)

    # Advisory banner
    action, reason = result.shown.action, result.shown.reason
    bh = int(70 * s)
    cv2.rectangle(out, (0, 0), (w, bh), (25, 25, 25), -1)
    cv2.rectangle(out, (0, 0), (int(300 * s), bh), ACTION_COLOR[action], -1)
    cv2.putText(out, action, (int(14 * s), int(47 * s)), cv2.FONT_HERSHEY_DUPLEX, 1.25 * s, (255, 255, 255), max(1, int(2 * s)), cv2.LINE_AA)
    cv2.putText(out, reason, (int(318 * s), int(44 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.85 * s, (255, 255, 255), max(1, int(2 * s)), cv2.LINE_AA)
    if fps:
        text = f"{fps:.0f} FPS"
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, 1)
        cv2.putText(out, text, (w - tw - int(12 * s), h - int(12 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (255, 255, 255), max(1, int(2 * s)), cv2.LINE_AA)
    return out


class VideoWriter:
    """H.264 MP4 through the ffmpeg that comes with imageio-ffmpeg, so browsers can play it."""

    def __init__(self, path, fps, width, height):
        import imageio_ffmpeg
        self.gen = imageio_ffmpeg.write_frames(str(path), (width, height), fps=fps, codec="libx264", pix_fmt_in="bgr24",
                                               pix_fmt_out="yuv420p", quality=None, bitrate=None,
                                               output_params=["-crf", "26", "-preset", "veryfast", "-movflags", "+faststart"],
                                               macro_block_size=8)
        self.gen.send(None)

    def write(self, frame):
        self.gen.send(np.ascontiguousarray(frame))

    def close(self):
        self.gen.close()
