// Shared by every panel: the four advisory signs, escaping and the detection overlay.
const SIGN = {
  "STOP": '<polygon points="30,3 70,3 97,30 97,70 70,97 30,97 3,70 3,30" fill="#C1121F"/><polygon points="31.7,7 68.3,7 93,31.7 93,68.3 68.3,93 31.7,93 7,68.3 7,31.7" fill="none" stroke="#fff" stroke-width="2.5"/><text x="50" y="60.5" text-anchor="middle" font-size="29" font-weight="800" fill="#fff">STOP</text>',
  "SLOW DOWN": '<rect x="16" y="16" width="68" height="68" rx="6" transform="rotate(45 50 50)" fill="#FFC629"/><rect x="19.5" y="19.5" width="61" height="61" rx="4" transform="rotate(45 50 50)" fill="none" stroke="#3B2A25" stroke-width="2.5"/><text x="50" y="57.500" text-anchor="middle" font-size="21" font-weight="800" fill="#3B2A25">SLOW</text>',
  "MAINTAIN": '<circle cx="50" cy="50" r="47" fill="#0B5CAD"/><circle cx="50" cy="50" r="43" fill="none" stroke="#fff" stroke-width="2.5"/><path d="M50 22 L69 45 H56 V77 H44 V45 H31 Z" fill="#fff"/>',
  "SPEED UP": '<rect x="6" y="6" width="88" height="88" rx="9" fill="#00784A"/><rect x="10" y="10" width="80" height="80" rx="6" fill="none" stroke="#fff" stroke-width="2.5"/><path d="M28 50 L50 28 L72 50 M28 73 L50 51 L72 73" fill="none" stroke="#fff" stroke-width="9" stroke-linejoin="miter"/>',
};
const COLOR = {"STOP": "#C1121F", "SLOW DOWN": "#FFC629", "MAINTAIN": "#0B5CAD", "SPEED UP": "#00784A"};
const INK_ON = {"STOP": "#fff", "SLOW DOWN": "#3B2A25", "MAINTAIN": "#fff", "SPEED UP": "#fff"};
const LAMP = {red: "#FF4D4D", yellow: "#FFC629", green: "#2ED68A"};
const sign = (a, cls = "") => `<svg class="sign ${cls}" viewBox="0 0 100 100" role="img" aria-label="${a}">${SIGN[a]}</svg>`;
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const clock = t => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, "0")}`;

// objects: [id, class, x1, y1, x2, y2, zone, distance, light, confidence], corners as fractions of the frame
function drawOverlay(canvas, objects, zones, show) {
  const r = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  if (!r.width) return;
  const W = Math.round(r.width * dpr), H = Math.round(r.height * dpr);
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, r.width, r.height);
  const w = r.width, h = r.height;
  if (show.zones) for (const [name, pts] of Object.entries(zones)) {
    g.beginPath(); pts.forEach(([x, y], i) => i ? g.lineTo(x * w, y * h) : g.moveTo(x * w, y * h)); g.closePath();
    g.fillStyle = name === "path" ? "rgba(255,255,255,.17)" : "rgba(255,255,255,.05)"; g.fill();
    g.strokeStyle = name === "path" ? "#fff" : "rgba(255,255,255,.55)"; g.lineWidth = name === "path" ? 2 : 1;
    g.setLineDash(name === "path" ? [] : [6, 6]); g.stroke(); g.setLineDash([]);
  }
  if (show.trails) for (const pts of show.trails) {
    g.beginPath(); pts.forEach(([x, y], i) => i ? g.lineTo(x * w, y * h) : g.moveTo(x * w, y * h));
    g.strokeStyle = "#fff"; g.lineWidth = 3; g.stroke();
  }
  if (!show.boxes) return;
  g.font = `700 ${w < 520 ? 10 : 12}px Overpass, "Segoe UI", sans-serif`; g.textBaseline = "middle";
  const taken = [];
  for (const [id, cls, x1, y1, x2, y2, zone, dist, light, conf] of objects) {
    const lit = LAMP[light], main = zone === "path" || (show.focusLights && cls === "traffic light");
    g.strokeStyle = lit && show.lights !== false ? lit : main ? "#fff" : "rgba(255,255,255,.8)";
    g.lineWidth = main ? 3 : 1.6; g.strokeRect(x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h);
    if (!show.labels) continue;
    const text = show.label ? show.label({id, cls, zone, dist, light, conf}) : `${cls === "traffic light" ? (light || "light") : cls}${dist ? " " + dist.toLowerCase() : ""}`;
    if (!text) continue;
    const tw = g.measureText(text).width + 10, th = w < 520 ? 14 : 18;
    const lx = Math.max(0, Math.min(x1 * w - 1, w - tw)); let ly = y1 * h - th; if (ly < 0) ly = y2 * h;
    if (taken.some(b => lx < b[0] + b[2] && b[0] < lx + tw && ly < b[1] + th && b[1] < ly + th)) continue;   // keep labels readable
    taken.push([lx, ly, tw]);
    g.fillStyle = main ? "#fff" : "rgba(59,42,37,.86)"; g.fillRect(lx, ly, tw, th);
    g.fillStyle = main ? "#3B2A25" : "#fff"; g.fillText(text, lx + 5, ly + th / 2 + 1);
  }
}
