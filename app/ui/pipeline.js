export default function ({data, parentElement}) {
  const root = parentElement.querySelector(".wrap"); if (root._ready) return; root._ready = true;
  const D = data, name = o => `${o.cls} ${o.conf.toFixed(2)}`;
  const S = [
    ["Detect", "Find every road user", "YOLOv8s, fine-tuned on 8,400 BDD100K images, looks at each frame and boxes people, cars, trucks and traffic lights. The number is how sure it is.", {boxes: 1, labels: 1, lights: false, label: name}],
    ["Track", "Give each one an ID", "ByteTrack matches boxes between frames, so an object keeps one ID. The lines show where each object moved during the last second.", {boxes: 1, labels: 1, lights: false, trails: D.trails, label: o => "ID " + o.id}],
    ["Read lights", "Red, yellow or green", `A small CNN looks at each traffic light and names its colour, or says it cannot tell. On the test split it was right ${D.lightCnn} of the time; the colour rule it replaced managed ${D.lightRule}.`, {boxes: 1, labels: 1, focusLights: 1, label: o => o.cls === "traffic light" ? (o.light || "not clear") : ""}],
    ["Locate", "In our path, and how near", "Each object is placed in the path ahead or in a side zone, using the point where it touches the road. The size and position of its box say whether it is near, mid or far.", {boxes: 1, labels: 1, zones: 1, label: o => o.dist ? `${o.zone === "path" ? "in path, " : o.zone === "side" ? "side, " : ""}${o.dist.toLowerCase()}` : ""}],
    ["Decide", "First rule that fits", `Fixed rules are checked in order and the first match wins. STOP: a person in our path, a red light, or our car standing still. SLOW DOWN: a vehicle ahead, a person at the side, a yellow light or a busy road. MAINTAIN: traffic far ahead or low visibility. SPEED UP: the road is clear. The rule that matched is the reason. Here: ${D.action}, ${D.reason}.`, {boxes: 1, labels: 1, zones: 1}],
    ["Smooth", "Keep the advice steady", `Advice that keeps changing is useless to a driver. STOP is shown after 3 frames in a row. Other advice needs a majority of the last 9 frames, and calmer advice has to hold for longer. On this clip the rules alone change ${D.rawChanges} times and the driver sees ${D.shownChanges} changes.`, {}],
  ];
  root.innerHTML = `<div class="walk"><div class="steps">${S.map((s, i) => `<button class="st" data-i="${i}" aria-label="${s[0]}"><i>${i + 1}</i><div><b>${s[0]}</b><span>${s[1]}</span></div></button>`).join("")}</div>
    <div class="view"><div class="shot"><img src="${D.image}" alt="One frame from a BDD100K dashcam clip"><canvas></canvas><div class="extra"></div></div><div class="text"><div><h2></h2><p class="muted" aria-live="polite"></p></div><div class="nav"><button class="back">Back</button><button class="fwd">Next step</button></div></div></div></div>`;
  const $ = s => root.querySelector(s); let k = 0;
  const strip = runs => `<svg viewBox="0 0 ${D.n} 10" preserveAspectRatio="none">${runs.map(([a, s, e]) => `<rect x="${s}" y="0" width="${e - s}" height="10" fill="${COLOR[a]}"/>`).join("")}</svg>`;
  const paint = () => {
    drawOverlay($("canvas"), D.objects, D.zones, S[k][3]);
  };
  const go = i => {
    k = i; root.querySelectorAll(".st").forEach((b, j) => { b.setAttribute("aria-pressed", j === k); b.classList.toggle("past", j < k); });
    $("h2").textContent = S[k][0]; $(".text p").textContent = S[k][2]; $(".back").disabled = k === 0; $(".fwd").disabled = k === S.length - 1;
    $(".extra").innerHTML = k === 4 ? `<div class="verdict">${sign(D.action)}</div>` : k === 5 ? `<div class="strips"><span>Rules alone</span>${strip(D.raw)}<span>Shown to the driver</span>${strip(D.shown)}</div>` : "";
    paint();
  };
  root.querySelectorAll(".st").forEach(b => b.onclick = () => go(+b.dataset.i));
  $(".back").onclick = () => go(Math.max(0, k - 1)); $(".fwd").onclick = () => go(Math.min(S.length - 1, k + 1));
  new ResizeObserver(paint).observe($("canvas")); go(0);
}
