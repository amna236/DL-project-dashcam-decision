export default function ({data, parentElement, setTriggerValue}) {
  const root = parentElement.querySelector(".wrap");
  root._send = setTriggerValue;
  if (root._token === data.token) return;            // same clip and same state: leave the playing video alone
  root._token = data.token; root._stop?.();
  const D = data, on = D.analysed, N = on ? D.objects.length : 0;
  const svg = d => `<svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">${d}</svg>`;
  const PLAY = svg('<path d="M7 4v16l13-8z"/>'), PAUSE = svg('<path d="M6 4h4v16H6zM14 4h4v16h-4z"/>');
  const side = on
    ? `<div class="board"><div class="holder" style="display:contents"></div><div class="act"></div><div class="why"></div></div><div class="seen"></div>`
    : `<div class="start"><div class="four">${Object.keys(SIGN).map(a => sign(a)).join("")}</div>
       <h2>What should the driver do?</h2><p class="muted">Run the analysis to see the advice for every moment of this clip, and the reason for it.</p>
       <button class="go">Analyse ${D.seconds} seconds</button><p class="muted" style="font-size:13.5px">Takes about ${Math.round(D.seconds * 1.4)} seconds on the laptop GPU.</p></div>`;
  root.innerHTML = `<div class="console"><div class="stage"><video src="${D.url}" muted playsinline loop preload="auto" ${on ? "" : "controls"} aria-label="${esc(D.name)}"></video><canvas></canvas></div>
    <div class="side">${side}</div>${on ? `
    <div class="deck"><div class="bar">
      <button class="ico prev" aria-label="Previous change of advice" title="Previous change">${svg('<path d="M18 5v14L8 12zM5 5h2.500v14H5z"/>')}</button>
      <button class="ico play" aria-label="Play or pause">${PLAY}</button>
      <button class="ico next" aria-label="Next change of advice" title="Next change">${svg('<path d="M6 5v14l10-7zM16.500 5H19v14h-2.500z"/>')}</button>
      <div class="time"></div>
      <span class="seg rate" role="group" aria-label="Speed">${[.5, 1, 2].map(r => `<button data-r="${r}" aria-pressed="${r === 1}">${r}x</button>`).join("")}</span>
      <span class="push"></span>
      ${[["boxes", "Detections"], ["labels", "Labels"], ["zones", "Path zone"]].map(([k, t]) => `<label class="chk"><input type="checkbox" data-l="${k}" checked>${t}</label>`).join("")}
    </div>
    <div class="line" tabindex="0" role="slider" aria-label="Position in the clip" aria-valuemin="0" aria-valuemax="${D.duration.toFixed(1)}">
      <svg class="dens" viewBox="0 0 ${N} 34" preserveAspectRatio="none"><title>Road users in view</title><path fill="#F6CDB6"/></svg>
      <div class="segs">${D.segments.map(s => `<i style="left:${s.s / D.duration * 100}%;width:${(s.e - s.s) / D.duration * 100}%;background:${COLOR[s.a]};color:${INK_ON[s.a]}" title="${s.a}: ${esc(s.r)}">${(s.e - s.s) / D.duration > .1 ? s.a : ""}</i>`).join("")}</div>
      <div class="ticks">${[0, .25, .5, .75, 1].map(f => `<span>${(f * D.duration).toFixed(0)} s</span>`).join("")}</div><div class="head"></div></div></div>
    <div class="log"><div class="events"><h3>Changes of advice</h3><div class="scroll">${D.segments.map((s, i) => `<button class="ev" data-i="${i}">${sign(s.a)}<span>${s.s.toFixed(1)} s</span><b>${s.a}</b><span class="r">${esc(s.r)}</span><span class="muted d">for ${(s.e - s.s).toFixed(1)} s</span></button>`).join("")}</div></div>
      <div class="share"><h3>Share of the clip</h3>${D.share.map(([a, p]) => `<div class="sh">${sign(a)}<span>${a}</span><span>${Math.round(p * 100)}%</span><div><i style="width:${p * 100}%;background:${COLOR[a]}"></i></div></div>`).join("")}
      <p class="speed muted">The system ran at ${D.fpsSystem} FPS, or ${D.fpsWall} FPS with video reading and drawing.</p></div></div>` : ""}</div>`;
  const $ = s => root.querySelector(s), video = $("video"), canvas = $("canvas");
  if (!on) {
    $(".go").onclick = e => { e.target.disabled = true; e.target.textContent = "Analysing the clip"; root._send("analyse", Date.now()); };
    root._stop = () => video.pause(); return;
  }
  const show = {boxes: true, labels: true, zones: true}, users = D.objects.map(f => f.filter(o => o[1] !== "traffic light").length), top = Math.max(4, ...users);
  $(".dens path").setAttribute("d", `M0 34 ${users.map((u, i) => `L${i} ${34 - u / top * 31}`).join(" ")} L${N} 34Z`);
  let current = -1, last = -1, raf;
  const segAt = t => { let k = 0; D.segments.forEach((s, i) => { if (t >= s.s - .001) k = i; }); return k; };
  const seek = t => { video.currentTime = Math.max(0, Math.min(D.duration - .03, t)); };
  const paint = force => {
    const t = Math.min(video.currentTime, D.duration), f = Math.min(N - 1, Math.floor(t * D.fps + .5));
    if (f === last && !force) return; last = f;
    const objects = D.objects[f]; drawOverlay(canvas, objects, D.zones, show);
    $(".head").style.left = `${t / D.duration * 100}%`;
    $(".time").innerHTML = `${clock(t)} <span>/ ${clock(D.duration)}</span>`;
    const k = segAt(f / D.fps), s = D.segments[k];
    if (k !== current) {
      current = k; $(".holder").innerHTML = sign(s.a, "swap"); $(".act").textContent = s.a; $(".why").textContent = s.r[0].toUpperCase() + s.r.slice(1);
      root.querySelectorAll(".ev").forEach((e, i) => e.setAttribute("aria-current", i === k));
      const box = $(".scroll"), row = root.querySelectorAll(".ev")[k], y = row.offsetTop - box.offsetTop;
      if (y < box.scrollTop || y + row.offsetHeight > box.scrollTop + box.clientHeight) box.scrollTop = y - 60;
      const line = $(".line"); line.setAttribute("aria-valuetext", `${s.s.toFixed(1)} seconds, ${s.a}`);
    }
    $(".line").setAttribute("aria-valuenow", t.toFixed(1));
    const count = c => objects.filter(o => o[1] === c).length, lamp = objects.filter(o => o[8]).map(o => o[8]);
    $(".seen").innerHTML = [["People", count("person")], ["Cars", count("car")], ["Trucks", count("truck")],
      ["Traffic lights", count("traffic light") ? `${count("traffic light")}${lamp.length ? ", " + [...new Set(lamp)].join(" and ") : ""}` : 0],
      ["In our path", objects.filter(o => o[6] === "path").length], ["Our car", D.motion[f] < D.stopped ? "standing still" : "moving"]]
      .map(([a, b]) => `<div class="row"><span class="muted">${a}</span><b>${b}</b></div>`).join("");
  };
  const loop = () => { paint(); raf = requestAnimationFrame(loop); };
  const toggle = () => video.paused ? video.play().catch(() => {}) : video.pause();
  video.onplay = () => $(".play").innerHTML = PAUSE; video.onpause = () => $(".play").innerHTML = PLAY;
  video.onclick = toggle; $(".play").onclick = toggle;
  $(".prev").onclick = () => { const t = video.currentTime, k = segAt(t); seek(D.segments[t - D.segments[k].s > .6 ? k : Math.max(0, k - 1)].s + .02); };
  $(".next").onclick = () => seek(D.segments[(segAt(video.currentTime) + 1) % D.segments.length].s + .02);
  root.querySelectorAll("[data-r]").forEach(b => b.onclick = () => { video.playbackRate = +b.dataset.r; root.querySelectorAll("[data-r]").forEach(x => x.setAttribute("aria-pressed", x === b)); });
  root.querySelectorAll("[data-l]").forEach(b => b.onchange = () => { show[b.dataset.l] = b.checked; paint(true); });
  root.querySelectorAll(".ev").forEach(b => b.onclick = () => seek(D.segments[+b.dataset.i].s + .02));
  const line = $(".line"), at = e => { const r = line.getBoundingClientRect(); seek((e.clientX - r.left) / r.width * D.duration); };
  line.onpointerdown = e => { line.setPointerCapture(e.pointerId); at(e); line.onpointermove = at; };
  line.onpointerup = line.onpointercancel = () => { line.onpointermove = null; };
  line.onkeydown = e => { const d = {ArrowLeft: -.5, ArrowRight: .5}[e.key]; if (d) { e.preventDefault(); seek(video.currentTime + d); } if (e.key === " ") { e.preventDefault(); toggle(); } };
  const ro = new ResizeObserver(() => paint(true)); ro.observe(canvas);
  loop(); if (!matchMedia("(prefers-reduced-motion: reduce)").matches) video.play().catch(() => {});
  root._stop = () => { cancelAnimationFrame(raf); ro.disconnect(); video.pause(); };
}
