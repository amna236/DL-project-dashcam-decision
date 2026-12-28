export default function ({data, parentElement}) {
  const root = parentElement.querySelector(".wrap"); if (root._ready) return; root._ready = true;
  const A = Object.keys(SIGN), D = data;
  const goal = g => `<div class="goal"><div><h3>${g.name}</h3><p class="muted" style="font-size:14px">${g.note}</p></div>
    <div class="road"><div class="lane"></div><div class="fill" style="width:${g.value / g.max * 100}%"></div><div class="post ${g.met ? "ok" : ""}" style="left:${g.target / g.max * 100}%"></div><div class="cap" style="left:${g.target / g.max * 100}%">target ${g.targetText}</div></div>
    <div class="big">${g.text}<small class="${g.met ? "met" : "miss"}">${g.met ? "Target met" : "Target missed"}</small></div></div>`;
  root.innerHTML = `<div class="res"><section class="panel">${D.goals.map(goal).join("")}</section>
    <div class="two"><section class="panel"><div class="top"><div><h2>What fine-tuning changed</h2><p class="muted">Detection quality (mAP50) on the test images</p></div>
      <span class="seg" role="group" aria-label="Time of day">${[["all", "All"], ["daytime", "Day"], ["night", "Night"]].map(([k, t]) => `<button data-c="${k}">${t}</button>`).join("")}</span></div>
      ${D.classes.map(c => `<div class="db" data-k="${c}"><span>${c === "all" ? "All classes" : c[0].toUpperCase() + c.slice(1)}</span><div class="track"><span class="j"></span><span class="a"></span><span class="b"></span><em class="ta"></em><em class="tb"></em></div><span class="n"></span></div>`).join("")}
      <div class="key"><span><i style="border:3px solid #A08678"></i>Before, COCO weights</span><span><i style="background:#F2A985"></i>After, fine-tuned on BDD100K</span><span>Right: points gained</span></div></section>
    <section class="panel"><h2>Where the advice goes wrong</h2><p class="muted" style="margin-bottom:10px">Rows: what the team labelled. Columns: what the system said. Select a row.</p>
      <table><thead><tr><th class="r"></th>${A.map(a => `<th>${sign(a)}</th>`).join("")}</tr></thead><tbody>${A.map((a, i) => { const n = D.confusion[i].reduce((x, y) => x + y, 0);
        return `<tr data-i="${i}"><th class="r"><button>${a}</button></th>${D.confusion[i].map((v, j) => { const p = v / n; return `<td class="${i === j ? "hit" : ""}" style="background:rgba(240,150,108,${(.05 + p * .95).toFixed(2)});color:#3B2A25">${v}</td>`; }).join("")}</tr>`; }).join("")}</tbody></table>
      <p class="say" aria-live="polite"></p></section></div>
    <section class="panel"><div class="top"><h2>Why the honest figure is ${D.final}</h2></div><div class="story four">
      ${[["round 2", "One label per clip. The best of the four tests."], ["round 3", "Open roads were labelled differently this time."], ["round 4", "With a written guide. Two members agreed on 68% of clips."], ["round 5", "Same guide. Two members agreed on 75% of clips."]].map(([t, d], i) => `<div><b>${D.rounds[i]}</b><h3>Same rules, ${t}</h3><p class="muted">${d}</p></div>`).join("")}</div>
      <p class="muted" style="margin-top:16px">Each test used 100 new clips, and the figure counts all 400. A check of only whether our car has stopped scores ${D.simple}. We also tried three other versions, a learned model (37%), rules from the labelling guide (49% and 44%) and a whole-scene network (39%). None was clearly better.</p></section></div>`;
  const cond = k => { root.querySelectorAll("[data-c]").forEach(b => b.setAttribute("aria-pressed", b.dataset.c === k));
    root.querySelectorAll(".db").forEach(r => { const [a, b] = D.detector[k][r.dataset.k], x = v => v / .8 * 100, q = s => r.querySelector(s);
      q(".a").style.left = q(".ta").style.left = x(a) + "%"; q(".b").style.left = q(".tb").style.left = x(b) + "%"; q(".j").style.left = x(a) + "%"; q(".j").style.width = x(b) - x(a) + "%";
      const near = b - a < .15; q(".ta").style.transform = near ? "translateX(-85%)" : ""; q(".tb").style.transform = near ? "translateX(-15%)" : "";
      q(".ta").textContent = a.toFixed(2); q(".tb").textContent = b.toFixed(2); q(".n").textContent = "+" + ((b - a) * 100).toFixed(1); }); };
  root.querySelectorAll("[data-c]").forEach(b => b.onclick = () => cond(b.dataset.c)); cond("all");
  const row = i => { const v = D.confusion[i], n = v.reduce((x, y) => x + y, 0); root.querySelector("table").classList.add("pick");
    root.querySelectorAll("tbody tr").forEach((r, j) => r.classList.toggle("on", j === i));
    const wrong = v.map((c, j) => [c, A[j]]).filter(([c, a]) => c && a !== A[i]).sort((x, y) => y[0] - x[0]);
    root.querySelector(".say").textContent = `The team labelled ${n} segments ${A[i]}. The system agreed on ${v[i]}${wrong.length ? ` and said ${wrong.map(([c, a]) => `${a} on ${c}`).join(", ")}` : ""}.`; };
  root.querySelectorAll("tbody tr").forEach((r, i) => r.onclick = () => row(i)); row(2);
}
