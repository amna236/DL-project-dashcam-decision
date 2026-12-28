export default function ({data, parentElement, setTriggerValue}) {
  const root = parentElement.querySelector(".wrap");
  root._light ??= "All";
  const paint = () => {
    const clips = data.clips.filter(c => root._light === "All" || c.light === root._light || c.light === "Yours");
    root.innerHTML = `<div class="lib"><div><span class="seg" role="group" aria-label="Filter clips">${["All", "Day", "Night"].map(k =>
      `<button data-f="${k}" aria-pressed="${k === root._light}">${k}</button>`).join("")}</span></div>
      <div class="list">${clips.map(c => `<button class="clip" data-id="${esc(c.id)}" aria-pressed="${c.id === data.selected}">
        <span class="pic"><img src="${c.poster}" alt="">${c.done ? '<span class="done" title="Analysed"><svg width="11" height="11" viewBox="0 0 12 12"><path d="M2 6.5 5 9.500 10 3" fill="none" stroke="#3B2A25" stroke-width="2"/></svg></span>' : ""}</span>
        <span class="name">${esc(c.name)}</span></button>`).join("")}</div></div>`;
    root.querySelectorAll("[data-f]").forEach(b => b.onclick = () => { root._light = b.dataset.f; paint(); });
    root.querySelectorAll("[data-id]").forEach(b => b.onclick = () => {
      root.querySelectorAll("[data-id]").forEach(x => x.setAttribute("aria-pressed", x === b));
      setTriggerValue("pick", b.dataset.id);
    });
  };
  const top = root.querySelector(".list")?.scrollTop || 0; paint(); root.querySelector(".list").scrollTop = top;
}
