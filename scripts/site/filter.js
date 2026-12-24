// Filters the experiments table and the decisions by status and text. Without JavaScript everything is shown.
for (const box of document.querySelectorAll("[data-filter]")) {
  const all = [...box.querySelectorAll("[data-status]")];
  const bar = document.createElement("form");
  bar.className = "filter";
  bar.addEventListener("submit", (e) => e.preventDefault());
  const field = (text, el) => {
    const l = document.createElement("label");
    l.append(text, " ", el);
    bar.append(l);
    return el;
  };
  const status = field("Status", document.createElement("select"));
  status.append(...["all", ...new Set(all.map((x) => x.dataset.status))].map((s) => new Option(s)));
  const words = field("Contains", document.createElement("input"));
  words.type = "search";
  const count = document.createElement("span");
  count.setAttribute("role", "status");
  bar.append(count);
  const run = () => {
    const w = words.value.trim().toLowerCase();
    for (const x of all) {
      x.hidden = (status.value !== "all" && x.dataset.status !== status.value) || !x.textContent.toLowerCase().includes(w);
    }
    count.textContent = `${all.filter((x) => !x.hidden).length} of ${all.length}`;
  };
  bar.addEventListener("input", run);
  (box.closest(".wide") ?? box).before(bar);
  run();
}
// A link to a decision that is hidden by the filter would lead nowhere
addEventListener("hashchange", () => document.getElementById(location.hash.slice(1))?.removeAttribute("hidden"));
