// Videos load only when near the screen and play while visible; a click opens them large with controls.
const figures = document.querySelectorAll("figure.vid");
const load = (v) => { if (!v.src) v.src = v.dataset.src; };
const io = new IntersectionObserver((items) => {
  for (const it of items) {
    const fig = it.target, v = fig.querySelector("video");
    if (it.isIntersecting) {
      load(v);
      v.muted = true;
      const go = () => v.play().then(() => fig.classList.add("playing")).catch(() => {});
      go();
      v.addEventListener("canplay", go, { once: true });  // a first play() can be refused while the page loads
    } else if (v.src) {
      v.pause(); fig.classList.remove("playing");
    }
  }
}, { rootMargin: "150px 0px", threshold: 0.35 });
figures.forEach((f) => io.observe(f));

const box = document.getElementById("lightbox"), big = box.querySelector("video");
figures.forEach((f) => f.addEventListener("click", () => {
  big.src = f.querySelector("video").dataset.src; box.hidden = false; big.play();
}));
const close = () => { big.pause(); big.removeAttribute("src"); big.load(); box.hidden = true; };
box.querySelector("button").addEventListener("click", close);
box.addEventListener("click", (e) => { if (e.target === box) close(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !box.hidden) close(); });

// Lab log: filter entries by phase.
document.querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => {
  document.querySelectorAll(".chip").forEach((x) => x.classList.toggle("on", x === c));
  const p = c.dataset.phase;
  document.querySelectorAll(".entry").forEach((e) => { e.hidden = p !== "all" && e.dataset.phase !== p; });
}));
