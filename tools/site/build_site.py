"""Build RODEO's static docs site: shots, benchmarks, the negative result, the lab log and every results folder.

    uv run --no-project --with markdown --with pyyaml python tools/site/build_site.py [--out _site] [--no-media]

Reads README.md, EXPERIMENTS.md, tools/site/featured.yaml and results/. Videos are remuxed for streaming
(ffmpeg -c copy -movflags +faststart, no re-encode) with a poster frame each; stills are copied. Needs ffmpeg on PATH.
The output is plain HTML, CSS and JS for any static host (GitHub Pages: push it to the gh-pages branch).
"""
from __future__ import annotations

import argparse
import html
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import markdown
import yaml

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
GITHUB = "https://github.com/byvfx/rodeo/blob/main/"
SKIP = {"smoke", "2026-12-16_ai_lounge"}  # a scratch folder and a personal talk, not results
RESULT_RE = re.compile(r"results/(\d{4}-\d{2}-\d{2}_[A-Za-z0-9_]+)")
NAV = [("index.html", "Home"), ("shots.html", "Shots"), ("benchmarks.html", "Benchmarks"),
       ("network.html", "The network"), ("log.html", "Lab log"), ("results/index.html", "All results"),
       ("reproduce.html", "Reproduce")]


def md(text: str) -> str:
    return markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists", "attr_list"])


def demote(body: str, by: int) -> str:
    """Headings inside a section sit below the page's own."""
    return __import__("re").sub(r"<(/?)h([1-6])>", lambda m: f"<{m.group(1)}h{min(6, int(m.group(2)) + by)}>", body)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:80]


# ---------- sources ----------

def readme_sections() -> dict[str, str]:
    """README body by heading text (each section runs to the next heading of the same or a higher level)."""
    lines = (REPO / "README.md").read_text(encoding="utf-8").splitlines()
    heads = [(i, len(m.group(1)), m.group(2).strip()) for i, l in enumerate(lines) if (m := re.match(r"(#+)\s+(.*)", l))]
    out = {"_intro": "\n".join(lines[1:heads[1][0]])}
    for k, (i, level, title) in enumerate(heads):
        end = next((j for j, lv, _ in heads[k + 1:] if lv <= level), len(lines))
        out[title] = "\n".join(lines[i + 1:end])
    return out


def log_entries() -> list[dict]:
    text = (REPO / "EXPERIMENTS.md").read_text(encoding="utf-8")
    parts = re.split(r"^## ", text, flags=re.M)[1:]
    entries = []
    for part in parts:
        head, _, body = part.partition("\n")
        fields = [f.strip() for f in head.split("·")]
        date = fields[0] if re.match(r"\d{4}-\d{2}-\d{2}", fields[0]) else ""
        tag = fields[1] if len(fields) > 2 else ""
        title = fields[-1]
        phase = m.group(0).title() if (m := re.search(r"phase \d", tag.lower())) else "Other"
        entries.append({"head": head.strip(), "date": date, "tag": tag, "title": title, "phase": phase,
                        "body": body.strip(), "id": slug(head), "results": sorted(set(RESULT_RE.findall(body)))})
    return entries


# ---------- HTML ----------

def link_fix(body: str, depth: int, folders: set[str]) -> str:
    """Point repo-relative links at the site's own pages or at GitHub, and link code spans naming a results folder."""
    up = "../" * depth

    def href(m):
        h = m.group(1)
        if h.startswith(("http", "#", "mailto:", "../", "data:")) or h.split("#")[0].endswith(".html") or h.startswith("assets/"):
            return m.group(0)  # absolute, or one of the site's own pages
        if h.startswith("EXPERIMENTS.md"):
            return f'href="{up}log.html"'
        if (r := RESULT_RE.match(h)) and r.group(1) in folders:
            return f'href="{up}results/{r.group(1)}.html"'
        return f'href="{GITHUB}{h}"'

    body = re.sub(r'href="([^"]+)"', href, body)
    body = re.sub(r'src="docs/([^"/]+)"', lambda m: f'src="{up}assets/{m.group(1)}"', body)  # README images

    def code(m):
        inner = m.group(1)
        r = RESULT_RE.search(inner)
        if r and r.group(1) in folders:
            return f'<a href="{up}results/{r.group(1)}.html"><code>{inner}</code></a>'
        if re.match(r"(configs|experiments|tools|rodeo|tests)/[\w./-]+\.\w+$", inner):
            return f'<a href="{GITHUB}{inner}"><code>{inner}</code></a>'
        return m.group(0)

    return re.sub(r"<code>([^<]+)</code>", code, body)


def page(title: str, body: str, depth: int, active: str, wide: bool = False) -> str:
    up = "../" * depth
    nav = "".join(f'<a href="{up}{h}"{" class=on" if h == active else ""}>{t}</a>' for h, t in NAV)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)} · RODEO</title><link rel="stylesheet" href="{up}assets/style.css">
<link rel="icon" href="data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 100 100%22><text y=%22.9em%22 font-size=%2290%22>▲</text></svg>">
</head><body>
<header class="top"><a class="brand" href="{up}index.html"><span class="mark">▲</span> RODEO</a>
<button class="menu" aria-label="Menu" onclick="document.body.classList.toggle('nav-open')">☰</button>
<nav>{nav}<a href="https://github.com/byvfx/rodeo" class="gh">GitHub ↗</a></nav></header>
<main class="{'wide' if wide else ''}">{body}</main>
<footer><p>RODEO is MIT-licensed. It builds on <a href="https://zhoujingyu.com/nedo/">NeDO</a> (Apache 2.0), whose contact
model it carries over to affine bodies. Every number on this site comes from an entry in the <a href="{up}log.html">lab log</a>
with its configuration and results folder.</p></footer>
<div id="lightbox" hidden><video controls playsinline></video><button aria-label="Close">×</button></div>
<script src="{up}assets/site.js"></script></body></html>"""


def video(rel: str, depth: int, caption: str = "", cls: str = "vid") -> str:
    up = "../" * depth
    src = f"{up}media/{rel}"
    poster = src[:-4] + ".jpg"
    cap = f"<figcaption>{caption}</figcaption>" if caption else ""
    return (f'<figure class="{cls}"><video muted loop playsinline preload="none" poster="{poster}" data-src="{src}"></video>'
            f'<span class="play">▶</span>{cap}</figure>')


# ---------- pages ----------

def build(out: Path, media: bool) -> None:
    feat = yaml.safe_load((HERE / "featured.yaml").read_text(encoding="utf-8"))
    readme = readme_sections()
    entries = log_entries()
    folders = {d.name for d in (REPO / "results").iterdir() if d.is_dir() and d.name not in SKIP}
    mentions: dict[str, list[dict]] = {}
    for e in entries:
        for r in e["results"]:
            mentions.setdefault(r, []).append(e)

    if out.exists():
        for p in out.iterdir():
            if p.name != "media":
                shutil.rmtree(p) if p.is_dir() else p.unlink()
    (out / "results").mkdir(parents=True, exist_ok=True)
    shutil.copytree(HERE / "static", out / "assets", dirs_exist_ok=True)
    (out / ".nojekyll").write_text("")
    (out / "assets" / "reference_scenes.png").write_bytes((REPO / "docs/reference_scenes.png").read_bytes())

    def write(name: str, title: str, body: str, active: str, depth: int = 0, wide: bool = False):
        (out / name).write_text(page(title, link_fix(body, depth, folders), depth, active, wide), encoding="utf-8")

    def res_link(name: str, depth: int = 0) -> str:
        return f'<a class="reslink" href="{"../" * depth}results/{name}.html">Results and lab notes →</a>'

    # Home
    h = feat["hero"]
    stats = "".join(f'<div class="stat"><b>{s["value"]}</b><span>{s["label"]}</span></div>' for s in feat["stats"])
    cards = "".join(
        f'<article class="card">{video(s["video"][8:], 0)}<h3>{s["title"]}</h3><p>{s["text"]}</p>{res_link(s["result"])}</article>'
        for s in feat["shots"][:6])
    intro = md("\n".join(l for l in readme["_intro"].strip().splitlines()
                         if not l.startswith("**R**") and "byvfx.github.io/rodeo" not in l))  # no tagline, no link to itself
    write("index.html", "Rigid-body destruction on affine bodies", f"""
<section class="hero">
  <div class="hero-text"><p class="eyebrow">Rigid-body Optimizer for Destruction, Extending NeDO</p>
  <h1>Destruction that never overlaps.<br><span>And an honest account of what it costs.</span></h1>
  <p class="lede">RODEO is an energy-based, penetration-free rigid-body solver for destruction scenes: affine bodies, NeDO's
  contact model, breakable glue and Houdini's constraint set, with a Houdini node. It began as a learned optimizer; that
  part did not pay, and is written up as a negative result.</p>
  <p class="cta"><a class="btn" href="shots.html">Watch the shots</a><a class="btn ghost" href="https://github.com/byvfx/rodeo">Code on GitHub</a></p></div>
  {video(h["video"][8:], 0, h["caption"], "vid hero-vid autoplay")}
</section>
<section class="stats">{stats}</section>
<section class="honest"><h2>Should you use it instead of Bullet?</h2>
<p>Probably not for a shot. Bullet overlaps by about a millimetre once it is set up for a scene, which nobody sees, and it
is far faster. RODEO is for when overlap must be exactly zero, and as a documented experiment: fair comparisons with a
production solver, a recipe for running NeDO's contact under Newton's method, and a learned optimizer that did not beat a
tuned classical one.</p></section>
<section><div class="section-head"><h2>Shots</h2><a href="shots.html">All shots →</a></div><div class="grid">{cards}</div></section>
<section class="prose"><h2>About the project</h2>{intro}</section>""", "index.html", wide=True)

    # Shots
    blocks = []
    for s in feat["shots"]:
        facts = "".join(f"<li>{f}</li>" for f in s.get("facts", []))
        blocks.append(f'<article class="shot" id="{slug(s["title"])}">{video(s["video"][8:], 0)}'
                      f'<div><h2>{s["title"]}</h2><p>{s["text"]}</p><ul class="facts">{facts}</ul>{res_link(s["result"])}</div></article>')
    write("shots.html", "Shots", "<h1>Shots</h1><p class=lede>Side by side with Houdini's Bullet on the same scene and "
          "contact shapes, unless marked. Runs on an RTX 4000 Ada laptop GPU; Bullet on the CPU. Failures are kept on "
          "each shot's results page.</p>" + "".join(blocks), "shots.html", wide=True)

    # Benchmarks
    bench = "".join(f'<section class="prose"><h2>{t}</h2>{md(readme[t])}</section>' for t in
                    ("Against Houdini's Bullet", "The 20-box stack, solver by solver", "Choosing a solver"))
    write("benchmarks.html", "Benchmarks", '<h1>Benchmarks</h1><figure class="still"><img src="assets/reference_scenes.png" '
          'alt="The reference scenes"><figcaption>The reference scenes.</figcaption></figure>' + bench, "benchmarks.html")

    # The network
    vids = "".join(video(v["video"][8:], 0, v["caption"]) for v in feat["network"])
    write("network.html", "The network: a negative result", "<h1>The network: a negative result</h1>"
          f'<section class="prose">{md(readme["The network: a negative result"])}</section><div class="grid three">{vids}</div>'
          f'<section class="prose"><h2>What "success" meant</h2>{md(readme["What \"success\" means"])}</section>'
          f'<section class="prose"><h2>Where each phase ended</h2>{md(readme["Where it stands"])}</section>', "network.html")

    # Reproduce
    write("reproduce.html", "Reproduce", "<h1>Reproduce</h1>" + "".join(
        f'<section class="prose"><h2>{t}</h2>{md(readme[t])}</section>' for t in ("Running it", "Layout", "Documents", "References")),
        "reproduce.html")

    # Lab log, newest first
    phases = sorted({e["phase"] for e in entries}, key=lambda p: (p == "Other", p))
    chips = '<button class="chip on" data-phase="all">All</button>' + "".join(
        f'<button class="chip" data-phase="{p}">{p}</button>' for p in phases)
    arts = []
    for e in reversed(entries):
        res = "".join(f'<a href="results/{r}.html">{r}</a>' for r in e["results"] if r in folders)
        res = f'<p class="entry-res">Results: {res}</p>' if res else ""
        arts.append(f'<article class="entry" id="{e["id"]}" data-phase="{e["phase"]}"><p class="meta">{e["date"]} · {html.escape(e["tag"])}</p>'
                    f'<h2><a href="#{e["id"]}">{html.escape(e["title"])}</a></h2>{md(e["body"])}{res}</article>')
    write("log.html", "Lab log", f'<h1>Lab log</h1><p class=lede>{len(entries)} entries, newest first. The log is '
          f'append-only: a wrong entry gets a dated correction, never an edit.</p><div class="chips">{chips}</div>'
          + "".join(arts), "log.html")

    # Results
    jobs, rows = [], []
    for name in sorted(folders, reverse=True):
        d = REPO / "results" / name
        vids = sorted(d.rglob("*.mp4"))
        stills = sorted(p for p in d.rglob("*.png"))
        groups: dict[str, list[str]] = {}
        for v in vids:
            rel = v.relative_to(REPO / "results").as_posix()
            groups.setdefault(v.parent.relative_to(d).as_posix(), []).append(rel)
            jobs.append(v)
        nice = name[11:].replace("_", " ").capitalize()
        body = [f'<p class="meta"><a href="index.html">All results</a> · {name[:10]} · <a href="{GITHUB}results/{name}">on GitHub</a></p>'
                f'<h1>{html.escape(nice)}</h1><p class="meta mono">results/{name}/</p>']
        if name in mentions:
            body.append('<div class="mentions"><b>In the lab log:</b>' + "".join(
                f'<a href="../log.html#{e["id"]}">{e["date"]} · {html.escape(e["title"])}</a>' for e in mentions[name]) + "</div>")
        if (d / "summary.md").exists():
            body.append(f'<section class="prose">{demote(md((d / "summary.md").read_text(encoding="utf-8")), 1)}</section>')
        noted = set()
        for group, items in sorted(groups.items(), key=lambda g: (g[0].startswith("variants"), g[0])):
            label = "Videos" if group == "." else group.replace("/", " / ")
            root = "/".join(group.split("/")[:2]) if group.startswith("variants/") else None
            if root and root not in noted and (d / root / "summary.md").exists():  # a tuning run's own notes
                noted.add(root)
                body.append(f'<section class="variant"><h2>{html.escape(root.split("/")[1].replace("_", " "))}</h2>'
                            f'{demote(md((d / root / "summary.md").read_text(encoding="utf-8")), 2)}</section>')
            body.append(f'<h2 class="group">{html.escape(label)}</h2><div class="grid three">' + "".join(
                video(rel, 1, Path(rel).stem.replace("_", " ")) for rel in items) + "</div>")
        if stills:
            for p in stills:
                dest = out / "media" / p.relative_to(REPO / "results")
                dest.parent.mkdir(parents=True, exist_ok=True)
                if media and (not dest.exists() or dest.stat().st_mtime < p.stat().st_mtime):
                    shutil.copy2(p, dest)
            body.append(f'<details class="stills"><summary>{len(stills)} stills</summary><div class="grid four">' + "".join(
                f'<a href="../media/{p.relative_to(REPO / "results").as_posix()}" target="_blank"><img loading="lazy" '
                f'src="../media/{p.relative_to(REPO / "results").as_posix()}" alt=""></a>' for p in stills) + "</div></details>")
        if not vids and not stills and not (d / "summary.md").exists():
            body.append('<p class="lede">Numbers only: see the metrics files on GitHub and the lab log entries above.</p>')
        write(f"results/{name}.html", name, "".join(body), "results/index.html", depth=1)
        first = mentions.get(name, [{}])[0].get("title", "")
        rows.append(f'<tr><td><a href="{name}.html">{name}</a></td><td>{len(vids) or ""}</td><td>{html.escape(first)}</td></tr>')
    write("results/index.html", "All results", "<h1>All results</h1><p class=lede>Every results folder, newest first, "
          "with its videos and the lab entries that cite it. Tuning runs and failures included.</p>"
          f'<table class="index"><tr><th>Folder</th><th>Videos</th><th>First cited by</th></tr>{"".join(rows)}</table>',
          "results/index.html", depth=1)

    if media:
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda v: prepare_video(v, out), jobs))
    print(f"{len(folders)} results folders, {len(jobs)} videos, {len(entries)} log entries -> {out}")


def prepare_video(src: Path, out: Path) -> None:
    dest = out / "media" / src.relative_to(REPO / "results")
    poster = dest.with_suffix(".jpg")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and poster.exists() and dest.stat().st_mtime >= src.stat().st_mtime:
        return
    run = dict(check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["ffmpeg", "-y", "-i", str(src), "-c", "copy", "-movflags", "+faststart", str(dest)], **run)
    dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(src)],
                         capture_output=True, text=True).stdout.strip()
    at = max(0.0, float(dur or 0) * 0.6)
    subprocess.run(["ffmpeg", "-y", "-ss", f"{at:.2f}", "-i", str(src), "-frames:v", "1", "-vf", "scale='min(1280,iw)':-2",
                    "-q:v", "4", str(poster)], **run)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "_site"))
    ap.add_argument("--no-media", action="store_true", help="pages only; keep the media already built")
    a = ap.parse_args()
    build(Path(a.out), not a.no_media)
