# Docs site

A static site for the shots, benchmarks, the negative result, the lab log and every results folder, built from the repo.

```bash
uv run --no-project --with markdown --with pyyaml python tools/site/build_site.py   # writes _site/ (gitignored)
uv run --no-project --with markdown --with pyyaml python tools/site/build_site.py --no-media   # pages only, fast
bash tools/site/publish.sh   # build, then replace the gh-pages branch with the result
```

- `featured.yaml`: the front page and the Shots page: which videos, and the facts shown with each. Every fact comes
  from the results folder it links to or from `README.md`; change both together.
- `build_site.py`: reads `README.md` (sections by heading), `EXPERIMENTS.md` (one entry per `## ` heading) and
  `results/`. Videos are remuxed for streaming with ffmpeg (`-c copy -movflags +faststart`, no re-encode), with a
  poster frame each; stills are copied. Repo-relative links point at the site's own pages or at GitHub.
- `static/`: the stylesheet and the small script that plays videos while they are on screen and opens them large.
- Needs `ffmpeg` and `ffprobe` on the path, and `uv`. The full build takes about 30 s and about 240 MB.

A new results folder, video or lab entry shows up on the next build. Only the front page and Shots need
`featured.yaml` edited.
