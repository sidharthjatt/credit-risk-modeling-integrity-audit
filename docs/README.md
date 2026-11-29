# The site

This folder is the static site published at <https://sidharthjatt.github.io/credit-risk-modeling-integrity-audit/>.
To view it locally, run this from the repository root and open the address it
prints:

```bash
python3 -m http.server -d docs 8000
```

There is no build step. The three pages, `index.html`, `runs.html` and
`replay.html`, read the JSON under `data/` when they load, and
`python -m scripts.export_site` writes that JSON.

The folder is called `docs/` rather than `site/` because GitHub Pages, when it
deploys from a branch, serves either the repository root or `docs/` and nothing
else.

`.nojekyll` stops GitHub from running Jekyll over the files. Nothing here starts
with an underscore, so nothing was actually being dropped; the file is there so
that it never can be.
