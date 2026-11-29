# The site

This folder is the static site for the project, published at
<https://sidharthjatt.github.io/credit-risk-modeling-integrity-audit/>.

To view it locally, run this from the repository root and open the address it
prints:

```bash
python3 -m http.server -d docs 8000
```

There is no build step. The three pages read the JSON in `docs/data/`, which
`scripts/export_site.py` writes (`python -m scripts.export_site`).
