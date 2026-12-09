# ReTrace-MAMR read-only results site

This folder is the static Vercel deployment target. It contains no inference API or model weights. It presents only saved result CSVs, and labels MATH-500 as in progress until completed artifacts are synchronized.

## Refresh the displayed evidence

From the repository root, run:

```sh
python3 scripts/build_vercel_snapshot.py
```

Review `results.json`, then redeploy. The script reads the Phase 9 report and aggregate CSVs. It does not run experiments or invent missing results.

## Vercel setup

- Framework preset: **Other**
- Root directory: repository root
- Build command: leave blank
- Output directory: `vercel-site`

The site is static HTML/CSS/JavaScript. The local deliberation runner remains available separately through `python -m frontend.server`; it is intentionally not exposed as a public inference endpoint.
