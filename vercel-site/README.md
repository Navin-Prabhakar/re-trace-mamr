# ReTrace-MAMR results site

Static, read-only dashboard for the project’s saved experiments. The page uses a light theme by default, a results index, an optional dark theme, centered comparison bars, saved-data tables, project environment details, and a separately labeled published-paper reference. It does not host model weights or an inference API.

## Refresh evidence

From the repository root, run:

```sh
python3 scripts/build_vercel_snapshot.py
```

The script reads the saved Phase 9 report and aggregate CSVs, Phase 6 event log, and controller metadata/metrics. It includes published Qwen2.5-3B-Instruct reference values from Table 11 of the supplied base paper. It does not run experiments or infer missing project results. Both benchmark snapshots include saved main-method and component-comparison artifacts. The dashboard labels their 25-question subsets and controller timing explicitly.

## Vercel configuration

- Framework preset: Other
- Root directory: repository root
- Build command: leave blank
- Output directory: `vercel-site`

The local interactive runner is separate and is not exposed as a public inference endpoint.
