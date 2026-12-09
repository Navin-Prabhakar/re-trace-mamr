# ReTrace-MAMR results site

Static, read-only dashboard for the project’s saved experiments. The page uses a light visual theme and presents the local GSM8K pilot, Phase 6 action log, latest controller validation, component ablations, and a separately labeled reference to published base-paper results. It does not host model weights or an inference API.

## Refresh evidence

From the repository root, run:

```sh
python3 scripts/build_vercel_snapshot.py
```

The script reads the saved Phase 9 report and aggregate CSVs, Phase 6 event log, and controller metadata/metrics. It includes published Qwen2.5-3B-Instruct reference values from Table 11 of the supplied base paper. It does not run experiments or infer missing project results. MATH-500 remains labeled in progress until Phase 9 result artifacts are saved locally.

## Vercel configuration

- Framework preset: Other
- Root directory: repository root
- Build command: leave blank
- Output directory: `vercel-site`

The local interactive runner is separate and is not exposed as a public inference endpoint.
