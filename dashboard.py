"""Lightweight local web frontend for inspecting ReTrace-MAMR results, plots, and trajectories.

Usage (Windows PowerShell):
    python dashboard.py
Then open http://127.0.0.1:8501 in your browser.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import parse_qs, urlparse


ROOT = Path(__file__).resolve().parent


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _render_table(rows: List[Dict[str, str]], empty_msg: str) -> str:
    if not rows:
        return f"<p class='muted'>{html.escape(empty_msg)}</p>"
    cols = list(rows[0].keys())
    head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(r.get(c, '')))}</td>" for c in cols) + "</tr>"
        for r in rows
    )
    return f"<div class='table-wrap'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def _load_trajectory_files(results_dir: Path) -> List[Path]:
    raw_dir = results_dir / "raw"
    if not raw_dir.exists():
        return []
    return sorted(
        p for p in raw_dir.rglob("*.json")
        if not p.name.startswith("baseline_comparison")
    )


def build_dashboard_html(
    results_dir: Path,
    checkpoint_dir: Path,
    selected_file: str | None = None,
) -> str:
    baseline_rows = _read_csv(results_dir / "tables" / "main_baseline_comparison.csv")
    ablation_rows = _read_csv(results_dir / "tables" / "ablation_comparison.csv")
    val_metrics = _read_json(checkpoint_dir / "validation_metrics.json") or {}
    train_hist = _read_json(checkpoint_dir / "training_history.json") or []
    ctrl_meta = _read_json(checkpoint_dir / "controller_metadata.json") or {}
    train_meta = ctrl_meta.get("training_metadata", {})

    plots_dir = results_dir / "plots"
    svg_cards: List[str] = []
    if plots_dir.exists():
        for svg_path in sorted(plots_dir.glob("*.svg")):
            svg_markup = svg_path.read_text(encoding="utf-8")
            svg_cards.append(
                f"<div class='plot-card'><h4>{html.escape(svg_path.stem)}</h4>{svg_markup}</div>"
            )

    traj_files = _load_trajectory_files(results_dir)
    options_html = []
    chosen_path: Path | None = None
    for p in traj_files:
        rel = str(p.resolve().relative_to(ROOT)).replace("\\", "/")
        if selected_file and rel == selected_file:
            chosen_path = p
        options_html.append(
            f"<option value='{html.escape(rel)}' {'selected' if selected_file == rel else ''}>{html.escape(rel)}</option>"
        )
    if chosen_path is None and traj_files:
        chosen_path = traj_files[0]

    traj_html = "<p class='muted'>No raw trajectory files found under results/phase9/raw/.</p>"
    if chosen_path and chosen_path.exists():
        payload = _read_json(chosen_path) or {}
        items = payload.get("results", [])
        blocks = []
        for item in items[:10]:
            pid = html.escape(str(item.get("id", "")))
            ok = item.get("is_correct")
            badge = "<span class='badge ok'>PASS</span>" if ok else "<span class='badge fail'>FAIL</span>"
            turns = item.get("turn_history", [])
            turn_rows = "".join(
                f"<tr><td>{t.get('turn')}</td><td>{html.escape(str(t.get('checkpoint_id')))}</td>"
                f"<td>{html.escape(str(t.get('verification_status')))}</td>"
                f"<td>{html.escape(str(t.get('eligible')))}</td>"
                f"<td><b>{html.escape(str(t.get('action')))}</b></td>"
                f"<td>{html.escape(str(t.get('execution_status')))}</td>"
                f"<td>{html.escape(str(t.get('extracted_answer')))}</td></tr>"
                for t in turns
            )
            blocks.append(
                f"<div class='traj-box'>"
                f"<div><b>Problem ID:</b> {pid} {badge} | "
                f"<b>Predicted:</b> {html.escape(str(item.get('extracted_answer')))} | "
                f"<b>Reference:</b> {html.escape(str(item.get('reference_answer')))} | "
                f"<b>Tokens:</b> {item.get('total_tokens')} (discarded: {item.get('discarded_tokens')})</div>"
                f"<table><thead><tr><th>Turn</th><th>Checkpoint</th><th>Verifier</th><th>Eligible</th><th>Action</th><th>Execution</th><th>Answer</th></tr></thead>"
                f"<tbody>{turn_rows}</tbody></table></div>"
            )
        traj_html = "".join(blocks)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>ReTrace-MAMR Results Dashboard</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f7fafc; color: #1a202c; }}
  header {{ background: #1a365d; color: #fff; padding: 20px 32px; }}
  header h1 {{ margin: 0 0 6px 0; font-size: 22px; }}
  header p {{ margin: 0; opacity: 0.85; font-size: 14px; }}
  main {{ max-width: 1200px; margin: 24px auto; padding: 0 20px 48px 20px; }}
  .card {{ background: #fff; border-radius: 8px; padding: 20px; margin-bottom: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; }}
  .kpi {{ background: #edf2f7; border-radius: 6px; padding: 14px; }}
  .kpi .label {{ font-size: 12px; color: #4a5568; text-transform: uppercase; }}
  .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; color: #2b6cb0; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 10px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; }}
  th {{ background: #edf2f7; font-weight: 600; }}
  .plots-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(500px, 1fr)); gap: 16px; }}
  .plot-card {{ border: 1px solid #e2e8f0; border-radius: 6px; padding: 12px; background: #fff; overflow-x: auto; }}
  .plot-card h4 {{ margin: 0 0 8px 0; font-size: 14px; color: #2d3748; }}
  .traj-box {{ border: 1px solid #cbd5e0; border-radius: 6px; padding: 12px; margin-top: 12px; background: #f8fafc; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }}
  .badge.ok {{ background: #c6f6d5; color: #22543d; }}
  .badge.fail {{ background: #fed7d7; color: #742a2a; }}
  .muted {{ color: #718096; }}
  select, button {{ padding: 6px 10px; font-size: 13px; border-radius: 4px; border: 1px solid #cbd5e0; }}
</style>
</head>
<body>
<header>
  <h1>ReTrace-MAMR: Selective Rollback &amp; Verified Episodic Memory</h1>
  <p>Results Dashboard — Phases 4–9 (Checkpoint Verification, Learned Controller, Baselines &amp; Ablations)</p>
</header>
<main>
  <section class="card">
    <h2>1. Phase 8 Learned Controller Summary</h2>
    <div class="grid">
      <div class="kpi"><div class="label">Device Used</div><div class="val">{html.escape(str(train_meta.get('device', 'N/A')))}</div></div>
      <div class="kpi"><div class="label">Epochs Run / Best</div><div class="val">{html.escape(str(train_meta.get('epochs_run', 'N/A')))} / {html.escape(str(train_meta.get('best_epoch', 'N/A')))}</div></div>
      <div class="kpi"><div class="label">Validation Accuracy</div><div class="val">{html.escape(str(val_metrics.get('accuracy', 'N/A')))}</div></div>
      <div class="kpi"><div class="label">Validation Macro F1</div><div class="val">{html.escape(str(val_metrics.get('macro_f1', 'N/A')))}</div></div>
      <div class="kpi"><div class="label">History Length</div><div class="val">{len(train_hist)} epochs</div></div>
    </div>
  </section>

  <section class="card">
    <h2>2. Phase 9 Baseline &amp; Controller Comparison</h2>
    {_render_table(baseline_rows, "No baseline comparison CSV found.")}
  </section>

  <section class="card">
    <h2>3. Phase 9 Ablation Study</h2>
    {_render_table(ablation_rows, "No ablation comparison CSV found.")}
  </section>

  <section class="card">
    <h2>4. Generated Evaluation Plots</h2>
    <div class="plots-grid">
      {''.join(svg_cards) if svg_cards else "<p class='muted'>No SVG plots found in results/phase9/plots/.</p>"}
    </div>
  </section>

  <section class="card">
    <h2>5. Trajectory &amp; Checkpoint Recovery Inspector</h2>
    <form method="get" action="/">
      <label for="file">Run File: </label>
      <select id="file" name="file">{''.join(options_html)}</select>
      <button type="submit">Load Trajectories</button>
    </form>
    {traj_html}
  </section>
</main>
</body>
</html>"""


def create_handler(results_dir: Path, checkpoint_dir: Path):
    class DashboardHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            selected = qs.get("file", [None])[0]
            page = build_dashboard_html(results_dir, checkpoint_dir, selected_file=selected)
            body = page.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return DashboardHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="ReTrace-MAMR Results Web Dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--results_dir", default="results/phase9")
    parser.add_argument("--checkpoint_dir", default="checkpoints/controller")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    if not res_dir.exists() and Path("results/phase9_smoke").exists():
        res_dir = Path("results/phase9_smoke")

    server = HTTPServer(
        (args.host, args.port),
        create_handler(res_dir, Path(args.checkpoint_dir)),
    )
    print(f"ReTrace-MAMR Dashboard running at http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
