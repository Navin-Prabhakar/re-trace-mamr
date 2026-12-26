"""Stage C: Cost-Aware Action-Value Controller Trainer (Roadmap p. 19).

Trains a small action-value MLP Q_theta(s, a) using masked MSE over observed
feasible branches from `branches.jsonl`, without assigning zero reward to
unobserved alternatives:
    u(a) = mean_R[offline_score - lambda * incremental_tokens / B]
    Gain(s, a) = Q_theta(s, a) - Q_theta(s, STOP)
Intervenes only when max_a Gain(s, a) > tau.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from retrace_mamr.recovery.value_controller import (
    ACTION_TO_IDX,
    BRANCH_ACTIONS,
    FEATURE_SUBSETS,
    ActionValueMLP,
    encode_state_action as _encode_state_action,
)


def load_grouped_branches(branches_path: Path) -> List[Dict[str, Any]]:
    """Groups repeat branch rows by (question_id, parent_state) into per-state records."""
    by_state: Dict[Tuple[str, str], Dict[str, Any]] = {}
    with branches_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            qid = str(row["question_id"])
            pstate = str(row["parent_state"])
            key = (qid, pstate)
            entry = by_state.setdefault(
                key,
                {
                    "question_id": qid,
                    "parent_state": pstate,
                    "prefix_correct": bool(row.get("prefix_correct", False)),
                    "state_features": row.get("state_features"),
                    "actions": {},
                },
            )
            act = str(row["branch_action"])
            if act not in ACTION_TO_IDX:
                continue
            act_bucket = entry["actions"].setdefault(act, [])
            act_bucket.append({
                "offline_score": float(row.get("offline_score", 0.0)),
                "incremental_tokens": float(row.get("incremental_tokens", 0.0)),
            })
    return list(by_state.values())


def _compute_target_utility(repeats: List[Dict[str, Any]], lam: float, token_budget: int) -> Tuple[float, float, float]:
    """Returns (mean_utility, mean_correctness, mean_incremental_tokens)."""
    n = max(1, len(repeats))
    mean_corr = sum(r["offline_score"] for r in repeats) / n
    mean_tok = sum(r["incremental_tokens"] for r in repeats) / n
    mean_u = mean_corr - lam * (mean_tok / max(1, token_budget))
    return mean_u, mean_corr, mean_tok


def train_and_select_value_controller(
    *,
    branches_path: str,
    output_dir: str = "checkpoints/value_controller",
    token_budget: int = 4096,
    lambdas: Tuple[float, ...] = (0.0, 0.05, 0.10, 0.20),
    taus: Tuple[float, ...] = (0.0, 0.02, 0.05),
    val_fraction: float = 0.2,
    epochs: int = 50,
    patience: int = 10,
    lr: float = 1e-3,
    seed: int = 42,
    mean_token_ceiling: Optional[float] = None,
    feature_subset_name: str = "full",
) -> Dict[str, Any]:
    """Fits ActionValueMLP per lambda and selects (lambda, tau) on validation."""
    if feature_subset_name not in FEATURE_SUBSETS:
        raise ValueError(f"Unknown feature_subset_name: {feature_subset_name!r}; expected {sorted(FEATURE_SUBSETS)}")
    feature_subset = FEATURE_SUBSETS[feature_subset_name]

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    states = load_grouped_branches(Path(branches_path))
    if len(states) < 2:
        raise ValueError(f"Need at least 2 grouped states to train/validate, got {len(states)}")

    # Problem-grouped split (zero question overlap)
    qids = sorted({s["question_id"] for s in states})
    rng = random.Random(seed)
    rng.shuffle(qids)
    n_val_q = max(1, int(round(len(qids) * val_fraction))) if len(qids) >= 2 else 1
    val_qids = set(qids[:n_val_q])
    train_states = [s for s in states if s["question_id"] not in val_qids] or states[:1]
    val_states = [s for s in states if s["question_id"] in val_qids] or states[-1:]

    input_dim = len(_encode_state_action(states[0], BRANCH_ACTIONS[0], feature_subset=feature_subset))
    sweep_results: List[Dict[str, Any]] = []
    best_model_state = None
    best_cfg: Optional[Dict[str, Any]] = None

    for lam in lambdas:
        torch.manual_seed(seed)
        model = ActionValueMLP(input_dim)
        opt = torch.optim.AdamW(model.parameters(), lr=lr)
        loss_fn = nn.MSELoss()

        train_x, train_y = [], []
        for st in train_states:
            for act, reps in st["actions"].items():
                u, _, _ = _compute_target_utility(reps, lam, token_budget)
                train_x.append(_encode_state_action(st, act, feature_subset=feature_subset))
                train_y.append(u)

        tx = torch.tensor(train_x, dtype=torch.float32)
        ty = torch.tensor(train_y, dtype=torch.float32)

        best_val_loss = float("inf")
        best_weights = {k: v.clone() for k, v in model.state_dict().items()}
        no_improve = 0

        for _ in range(epochs):
            model.train()
            opt.zero_grad()
            pred = model(tx)
            loss = loss_fn(pred, ty)
            loss.backward()
            opt.step()

            model.eval()
            with torch.no_grad():
                val_x, val_y = [], []
                for st in val_states:
                    for act, reps in st["actions"].items():
                        u, _, _ = _compute_target_utility(reps, lam, token_budget)
                        val_x.append(_encode_state_action(st, act, feature_subset=feature_subset))
                        val_y.append(u)
                v_loss = float(loss_fn(model(torch.tensor(val_x, dtype=torch.float32)), torch.tensor(val_y, dtype=torch.float32)).item())
            if v_loss < best_val_loss - 1e-6:
                best_val_loss = v_loss
                best_weights = {k: v.clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        model.load_state_dict(best_weights)
        model.eval()

        for tau in taus:
            val_acc_sum = 0.0
            val_tok_sum = 0.0
            for st in val_states:
                avail = list(st["actions"].keys())
                with torch.no_grad():
                    x_cand = torch.tensor(
                        [_encode_state_action(st, a, feature_subset=feature_subset) for a in avail],
                        dtype=torch.float32,
                    )
                    q_vals = {a: float(q) for a, q in zip(avail, model(x_cand).tolist())}
                q_stop = q_vals.get("STOP", 0.0)
                non_stop = [(a, q_vals[a] - q_stop) for a in avail if a != "STOP"]
                chosen = "STOP"
                if non_stop:
                    best_a, best_gain = max(non_stop, key=lambda item: item[1])
                    if best_gain > tau:
                        chosen = best_a
                _, corr, tok = _compute_target_utility(st["actions"][chosen], lam, token_budget)
                val_acc_sum += corr
                val_tok_sum += tok

            val_acc = val_acc_sum / len(val_states)
            val_tok = val_tok_sum / len(val_states)
            row = {
                "lambda": lam,
                "tau": tau,
                "val_accuracy": round(val_acc, 4),
                "val_mean_extra_tokens": round(val_tok, 2),
                "val_mse": round(best_val_loss, 6),
            }
            sweep_results.append(row)

            within_ceiling = mean_token_ceiling is None or val_tok <= mean_token_ceiling
            if within_ceiling:
                if best_cfg is None or (val_acc, -val_tok) > (best_cfg["val_accuracy"], -best_cfg["val_mean_extra_tokens"]):
                    best_cfg = row
                    best_model_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_cfg is None:
        best_cfg = max(sweep_results, key=lambda r: (r["val_accuracy"], -r["val_mean_extra_tokens"]))
        best_model_state = best_weights

    torch.save(best_model_state, out_path / "value_controller.pt")
    summary = {
        "best_config": best_cfg,
        "feature_subset_name": feature_subset_name,
        "feature_subset": list(feature_subset) if feature_subset is not None else None,
        "input_dim": input_dim,
        "train_states": len(train_states),
        "val_states": len(val_states),
        "sweep_results": sweep_results,
    }
    (out_path / "value_controller_metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage C Action-Value Controller Trainer")
    parser.add_argument("--branches_path", required=True)
    parser.add_argument("--output_dir", default="checkpoints/value_controller")
    parser.add_argument("--token_budget", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--feature_subset", default="full", choices=sorted(FEATURE_SUBSETS))
    args = parser.parse_args()

    res = train_and_select_value_controller(
        branches_path=args.branches_path,
        output_dir=args.output_dir,
        token_budget=args.token_budget,
        seed=args.seed,
        feature_subset_name=args.feature_subset,
    )
    print(json.dumps(res["best_config"], indent=2))


if __name__ == "__main__":
    main()
