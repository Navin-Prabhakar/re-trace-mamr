"""Offline / Supervised Training for ReTrace-MAMR Recovery Policy."""

from typing import List, Dict, Any, Tuple, Optional
import json
import os
import random
import math
from retrace_mamr.recovery.policy import LearnedRecoveryPolicy, ACTIONS
from retrace_mamr.recovery.features import RecoveryFeatureExtractor


class ControllerTrainer:
    """Trains the lightweight recovery policy pi_rec using retrospective supervision."""

    def __init__(
        self,
        policy: Optional[LearnedRecoveryPolicy] = None,
        learning_rate: float = 0.01,
        epochs: int = 15,
        batch_size: int = 16,
    ):
        self.policy = policy or LearnedRecoveryPolicy()
        self.lr = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.action_to_idx = {act: i for i, act in enumerate(ACTIONS)}

    def train_on_trajectories(self, trajectory_file: str, model_save_path: str = "controller_checkpoint.json") -> Dict[str, Any]:
        """Trains the policy on logged trajectories containing retrospective labels."""
        dataset: List[Tuple[List[float], int]] = []
        feature_keys = [
            "verification_passed", "confidence", "disagreement", "buffer_fill_ratio",
            "num_checkpoints", "causal_trend", "answer_changed", "budget_used_ratio",
            "turns_used_ratio", "has_finish_tag"
        ]

        if not os.path.exists(trajectory_file):
            raise FileNotFoundError(f"Trajectory file {trajectory_file} does not exist.")

        with open(trajectory_file, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rollout = json.loads(line)
                for step in rollout.get("labeled_trajectory", []):
                    target_action = step.get("retrospective_optimal_action", "CONTINUE")
                    target_idx = self.action_to_idx.get(target_action, 0)

                    # Extract numerical features if stored directly, otherwise construct from step
                    step_features = step.get("features", {})
                    if step_features:
                        vec = [float(step_features.get(k, 0.0)) for k in feature_keys]
                    else:
                        v_passed = 1.0 if step.get("verification", {}).get("verification_passed", True) else 0.0
                        conf = float(step.get("verification", {}).get("confidence_estimate", 0.8))
                        has_finish = 1.0 if "[FINISH]" in step.get("meta_directive", "") else 0.0
                        turn = float(step.get("turn", 1))

                        vec = [
                            v_passed, conf, 0.0, 0.5,
                            turn, 0.0, 0.0, 0.2,
                            turn / 6.0, has_finish
                        ]
                    dataset.append((vec, target_idx))

        if not dataset:
            return {"status": "no_data", "epochs": 0, "final_loss": 0.0}

        # SGD training loop with exact 2-layer backpropagation
        losses = []
        for epoch in range(self.epochs):
            random.shuffle(dataset)
            epoch_loss = 0.0

            for vec, target_idx in dataset:
                loss = self.policy.backward_step(vec, target_idx, lr=self.lr)
                epoch_loss += loss

            avg_loss = epoch_loss / len(dataset)
            losses.append(avg_loss)

        self.policy.save_weights(model_save_path)
        return {
            "status": "success",
            "samples": len(dataset),
            "epochs": self.epochs,
            "final_loss": round(losses[-1], 4),
            "checkpoint_path": model_save_path,
        }


def compute_classification_metrics(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str],
) -> Dict[str, Any]:
    """Compute accuracy, macro precision/recall/F1, per-class metrics, and confusion matrix."""
    num_classes = len(class_names)
    cm = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t][p] += 1

    total = len(y_true)
    correct = sum(cm[i][i] for i in range(num_classes))
    accuracy = (correct / total) if total > 0 else 0.0

    per_class: Dict[str, Dict[str, float | int]] = {}
    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []

    for idx, name in enumerate(class_names):
        tp = cm[idx][idx]
        fp = sum(cm[r][idx] for r in range(num_classes) if r != idx)
        fn = sum(cm[idx][c] for c in range(num_classes) if c != idx)
        support = tp + fn
        prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = (tp / support) if support > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0 or (tp + fp) > 0:
            precisions.append(prec)
            recalls.append(rec)
            f1s.append(f1)

    macro_p = (sum(precisions) / len(precisions)) if precisions else 0.0
    macro_r = (sum(recalls) / len(recalls)) if recalls else 0.0
    macro_f1 = (sum(f1s) / len(f1s)) if f1s else 0.0

    return {
        "accuracy": round(accuracy, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "num_examples": total,
    }


class Phase8ControllerTrainer:
    """PyTorch MLP trainer for the Phase 8 learned recovery controller."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config

    def train(
        self,
        splits: Dict[str, List[Dict[str, Any]]],
        dataset_fingerprint: str,
        checkpoint_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        import platform
        import numpy as np
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        from retrace_mamr.recovery.learned_controller import (
            ControllerMLP,
            LearnedRecoveryController,
        )
        from retrace_mamr.train.controller_preprocessing import ControllerPreprocessor
        from retrace_mamr.train.controller_validation import ControllerDatasetValidator
        from retrace_mamr.train.label_generation import VALID_LABELS
        from retrace_mamr.train.trajectory_dataset import FEATURE_SCHEMA

        validator = ControllerDatasetValidator()
        val_report = validator.validate_splits(splits, require_non_empty_val=True)
        if not val_report.is_valid_for_training:
            return {
                "status": "dataset_invalid",
                "errors": val_report.errors,
                "warnings": val_report.warnings,
                "split_counts": val_report.split_counts,
                "class_distributions": val_report.class_distributions,
            }

        train_cfg = self.config.get("training", {})
        model_cfg = self.config.get("model", {})
        prep_cfg = self.config.get("preprocessing", {})

        seed = int(train_cfg.get("seed", 42))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        device = str(train_cfg.get("device", "cpu"))
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"

        feature_order = list(FEATURE_SCHEMA.keys())
        preprocessor = ControllerPreprocessor(
            feature_order=feature_order,
            add_missing_indicators=bool(prep_cfg.get("add_missing_indicators", True)),
            standardize=bool(prep_cfg.get("standardize", True)),
        )
        preprocessor.fit(splits["train"])

        action_names = list(VALID_LABELS)
        action_to_idx = {a: i for i, a in enumerate(action_names)}

        x_train = preprocessor.transform(splits["train"])
        y_train = np.asarray(
            [action_to_idx[r["retrospective_label"]] for r in splits["train"]],
            dtype=np.int64,
        )
        x_val = preprocessor.transform(splits["validation"])
        y_val = np.asarray(
            [action_to_idx[r["retrospective_label"]] for r in splits["validation"]],
            dtype=np.int64,
        )

        batch_size = max(1, int(train_cfg.get("batch_size", 16)))
        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
            batch_size=batch_size,
            shuffle=True,
        )

        # Class weighting for imbalanced recovery actions
        class_weighting = str(train_cfg.get("class_weighting", "balanced")).lower()
        weight_tensor = None
        if class_weighting == "balanced":
            counts = np.bincount(y_train, minlength=len(action_names)).astype(np.float32)
            raw_weights = np.where(counts > 0, len(y_train) / (len(action_names) * np.maximum(counts, 1.0)), 1.0)
            raw_weights = np.clip(raw_weights, 0.25, 10.0)
            weight_tensor = torch.tensor(raw_weights, dtype=torch.float32, device=device)

        criterion = nn.CrossEntropyLoss(weight=weight_tensor)
        model = ControllerMLP(
            input_dim=preprocessor.input_dim,
            num_classes=len(action_names),
            hidden_dims=model_cfg.get("hidden_dims", [32, 16]),
            dropout=float(model_cfg.get("dropout", 0.2)),
            activation=str(model_cfg.get("activation", "relu")),
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(train_cfg.get("learning_rate", 0.001)),
            weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        )

        max_epochs = int(train_cfg.get("max_epochs", 50))
        patience = int(train_cfg.get("early_stopping_patience", 10))
        selection_metric = str(train_cfg.get("selection_metric", "val_macro_f1"))
        grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))

        best_score = float("-inf") if selection_metric != "val_loss" else float("inf")
        best_state_dict = None
        best_val_metrics: Dict[str, Any] = {}
        best_epoch = 0
        epochs_no_improve = 0
        history: List[Dict[str, Any]] = []

        x_train_t = torch.from_numpy(x_train).to(device)
        x_val_t = torch.from_numpy(x_val).to(device)
        y_val_t = torch.from_numpy(y_val).to(device)

        for epoch in range(1, max_epochs + 1):
            model.train()
            epoch_loss = 0.0
            n_batches = 0
            for bx, by in train_loader:
                bx = bx.to(device)
                by = by.to(device)
                optimizer.zero_grad()
                logits = model(bx)
                loss = criterion(logits, by)
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                epoch_loss += float(loss.item())
                n_batches += 1

            train_loss = epoch_loss / max(1, n_batches)

            model.eval()
            with torch.no_grad():
                tr_preds = torch.argmax(model(x_train_t), dim=-1).cpu().tolist()
                tr_acc = sum(1 for a, b in zip(y_train.tolist(), tr_preds) if a == b) / len(y_train)

                val_logits = model(x_val_t)
                val_loss = float(criterion(val_logits, y_val_t).item())
                val_preds = torch.argmax(val_logits, dim=-1).cpu().tolist()
                val_metrics = compute_classification_metrics(
                    y_val.tolist(), val_preds, action_names
                )
                val_metrics["loss"] = round(val_loss, 4)

            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(train_loss, 4),
                    "train_accuracy": round(tr_acc, 4),
                    "val_loss": val_metrics["loss"],
                    "val_accuracy": val_metrics["accuracy"],
                    "val_macro_f1": val_metrics["macro_f1"],
                }
            )

            current = val_metrics["loss"] if selection_metric == "val_loss" else val_metrics["macro_f1"]
            improved = current < best_score if selection_metric == "val_loss" else current > best_score
            if improved or best_state_dict is None:
                best_score = current
                best_epoch = epoch
                best_val_metrics = val_metrics
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    break

        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)

        out_dir = checkpoint_dir or self.config.get("checkpoint_dir", "checkpoints/controller")
        training_metadata = {
            "seed": seed,
            "device": device,
            "epochs_run": len(history),
            "best_epoch": best_epoch,
            "selection_metric": selection_metric,
            "class_weighting": class_weighting,
            "dataset_fingerprint": dataset_fingerprint,
            "split_counts": val_report.split_counts,
            "class_distributions": val_report.class_distributions,
            "best_validation_metrics": best_val_metrics,
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
        }

        controller = LearnedRecoveryController(
            model=model,
            preprocessor=preprocessor,
            action_names=action_names,
            model_config={
                "architecture": model_cfg.get("architecture", "mlp"),
                "hidden_dims": list(model_cfg.get("hidden_dims", [32, 16])),
                "dropout": float(model_cfg.get("dropout", 0.2)),
                "activation": str(model_cfg.get("activation", "relu")),
            },
            training_metadata=training_metadata,
            device=device,
        )
        saved = controller.save_checkpoint(out_dir)

        out_root = os.path.abspath(out_dir)
        with open(os.path.join(out_root, "training_history.json"), "w", encoding="utf-8") as fh:
            json.dump(history, fh, indent=2)
        with open(os.path.join(out_root, "validation_metrics.json"), "w", encoding="utf-8") as fh:
            json.dump(best_val_metrics, fh, indent=2)

        return {
            "status": "success",
            "checkpoint_dir": out_dir,
            "saved_files": saved,
            "epochs_run": len(history),
            "best_epoch": best_epoch,
            "best_validation_metrics": best_val_metrics,
            "split_counts": val_report.split_counts,
            "class_distributions": val_report.class_distributions,
            "device": device,
        }
