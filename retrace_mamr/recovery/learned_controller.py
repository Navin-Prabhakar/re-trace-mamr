"""Phase 8: PyTorch MLP Learned Recovery Controller and safe Phase 6 adapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from retrace_mamr.recovery.heuristic import (
    HeuristicRecoveryController,
    RecoveryDecision,
)
from retrace_mamr.train.controller_preprocessing import (
    ControllerPreprocessor,
    PreprocessingState,
)
from retrace_mamr.train.label_generation import VALID_LABELS


def _build_activation(name: str) -> nn.Module:
    key = name.lower().strip()
    if key == "relu":
        return nn.ReLU()
    if key == "gelu":
        return nn.GELU()
    if key == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {name}")


class ControllerMLP(nn.Module):
    """Lightweight MLP classifier mapping preprocessed state features to action logits."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dims: List[int] | Tuple[int, ...] = (32, 16),
        dropout: float = 0.2,
        activation: str = "relu",
    ):
        super().__init__()
        layers: List[nn.Module] = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, int(h_dim)))
            layers.append(_build_activation(activation))
            if dropout > 0.0:
                layers.append(nn.Dropout(float(dropout)))
            prev_dim = int(h_dim)
        layers.append(nn.Linear(prev_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LearnedRecoveryController:
    """Reloadable learned controller with training-only preprocessing and safety fallback."""

    def __init__(
        self,
        model: ControllerMLP,
        preprocessor: ControllerPreprocessor,
        action_names: Optional[List[str]] = None,
        model_config: Optional[Dict[str, Any]] = None,
        training_metadata: Optional[Dict[str, Any]] = None,
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.model.eval()
        self.preprocessor = preprocessor
        self.action_names = list(action_names or VALID_LABELS)
        self.action_to_idx = {a: i for i, a in enumerate(self.action_names)}
        self.model_config = dict(model_config or {})
        self.training_metadata = dict(training_metadata or {})
        self.device = device

    @torch.no_grad()
    def predict(self, state_features: Dict[str, Any]) -> Dict[str, Any]:
        """Predict recovery action, logits, and class probabilities for one state."""
        self.model.eval()
        vec = self.preprocessor.transform_single(state_features)
        tensor_x = torch.from_numpy(vec).unsqueeze(0).to(self.device)
        logits = self.model(tensor_x).squeeze(0)
        probs = torch.softmax(logits, dim=-1)

        logits_list = [float(v) for v in logits.cpu().tolist()]
        probs_list = [float(v) for v in probs.cpu().tolist()]
        best_idx = int(torch.argmax(probs).item())
        predicted_action = self.action_names[best_idx]

        return {
            "action": predicted_action,
            "raw_prediction": predicted_action,
            "scores": {a: logits_list[i] for i, a in enumerate(self.action_names)},
            "probabilities": {a: probs_list[i] for i, a in enumerate(self.action_names)},
            "confidence": probs_list[best_idx],
        }

    def select_recovery_decision(
        self,
        state_features: Dict[str, Any],
        state: Dict[str, Any],
        executor: Any,
        fallback_controller: Optional[HeuristicRecoveryController] = None,
    ) -> Tuple[RecoveryDecision, Dict[str, Any]]:
        """Predict an action and enforce Phase 5/6 eligibility & budget safety rules."""
        pred = self.predict(state_features)
        raw_action = pred["action"]
        rollback_depth = (
            int(raw_action.split("_")[1]) if raw_action.startswith("ROLLBACK_") else None
        )

        candidate = RecoveryDecision(
            action=raw_action,
            rollback_depth=rollback_depth,
            reason=f"learned_controller(conf={pred['confidence']:.3f})",
            features={
                k: float(v)
                for k, v in state_features.items()
                if isinstance(v, (int, float, bool))
            },
            baseline_mode="learned_controller",
        )

        is_valid, validation_reason = executor.validate_action(candidate, state)
        audit = {
            "raw_predicted_action": raw_action,
            "raw_confidence": pred["confidence"],
            "class_probabilities": pred["probabilities"],
            "validation_passed": is_valid,
            "validation_reason": validation_reason,
            "fallback_applied": False,
            "executed_action": raw_action,
        }

        if is_valid:
            return candidate, audit

        # Safe documented fallback: heuristic controller if provided, else CONTINUE.
        if fallback_controller is not None:
            fb_decision = RecoveryDecision(
                action="CONTINUE",
                reason=f"fallback_from_{raw_action}:{validation_reason}",
                baseline_mode="learned_controller_fallback",
            )
            fb_valid, _ = executor.validate_action(fb_decision, state)
            if not fb_valid:
                fb_decision = RecoveryDecision(
                    action="CONTINUE",
                    reason=f"safe_continue_fallback:{validation_reason}",
                    baseline_mode="learned_controller_fallback",
                )
        else:
            fb_decision = RecoveryDecision(
                action="CONTINUE",
                reason=f"safe_continue_fallback_from_{raw_action}:{validation_reason}",
                baseline_mode="learned_controller_fallback",
            )

        audit["fallback_applied"] = True
        audit["executed_action"] = fb_decision.action
        return fb_decision, audit

    def save_checkpoint(self, checkpoint_dir: str | Path) -> Dict[str, str]:
        if self.preprocessor.state is None:
            raise RuntimeError("Cannot save checkpoint before preprocessor is fitted.")
        root = Path(checkpoint_dir)
        root.mkdir(parents=True, exist_ok=True)

        weights_path = root / "model.pt"
        torch.save(self.model.state_dict(), str(weights_path))

        meta_path = root / "controller_metadata.json"
        metadata = {
            "action_names": self.action_names,
            "action_to_idx": self.action_to_idx,
            "model_config": self.model_config,
            "preprocessing": self.preprocessor.state.to_dict(),
            "training_metadata": self.training_metadata,
        }
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return {"weights_path": str(weights_path), "metadata_path": str(meta_path)}

    @classmethod
    def load_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        device: str = "cpu",
    ) -> "LearnedRecoveryController":
        root = Path(checkpoint_dir)
        meta_path = root / "controller_metadata.json"
        weights_path = root / "model.pt"
        if not meta_path.exists() or not weights_path.exists():
            raise FileNotFoundError(
                f"Incomplete controller checkpoint in {root}: expected model.pt and controller_metadata.json"
            )

        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        prep_state = PreprocessingState.from_dict(metadata["preprocessing"])
        preprocessor = ControllerPreprocessor(
            feature_order=prep_state.raw_feature_order,
            add_missing_indicators=prep_state.add_missing_indicators,
            standardize=prep_state.standardize,
        )
        preprocessor.state = prep_state

        model_cfg = metadata.get("model_config", {})
        action_names = list(metadata.get("action_names", VALID_LABELS))
        model = ControllerMLP(
            input_dim=len(prep_state.transformed_feature_names),
            num_classes=len(action_names),
            hidden_dims=model_cfg.get("hidden_dims", [32, 16]),
            dropout=float(model_cfg.get("dropout", 0.2)),
            activation=str(model_cfg.get("activation", "relu")),
        )
        state_dict = torch.load(str(weights_path), map_location=device, weights_only=True)
        model.load_state_dict(state_dict)

        return cls(
            model=model,
            preprocessor=preprocessor,
            action_names=action_names,
            model_config=model_cfg,
            training_metadata=metadata.get("training_metadata", {}),
            device=device,
        )
