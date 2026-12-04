"""Phase 8: Training-only feature preprocessing for the learned recovery controller."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from retrace_mamr.train.trajectory_dataset import FEATURE_SCHEMA


VERIFICATION_STATUS_VOCAB = (
    "PASSED",
    "FAILED",
    "PENDING",
    "NOT_CHECKED",
    "UNKNOWN",
)


@dataclass
class PreprocessingState:
    """Serializable preprocessing parameters fitted strictly on the training split."""

    raw_feature_order: List[str] = field(default_factory=list)
    numeric_medians: Dict[str, float] = field(default_factory=dict)
    feature_means: List[float] = field(default_factory=list)
    feature_stds: List[float] = field(default_factory=list)
    transformed_feature_names: List[str] = field(default_factory=list)
    add_missing_indicators: bool = True
    standardize: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_feature_order": list(self.raw_feature_order),
            "numeric_medians": dict(self.numeric_medians),
            "feature_means": list(self.feature_means),
            "feature_stds": list(self.feature_stds),
            "transformed_feature_names": list(self.transformed_feature_names),
            "add_missing_indicators": self.add_missing_indicators,
            "standardize": self.standardize,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "PreprocessingState":
        return cls(
            raw_feature_order=list(payload.get("raw_feature_order", [])),
            numeric_medians={
                str(k): float(v)
                for k, v in (payload.get("numeric_medians") or {}).items()
            },
            feature_means=[float(x) for x in payload.get("feature_means", [])],
            feature_stds=[float(x) for x in payload.get("feature_stds", [])],
            transformed_feature_names=list(
                payload.get("transformed_feature_names", [])
            ),
            add_missing_indicators=bool(payload.get("add_missing_indicators", True)),
            standardize=bool(payload.get("standardize", True)),
        )


class ControllerPreprocessor:
    """Fits imputation and standardization on train split only, then transforms splits."""

    def __init__(
        self,
        feature_order: Optional[List[str]] = None,
        add_missing_indicators: bool = True,
        standardize: bool = True,
    ):
        self.feature_order = list(feature_order or FEATURE_SCHEMA.keys())
        self.add_missing_indicators = add_missing_indicators
        self.standardize = standardize
        self.state: Optional[PreprocessingState] = None

    def fit(self, train_rows: List[Dict[str, Any]]) -> "ControllerPreprocessor":
        if not train_rows:
            raise ValueError("Cannot fit ControllerPreprocessor on empty training split.")

        medians: Dict[str, float] = {}
        for name in self.feature_order:
            if name == "checkpoint_verification_status":
                continue
            vals: List[float] = []
            for row in train_rows:
                raw_feats = self._get_features(row)
                v = raw_feats.get(name)
                if v is not None:
                    vals.append(float(v))
            medians[name] = float(np.median(vals)) if vals else 0.0

        raw_matrix, names = self._encode_rows(
            train_rows, medians=medians, add_missing_indicators=self.add_missing_indicators
        )

        if self.standardize:
            means = np.mean(raw_matrix, axis=0)
            stds = np.std(raw_matrix, axis=0)
            stds = np.where(stds < 1e-6, 1.0, stds)
        else:
            means = np.zeros(raw_matrix.shape[1], dtype=np.float32)
            stds = np.ones(raw_matrix.shape[1], dtype=np.float32)

        self.state = PreprocessingState(
            raw_feature_order=list(self.feature_order),
            numeric_medians=medians,
            feature_means=[float(x) for x in means],
            feature_stds=[float(x) for x in stds],
            transformed_feature_names=names,
            add_missing_indicators=self.add_missing_indicators,
            standardize=self.standardize,
        )
        return self

    def transform(self, rows: List[Dict[str, Any]]) -> np.ndarray:
        if self.state is None:
            raise RuntimeError("ControllerPreprocessor must be fitted before transform().")
        if not rows:
            return np.zeros(
                (0, len(self.state.transformed_feature_names)), dtype=np.float32
            )
        matrix, _ = self._encode_rows(
            rows,
            medians=self.state.numeric_medians,
            add_missing_indicators=self.state.add_missing_indicators,
        )
        if self.state.standardize:
            means = np.asarray(self.state.feature_means, dtype=np.float32)
            stds = np.asarray(self.state.feature_stds, dtype=np.float32)
            matrix = (matrix - means) / stds
        return matrix.astype(np.float32)

    def transform_single(self, state_features: Dict[str, Any]) -> np.ndarray:
        return self.transform([{"state_features": state_features}])[0]

    @property
    def input_dim(self) -> int:
        if self.state is None:
            raise RuntimeError("ControllerPreprocessor is not fitted.")
        return len(self.state.transformed_feature_names)

    def _encode_rows(
        self,
        rows: List[Dict[str, Any]],
        medians: Dict[str, float],
        add_missing_indicators: bool,
    ) -> Tuple[np.ndarray, List[str]]:
        col_names: List[str] = []
        built_names = False
        encoded_rows: List[List[float]] = []

        for row in rows:
            feats = self._get_features(row)
            vec: List[float] = []
            for name in self.feature_order:
                val = feats.get(name)
                if name == "checkpoint_verification_status":
                    status = str(val or "UNKNOWN").upper()
                    for tok in VERIFICATION_STATUS_VOCAB:
                        vec.append(1.0 if status == tok else 0.0)
                        if not built_names:
                            col_names.append(f"status__{tok}")
                else:
                    is_missing = val is None
                    num_val = medians.get(name, 0.0) if is_missing else float(val)
                    vec.append(num_val)
                    if not built_names:
                        col_names.append(name)
                    if add_missing_indicators:
                        vec.append(1.0 if is_missing else 0.0)
                        if not built_names:
                            col_names.append(f"{name}__is_missing")
            built_names = True
            encoded_rows.append(vec)

        return np.asarray(encoded_rows, dtype=np.float32), col_names

    @staticmethod
    def _get_features(row: Dict[str, Any]) -> Dict[str, Any]:
        return row.get("state_features") or row.get("features") or {}
