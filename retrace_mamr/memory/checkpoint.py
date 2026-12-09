"""Dataclass defining a compact verified episodic checkpoint (Phase 1 & Phase 4)."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any


VALID_VERIFICATION_STATUSES = ("NOT_CHECKED", "PENDING", "PASSED", "FAILED")


@dataclass
class EpisodicCheckpoint:
    """Represents a discrete, compact reasoning checkpoint in episodic memory."""

    checkpoint_id: str
    turn_index: int
    agent_role: str                   # 'meta-thinker' or 'reasoner'
    raw_content: str
    compact_summary: str              # Condensed representation (key facts/equations)
    extracted_answer: Optional[str] = None
    equations: List[str] = field(default_factory=list)
    confidence: Optional[float] = 0.8
    causal_influence: Optional[float] = 0.0
    verification_passed: bool = True
    disagreement_score: Optional[float] = 0.0
    token_count: int = 0
    token_offset: int = 0             # Cumulative token count / position at creation
    metadata: Dict[str, Any] = field(default_factory=dict)
    # Phase 4 extensions (defaults preserve backward compatibility with Phase 1 positional calls)
    problem_id: str = "default"
    key_facts: List[str] = field(default_factory=list)
    verification_status: str = "NOT_CHECKED"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    schema_version: str = "1.0"
    # Phase 5 verification metadata
    eligible_for_recovery: bool = False
    verification_result: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        if self.verification_status not in VALID_VERIFICATION_STATUSES:
            self.verification_status = "NOT_CHECKED"

    # Phase 4 clean property aliases
    @property
    def turn_id(self) -> int:
        return self.turn_index

    @property
    def summary(self) -> str:
        return self.compact_summary

    @property
    def answer_belief(self) -> Optional[str]:
        return self.extracted_answer

    @property
    def disagreement(self) -> Optional[float]:
        return self.disagreement_score

    @property
    def token_position(self) -> int:
        return self.token_offset

    def compute_score(
        self,
        w_confidence: float = 0.25,
        w_influence: float = 0.35,
        w_verification: float = 0.30,
        w_disagreement: float = 0.10,
    ) -> float:
        """Computes checkpoint quality score S_k = w_c*c_k + w_i*C_k + w_v*V_k - w_d*D_k."""
        c_val = float(self.confidence) if self.confidence is not None else 0.0
        i_val = float(self.causal_influence) if self.causal_influence is not None else 0.0
        d_val = float(self.disagreement_score) if self.disagreement_score is not None else 0.0
        v_flag = 1.0 if self.verification_passed else 0.0
        score = (
            w_confidence * c_val
            + w_influence * i_val
            + w_verification * v_flag
            - w_disagreement * d_val
        )
        return float(score)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes compact checkpoint fields (excludes raw_content to avoid log bloat)."""
        return {
            "schema_version": self.schema_version,
            "checkpoint_id": self.checkpoint_id,
            "problem_id": str(self.problem_id),
            "turn_id": self.turn_index,
            "turn_index": self.turn_index,
            "agent_role": self.agent_role,
            "summary": self.compact_summary,
            "compact_summary": self.compact_summary,
            "key_facts": list(self.key_facts),
            "equations": list(self.equations),
            "answer_belief": self.extracted_answer,
            "extracted_answer": self.extracted_answer,
            "causal_influence": self.causal_influence,
            "disagreement": self.disagreement_score,
            "disagreement_score": self.disagreement_score,
            "confidence": self.confidence,
            "verification_status": self.verification_status,
            "verification_passed": self.verification_passed,
            "eligible_for_recovery": self.eligible_for_recovery,
            "verification_result": self.verification_result,
            "token_count": self.token_count,
            "token_position": self.token_offset,
            "token_offset": self.token_offset,
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EpisodicCheckpoint":
        """Deserializes an EpisodicCheckpoint from a dictionary."""
        if not isinstance(data, dict) or "checkpoint_id" not in data:
            raise ValueError("Invalid checkpoint record: missing 'checkpoint_id'.")

        turn_idx = int(data.get("turn_index", data.get("turn_id", 0)))
        summary = str(data.get("compact_summary", data.get("summary", "")))
        ans = data.get("extracted_answer", data.get("answer_belief"))
        disagree = data.get("disagreement_score", data.get("disagreement"))
        tok_pos = int(data.get("token_offset", data.get("token_position", 0)))

        return cls(
            checkpoint_id=str(data["checkpoint_id"]),
            turn_index=turn_idx,
            agent_role=str(data.get("agent_role", "reasoner")),
            raw_content=str(data.get("raw_content", "")),
            compact_summary=summary,
            extracted_answer=str(ans) if ans is not None else None,
            equations=list(data.get("equations", [])),
            confidence=data.get("confidence"),
            causal_influence=data.get("causal_influence"),
            verification_passed=bool(data.get("verification_passed", True)),
            disagreement_score=disagree,
            token_count=int(data.get("token_count", 0)),
            token_offset=tok_pos,
            metadata=dict(data.get("metadata", {})),
            problem_id=str(data.get("problem_id", "default")),
            key_facts=list(data.get("key_facts", [])),
            verification_status=str(data.get("verification_status", "NOT_CHECKED")),
            created_at=str(data.get("created_at", "")),
            schema_version=str(data.get("schema_version", "1.0")),
            eligible_for_recovery=bool(data.get("eligible_for_recovery", False)),
            verification_result=data.get("verification_result"),
        )
