"""Reward and Recovery Utility computation for Dr. MAMR and ReTrace-MAMR."""

from typing import Dict, Any, Optional
import math


class RecoveryRewardCalculator:
    """Calculates verifiable recovery utility and step-level advantages."""

    def __init__(
        self,
        eta_token_penalty: float = 0.05,
        token_budget: int = 4096,
        alpha_causal: float = 0.1,
        beta_recovery: float = 0.1,
        lambda_token_cost: float = 0.01,
    ):
        self.eta = eta_token_penalty
        self.token_budget = token_budget
        self.alpha = alpha_causal
        self.beta = beta_recovery
        self.lambda_token = lambda_token_cost

    def compute_dr_mamr_restart_reward(
        self,
        is_final_correct: bool,
        delta_ell: float,
        is_restart_called: bool,
    ) -> float:
        """Computes verifiable restart reward r_restart from Dr. MAMR Eq. 7."""
        if not is_restart_called:
            return 0.0

        z = 1 if is_final_correct else -1

        if (z == 1 and delta_ell > 0) or (z == -1 and delta_ell < 0):
            return 1.0
        elif (z == 1 and delta_ell < 0) or (z == -1 and delta_ell > 0):
            return -1.0
        return 0.0

    def compute_retrace_recovery_utility(
        self,
        is_final_correct: bool,
        recovery_used: bool,
        discarded_tokens: int,
    ) -> float:
        """Computes ReTrace-MAMR Recovery Utility:

        R_rec = I[final_correct] * I[recovery_used] - eta * (discarded_tokens / B).
        """
        indicator_correct = 1.0 if is_final_correct else 0.0
        indicator_recovery = 1.0 if recovery_used else 0.0

        token_waste_penalty = self.eta * (float(discarded_tokens) / max(1, self.token_budget))
        r_rec = (indicator_correct * indicator_recovery) - token_waste_penalty
        return float(r_rec)

    def compute_controller_advantage(
        self,
        outcome_advantage: float,
        causal_influence: float,
        recovery_utility: float,
        turn_token_count: int,
    ) -> float:
        """Computes controller advantage signal:

        A_ctrl = A_outcome + alpha*C_causal + beta*R_rec - lambda_t*C_tokens.
        """
        token_cost = self.lambda_token * (float(turn_token_count) / max(1, self.token_budget))
        a_ctrl = (
            outcome_advantage
            + (self.alpha * causal_influence)
            + (self.beta * recovery_utility)
            - token_cost
        )
        return float(a_ctrl)

