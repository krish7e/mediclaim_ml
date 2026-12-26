"""Shadow-mode evaluation utility comparing MediClaim AI signals vs human TPA decisions.

Computes:
- Exact decision agreement rate
- Human override rate
- Calibrated ECE (10-bin)
- PR-AUC (when both classes are present)
- 1-hour IRDAI pre-authorization turnaround time (TAT) compliance
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

from mediclaim_ml.calibrate_explain import compute_ece

IRDAI_TAT_LIMIT_MINUTES = 60.0


@dataclass(frozen=True)
class ShadowRecord:
    claim_id: str
    ai_signal: str
    calibrated_risk: float
    human_decision: str
    actual_denied_or_queried: int
    turnaround_minutes: float


def evaluate_shadow_mode(
    records: Sequence[ShadowRecord],
    *,
    tat_limit_minutes: float = IRDAI_TAT_LIMIT_MINUTES,
) -> dict[str, Any]:
    """Evaluate a batch of shadow-mode claims against real human TPA decisions."""

    items = list(records)
    if not items:
        raise ValueError("records must contain at least one ShadowRecord.")

    n = len(items)
    ai_signals = [r.ai_signal.strip().upper() for r in items]
    human_decisions = [r.human_decision.strip().upper() for r in items]
    probs = np.clip(
        np.asarray([float(r.calibrated_risk) for r in items], dtype="float64"),
        0.0,
        1.0,
    )
    y_true = np.asarray(
        [int(r.actual_denied_or_queried) for r in items], dtype="int64"
    )
    tats = np.asarray([float(r.turnaround_minutes) for r in items], dtype="float64")

    agreements = sum(1 for a, h in zip(ai_signals, human_decisions) if a == h)
    agreement_rate = agreements / n
    override_rate = 1.0 - agreement_rate

    ece = float(compute_ece(y_true, probs, n_bins=10))
    pr_auc: float | None = (
        float(average_precision_score(y_true, probs))
        if len(np.unique(y_true)) >= 2
        else None
    )

    within_sla = int(np.sum(tats <= float(tat_limit_minutes)))
    tat_compliance_rate = within_sla / n

    return {
        "n_claims": n,
        "agreement_rate": float(agreement_rate),
        "override_rate": float(override_rate),
        "ece": ece,
        "pr_auc": pr_auc,
        "tat_limit_minutes": float(tat_limit_minutes),
        "tat_compliance_rate": float(tat_compliance_rate),
        "median_tat_minutes": float(np.median(tats)),
        "p95_tat_minutes": float(np.percentile(tats, 95)),
    }


__all__ = ["IRDAI_TAT_LIMIT_MINUTES", "ShadowRecord", "evaluate_shadow_mode"]
