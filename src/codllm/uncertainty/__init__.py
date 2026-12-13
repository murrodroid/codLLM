"""Production-path uncertainty signals, RC curves, and end-of-training W&B logging."""

from typing import Any

from codllm.uncertainty.rc_curve import (
    UNCERTAINTY_SIGNAL_DIRECTION,
    UNCERTAINTY_SIGNAL_NAMES,
    compute_rc_curve_by_coverage,
    coverage_at_threshold,
)
from codllm.uncertainty.signals import (
    UncertaintySignals,
    compute_batch_signals,
    compute_per_record_signals,
)


def require_legacy_decoder(model: Any) -> None:
    """Reject uncertainty calibration and scoring under a constrained decoding policy."""
    if (
        getattr(model, "icd10h_codec", None) is not None
        or getattr(getattr(model, "config", None), "icd10h_decoder", None) is not None
    ):
        raise ValueError(
            "Uncertainty and correctness scoring require legacy decoding. For constrained "
            "training or frozen evaluation set CODLLM_UNCERTAINTY_EVAL=false."
        )


__all__ = [
    "UNCERTAINTY_SIGNAL_DIRECTION",
    "UNCERTAINTY_SIGNAL_NAMES",
    "UncertaintySignals",
    "compute_batch_signals",
    "compute_per_record_signals",
    "compute_rc_curve_by_coverage",
    "coverage_at_threshold",
    "require_legacy_decoder",
]
