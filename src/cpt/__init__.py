"""Construction progress tracking from site photographs.

Open-source implementation of the framework proposed in Vayadande et al., "Progress Tracking
and Evaluation of Construction Sites using Rule-based Comparison and Deep Learning",
GIJET 11(2), 2025.
"""

STAGES: tuple[str, ...] = ("foundation", "framework", "brickwork", "plastering", "finishing")

__version__ = "1.0.0"

__all__ = ["STAGES", "__version__"]
