"""WiseOWL reproduction - ontology descriptiveness and semantic correctness.

An independent reimplementation of the methodology in arXiv:2604.12025.
See ``docs/reproduction_assumptions.md`` for every decision the paper does not
specify. Scores are not evidence of logical or factual correctness.
"""

from .config import Settings, load_settings
from .embeddings import BertBackend, EmbeddingBackend
from .evaluator import METRIC_ORDER, OntologyEvaluator
from .exceptions import (
    ConfigError,
    IngestionError,
    MetricError,
    UnsupportedFormatError,
    WiseOwlError,
)
from .models import EvaluationResult, GraphStats, MetricResult, MetricStatus, RunManifest

__version__ = "0.1.0"
PAPER = "arXiv:2604.12025"

__all__ = [
    "METRIC_ORDER",
    "PAPER",
    "BertBackend",
    "ConfigError",
    "EmbeddingBackend",
    "EvaluationResult",
    "GraphStats",
    "IngestionError",
    "MetricError",
    "MetricResult",
    "MetricStatus",
    "OntologyEvaluator",
    "RunManifest",
    "Settings",
    "UnsupportedFormatError",
    "WiseOwlError",
    "__version__",
    "load_settings",
]
