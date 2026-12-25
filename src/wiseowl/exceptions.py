"""WiseOWL exception hierarchy."""


class WiseOwlError(Exception):
    """Base class for all WiseOWL errors."""


class IngestionError(WiseOwlError):
    """Ontology could not be loaded or parsed."""


class UnsupportedFormatError(IngestionError):
    """Serialization is recognised but not supported (e.g. OWL Functional Syntax)."""


class ConfigError(WiseOwlError):
    """Profile or predicate registry is invalid."""


class MetricError(WiseOwlError):
    """A metric failed to compute. Never silently becomes a zero score."""
