"""The single scoring engine shared by the Python API, the CLI and the app."""

from __future__ import annotations

import logging
import platform
import resource
import subprocess
import sys
import time
import uuid
from collections.abc import Iterable
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from rdflib import URIRef

from .config import Settings, load_settings
from .embeddings import (
    BertBackend,
    CrossEncoderBackend,
    OnnxCrossEncoderBackend,
    RelevanceBackend,
    ZeroShotBackend,
    resolve_device,
)
from .exceptions import MetricError
from .extraction import GraphIndex
from .ingestion import LoadedOntology, load_graph
from .metrics import connection, hierarchical_breadth, well_defined, well_described
from .metrics.base import unavailable
from .models import EvaluationResult, GraphStats, MetricResult, RunManifest
from .stopwords import STOPWORD_VERSION

log = logging.getLogger(__name__)

METRIC_ORDER = ("well_described", "well_defined", "connection", "hierarchical_breadth")
_TRACKED_PACKAGES = ("rdflib", "torch", "transformers", "numpy", "pydantic", "typer")

__all__ = ["METRIC_ORDER", "OntologyEvaluator"]


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):  # pragma: no cover
        return None
    return out.stdout.strip() or None


def _dependency_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for pkg in _TRACKED_PACKAGES:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:  # pragma: no cover
            out[pkg] = "not-installed"
    return out


def _peak_memory_mb() -> float:
    """Peak RSS. ``ru_maxrss`` is KiB on Linux and bytes on macOS."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1024 if sys.platform != "darwin" else peak / (1024 * 1024)


class OntologyEvaluator:
    """Evaluate ontologies against the four WiseOWL metrics.

    >>> evaluator = OntologyEvaluator(profile="paper_faithful", device="auto")
    >>> result = evaluator.evaluate("ontology.owl")        # doctest: +SKIP
    >>> result.overall_score                                # doctest: +SKIP

    ``embedder`` accepts any object satisfying
    :class:`~wiseowl.embeddings.EmbeddingBackend`, so tests can inject
    deterministic mock embeddings instead of loading BERT.
    """

    def __init__(
        self,
        profile: str | Path = "paper_faithful",
        *,
        device: str = "auto",
        settings: Settings | None = None,
        embedder: RelevanceBackend | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> None:
        self.settings = settings or load_settings(profile, overrides=overrides)
        self.device = resolve_device(device)
        self._embedder = embedder
        if not self.settings.is_paper_faithful:
            log.warning(
                "profile %r is not paper-faithful; results are not comparable to Table I",
                self.settings.profile,
            )

    # embedding backend
    @property
    def embedder(self) -> RelevanceBackend:
        """Load BERT once and reuse it (never per entity, never per batch)."""
        if self._embedder is None:
            cfg = self.settings.well_defined
            if cfg.zero_shot_model:  # category C, see ZeroShotBackend
                self._embedder = ZeroShotBackend(
                    cfg.zero_shot_model,
                    hypothesis=cfg.zero_shot_hypothesis,
                    batch_size=cfg.batch_size,
                    device=self.device,
                    seed=self.settings.runtime.seed,
                )
                return self._embedder
            if cfg.cross_encoder and cfg.cross_encoder_onnx:
                self._embedder = OnnxCrossEncoderBackend(
                    cfg.cross_encoder,
                    cfg.cross_encoder_onnx,
                    batch_size=cfg.batch_size,
                )
                return self._embedder
            if cfg.cross_encoder:  # category C, see CrossEncoderBackend
                self._embedder = CrossEncoderBackend(
                    cfg.cross_encoder,
                    batch_size=cfg.batch_size,
                    device=self.device,
                    seed=self.settings.runtime.seed,
                )
                return self._embedder
            self._embedder = BertBackend(
                cfg.model,
                revision=cfg.model_revision,
                pooling=cfg.pooling,
                batch_size=cfg.batch_size,
                max_length=cfg.max_length,
                device=self.device,
                seed=self.settings.runtime.seed,
                cache=self.settings.runtime.cache_embeddings,
            )
        return self._embedder

    # public API
    def load(self, source: str | Path) -> LoadedOntology:
        ing = self.settings.ingestion
        return load_graph(
            source,
            follow_imports=ing.follow_imports,
            allow_remote_imports=ing.allow_remote_imports,
            strict=ing.strict,
        )

    def index(self, loaded: LoadedOntology) -> GraphIndex:
        return GraphIndex.build(loaded, self.settings)

    def evaluate(
        self,
        source: str | Path,
        *,
        metrics: Iterable[str] | None = None,
        run_dir: str | Path | None = None,
    ) -> EvaluationResult:
        """Score one ontology. ``metrics`` restricts which of the four run."""
        started = time.perf_counter()
        run_id = uuid.uuid4().hex[:12]
        wanted = tuple(metrics) if metrics else METRIC_ORDER
        unknown = set(wanted) - set(METRIC_ORDER)
        if unknown:
            raise ValueError(f"unknown metric(s): {sorted(unknown)}")
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        loaded = self.load(source)
        timings["ingestion"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        index = self.index(loaded)
        timings["extraction"] = time.perf_counter() - t0

        results: dict[str, MetricResult] = {}
        for name in METRIC_ORDER:
            if name not in wanted:
                results[name] = unavailable(name, "not requested in this run")
                continue
            t0 = time.perf_counter()
            try:
                results[name] = self._run_metric(name, index)
            except MetricError as exc:
                results[name] = unavailable(name, str(exc))
            except Exception as exc:
                log.exception("metric %s failed", name)
                results[name] = unavailable(name, f"{type(exc).__name__}: {exc}")
            timings[name] = time.perf_counter() - t0

        duration = time.perf_counter() - started
        stats = self.stats(loaded, index)
        manifest = self._manifest(run_id=run_id, loaded=loaded, duration=duration, timings=timings)
        result = EvaluationResult(
            metrics=results, stats=stats, manifest=manifest, provenance=index.provenance
        )
        if run_dir is not None:
            self.save_run(result, run_dir)
        return result

    def _run_metric(self, name: str, index: GraphIndex) -> MetricResult:
        if name == "well_described":
            return well_described.evaluate(index, self.settings)
        if name == "connection":
            return connection.evaluate(index, self.settings)
        if name == "hierarchical_breadth":
            return hierarchical_breadth.evaluate(index, self.settings)
        if name == "well_defined":
            # Only load BERT if anything could need embedding. This is a cheap
            # graph-level check (a handful of index lookups): it over-approximates,
            # never under-approximates, so the model is never skipped when needed.
            needs_model = any(
                next(index.graph.subject_objects(URIRef(p)), None) is not None
                for p in self.settings.predicates.definition_iris
            )
            embedder = self.embedder if needs_model else self._embedder
            return well_defined.evaluate(index, self.settings, embedder)
        raise MetricError(f"no such metric: {name}")  # pragma: no cover

    # metadata
    def stats(self, loaded: LoadedOntology, index: GraphIndex) -> GraphStats:
        return GraphStats(
            triples=loaded.triples,
            classes=len(index.classes),
            individuals=len(index.individuals),
            entities=index.n,
            object_properties=len(index.object_properties),
            datatype_properties=len(index.declared_datatype_properties),
            annotation_properties=len(index.declared_annotation_properties),
            annotations=index.annotation_triples,
            restrictions=len(index.restrictions),
            hierarchy_edges=len(index.hierarchy),
            namespaces=loaded.namespaces,
            ontology_iri=loaded.ontology_iri,
            version_iri=loaded.version_iri,
            serialization=loaded.serialization,
        )

    def _manifest(
        self,
        *,
        run_id: str,
        loaded: LoadedOntology,
        duration: float,
        timings: dict[str, float],
    ) -> RunManifest:
        cfg = self.settings.well_defined
        emb = self._embedder
        return RunManifest(
            run_id=run_id,
            timestamp=datetime.now(UTC).isoformat(),
            source_path=str(loaded.path),
            ontology_sha256=loaded.sha256,
            ontology_version=loaded.version_iri,
            git_commit=_git_commit(),
            python_version=platform.python_version(),
            dependency_versions=_dependency_versions(),
            profile=self.settings.profile,
            config_hash=self.settings.config_hash(),
            embedding_model=getattr(emb, "name", cfg.model),
            embedding_model_revision=getattr(emb, "resolved_revision", cfg.model_revision),
            pooling=getattr(emb, "pooling", cfg.pooling),
            stopword_version=STOPWORD_VERSION,
            seed=self.settings.runtime.seed,
            device=self.device,
            hardware={
                "platform": platform.platform(),
                "machine": platform.machine(),
                "processor": platform.processor() or "unknown",
            },
            batch_size=cfg.batch_size,
            normalization=cfg.normalization.model_dump(),
            duration_s=duration,
            peak_memory_mb=_peak_memory_mb(),
            stage_timings=timings,
        )

    # artifacts
    def save_run(self, result: EvaluationResult, run_dir: str | Path) -> Path:
        """Write the reproducibility bundle for one run (spec section 20)."""
        from .reporting import write_run_artifacts

        base = Path(run_dir) / result.manifest.run_id
        write_run_artifacts(result, base, self.settings)
        return base
