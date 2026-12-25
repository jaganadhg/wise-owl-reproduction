"""Metric 2 - Well-Defined (paper Section II-B).

    Score_e = 0.4 * Relevance_e + 0.6 * Adequacy_e      (0 if no definition)
    S_def   = 10 * sum(Score_e) / N

The denominator is N, every eligible entity, including those with no definition.

Relevance is the cosine between the BERT embedding of the label and of the
concatenated definition, normalized by a sigmoid over the batch mean and
standard deviation. The paper states the sigmoid but not its form; the z-score
variant used here is B-DEF-05.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass

import numpy as np

from ..config import AdequacySettings, NormalizationSettings, Settings
from ..embeddings import RelevanceBackend
from ..extraction import GraphIndex
from ..models import DefinedEntity, MetricResult
from ..stopwords import STOPWORDS
from .base import clamp_score, unavailable

NAME = "well_defined"

#: B-DEF-11. Words keep internal apostrophes and hyphens; punctuation is dropped.
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")


# Textual adequacy (Section II-B.2)
def tokenize(text: str, mode: str = "regex_word") -> list[str]:
    """Deterministic tokenizer (B-DEF-11)."""
    if mode == "whitespace":  # pragma: no cover - non-baseline path
        return [t for t in text.lower().split() if t]
    return _WORD_RE.findall(text.lower())


@dataclass(frozen=True, slots=True)
class Adequacy:
    completeness: float
    quality: float
    adequacy: float
    token_count: int
    meaningful_token_count: int


def adequacy(text: str, cfg: AdequacySettings) -> Adequacy:
    """completeness = min(n/T, 1); quality = non-stopwords/n; weighted mean."""
    tokens = tokenize(text, cfg.tokenizer)
    n = len(tokens)
    if n == 0:
        return Adequacy(0.0, 0.0, 0.0, 0, 0)
    stops = STOPWORDS.get(cfg.stopwords)
    if stops is None:
        raise KeyError(f"unknown stopword list: {cfg.stopwords}")
    meaningful = sum(1 for t in tokens if t not in stops)
    completeness = min(n / cfg.target_length, 1.0)  # B-DEF-08/10
    quality = meaningful / n
    value = cfg.completeness_weight * completeness + cfg.quality_weight * quality
    return Adequacy(completeness, quality, value, n, meaningful)


# Semantic relevance (Section II-B.1)
def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity. No quadratic pairwise matrix is built."""
    if a.size == 0:
        return np.zeros((0,), dtype=np.float64)
    a64 = a.astype(np.float64, copy=False)
    b64 = b.astype(np.float64, copy=False)
    num = np.einsum("ij,ij->i", a64, b64)
    den = np.linalg.norm(a64, axis=1) * np.linalg.norm(b64, axis=1)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def normalize_relevance(cosines: np.ndarray, cfg: NormalizationSettings) -> np.ndarray:
    """Sigmoid normalization over the scoring population (B-DEF-05/06/07)."""
    if cosines.size == 0:
        return cosines
    if cfg.kind == "identity":  # pragma: no cover - non-baseline path
        return cosines
    if cfg.kind == "sigmoid":  # pragma: no cover - non-baseline path
        return 1.0 / (1.0 + np.exp(-cosines))
    if cfg.kind == "minmax":  # pragma: no cover - non-baseline path
        lo, hi = float(cosines.min()), float(cosines.max())
        span = hi - lo
        return np.full_like(cosines, 0.5) if span <= 0 else (cosines - lo) / span
    # zscore_sigmoid (baseline)
    mean = float(cosines.mean())
    std = float(cosines.std())
    z = (cosines - mean) / (std + cfg.epsilon)  # B-DEF-07: std == 0 -> all zeros
    # exp overflows for |z| > ~710; clip keeps the sigmoid numerically stable.
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


# Score combination (testable without any embedding model)
@dataclass(frozen=True, slots=True)
class EntityScores:
    relevance: float | None
    adequacy: float
    has_definition: bool


@dataclass(frozen=True, slots=True)
class CombinedScore:
    per_entity: tuple[float, ...]
    score: float


def combine_scores(
    scores: list[EntityScores],
    *,
    relevance_weight: float = 0.4,
    adequacy_weight: float = 0.6,
) -> CombinedScore:
    """``S_def = 10 * sum(0.4*rel + 0.6*adq) / N``; 0 for entities with no definition."""
    if not scores:
        raise ValueError("combine_scores requires at least one entity")
    per_entity = tuple(
        0.0
        if not s.has_definition
        else relevance_weight * (s.relevance or 0.0) + adequacy_weight * s.adequacy
        for s in scores
    )
    return CombinedScore(
        per_entity=per_entity,
        score=clamp_score(10.0 * sum(per_entity) / len(per_entity)),
    )


def evaluate(
    index: GraphIndex, settings: Settings, embedder: RelevanceBackend | None = None
) -> MetricResult:
    started = time.perf_counter()
    n = index.n
    if n == 0:
        return unavailable(NAME, "entity set is empty (N = 0)")

    cfg = settings.well_defined

    labels: list[str | None] = []
    definitions: list[str] = []
    for iri in index.entities:  # deterministic order (B-ENT-05)
        labels.append(index.preferred_label(iri))
        definitions.append(index.definition_text(iri))

    # Entities eligible for an embedding comparison: both texts present.
    eligible = [i for i, (lab, d) in enumerate(zip(labels, definitions, strict=True)) if lab and d]

    cosines = np.zeros(len(eligible), dtype=np.float64)
    if eligible:
        if embedder is None:
            return unavailable(
                NAME,
                f"{len(eligible)} entities have label+definition but no embedding "
                "backend was provided",
            )
        left = [labels[i] or "" for i in eligible]
        right = [definitions[i] for i in eligible]
        if hasattr(embedder, "score_pairs"):
            # Category C: a cross-encoder returns the pair score directly, so
            # there is no vector to take a cosine of. Normalization below is
            # unchanged, which is what keeps the two paths comparable.
            cosines = np.asarray(embedder.score_pairs(left, right), dtype=np.float64)
        else:
            cosines = cosine_rows(
                np.asarray(embedder.encode(left)), np.asarray(embedder.encode(right))
            )

    # B-DEF-06: the normalization population is the ontology's eligible
    # entities, not the 64-item inference batch. Caching cannot change it.
    relevances = normalize_relevance(cosines, cfg.normalization)
    # Position lookups must be O(1): `eligible.index(i)` inside the per-entity
    # loop below would make the whole metric quadratic in |E|.
    cosine_by_index = dict(zip(eligible, cosines.tolist(), strict=True))
    relevance_by_index = dict(zip(eligible, relevances.tolist(), strict=True))

    rows: list[DefinedEntity] = []
    entity_scores: list[EntityScores] = []
    rw, aw = cfg.relevance_weight, cfg.adequacy_weight
    for i, iri in enumerate(index.entities):
        label, definition = labels[i], definitions[i]
        has_def = bool(definition)
        adq = adequacy(definition, cfg.adequacy) if has_def else Adequacy(0, 0, 0, 0, 0)
        relevance = relevance_by_index.get(i)

        flags: list[str] = []
        if not has_def:
            flags.append("missing_definition")
        if not label:
            flags.append("missing_label")
        if has_def and relevance is None:
            flags.append("definition_without_label")
        if has_def and adq.token_count < cfg.adequacy.target_length:
            flags.append("short_definition")

        entity_scores.append(
            EntityScores(relevance=relevance, adequacy=adq.adequacy, has_definition=has_def)
        )
        # Same arithmetic as combine_scores, inlined so each row is built once
        # instead of rebuilt by model_copy. test_row_scores_match_combine_scores
        # pins the two together.
        value = 0.0 if not has_def else rw * (relevance or 0.0) + aw * adq.adequacy
        rows.append(
            DefinedEntity(
                iri=iri,
                label=label,
                definition=definition or None,
                cosine=cosine_by_index.get(i),
                relevance=relevance,
                token_count=adq.token_count,
                meaningful_token_count=adq.meaningful_token_count,
                completeness=adq.completeness,
                quality=adq.quality,
                adequacy=adq.adequacy,
                score=value,
                flags=tuple(flags),
            )
        )

    combined = combine_scores(
        entity_scores,
        relevance_weight=cfg.relevance_weight,
        adequacy_weight=cfg.adequacy_weight,
    )
    defined = sum(1 for s in entity_scores if s.has_definition)
    cos_list = cosines.tolist()
    return MetricResult(
        name=NAME,
        score=combined.score,
        components={
            "defined_entities": float(defined),
            "total": float(n),
            "definition_coverage": defined / n,
            "mean_relevance": float(np.mean(relevances)) if relevances.size else 0.0,
            "mean_adequacy": (
                sum(s.adequacy for s in entity_scores if s.has_definition) / defined
                if defined
                else 0.0
            ),
            "cosine_mean": float(np.mean(cosines)) if cosines.size else 0.0,
            "cosine_std": float(np.std(cosines)) if cosines.size else 0.0,
        },
        details={
            "embedding_model": getattr(embedder, "name", None),
            "embedding_revision": getattr(embedder, "revision", None),
            "pooling": getattr(embedder, "pooling", None),
            "normalization": cfg.normalization.model_dump(),
            "normalization_population": len(eligible),
            "zero_variance": bool(cosines.size and math.isclose(float(cosines.std()), 0.0)),
            "missing_definitions": tuple(r.iri for r in rows if "missing_definition" in r.flags),
            "missing_labels": tuple(r.iri for r in rows if "missing_label" in r.flags),
            "raw_cosines": cos_list,
            "entities": [r.model_dump() for r in rows],
        },
        duration_s=time.perf_counter() - started,
    )
