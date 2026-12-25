"""Profile and predicate-registry loading.

A profile is a YAML file under ``configs/``. ``paper_faithful`` is the default
and the only profile valid for benchmark reproduction. Every value traceable to
the paper is marked ``[A]`` in the YAML; everything else is a documented
reproduction assumption.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, ClassVar, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .exceptions import ConfigError

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"

__all__ = [
    "CONFIG_DIR",
    "PredicateRegistry",
    "Settings",
    "expand_curie",
    "load_settings",
]


def expand_curie(curie: str, namespaces: dict[str, str]) -> str:
    """``rdfs:label`` -> the full IRI. A full IRI passes through unchanged."""
    if curie.startswith(("http://", "https://", "urn:")):
        return curie
    prefix, _, local = curie.partition(":")
    if not _ or prefix not in namespaces:
        raise ConfigError(f"cannot expand CURIE {curie!r}: unknown prefix {prefix!r}")
    return namespaces[prefix] + local


class PredicateEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    iri: str
    paper: bool = False
    kind: str = "other"


class PredicateRegistry(BaseModel):
    """``configs/predicates.yaml``, with every CURIE expanded to an IRI."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: int
    namespaces: dict[str, str]
    well_described: tuple[PredicateEntry, ...]
    label_priority: tuple[PredicateEntry, ...]
    definition_predicates: tuple[PredicateEntry, ...]
    connection: dict[str, Any]
    hierarchy: dict[str, Any]
    builtin_blocklist: tuple[str, ...]

    def _expand(self, entries: tuple[PredicateEntry, ...]) -> tuple[str, ...]:
        return tuple(expand_curie(e.iri, self.namespaces) for e in entries)

    @property
    def described_iris(self) -> tuple[str, ...]:
        return self._expand(self.well_described)

    @property
    def paper_described_iris(self) -> frozenset[str]:
        return frozenset(
            expand_curie(e.iri, self.namespaces) for e in self.well_described if e.paper
        )

    @property
    def xl_label_iris(self) -> frozenset[str]:
        """SKOS-XL predicates whose object must be resolved via skosxl:literalForm."""
        return frozenset(
            expand_curie(e.iri, self.namespaces)
            for e in self.well_described
            if e.kind == "xl_label"
        )

    @property
    def label_iris(self) -> tuple[str, ...]:
        """Ordered label priority chain."""
        return self._expand(self.label_priority)

    @property
    def definition_iris(self) -> tuple[str, ...]:
        """Ordered definition predicates; order fixes concatenation (B-DEF-03)."""
        return self._expand(self.definition_predicates)

    @property
    def connection_excluded(self) -> frozenset[str]:
        out: set[str] = set()
        for group in self.connection.get("excluded", {}).values():
            out.update(expand_curie(c, self.namespaces) for c in group)
        # Every descriptive predicate is an annotation predicate -> excluded [A].
        out.update(self.described_iris)
        out.update(self.definition_iris)
        out.update(self.label_iris)
        return frozenset(out)

    @property
    def restriction_filler_iris(self) -> tuple[str, ...]:
        return tuple(
            expand_curie(c, self.namespaces) for c in self.connection.get("restriction_fillers", [])
        )

    @property
    def hierarchy_direct_iris(self) -> tuple[str, ...]:
        return tuple(expand_curie(c, self.namespaces) for c in self.hierarchy.get("direct", []))

    @property
    def hierarchy_filler_iris(self) -> tuple[str, ...]:
        h = self.hierarchy.get("heuristic", {})
        return tuple(expand_curie(c, self.namespaces) for c in h.get("restriction_fillers", []))

    @property
    def use_equivalent_class(self) -> bool:
        return bool(self.hierarchy.get("heuristic", {}).get("equivalent_class", False))

    @property
    def use_intersection_of(self) -> bool:
        return bool(self.hierarchy.get("heuristic", {}).get("intersection_of", False))

    @property
    def builtin_iris(self) -> frozenset[str]:
        return frozenset(expand_curie(c, self.namespaces) for c in self.builtin_blocklist)


class IngestionSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    follow_imports: bool = False
    allow_remote_imports: bool = False
    reasoning: Literal["none", "rdfs", "owlrl"] = "none"
    strict: bool = False


class EntitySettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    include_skos_concepts: bool = True
    include_subclassof_endpoints: bool = True
    include_blank_nodes: bool = False
    require_class_typed_individuals: bool = True
    include_deprecated: bool = True
    exclude_builtins: bool = True


class WellDescribedSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    include_declared_annotation_properties: bool = True
    require_non_empty_literal: bool = True
    require_literal_object: bool = True
    resolve_skosxl_literal_form: bool = True


class NormalizationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["zscore_sigmoid", "sigmoid", "minmax", "identity"] = "zscore_sigmoid"
    epsilon: float = 1e-8
    population: Literal["ontology", "inference_batch"] = "ontology"


class AdequacySettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    target_length: int = Field(default=10, gt=0)
    completeness_weight: float = 0.5
    quality_weight: float = 0.5
    tokenizer: Literal["regex_word", "whitespace"] = "regex_word"
    stopwords: str = "en_v1"


class WellDefinedSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    relevance_weight: float = 0.4
    adequacy_weight: float = 0.6
    model: str = "bert-base-uncased"
    model_revision: str | None = None
    #: Category C. When set, relevance comes from a cross-encoder scoring
    #: (label, definition) as one input instead of the paper's two embeddings
    #: and a cosine. Never set in `paper_faithful`.
    cross_encoder: str | None = None
    #: Category C. Served path of the model's ONNX export, e.g.
    #: ``onnx/model.onnx``. Set alongside ``cross_encoder`` to score on CPU
    #: through onnxruntime instead of torch.
    cross_encoder_onnx: str | None = None
    #: Category C. A zero-shot entailment model. Unlike the backends above it
    #: scores a question, not a similarity, so it also takes the question.
    zero_shot_model: str | None = None
    zero_shot_hypothesis: str | None = None
    pooling: Literal["mean", "cls", "pooler"] = "mean"
    batch_size: int = Field(default=64, gt=0)
    max_length: int = Field(default=128, gt=0)
    normalization: NormalizationSettings = NormalizationSettings()
    adequacy: AdequacySettings = AdequacySettings()
    definition_separator: str = " "
    label_fallback: Literal["local_name", "none"] = "local_name"
    languages: tuple[str, ...] = ("en",)


class ConnectionSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    coverage_weight: float = 0.7
    diversity_weight: float = 0.2
    richness_weight: float = 0.1
    diversity_target: int = Field(default=5, gt=0)
    richness_log_base: float = Field(default=11.0, gt=1.0)
    include_restrictions: bool = True
    count_self_loops_twice: bool = True
    count_external_targets: bool = True


class HierarchySettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    target_depth: int = Field(default=5, gt=0)
    target_breadth: float = Field(default=3.0, gt=0)
    depth_unit: Literal["edges", "nodes"] = "edges"
    # Single legal value: it records what the implementation does (B-HIER-02).
    cycle_policy: Literal["scc_condensation"] = "scc_condensation"
    normalization: Literal["saturating", "linear"] = "saturating"
    rounding: Literal["half_up", "bankers", "none"] = "half_up"
    include_heuristic_edges: bool = True


class RuntimeSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    device: str = "auto"
    seed: int = 0
    cache_embeddings: bool = True


class ExperimentalSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = False
    reasoning: Literal["none", "rdfs", "owlrl"] = "none"
    sentence_model: str | None = None
    adaptive_targets: bool = False


class Settings(BaseModel):
    """A fully resolved evaluation profile."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    profile: str = "paper_faithful"
    predicates: PredicateRegistry
    ingestion: IngestionSettings = IngestionSettings()
    entities: EntitySettings = EntitySettings()
    well_described: WellDescribedSettings = WellDescribedSettings()
    well_defined: WellDefinedSettings = WellDefinedSettings()
    connection: ConnectionSettings = ConnectionSettings()
    hierarchy: HierarchySettings = HierarchySettings()
    runtime: RuntimeSettings = RuntimeSettings()
    experimental: ExperimentalSettings = ExperimentalSettings()

    @field_validator("profile")
    @classmethod
    def _known_profile(cls, v: str) -> str:
        if not v:
            raise ValueError("profile name must not be empty")
        return v

    #: The paper names this model [A]; any other is a category C substitution.
    PAPER_MODEL: ClassVar[str] = "bert-base-uncased"

    @property
    def is_paper_faithful(self) -> bool:
        """True only if nothing in category C is active.

        The embedding model is checked because the paper names
        ``bert-base-uncased`` explicitly. Pooling and normalization are not:
        those are unspecified assumptions (B-DEF-04/05), so varying them is a
        category B ablation that stays inside the paper's own text.
        """
        return (
            self.profile == "paper_faithful"
            and not self.experimental.enabled
            and self.ingestion.reasoning == "none"
            and self.well_defined.model == self.PAPER_MODEL
            and self.well_defined.cross_encoder is None
            and self.well_defined.zero_shot_model is None
        )

    def config_hash(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"config not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a YAML mapping")
    return data


def load_settings(
    profile: str | Path = "paper_faithful",
    *,
    config_dir: Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> Settings:
    """Load a profile by name (``paper_faithful``) or by path to a YAML file."""
    base = config_dir or CONFIG_DIR
    path = Path(profile)
    if not path.suffix:
        # A bare name like "paper_faithful" means a profile shipped in configs/.
        path = base / f"{profile}.yaml"

    data = _read_yaml(path)
    reg_name = data.pop("predicates", "predicates.yaml")
    reg_path = Path(reg_name)
    if not reg_path.is_absolute():
        reg_path = path.parent / reg_path
    data["predicates"] = PredicateRegistry.model_validate(_read_yaml(reg_path))

    if overrides:
        for key, value in overrides.items():
            section, _, field = key.partition(".")
            if field:
                data.setdefault(section, {})
                if not isinstance(data[section], dict):
                    raise ConfigError(f"cannot override {key}: {section} is not a mapping")
                data[section][field] = value
            else:
                data[section] = value

    try:
        settings = Settings.model_validate(data)
    except Exception as exc:  # pydantic ValidationError
        raise ConfigError(f"invalid profile {path}: {exc}") from exc
    _reject_unimplemented(settings, path)
    return settings


# Declared in the schema as category-C extension points, but no code reads them.
# Accepting one silently would report a non-paper-faithful profile that behaves
# exactly like the baseline.
_UNIMPLEMENTED = (
    ("ingestion.reasoning", lambda s: s.ingestion.reasoning != "none"),
    ("experimental.reasoning", lambda s: s.experimental.reasoning != "none"),
    ("experimental.sentence_model", lambda s: s.experimental.sentence_model is not None),
    ("experimental.adaptive_targets", lambda s: s.experimental.adaptive_targets),
)


def _reject_unimplemented(settings: Settings, path: Path) -> None:
    active = [name for name, is_set in _UNIMPLEMENTED if is_set(settings)]
    if active:
        raise ConfigError(
            f"{path}: {', '.join(active)} is declared in the schema but not implemented. "
            "Remove the setting or implement the feature."
        )
