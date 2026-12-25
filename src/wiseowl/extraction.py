"""Entity, annotation, relationship, restriction and hierarchy extraction.

Algorithm 1, lines 3-6. One :class:`GraphIndex` is built per evaluation and
shared by all four metrics; no metric rescans the graph.

RDFLib's in-memory store already keeps SPO/POS/OSP indexes, so
``predicate_objects`` / ``subject_predicates`` lookups are index hits rather
than scans. Only the derived structures RDFLib does not provide are built here.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal as TypingLiteral

from rdflib import OWL, RDF, RDFS, SKOS, BNode, Graph, Literal, URIRef
from rdflib.term import Node

from .config import Settings
from .ingestion import LoadedOntology
from .models import EntityProvenance, HierarchyEdge

log = logging.getLogger(__name__)

SKOSXL = "http://www.w3.org/2008/05/skos-xl#"
SKOSXL_LITERAL_FORM = URIRef(SKOSXL + "literalForm")

#: Predicates that can carry a class expression away from a named class.
_EXPRESSION_LINKS = (RDFS.subClassOf, OWL.equivalentClass)
#: Set-theoretic constructors whose RDF list members are class expressions.
_SET_CONSTRUCTORS = (OWL.intersectionOf, OWL.unionOf)

__all__ = ["GraphIndex", "RestrictionEdge", "local_name"]


def local_name(iri: str) -> str:
    """Human-readable tail of an IRI, used as the label fallback (B-DEF-01)."""
    for sep in ("#", "/", ":"):
        _head, found, tail = iri.rpartition(sep)
        if found and tail:
            return tail
    return iri


@dataclass(frozen=True, slots=True)
class RestrictionEdge:
    """One logical relationship recovered from an ``owl:Restriction``."""

    owner: str
    prop: str
    filler: str
    filler_is_literal: bool
    kind: str  # the filler predicate's local name, e.g. "someValuesFrom"


@dataclass(slots=True)
class GraphIndex:
    """Derived views over a parsed ontology."""

    graph: Graph
    settings: Settings

    # Entity set (Algorithm 1, lines 3-4)
    classes: frozenset[str] = field(default_factory=frozenset)
    individuals: frozenset[str] = field(default_factory=frozenset)
    entities: tuple[str, ...] = ()  # sorted, deterministic (B-ENT-05)
    provenance: tuple[EntityProvenance, ...] = ()

    # Properties
    declared_object_properties: frozenset[str] = frozenset()
    declared_datatype_properties: frozenset[str] = frozenset()
    declared_annotation_properties: frozenset[str] = frozenset()
    object_properties: frozenset[str] = frozenset()

    # Restrictions and hierarchy
    restrictions: tuple[RestrictionEdge, ...] = ()
    hierarchy: tuple[HierarchyEdge, ...] = ()

    annotation_triples: int = 0
    _entity_lookup: frozenset[str] = frozenset()
    _intersections: tuple[tuple[str, str], ...] = ()

    # construction
    @classmethod
    def build(cls, loaded: LoadedOntology, settings: Settings) -> GraphIndex:
        g = loaded.graph
        idx = cls(graph=g, settings=settings)
        idx._build_properties()
        idx._build_entities()
        idx._build_expressions()
        idx._build_hierarchy()
        idx._count_annotations()
        return idx

    @property
    def n(self) -> int:
        """``N = |E|``."""
        return len(self.entities)

    # properties
    def _build_properties(self) -> None:
        g = self.graph
        self.declared_object_properties = frozenset(
            str(s) for s in g.subjects(RDF.type, OWL.ObjectProperty) if isinstance(s, URIRef)
        )
        self.declared_datatype_properties = frozenset(
            str(s) for s in g.subjects(RDF.type, OWL.DatatypeProperty) if isinstance(s, URIRef)
        )
        self.declared_annotation_properties = frozenset(
            str(s) for s in g.subjects(RDF.type, OWL.AnnotationProperty) if isinstance(s, URIRef)
        )

        # [A] P_obj = declared ObjectProperty + predicates used with a
        #     non-literal object, minus annotation and structural predicates.
        used_with_resources: set[str] = set()
        for _s, p, o in g:
            if not isinstance(o, Literal) and isinstance(p, URIRef):
                used_with_resources.add(str(p))

        excluded = set(self.settings.predicates.connection_excluded)
        excluded |= self.declared_annotation_properties  # [A]
        excluded |= self.declared_datatype_properties
        self.object_properties = frozenset(
            (self.declared_object_properties | used_with_resources) - excluded
        )

    # entity set
    def _build_entities(self) -> None:
        g = self.graph
        cfg = self.settings.entities
        builtins = self.settings.predicates.builtin_iris

        reasons: dict[str, set[str]] = defaultdict(set)
        excluded: dict[str, set[str]] = defaultdict(set)
        classes: set[str] = set()

        def admit_class(node: Node, reason: str) -> None:
            if isinstance(node, BNode):
                if cfg.include_blank_nodes:
                    classes.add(str(node))
                    reasons[str(node)].add(reason)
                else:
                    excluded[str(node)].add("blank node excluded (B-ENT-01)")
                return
            if not isinstance(node, URIRef):
                return
            iri = str(node)
            if cfg.exclude_builtins and iri in builtins:
                excluded[iri].add("built-in vocabulary excluded (B-GEN-05)")
                return
            classes.add(iri)
            reasons[iri].add(reason)

        # [A] owl:Class, rdfs:Class, skos:Concept
        for rdf_class, reason in (
            (OWL.Class, "rdf:type owl:Class"),
            (RDFS.Class, "rdf:type rdfs:Class"),
        ):
            for s in g.subjects(RDF.type, rdf_class):
                admit_class(s, reason)
        if cfg.include_skos_concepts:
            for s in g.subjects(RDF.type, SKOS.Concept):
                admit_class(s, "rdf:type skos:Concept")

        # [A] named endpoints of rdfs:subClassOf
        if cfg.include_subclassof_endpoints:
            for s, o in g.subject_objects(RDFS.subClassOf):
                admit_class(s, "subject of rdfs:subClassOf")
                admit_class(o, "object of rdfs:subClassOf")

        # [A] I = individuals typed by a class in C
        individuals: set[str] = set()
        for iri in classes:
            for s in g.subjects(RDF.type, URIRef(iri)):
                if isinstance(s, BNode) and not cfg.include_blank_nodes:
                    excluded[str(s)].add("blank node excluded (B-ENT-01)")
                    continue
                if not isinstance(s, (URIRef, BNode)):
                    continue
                individuals.add(str(s))
                reasons[str(s)].add(f"rdf:type <{iri}>")

        if cfg.require_class_typed_individuals:
            for s in g.subjects(RDF.type, OWL.NamedIndividual):
                iri = str(s)
                if iri not in individuals and iri not in classes:
                    excluded[iri].add("owl:NamedIndividual only, no class in C as type (B-ENT-02)")
        else:  # pragma: no cover - non-baseline path
            for s in g.subjects(RDF.type, OWL.NamedIndividual):
                individuals.add(str(s))
                reasons[str(s)].add("rdf:type owl:NamedIndividual")

        if not cfg.include_deprecated:  # pragma: no cover - non-baseline path
            for s in g.subjects(OWL.deprecated, Literal(True)):
                iri = str(s)
                classes.discard(iri)
                individuals.discard(iri)
                reasons.pop(iri, None)
                excluded[iri].add("owl:deprecated true (B-GEN-04)")

        self.classes = frozenset(classes)
        self.individuals = frozenset(individuals)
        # E = C ∪ I, set union: a punned resource appears once (B-ENT-03).
        self.entities = tuple(sorted(classes | individuals))
        self._entity_lookup = frozenset(self.entities)

        prov: list[EntityProvenance] = []
        for iri in self.entities:
            in_c, in_i = iri in classes, iri in individuals
            kind: TypingLiteral["class", "individual", "both"] = (
                "both" if in_c and in_i else ("class" if in_c else "individual")
            )
            prov.append(
                EntityProvenance(
                    iri=iri, kind=kind, included=True, reasons=tuple(sorted(reasons[iri]))
                )
            )
        for iri, why in sorted(excluded.items()):
            if iri in self._entity_lookup:
                continue
            prov.append(
                EntityProvenance(iri=iri, kind="class", included=False, reasons=tuple(sorted(why)))
            )
        self.provenance = tuple(prov)

    def is_entity(self, iri: str) -> bool:
        return iri in self._entity_lookup

    # restrictions
    def _class_expressions(self, owner: URIRef) -> Iterable[Node]:
        """Class expression nodes reachable from a named class.

        Follows ``rdfs:subClassOf`` / ``owl:equivalentClass`` and descends
        through ``owl:intersectionOf`` / ``owl:unionOf`` RDF collections.
        Iterative with a visited set, so nesting and cycles terminate.
        """
        g = self.graph
        stack: list[Node] = []
        for link in _EXPRESSION_LINKS:
            stack.extend(g.objects(owner, link))
        seen: set[Node] = set()
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            yield node
            for ctor in _SET_CONSTRUCTORS:
                for list_node in g.objects(node, ctor):
                    stack.extend(g.items(list_node))

    def _build_expressions(self) -> None:
        """Collect restriction edges and intersection memberships in one walk.

        Both come from the same nested class expressions, so splitting them into
        two methods would traverse every expression twice (spec section 19).
        """
        g = self.graph
        fillers = tuple(URIRef(f) for f in self.settings.predicates.restriction_filler_iris)
        want_intersection = self.settings.predicates.use_intersection_of
        edges: set[RestrictionEdge] = set()
        intersections: set[tuple[str, str]] = set()  # (member, owner)

        for owner in self.entities:
            node = URIRef(owner)
            for expr in self._class_expressions(node):
                if want_intersection:
                    for list_node in g.objects(expr, OWL.intersectionOf):
                        for member in g.items(list_node):
                            if isinstance(member, URIRef):
                                intersections.add((str(member), owner))
                if (expr, RDF.type, OWL.Restriction) not in g:
                    continue
                prop = g.value(expr, OWL.onProperty)
                if not isinstance(prop, URIRef):
                    continue
                for filler_pred in fillers:
                    for filler in g.objects(expr, filler_pred):
                        # One edge per (owner, property, filler) (B-CONN-05).
                        edges.add(
                            RestrictionEdge(
                                owner=owner,
                                prop=str(prop),
                                filler=str(filler),
                                filler_is_literal=isinstance(filler, Literal),
                                kind=local_name(str(filler_pred)),
                            )
                        )
        self.restrictions = tuple(sorted(edges, key=lambda e: (e.owner, e.prop, e.filler)))
        self._intersections = tuple(sorted(intersections))

    # hierarchy
    def _build_hierarchy(self) -> None:
        g = self.graph
        cfg = self.settings
        edges: set[HierarchyEdge] = set()

        def add(parent: Node, child: Node, prov: str) -> None:
            p, c = str(parent), str(child)
            if p == c:  # [A] self-edges removed
                return
            if not (self.is_entity(p) and self.is_entity(c)):
                return
            edges.add(HierarchyEdge(parent=p, child=c, provenance=prov))  # type: ignore[arg-type]

        # [A] rdfs:subClassOf
        for pred in cfg.predicates.hierarchy_direct_iris:
            for child, parent in g.subject_objects(URIRef(pred)):
                add(parent, child, "subclass")

        if cfg.hierarchy.include_heuristic_edges:
            # [A] restriction fillers as parents - heuristic (B-HIER-03)
            filler_kinds = {local_name(f) for f in cfg.predicates.hierarchy_filler_iris}
            for edge in self.restrictions:
                if edge.kind in filler_kinds and not edge.filler_is_literal:
                    add(URIRef(edge.filler), URIRef(edge.owner), "restriction")

            # [A] owl:equivalentClass between named classes (B-HIER-07)
            if cfg.predicates.use_equivalent_class:
                for a, b in g.subject_objects(OWL.equivalentClass):
                    if isinstance(a, URIRef) and isinstance(b, URIRef):
                        add(a, b, "equivalent_class")
                        add(b, a, "equivalent_class")

            # [A] owl:intersectionOf components as parents
            for member, owner in self._intersections:
                add(URIRef(member), URIRef(owner), "intersection")

        self.hierarchy = tuple(sorted(edges, key=lambda e: (e.parent, e.child, e.provenance)))

    # annotations
    def _count_annotations(self) -> None:
        described = set(self.settings.predicates.described_iris)
        described |= self.declared_annotation_properties
        total = 0
        for p in described:
            total += sum(1 for _ in self.graph.triples((None, URIRef(p), None)))
        self.annotation_triples = total

    # annotation access
    def _literal_values(self, subject: URIRef, predicate: URIRef) -> list[Literal]:
        """Literal objects of ``predicate``, resolving SKOS-XL label resources."""
        out: list[Literal] = []
        xl = self.settings.predicates.xl_label_iris
        resolve_xl = self.settings.well_described.resolve_skosxl_literal_form
        is_xl = str(predicate) in xl
        for obj in self.graph.objects(subject, predicate):
            if isinstance(obj, Literal):
                out.append(obj)
            elif is_xl and resolve_xl:
                # [A] SKOS-XL: the text lives on skosxl:literalForm.
                for form in self.graph.objects(obj, SKOSXL_LITERAL_FORM):
                    if isinstance(form, Literal):
                        out.append(form)
        return out

    def described_predicates_by_entity(self) -> dict[str, tuple[str, ...]]:
        """Qualifying descriptive predicates for every entity (Metric 1).

        Iterates the annotation triples - one index lookup per predicate -
        instead of probing every predicate on every entity, which would be
        ``O(|E| x |P_desc|)`` lookups. Spec section 19: no repeated full scans.
        """
        cfg = self.settings.well_described
        candidates = list(self.settings.predicates.described_iris)
        if cfg.include_declared_annotation_properties:  # [A]
            candidates += sorted(self.declared_annotation_properties)

        xl = self.settings.predicates.xl_label_iris
        resolve_xl = cfg.resolve_skosxl_literal_form
        found: dict[str, list[str]] = {}
        for pred in dict.fromkeys(candidates):
            p = URIRef(pred)
            is_xl = pred in xl
            for subject, obj in self.graph.subject_objects(p):
                iri = str(subject)
                if not self.is_entity(iri):
                    continue
                if found.get(iri) and found[iri][-1] == pred:
                    continue  # already recorded for this predicate
                if cfg.require_literal_object:
                    if isinstance(obj, Literal):
                        if cfg.require_non_empty_literal and not str(obj).strip():
                            continue  # B-DESC-02
                    elif is_xl and resolve_xl:
                        # [A] SKOS-XL: the text lives on skosxl:literalForm.
                        forms = [
                            f
                            for f in self.graph.objects(obj, SKOSXL_LITERAL_FORM)
                            if isinstance(f, Literal)
                            and (not cfg.require_non_empty_literal or str(f).strip())
                        ]
                        if not forms:
                            continue
                    else:
                        continue  # B-DESC-03
                found.setdefault(iri, []).append(pred)

        order = {p: i for i, p in enumerate(dict.fromkeys(candidates))}
        return {
            iri: tuple(sorted(dict.fromkeys(preds), key=lambda x: order[x]))
            for iri, preds in found.items()
        }

    # label / definition (Metric 2)
    def _pick_language(self, values: list[Literal]) -> list[Literal]:
        """Language preference, then any tagged literal, then plain (B-DEF-13)."""
        if not values:
            return []
        for lang in self.settings.well_defined.languages:
            hit = [v for v in values if (v.language or "").lower().startswith(lang)]
            if hit:
                return hit
        plain = [v for v in values if not v.language]
        return plain or values

    def preferred_label(self, iri: str) -> str | None:
        """[A] skos:prefLabel, then rdfs:label, then the configured fallback."""
        subject = URIRef(iri)
        for pred in self.settings.predicates.label_iris:
            values = [v for v in self._literal_values(subject, URIRef(pred)) if str(v).strip()]
            chosen = self._pick_language(values)
            if chosen:
                return str(sorted(chosen, key=str)[0])  # deterministic
        if self.settings.well_defined.label_fallback == "local_name":
            return local_name(iri)  # B-DEF-01
        return None

    def definition_text(self, iri: str) -> str:
        """[A] Concatenated definition text. Order is fixed by B-DEF-03."""
        subject = URIRef(iri)
        parts: list[str] = []
        for pred in self.settings.predicates.definition_iris:
            values = [v for v in self._literal_values(subject, URIRef(pred)) if str(v).strip()]
            chosen = self._pick_language(values)
            parts.extend(str(v).strip() for v in sorted(chosen, key=str))
        sep = self.settings.well_defined.definition_separator
        return sep.join(parts)
