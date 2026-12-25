"""Ontology ingestion: format detection, parsing, validation and statistics.

Remote ``owl:imports`` resolution is **off** by default (B-GEN-03). RDFLib does
not follow imports on its own, so a default run touches nothing but the file it
was given.
"""

from __future__ import annotations

import gzip
import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from rdflib import OWL, Graph, URIRef
from rdflib.exceptions import ParserError

from .exceptions import IngestionError, UnsupportedFormatError

log = logging.getLogger(__name__)

__all__ = ["LoadedOntology", "detect_format", "load_graph", "sha256_file", "to_turtle"]

# Serializations RDFLib can parse, keyed by the name we pass to ``Graph.parse``.
_EXTENSION_HINTS = {
    ".ttl": "turtle",
    ".turtle": "turtle",
    ".n3": "n3",
    ".nt": "nt",
    ".ntriples": "nt",
    ".nq": "nquads",
    ".trig": "trig",
    ".jsonld": "json-ld",
    ".json": "json-ld",
    ".rdf": "xml",
    ".xml": "xml",
    ".owx": "xml",
    # .owl deliberately absent: it is a packaging extension, not a syntax.
}

# Syntaxes we recognise but cannot parse without a dedicated converter.
_UNSUPPORTED = {
    "owl-functional": "OWL 2 Functional-Style Syntax",
    "manchester": "OWL 2 Manchester Syntax",
    "obo": "OBO Flat File Format",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _head_bytes(path: Path, size: int = 65536) -> bytes:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as fh:  # type: ignore[operator]
        return fh.read(size)


def detect_format(path: Path) -> str:
    """Determine the serialization from content first, extension second.

    Returns an RDFLib format name. Raises :class:`UnsupportedFormatError` for
    syntaxes we recognise but do not parse.
    """
    try:
        head = _head_bytes(path)
    except OSError as exc:
        raise IngestionError(f"cannot read {path}: {exc}") from exc
    if not head.strip():
        raise IngestionError(f"{path} is empty")

    text = head.decode("utf-8", errors="replace")
    stripped = text.lstrip("﻿ \t\r\n")

    # content sniffing
    if stripped.startswith("<?xml") or "<rdf:RDF" in text or "<owl:Ontology" in text:
        return "xml"
    if stripped.startswith(("{", "[")):
        return "json-ld"
    if re.search(r"^\s*(Prefix\(|Ontology\()", text, re.M):
        raise UnsupportedFormatError(
            f"{path.name} looks like {_UNSUPPORTED['owl-functional']}, which this "
            "reproduction does not parse. Convert it first, e.g. with ROBOT: "
            "`robot convert -i input.owl -o output.ttl`."
        )
    if re.search(r"^\s*(Ontology:|Class:|ObjectProperty:)\s", text, re.M):
        raise UnsupportedFormatError(
            f"{path.name} looks like {_UNSUPPORTED['manchester']}, which this "
            "reproduction does not parse. Convert it to Turtle or RDF/XML first."
        )
    if re.search(r"^\s*\[Term\]\s*$", text, re.M) or stripped.startswith("format-version:"):
        raise UnsupportedFormatError(
            f"{path.name} looks like {_UNSUPPORTED['obo']}. Convert it to OWL first, "
            "e.g. `robot convert -i input.obo -o output.ttl`."
        )
    if re.search(r"^\s*@(prefix|base)\b", text, re.M) or re.search(
        r"^\s*(PREFIX|BASE)\b", text, re.M
    ):
        return "turtle"
    if re.search(r"^\s*(<[^>\s]+>|_:\S+)\s+<[^>\s]+>\s", text, re.M):
        return "nt"

    # extension fallback
    suffixes = [s.lower() for s in path.suffixes if s.lower() != ".gz"]
    for suffix in reversed(suffixes):
        if suffix in _EXTENSION_HINTS:
            log.debug("format for %s taken from extension %s", path.name, suffix)
            return _EXTENSION_HINTS[suffix]

    raise UnsupportedFormatError(
        f"cannot determine the serialization of {path.name}. Supported: RDF/XML, "
        "Turtle, N-Triples, N3, TriG, N-Quads and JSON-LD."
    )


@dataclass(slots=True)
class LoadedOntology:
    """A parsed graph plus the provenance needed to reproduce the parse."""

    graph: Graph
    path: Path
    serialization: str
    sha256: str
    byte_size: int
    namespaces: dict[str, str] = field(default_factory=dict)
    ontology_iri: str | None = None
    version_iri: str | None = None
    imports: tuple[str, ...] = ()
    resolved_imports: tuple[str, ...] = ()
    unresolved_imports: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def triples(self) -> int:
        return len(self.graph)


def _ontology_metadata(graph: Graph) -> tuple[str | None, str | None, tuple[str, ...]]:
    onto = next(graph.subjects(predicate=None, object=OWL.Ontology, unique=True), None)
    if onto is None:
        for s in graph.subjects(None, OWL.Ontology):
            onto = s
            break
    iri = str(onto) if isinstance(onto, URIRef) else None
    version = None
    imports: list[str] = []
    if onto is not None:
        v = graph.value(onto, OWL.versionIRI)
        version = str(v) if v is not None else None
        imports = sorted(str(o) for o in graph.objects(onto, OWL.imports))
    # Imports can also be declared on an ontology node we did not pick.
    for o in graph.objects(None, OWL.imports):
        if str(o) not in imports:
            imports.append(str(o))
    return iri, version, tuple(sorted(imports))


def _resolve_imports(
    loaded: LoadedOntology, cache_dir: Path, *, allow_remote: bool
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Explicit, opt-in import resolution with a local cache.

    Returns (resolved, unresolved, warnings). Remote fetches happen only when
    ``allow_remote`` is true - that is the user's explicit decision, recorded in
    the run manifest.
    """
    resolved: list[str] = []
    unresolved: list[str] = []
    warnings: list[str] = []
    seen: set[str] = set()
    queue = list(loaded.imports)

    cache_dir.mkdir(parents=True, exist_ok=True)
    while queue:
        iri = queue.pop(0)
        if iri in seen:
            continue
        seen.add(iri)
        parsed = urlparse(iri)
        cached = cache_dir / (hashlib.sha256(iri.encode()).hexdigest()[:24] + ".cache")
        try:
            if cached.exists():
                source = cached
            elif parsed.scheme in ("", "file"):
                source = Path(parsed.path or iri)
            elif allow_remote:
                import urllib.request

                with urllib.request.urlopen(iri, timeout=60) as resp:
                    cached.write_bytes(resp.read())
                source = cached
            else:
                unresolved.append(iri)
                warnings.append(f"import not resolved (remote fetch disabled): {iri}")
                continue
            sub = Graph()
            sub.parse(source=str(source), format=detect_format(Path(source)))
            loaded.graph += sub
            resolved.append(iri)
            queue.extend(str(o) for o in sub.objects(None, OWL.imports))
        except Exception as exc:
            unresolved.append(iri)
            warnings.append(f"import failed for {iri}: {exc}")
    return tuple(resolved), tuple(unresolved), tuple(warnings)


def load_graph(
    source: str | Path,
    *,
    follow_imports: bool = False,
    allow_remote_imports: bool = False,
    import_cache: Path | None = None,
    strict: bool = False,
) -> LoadedOntology:
    """Load and parse an ontology file into an RDFLib graph.

    Language tags, typed literals, blank nodes and RDF collections are preserved
    verbatim - RDFLib keeps them, and nothing here rewrites the graph.
    """
    path = Path(source).expanduser()
    if not path.exists():
        raise IngestionError(f"ontology not found: {path}")
    if path.is_dir():
        raise IngestionError(f"{path} is a directory, not an ontology file")

    fmt = detect_format(path)
    graph = Graph()
    try:
        if path.suffix == ".gz":
            with gzip.open(path, "rb") as fh:
                graph.parse(source=fh, format=fmt)  # type: ignore[arg-type]
        else:
            graph.parse(source=str(path), format=fmt)
    except (ParserError, SyntaxError, ValueError) as exc:
        raise IngestionError(f"failed to parse {path.name} as {fmt}: {exc}") from exc

    iri, version, imports = _ontology_metadata(graph)
    loaded = LoadedOntology(
        graph=graph,
        path=path,
        serialization=fmt,
        sha256=sha256_file(path),
        byte_size=path.stat().st_size,
        namespaces={p: str(n) for p, n in graph.namespaces()},
        ontology_iri=iri,
        version_iri=version,
        imports=imports,
    )

    warnings: list[str] = []
    if imports and not follow_imports:
        warnings.append(
            f"{len(imports)} owl:imports declaration(s) were NOT resolved "
            "(follow_imports=false). Scores reflect the single file only."
        )
        loaded.unresolved_imports = imports
    elif imports and follow_imports:
        cache = import_cache or (path.parent / ".wiseowl_import_cache")
        res, unres, warn = _resolve_imports(loaded, cache, allow_remote=allow_remote_imports)
        loaded.resolved_imports, loaded.unresolved_imports = res, unres
        warnings.extend(warn)

    if len(graph) == 0:
        msg = f"{path.name} parsed as {fmt} but contains no triples"
        if strict:
            raise IngestionError(msg)
        warnings.append(msg)

    loaded.warnings = tuple(warnings)
    for w in warnings:
        log.warning("%s", w)
    return loaded


def to_turtle(loaded: LoadedOntology, path: str | Path | None = None) -> str:
    """Serialize to Turtle (Algorithm 1, line 2). Optional; does not affect scoring."""
    text = loaded.graph.serialize(format="turtle")
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text
