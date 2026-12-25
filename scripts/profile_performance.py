#!/usr/bin/env python
"""Per-stage performance profiling (spec section 19).

Generates synthetic ontologies of increasing size and times ingestion,
extraction and each metric separately, so bottlenecks are attributable.

    uv run python scripts/profile_performance.py --sizes 1000 10000 50000
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

from rdflib import OWL, RDF, RDFS, SKOS, Graph, Literal, URIRef

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wiseowl import OntologyEvaluator
from wiseowl.embeddings import EmbeddingBackend

EX = "http://example.org/synthetic#"


class ConstantEmbedder:
    """Isolates graph cost from model cost: embeddings are free and constant."""

    name = "constant"
    revision = None
    pooling = "constant"

    def encode(self, texts: list[str]):
        import numpy as np

        rng = np.random.default_rng(0)
        return rng.standard_normal((len(texts), 768)).astype("float32")


def synthesize(n_classes: int, *, branching: int = 4, properties: int = 8) -> Graph:
    """A broad, deep, annotated, interconnected synthetic ontology."""
    g = Graph()
    props = [URIRef(f"{EX}p{i}") for i in range(properties)]
    for p in props:
        g.add((p, RDF.type, OWL.ObjectProperty))
    for i in range(n_classes):
        c = URIRef(f"{EX}C{i}")
        g.add((c, RDF.type, OWL.Class))
        g.add((c, RDFS.label, Literal(f"Class {i}", lang="en")))
        g.add(
            (
                c,
                SKOS.definition,
                Literal(
                    f"Synthetic class number {i}, defined for performance profiling of the "
                    f"WiseOWL scoring pipeline.",
                    lang="en",
                ),
            )
        )
        if i:
            g.add((c, RDFS.subClassOf, URIRef(f"{EX}C{(i - 1) // branching}")))
        for k in range(3):
            target = URIRef(f"{EX}C{(i * 7 + k * 13 + 1) % n_classes}")
            g.add((c, props[(i + k) % properties], target))
        if i % 10 == 0:
            g.add((URIRef(f"{EX}i{i}"), RDF.type, c))
            g.add((URIRef(f"{EX}i{i}"), RDFS.label, Literal(f"Individual {i}")))
    return g


def peak_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1024 if sys.platform != "darwin" else peak / (1024 * 1024)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[1_000, 10_000, 50_000])
    ap.add_argument("--out", type=Path, default=Path("benchmarks/performance.json"))
    ap.add_argument("--real-bert", action="store_true", help="Use bert-base-uncased.")
    args = ap.parse_args()

    embedder: EmbeddingBackend | None = None if args.real_bert else ConstantEmbedder()
    evaluator = OntologyEvaluator(device="cpu", embedder=embedder)
    rows = []

    for size in args.sizes:
        t0 = time.perf_counter()
        graph = synthesize(size)
        gen_s = time.perf_counter() - t0
        path = Path(f"/tmp/wiseowl_perf_{size}.ttl")
        t0 = time.perf_counter()
        path.write_text(graph.serialize(format="turtle"), encoding="utf-8")
        write_s = time.perf_counter() - t0

        result = evaluator.evaluate(path)
        timings = dict(result.manifest.stage_timings)
        row = {
            "classes": size,
            "triples": result.stats.triples,
            "entities": result.stats.entities,
            "generate_s": round(gen_s, 3),
            "serialize_s": round(write_s, 3),
            **{f"{k}_s": round(v, 3) for k, v in timings.items()},
            "total_s": round(result.manifest.duration_s, 3),
            "triples_per_s": round(result.stats.triples / result.manifest.duration_s),
            "peak_rss_mb": round(peak_mb()),
        }
        rows.append(row)
        print(json.dumps(row))
        path.unlink(missing_ok=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "embedder": "bert-base-uncased" if args.real_bert else "constant",
                "device": evaluator.device,
                "platform": sys.platform,
                "rows": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
