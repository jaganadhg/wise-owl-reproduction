"""Score the Ontobricks ontologies and write a standalone report.

These are not paper ontologies. No published WiseOWL score exists for any of
them, so nothing here can confirm or refute Table I, and none of it belongs in
`reports/reproduction_gap_analysis.md`. What it does test is whether the metrics
behave sensibly on real artifacts built under conventions none of the paper's
six use, in particular OMG Commons annotation predicates (FIBO) and SKOS-only
vocabularies (CDISC).

Usage:
    uv run python scripts/score_ontobricks.py
    uv run python scripts/score_ontobricks.py --device cpu
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

from wiseowl import OntologyEvaluator
from wiseowl.exceptions import WiseOwlError
from wiseowl.models import DISCLAIMER

log = logging.getLogger("score_ontobricks")


FINDINGS = """
## Findings

Four observations, each checked against the artifacts rather than inferred from
the scores. None of them is a defect in the four formulas. All four are
properties of the methodology that the paper's six ontologies do not expose.

### O-1: CDISC hides its labels and definitions behind its own predicates

`cdisc_sdtmig_3_1_3_with_schemas` holds 1,282 typed subjects. Of those, 73 carry
`rdfs:label` and 71 carry `skos:definition`. The actual names and descriptions
are in `mms:dataElementLabel` (818 uses) and `mms:dataElementDescription` (791),
which the paper's annotation and definition lists do not contain. Describe
lands at 0.22 and Define at 0.15 on a standard that is in fact fully documented.

Connection on the same file is 9.13, because `mms:` and `cdiscs:` object
properties interlink the entities densely. A reader looking only at the overall
4.37 would conclude CDISC is mediocre. It is well documented in a vocabulary the
metric cannot see.

This is the paper's own first stated limitation, fixed thresholds and lists,
showing up as a measurement artifact. **The predicates were deliberately not
added to `configs/predicates.yaml`.** Adding a family-specific predicate for
every ontology that scores badly is unfalsifiable, and the paper's annotation
categories do not cover `mms:dataElementLabel` by any reading.

### O-2: IOF definitions are invisible for the same reason

`iof_core` carries 177 `rdfs:label` and 177 `iof-av:naturalLanguageDefinition`
annotations, a definition for every labelled term. Describe is 9.01 and Define
is **0.00**, on all three IOF content files. `iof_annotation_vocabulary` scores
Define 6.70 only because it is the file that declares those predicates and
documents them conventionally.

A Define of exactly 0.00 beside a Describe of 9.01 is the signature of this
failure: every entity is annotated, no entity has recognized definition text.

### O-3: Scoring a module subset collapses Connection

The six FIBO domain rows score Connection 2.36 to 2.82. The merged production
FIBO scores 8.04. Same ontology, same conventions, same predicates.

Connection components for FND alone against the full merge:

| Unit | Coverage | Diversity | Richness | Connected entities |
|---|---|---|---|---|
| FND merged with its 15 modules | 0.298 | 0.107 | 0.123 | 86 of 289 |
| Production quickstart | 0.917 | 0.549 | 0.531 | 14,382 of 15,693 |

Only 30 percent of entities in a domain subset take part in any relationship,
because their relationship targets sit in modules the subset does not load.
Coverage carries 70 percent of Connection, so the score tracks how much of the
ontology was loaded rather than how well it is connected.

This matters for Ontobricks specifically: its FIBO import is per domain, so a
user scoring what Ontobricks loads sees roughly 2.5 where the full artifact
scores 8.04. Scores are not comparable across differently scoped loads of the
same ontology.

### O-4: Eight CDISC standards have an empty entity set when scored alone

Reported as unavailable above rather than as a zero. The std files declare no
`owl:Class`. Every subject is typed against a `cdiscs:` class defined in
`std/schema`, reached by `owl:imports`, and imports are unresolved by B-GEN-03.
With no class declarations, C is empty and nothing is admitted to I, so N is 0
and all four metrics are correctly unavailable.

Merging the three schema files restores the entity set, which is what
`CdiscImportService` does, so both rows are kept: the `_with_schemas` rows are
the realistic unit, and the bare rows document what happens to a modular
ontology scored one file at a time.

### What this says about Well-Defined's floor

Define reads 0.00 on three IOF files and under 0.35 on five CDISC files. In
every one of those cases the ontology does carry definitions. A score of 0.00 on
this metric means "no text behind a predicate I recognize," not "no definition."
The metric has no way to distinguish an undocumented ontology from one
documented in an unfamiliar vocabulary, and nothing in the output warns a reader
which of the two they are looking at.
"""


METRICS = ("well_described", "well_defined", "connection", "hierarchical_breadth")
TITLES = {
    "well_described": "Describe",
    "well_defined": "Define",
    "connection": "Conn",
    "hierarchical_breadth": "Hier",
}
FAMILY_ORDER = ("FIBO", "CDISC", "IOF", "FHIR")


def score_one(evaluator: OntologyEvaluator, entry: dict[str, Any]) -> dict[str, Any]:
    path = Path(str(entry["path"]))
    row: dict[str, Any] = {
        "key": entry["key"],
        "family": entry["family"],
        "unit": entry.get("unit"),
        "source_url": entry.get("source_url"),
        "sha256": entry.get("sha256"),
    }
    started = time.perf_counter()
    try:
        result = evaluator.evaluate(path)
    except WiseOwlError as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row
    row["duration_s"] = round(time.perf_counter() - started, 2)
    row["scores"] = {m: result.metrics[m].score for m in METRICS}
    row["unavailable"] = {
        m: result.metrics[m].reason for m in METRICS if result.metrics[m].score is None
    }
    row["overall"] = result.overall_score
    row["stats"] = {
        "triples": result.stats.triples,
        "classes": result.stats.classes,
        "individuals": result.stats.individuals,
        "entities": result.stats.entities,
        "object_properties": result.stats.object_properties,
        "restrictions": result.stats.restrictions,
        "hierarchy_edges": result.stats.hierarchy_edges,
    }
    return row


def cell(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def render(rows: list[dict[str, Any]], device: str) -> str:
    lines = [
        "# Ontobricks ontology scores",
        "",
        "The ontologies Databricks Ontobricks imports, scored with the",
        "`paper_faithful` profile. Ontobricks itself ships no ontology files: it",
        "has four import services that fetch these from upstream, and the",
        "catalogs in `scripts/fetch_ontobricks.py` mirror that source.",
        "",
        "**No published WiseOWL score exists for any ontology below.** These are",
        "not Table I artifacts and these numbers are not a reproduction result.",
        "They test whether the metrics behave sensibly on modelling conventions",
        "the paper's six ontologies do not use.",
        "",
        f"Device: `{device}`. FIBO rows are a domain merged with FND, which is what",
        "`FiboImportService._collect_module_paths` does for any selection.",
        "",
        "| Ontology | Family | Triples | N | Describe | Define | Conn | Hier | Overall |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    by_family: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_family.setdefault(str(row["family"]), []).append(row)

    for family in FAMILY_ORDER:
        for row in by_family.get(family, []):
            if "scores" not in row:
                lines.append(
                    f"| `{row['key']}` | {family} | n/a | n/a | n/a | n/a | n/a | n/a | "
                    f"failed: {row.get('error', 'unknown')} |"
                )
                continue
            stats, scores = row["stats"], row["scores"]
            lines.append(
                f"| `{row['key']}` | {family} | {stats['triples']:,} | {stats['entities']:,} | "
                + " | ".join(cell(scores[m]) for m in METRICS)
                + f" | {cell(row['overall'])} |"
            )

    scored = [r for r in rows if "scores" in r]
    lines += [
        "",
        "## Per-metric spread",
        "",
        "| Metric | Min | Median | Max | n scored |",
        "|---|---|---|---|---|",
    ]
    for metric in METRICS:
        values = sorted(r["scores"][metric] for r in scored if r["scores"][metric] is not None)
        if not values:
            lines.append(f"| {TITLES[metric]} | n/a | n/a | n/a | 0 |")
            continue
        median = values[len(values) // 2]
        lines.append(
            f"| {TITLES[metric]} | {values[0]:.2f} | {median:.2f} "
            f"| {values[-1]:.2f} | {len(values)} |"
        )

    unavailable = [(r["key"], m, why) for r in scored for m, why in r["unavailable"].items()]
    if unavailable:
        lines += ["", "## Unavailable metrics", ""]
        lines += [f"- `{key}` {TITLES[m]}: {why}" for key, m, why in unavailable]

    lines += ["", FINDINGS.strip(), "", "---", "", DISCLAIMER, ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, default=Path("benchmarks/data/ontobricks/index.json"))
    parser.add_argument(
        "--extra",
        type=Path,
        action="append",
        default=[],
        help="Another ontology to score, e.g. the merged FIBO production quickstart.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    entries = [e for e in json.loads(args.index.read_text()) if "error" not in e]
    for extra in args.extra:
        family = next(
            (f for f in FAMILY_ORDER if extra.stem.upper().startswith(f)), extra.stem.upper()
        )
        entries.insert(
            0, {"key": extra.stem, "family": family, "unit": extra.name, "path": str(extra)}
        )

    evaluator = OntologyEvaluator("paper_faithful", device=args.device)
    log.info("device: %s, %d ontologies", evaluator.device, len(entries))

    rows = []
    for position, entry in enumerate(entries, start=1):
        log.info("[%2d/%d] %s", position, len(entries), entry["key"])
        row = score_one(evaluator, entry)
        rows.append(row)
        if "scores" in row:
            log.info("        overall %s in %ss", cell(row["overall"]), row["duration_s"])
        else:
            log.warning("        %s", row["error"])

    args.output.mkdir(parents=True, exist_ok=True)
    payload = {"device": evaluator.device, "profile": "paper_faithful", "rows": rows}
    (args.output / "ontobricks_scores.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    (args.output / "ontobricks_scores.md").write_text(
        render(rows, evaluator.device), encoding="utf-8"
    )
    log.info("wrote %s", args.output / "ontobricks_scores.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
