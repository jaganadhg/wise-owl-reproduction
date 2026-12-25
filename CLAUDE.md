# CLAUDE.md

Independent reproduction of the WiseOWL ontology evaluation methodology
(arXiv:2604.12025). Treat this as a scientific reproduction with
production-quality engineering, not a toy.

## Non-negotiables

1. **Never invent paper content.** If the paper does not state something, it is
   a reproduction assumption with an ID in `docs/reproduction_assumptions.md`.
   Never write or say "the paper specifies X" unless it does. Category markers:
   `[A]` paper-specified, `B-*` assumption, category C experimental.
2. **Never tune to Table I.** Published scores live only in
   `src/wiseowl/benchmarking.py::PUBLISHED` and `benchmarks/table_i.csv`, and no
   scoring code may read them. Never tune a parameter per ontology. Never claim
   numerical reproduction because the code merely ran.
3. **Never substitute a zero for a failure.** An uncomputable metric is
   `MetricStatus.UNAVAILABLE` with a reason, and `overall_score` becomes `None`.
4. **Never overclaim.** The scores say nothing about logical consistency,
   factual correctness, or business fitness. `models.DISCLAIMER` must survive in
   every report path.
5. **Experimental extensions never touch the baseline.** They go in
   `configs/experimental.yaml`; `Settings.is_paper_faithful` must go false.

## Commands

```bash
make check                     # lint + typecheck + fast tests  (run before claiming done)
make test                      # fast tests only
make test-slow                 # real bert-base-uncased
make perf                      # per-stage profile
uv run wiseowl evaluate <file> --device cpu
```

Dependencies are managed with **uv** only. `uv add` / `uv add --dev`; never pip.

## Architecture

The scoring engine is UI-free. `OntologyEvaluator` is the single entry point for
the Python API, the CLI and Streamlit. There is no second code path.

```
ingestion.py    format sniffing (content first, extension second), parsing, provenance
extraction.py   GraphIndex: entity set, P_obj, restrictions, hierarchy edges (built ONCE)
graphs.py       iterative SCC / longest path / components; no paper content
metrics/*.py    one file per paper subsection; each takes (GraphIndex, Settings)
evaluator.py    orchestration, timings, run manifest
reporting.py    Markdown/CSV/JSON, recommendations, Plotly donut
benchmarking.py Table I comparison
```

`GraphIndex` is shared by all four metrics. **No metric may rescan the graph per
entity.** RDFLib's store is already SPO/POS/OSP indexed, so use
`predicate_objects` / `subject_predicates` / `subject_objects` rather than
building a parallel index or iterating all triples.

Two performance traps already fixed, do not reintroduce:
- probing every descriptive predicate on every entity (use
  `GraphIndex.described_predicates_by_entity()`)
- `list.index()` inside a per-entity loop (quadratic)

## Conventions

- Graph traversal is **iterative** and lives in `graphs.py`, not in a metric.
  Deep hierarchies must not hit the recursion limit; there is a 20,000-node
  chain test.
- `models.py` is data only. Every output format (Markdown, CSV, JSON) lives in
  `reporting.py`, so the dependency runs one way.
- Entity ordering is sorted by IRI, always. Scores must be invariant to triple
  order, duplicate triples and re-serialization. Property tests enforce this.
- Depth is in **edges** (root = 0) per B-HIER-01. `S_hier` rounds **half-up**
  per B-HIER-06. These are assumptions, not the paper's words.
- Predicate IRIs belong in `configs/predicates.yaml` with a `paper:` flag, never
  hardcoded in a metric.
- Full float precision internally; two decimals only at presentation. `S_hier`
  is the one score rounded inside the computation, because the paper's formula
  requires it.

## Testing

TDD for anything touching a formula: the hand-calculated value goes in
`tests/regression/test_table_math.py` first. Keep real-BERT tests behind
`@pytest.mark.slow`. Unit tests inject `MockEmbedder` from `tests/conftest.py`
rather than loading a model.

Scoring modules are at 93–100% coverage; do not regress them.

## Documents to keep current

`docs/traceability_matrix.md` maps every paper requirement to its
implementation and test. Update the row when you change either. Discrepancies
and ablations go in `reports/reproduction_gap_analysis.md` with observation,
hypothesis, experiment, result, interpretation and remaining uncertainty.
