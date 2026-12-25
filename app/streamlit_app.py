"""WiseOWL reproduction - interactive interface (paper Section III).

The scoring engine is independent of this file: the app only calls
``wiseowl.OntologyEvaluator`` and renders what it returns.

Large ontologies are never rendered whole. Tables are paginated and the
hierarchy view explores a bounded subgraph around a chosen root.
"""

from __future__ import annotations

import contextlib
import json
import re
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

from wiseowl import OntologyEvaluator, __version__
from wiseowl.exceptions import WiseOwlError
from wiseowl.models import DISCLAIMER, EvaluationResult
from wiseowl.reporting import (
    donut,
    entities_csv,
    metrics_csv,
    recommendations,
    render_markdown,
    result_json,
    write_run_artifacts,
)

PAGE_SIZE = 50
MAX_HIERARCHY_NODES = 250

#: Saved runs live beside the repository, one directory per ontology. Ignored
#: by git: a run bundle is output, not source.
RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"

st.set_page_config(page_title="WiseOWL Evaluation", page_icon="chart", layout="wide")

METRIC_TITLES = {
    "well_described": "Well-Described",
    "well_defined": "Well-Defined",
    "connection": "Connection",
    "hierarchical_breadth": "Hierarchical Breadth",
}


@st.cache_resource(show_spinner=False)
def get_evaluator(profile: str, device: str) -> OntologyEvaluator:
    """One evaluator per (profile, device): the BERT model loads once."""
    return OntologyEvaluator(profile, device=device)


@st.cache_data(show_spinner=False, max_entries=4)
def run_evaluation(data: bytes, filename: str, profile: str, device: str) -> EvaluationResult:
    """Score one upload. Cached on the bytes: every widget interaction reruns the
    script from the top, and a large ontology takes minutes to score."""

    suffix = "".join(Path(filename).suffixes) or ".ttl"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as fh:
        fh.write(data)
        path = Path(fh.name)
    try:
        return get_evaluator(profile, device).evaluate(path)
    finally:
        path.unlink(missing_ok=True)


def entity_rows(result: EvaluationResult, metric: str) -> pd.DataFrame:
    rows = result.metrics[metric].details.get("entities", [])
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def paginate(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Bounded rendering: never push a whole large ontology to the browser."""
    if df.empty:
        return df
    pages = max(1, (len(df) + PAGE_SIZE - 1) // PAGE_SIZE)
    if pages == 1:
        return df
    page = st.number_input(f"Page (1-{pages}, {len(df)} rows)", 1, pages, 1, key=key, step=1)
    start = (int(page) - 1) * PAGE_SIZE
    return df.iloc[start : start + PAGE_SIZE]


def short(iri: str) -> str:
    for sep in ("#", "/"):
        if sep in iri:
            return iri.rsplit(sep, 1)[-1] or iri
    return iri


def histogram(values, title: str, xaxis: str) -> go.Figure:
    fig = go.Figure(go.Histogram(x=list(values), marker_color="#2E86AB"))
    fig.update_layout(
        title=title,
        xaxis_title=xaxis,
        yaxis_title="entities",
        height=320,
        margin={"l": 10, "r": 10, "t": 48, "b": 40},
        bargap=0.05,
    )
    return fig


def save_run(result: EvaluationResult, settings, stem: str) -> Path:
    """Write a run bundle under ``runs/<ontology>/<timestamp>/``.

    Reuses ``write_run_artifacts`` so a run saved from the app is byte-identical
    to one saved by the CLI; there is no second serialization path.
    """
    # The stem comes from an upload filename, so it is untrusted: strip anything
    # that could walk out of RUNS_DIR.
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", stem).strip("._") or "ontology"
    base = RUNS_DIR / safe / datetime.now().strftime("%Y%m%d-%H%M%S")
    write_run_artifacts(result, base, settings)
    return base


def saved_ontologies() -> list[str]:
    if not RUNS_DIR.is_dir():
        return []
    return sorted(d.name for d in RUNS_DIR.iterdir() if d.is_dir() and any(d.iterdir()))


def run_summary(run_dir: Path) -> tuple[str, str]:
    """(label, profile) for one saved run, read from its own bundle."""
    score, profile = "score unavailable", "unknown profile"
    # A bundle may be partial (interrupted write, hand-edited, older layout);
    # an unreadable file costs that one label, never the whole listing.
    with contextlib.suppress(OSError, ValueError):
        metrics = json.loads((run_dir / "metrics.json").read_text())
        overall = metrics.get("overall_score")
        score = "overall unavailable" if overall is None else f"overall {overall:.2f}"
    with contextlib.suppress(OSError, ValueError, AttributeError):
        profile = yaml.safe_load((run_dir / "config.yaml").read_text()).get("profile", profile)
    return f"{run_dir.name} | {score} | {profile}", profile


def saved_runs_browser() -> None:
    """Browse previously saved runs, grouped by ontology."""
    names = saved_ontologies()
    if not names:
        st.info("No saved runs yet. Score an ontology, then use Export -> Save this run.")
        return

    left, right = st.columns([1, 2])
    ontology = left.selectbox("Ontology", names, key="saved_ontology")
    runs = sorted((RUNS_DIR / ontology).iterdir(), reverse=True)
    runs = [d for d in runs if d.is_dir()]
    if not runs:
        st.warning(f"No run directories under {ontology}.")
        return
    labels = {run_summary(d)[0]: d for d in runs}
    chosen = right.selectbox(f"Run ({len(runs)} saved)", list(labels), key="saved_run")
    run_dir = labels[chosen]

    if (run_dir / "config.yaml").is_file() and run_summary(run_dir)[1] != "paper_faithful":
        st.warning("This run was not paper-faithful: its scores are not comparable to Table I.")

    report = run_dir / "report.md"
    if report.is_file():
        st.markdown(report.read_text())
    else:
        st.warning("This bundle has no report.md.")

    st.divider()
    cols = st.columns(3)
    for i, name in enumerate(
        [
            "report.md",
            "metrics.json",
            "manifest.json",
            "entities.csv",
            "diagnostics.json",
            "config.yaml",
        ]
    ):
        path = run_dir / name
        if path.is_file():
            cols[i % 3].download_button(
                name,
                path.read_bytes(),
                file_name=f"{ontology}_{run_dir.name}_{name}",
                key=f"dl_{run_dir.name}_{name}",
            )
    st.caption(f"Loaded from {run_dir}")
    st.caption(DISCLAIMER)


st.sidebar.title("WiseOWL")
st.sidebar.caption(f"reproduction v{__version__} - arXiv:2604.12025")
profile = st.sidebar.selectbox("Profile", ["paper_faithful", "experimental"])
device = st.sidebar.selectbox("Device", ["auto", "cpu", "cuda", "mps"])
if profile != "paper_faithful":
    st.sidebar.warning("Not paper-faithful: results are not comparable to Table I.")

uploaded = st.sidebar.file_uploader(
    "Ontology", type=["owl", "ttl", "rdf", "xml", "nt", "n3", "jsonld", "json", "trig", "gz"]
)
compare_file = st.sidebar.file_uploader(
    "Second ontology (for Comparison)",
    type=["owl", "ttl", "rdf", "xml", "nt", "n3", "jsonld", "json", "trig", "gz"],
    key="cmp",
)
st.sidebar.divider()
st.sidebar.caption(DISCLAIMER)

if uploaded is None:
    st.title("WiseOWL Ontology Evaluation")
    st.info("Upload an ontology in the sidebar to begin.")
    st.markdown(
        "Scores four internal properties of an RDF/OWL graph on a 0-10 scale: "
        "**Well-Described**, **Well-Defined**, **Connection** and "
        "**Hierarchical Breadth**. This is an independent reimplementation; see "
        "`docs/reproduction_assumptions.md` for the decisions the paper leaves open."
    )
    if saved_ontologies():
        st.divider()
        st.subheader("Saved runs")
        st.caption("Previous evaluations, by ontology. No upload needed to read these.")
        saved_runs_browser()
    st.stop()

try:
    with st.spinner("Parsing and scoring..."):
        result = run_evaluation(uploaded.getvalue(), uploaded.name, profile, device)
except WiseOwlError as exc:
    st.error(f"{type(exc).__name__}: {exc}")
    st.stop()

tabs = st.tabs(
    [
        "Overview",
        "Well-Described",
        "Well-Defined",
        "Connection",
        "Hierarchy",
        "Comparison",
        "Export",
        "Saved runs",
    ]
)


with tabs[0]:
    stats = result.stats
    st.subheader(uploaded.name)
    st.caption(
        f"{stats.ontology_iri or 'no ontology IRI'} | "
        f"version: {stats.version_iri or 'not declared'} | "
        f"serialization: {stats.serialization}"
    )
    cols = st.columns(5)
    cols[0].metric("Triples", f"{stats.triples:,}")
    cols[1].metric("Classes", f"{stats.classes:,}")
    cols[2].metric("Individuals", f"{stats.individuals:,}")
    cols[3].metric("Entities (N)", f"{stats.entities:,}")
    cols[4].metric("Object properties", f"{stats.object_properties:,}")

    st.divider()
    donuts = st.columns(4)
    for col, (key, title) in zip(donuts, METRIC_TITLES.items(), strict=True):
        with col:
            st.plotly_chart(donut(result.metrics[key].score, title), use_container_width=True)
            if result.metrics[key].status.value != "ok":
                st.warning(result.metrics[key].reason)

    overall = result.overall_score
    left, right = st.columns(2)
    left.metric("Overall average", "unavailable" if overall is None else f"{overall:.2f}")
    right.metric("Evaluation duration", f"{result.manifest.duration_s:.2f} s")

    notes = recommendations(result)
    if notes:
        st.subheader("Observations")
        for note in notes:
            st.markdown(f"- {note}")

# Well-Described
with tabs[1]:
    metric = result.metrics["well_described"]
    if metric.score is None:
        st.warning(metric.reason)
    else:
        c = st.columns(3)
        c[0].metric("Score", f"{metric.score:.2f}")
        c[1].metric("Documentation coverage", f"{metric.components['coverage']:.1%}")
        c[2].metric("Missing annotations", f"{metric.details['undocumented_count']:,}")

        dist = metric.details["predicate_coverage"]
        if dist:
            items = list(dist.items())[:25]
            fig = go.Figure(
                go.Bar(
                    x=[v for _k, v in items],
                    y=[short(k) for k, _v in items],
                    orientation="h",
                    marker_color="#2E86AB",
                )
            )
            fig.update_layout(
                title="Descriptive predicate distribution (top 25)",
                height=max(320, 22 * len(items)),
                margin={"l": 10, "r": 10, "t": 48, "b": 40},
                yaxis={"autorange": "reversed"},
            )
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Entity-level evidence")
        df = entity_rows(result, "well_described")
        if not df.empty:
            df["predicates"] = df["predicates"].map(lambda ps: ", ".join(short(p) for p in ps))
            only_missing = st.checkbox("Show only undocumented entities")
            view = df[~df["described"]] if only_missing else df
            st.dataframe(paginate(view, "wd_page"), use_container_width=True, hide_index=True)

# Well-Defined
with tabs[2]:
    metric = result.metrics["well_defined"]
    if metric.score is None:
        st.warning(metric.reason)
    else:
        c = st.columns(4)
        c[0].metric("Score", f"{metric.score:.2f}")
        c[1].metric("Definition coverage", f"{metric.components['definition_coverage']:.1%}")
        c[2].metric("Mean relevance", f"{metric.components['mean_relevance']:.3f}")
        c[3].metric("Mean adequacy", f"{metric.components['mean_adequacy']:.3f}")
        st.caption(
            f"Model `{metric.details['embedding_model']}`, pooling "
            f"`{metric.details['pooling']}`, normalization "
            f"`{metric.details['normalization']['kind']}` over "
            f"{metric.details['normalization_population']} entities."
        )
        if metric.details["zero_variance"]:
            st.info("All cosine similarities are identical; every relevance is 0.5 (B-DEF-07).")

        df = entity_rows(result, "well_defined")
        if not df.empty:
            left, right = st.columns(2)
            rel = df["relevance"].dropna()
            if not rel.empty:
                left.plotly_chart(
                    histogram(rel, "Semantic relevance", "normalized relevance"),
                    use_container_width=True,
                )
            adq = df.loc[df["definition"].notna(), "adequacy"]
            if not adq.empty:
                right.plotly_chart(
                    histogram(adq, "Textual adequacy", "adequacy"), use_container_width=True
                )

            st.subheader("Labels and definitions")
            view_choice = st.radio(
                "View",
                ["All", "Lowest-scoring definitions", "Missing definitions"],
                horizontal=True,
            )
            if view_choice == "Missing definitions":
                view = df[df["definition"].isna()]
            elif view_choice == "Lowest-scoring definitions":
                view = df[df["definition"].notna()].nsmallest(200, "score")
            else:
                view = df
            st.dataframe(
                paginate(
                    view[
                        [
                            "iri",
                            "label",
                            "definition",
                            "cosine",
                            "relevance",
                            "token_count",
                            "meaningful_token_count",
                            "completeness",
                            "adequacy",
                            "score",
                            "flags",
                        ]
                    ],
                    "wdef_page",
                ),
                use_container_width=True,
                hide_index=True,
            )


with tabs[3]:
    metric = result.metrics["connection"]
    if metric.score is None:
        st.warning(metric.reason)
    else:
        c = st.columns(4)
        c[0].metric("Score", f"{metric.score:.2f}")
        c[1].metric("Coverage (70%)", f"{metric.components['coverage']:.3f}")
        c[2].metric("Diversity (20%)", f"{metric.components['diversity']:.3f}")
        c[3].metric("Richness (10%)", f"{metric.components['richness']:.3f}")
        c2 = st.columns(3)
        c2[0].metric("Isolated entities", f"{metric.details['isolated_count']:,}")
        c2[1].metric("Object properties", f"{metric.details['object_property_count']:,}")
        c2[2].metric(
            "From restrictions", f"{metric.details['restriction_derived_relationships']:,}"
        )

        df = entity_rows(result, "connection")
        if not df.empty:
            st.plotly_chart(
                histogram(df["degree"], "Degree distribution", "incoming + outgoing"),
                use_container_width=True,
            )
            dist = metric.details["predicate_distribution"]
            if dist:
                items = list(dist.items())[:25]
                fig = go.Figure(
                    go.Bar(
                        x=[v for _k, v in items],
                        y=[short(k) for k, _v in items],
                        orientation="h",
                        marker_color="#2E86AB",
                    )
                )
                fig.update_layout(
                    title="Object property usage (top 25)",
                    height=max(320, 22 * len(items)),
                    margin={"l": 10, "r": 10, "t": 48, "b": 40},
                    yaxis={"autorange": "reversed"},
                )
                st.plotly_chart(fig, use_container_width=True)

            st.subheader("Relationship statistics")
            only_isolated = st.checkbox("Show only isolated entities")
            view = df[df["degree"] == 0] if only_isolated else df
            st.dataframe(
                paginate(
                    view[["iri", "incoming", "outgoing", "degree", "distinct_predicates"]],
                    "conn_page",
                ),
                use_container_width=True,
                hide_index=True,
            )


with tabs[4]:
    metric = result.metrics["hierarchical_breadth"]
    if metric.score is None:
        st.warning(metric.reason)
    else:
        c = st.columns(4)
        c[0].metric("Score", f"{metric.score:.0f}")
        c[1].metric(
            f"Max depth ({metric.details['depth_unit']})",
            f"{metric.components['max_depth']:.0f}",
        )
        c[2].metric("Mean branching", f"{metric.components['mean_breadth']:.2f}")
        c[3].metric("Cycles", f"{metric.details['cycle_count']:,}")
        c2 = st.columns(4)
        c2[0].metric("Roots", f"{metric.details['root_count']:,}")
        c2[1].metric("Leaves", f"{metric.details['leaf_count']:,}")
        c2[2].metric("Asserted subClassOf edges", f"{metric.details['direct_subclass_edges']:,}")
        c2[3].metric("Heuristic edges", f"{metric.details['heuristic_edges']:,}")
        st.caption(
            "Heuristic edges come from restriction fillers, equivalence and intersection. "
            "They are scoring inputs, not entailed subclass axioms."
        )
        if metric.details["cycle_count"]:
            st.warning(
                f"{metric.details['cycle_count']} subclass cycle(s). They were condensed "
                "before depth was measured (B-HIER-02) and usually indicate a modelling error."
            )

        branching = metric.details["branching_factors"]
        if branching:
            st.plotly_chart(
                histogram(branching.values(), "Branching factor distribution", "direct children"),
                use_container_width=True,
            )

        st.subheader("Bounded hierarchy exploration")
        st.caption(
            f"A spanning tree of at most {MAX_HIERARCHY_NODES} nodes, expanded breadth-first "
            "from the chosen root. Large ontologies are never rendered whole in the browser. "
            "Under multiple inheritance each node is drawn under the first parent that "
            "reaches it."
        )
        adjacency = metric.details.get("adjacency", {})
        roots = list(metric.details["roots"])
        if metric.details.get("adjacency_truncated"):
            st.warning("The hierarchy is too large to export in full; the view is partial.")
        if not roots:
            st.info("No hierarchy roots: every node has a parent (the graph is cyclic).")
        elif not adjacency:
            st.info("No parent nodes to expand.")
        else:
            chosen = st.selectbox("Root", roots, format_func=short)
            view_depth = st.slider("Levels to expand", 1, 8, 3)

            labels: list[str] = [chosen]
            parents_col: list[str] = [""]
            seen = {chosen}
            frontier = [chosen]
            for _level in range(view_depth):
                next_frontier = []
                for node in frontier:
                    for child in adjacency.get(node, ()):
                        if child in seen or len(labels) >= MAX_HIERARCHY_NODES:
                            continue
                        seen.add(child)
                        labels.append(child)
                        parents_col.append(node)
                        next_frontier.append(child)
                frontier = next_frontier
                if len(labels) >= MAX_HIERARCHY_NODES:
                    st.info(f"Truncated at {MAX_HIERARCHY_NODES} nodes.")
                    break

            fig = go.Figure(
                go.Treemap(
                    labels=[short(x) for x in labels],
                    ids=labels,
                    parents=parents_col,
                    hovertext=labels,
                    hoverinfo="text",
                    marker_colorscale="Blues",
                    tiling={"packing": "squarify"},
                )
            )
            fig.update_layout(
                height=520,
                margin={"l": 10, "r": 10, "t": 40, "b": 10},
                title=f"{len(labels)} nodes under {short(chosen)}",
            )
            st.plotly_chart(fig, use_container_width=True)


with tabs[5]:
    if compare_file is None:
        st.info("Upload a second ontology in the sidebar to compare.")
    else:
        try:
            with st.spinner("Scoring the second ontology..."):
                other = run_evaluation(compare_file.getvalue(), compare_file.name, profile, device)
        except WiseOwlError as exc:
            st.error(f"{type(exc).__name__}: {exc}")
            other = None

        if other is not None:
            rows = []
            for key, title in METRIC_TITLES.items():
                a, b = result.metrics[key].score, other.metrics[key].score
                rows.append(
                    {
                        "Metric": title,
                        uploaded.name: None if a is None else round(a, 2),
                        compare_file.name: None if b is None else round(b, 2),
                        "Delta": None if a is None or b is None else round(b - a, 2),
                    }
                )
            oa, ob = result.overall_score, other.overall_score
            rows.append(
                {
                    "Metric": "Overall",
                    uploaded.name: None if oa is None else round(oa, 2),
                    compare_file.name: None if ob is None else round(ob, 2),
                    "Delta": None if oa is None or ob is None else round(ob - oa, 2),
                }
            )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            titles = list(METRIC_TITLES.values())
            fig = go.Figure()
            for name, res in ((uploaded.name, result), (compare_file.name, other)):
                values = [res.metrics[k].score or 0.0 for k in METRIC_TITLES]
                fig.add_trace(
                    go.Scatterpolar(
                        r=[*values, values[0]],
                        theta=[*titles, titles[0]],
                        fill="toself",
                        name=name,
                    )
                )
            fig.update_layout(
                polar={"radialaxis": {"visible": True, "range": [0, 10]}},
                height=460,
                title="Metric comparison",
            )
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Entity-level changes")
            left = entity_rows(result, "well_defined")
            right = entity_rows(other, "well_defined")
            if not left.empty and not right.empty:
                merged = left[["iri", "score"]].merge(
                    right[["iri", "score"]],
                    on="iri",
                    how="outer",
                    suffixes=("_a", "_b"),
                    indicator=True,
                )
                merged["delta"] = merged["score_b"].fillna(0) - merged["score_a"].fillna(0)
                merged["change"] = merged["_merge"].map(
                    {"left_only": "removed", "right_only": "added", "both": "changed"}
                )
                changed = merged[
                    (merged["change"] != "changed") | (merged["delta"].abs() > 1e-9)
                ].drop(columns="_merge")
                st.caption(f"{len(changed)} entities differ in Well-Defined score or presence.")
                st.dataframe(
                    paginate(changed.sort_values("delta"), "cmp_page"),
                    use_container_width=True,
                    hide_index=True,
                )


with tabs[6]:
    st.subheader("Downloads")
    stem = Path(uploaded.name).stem
    c = st.columns(2)
    c[0].download_button(
        "Evaluation report (Markdown)",
        render_markdown(result),
        file_name=f"{stem}_report.md",
        mime="text/markdown",
    )
    c[0].download_button(
        "Scores (JSON)",
        result_json(result),
        file_name=f"{stem}_report.json",
        mime="application/json",
    )
    c[0].download_button(
        "Scores (CSV)",
        metrics_csv(result),
        file_name=f"{stem}_scores.csv",
        mime="text/csv",
    )
    c[1].download_button(
        "Entity-level evidence (CSV)",
        entities_csv(result),
        file_name=f"{stem}_entities.csv",
        mime="text/csv",
    )
    c[1].download_button(
        "Reproduction metadata (JSON)",
        result.manifest.model_dump_json(indent=2),
        file_name=f"{stem}_manifest.json",
        mime="application/json",
    )
    c[1].download_button(
        "Evaluation configuration (YAML)",
        yaml.safe_dump(
            get_evaluator(profile, device).settings.model_dump(mode="json"), sort_keys=True
        ),
        file_name=f"{stem}_config.yaml",
        mime="text/yaml",
    )

    st.divider()
    st.subheader("Save this run")
    st.caption(
        f"Writes the full bundle (report, scores, entity evidence, manifest, config) "
        f"to runs/{re.sub(r'[^A-Za-z0-9_.-]', '_', stem).strip('._') or 'ontology'}/ "
        "so it can be reopened from the Saved runs tab."
    )
    if st.button("Save run to disk"):
        try:
            saved = save_run(result, get_evaluator(profile, device).settings, stem)
            st.success(f"Saved to {saved}")
        except OSError as exc:
            st.error(f"Could not write the run bundle: {exc}")

    st.divider()
    st.subheader("Reproduction metadata")
    st.json(result.manifest.model_dump(mode="json"), expanded=False)
    st.caption(DISCLAIMER)


with tabs[7]:
    st.subheader("Saved runs")
    st.caption("Previous evaluations on this machine, grouped by ontology.")
    saved_runs_browser()
