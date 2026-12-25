#!/usr/bin/env python
"""Controlled ablation experiments (spec section 17).

One variable changes per run; the baseline profile is never mutated. Results
feed reports/reproduction_gap_analysis.md.

    uv run python scripts/ablate.py --ontology goodrelations --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wiseowl import OntologyEvaluator
from wiseowl.benchmarking import BENCHMARKS, PUBLISHED
from wiseowl.evaluator import METRIC_ORDER

#: name -> (assumption id, overrides). Each changes exactly one thing.
ABLATIONS: dict[str, tuple[str, dict]] = {
    "baseline": ("-", {}),
    "depth_in_nodes": ("B-HIER-01", {"hierarchy.depth_unit": "nodes"}),
    "rounding_bankers": ("B-HIER-06", {"hierarchy.rounding": "bankers"}),
    "no_heuristic_hierarchy": ("B-HIER-03", {"hierarchy.include_heuristic_edges": False}),
    "no_restriction_connections": ("B-CONN-06", {"connection.include_restrictions": False}),
    "intra_entity_edges_only": ("B-CONN-04", {"connection.count_external_targets": False}),
    "self_loops_once": ("B-CONN-02", {"connection.count_self_loops_twice": False}),
    "pooling_cls": ("B-DEF-04", {"well_defined.pooling": "cls"}),
    # Category C: the paper names bert-base-uncased, so these are substitutions,
    # not assumption variants. Each uses the pooling its own model card
    # specifies, because pooling is part of how a sentence encoder was trained.
    "model_gte_small": ("C", {"well_defined.model": "thenlper/gte-small"}),
    # Category C: relevance from a cross-encoder instead of two embeddings and a
    # cosine. Reported separately from the paper-faithful Well-Defined.
    "crossenc_minilm_l4": (
        "C",
        {"well_defined.cross_encoder": "cross-encoder/ms-marco-MiniLM-L-4-v2"},
    ),
    # Zero-shot entailment: scores a question, not a similarity. The only
    # relevance backend measured to prefer real definitions over restatements.
    "zeroshot_deberta_xsmall": (
        "C",
        {"well_defined.zero_shot_model": "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33"},
    ),
    # jina's torch checkpoint has no trained head, so it is scored through its
    # ONNX export on CPU. See OnnxCrossEncoderBackend.
    "crossenc_jina_tiny_onnx": (
        "C",
        {
            "well_defined.cross_encoder": "jinaai/jina-reranker-v1-tiny-en",
            "well_defined.cross_encoder_onnx": "onnx/model.onnx",
        },
    ),
    "crossenc_minilm_l6": (
        "C",
        {"well_defined.cross_encoder": "cross-encoder/ms-marco-MiniLM-L-6-v2"},
    ),
    "model_bge_small": (
        "C",
        {"well_defined.model": "BAAI/bge-small-en-v1.5", "well_defined.pooling": "cls"},
    ),
    "pooling_pooler": ("B-DEF-04", {"well_defined.pooling": "pooler"}),
    "sigmoid_raw_cosine": ("B-DEF-05", {"well_defined.normalization": {"kind": "sigmoid"}}),
    "minmax_normalization": ("B-DEF-05", {"well_defined.normalization": {"kind": "minmax"}}),
    "target_length_5": ("B-DEF-08", {"well_defined.adequacy": {"target_length": 5}}),
    "target_length_20": ("B-DEF-08", {"well_defined.adequacy": {"target_length": 20}}),
    "adequacy_weights_60_40": (
        "B-DEF-09",
        {"well_defined.adequacy": {"completeness_weight": 0.6, "quality_weight": 0.4}},
    ),
    "whitespace_tokenizer": ("B-DEF-11", {"well_defined.adequacy": {"tokenizer": "whitespace"}}),
    "no_label_fallback": ("B-DEF-01", {"well_defined.label_fallback": "none"}),
    "all_languages": ("B-DEF-13", {"well_defined.languages": []}),
    "blank_nodes_as_entities": ("B-ENT-01", {"entities.include_blank_nodes": True}),
    "named_individuals_admitted": (
        "B-ENT-02",
        {"entities.require_class_typed_individuals": False},
    ),
    "exclude_deprecated": ("B-GEN-04", {"entities.include_deprecated": False}),
    "include_builtins": ("B-GEN-05", {"entities.exclude_builtins": False}),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ontology", required=True, help="Benchmark key or a file path.")
    ap.add_argument("--data-dir", type=Path, default=Path("benchmarks/data"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--only", nargs="*", help="Run only these ablations.")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.ontology in BENCHMARKS:
        path = args.data_dir / BENCHMARKS[args.ontology].filename
        published = PUBLISHED[args.ontology]
    else:
        path = Path(args.ontology)
        published = {}
    if not path.exists():
        raise SystemExit(f"missing artifact: {path}")

    names = args.only or list(ABLATIONS)
    rows = []
    for name in names:
        assumption, overrides = ABLATIONS[name]
        try:
            evaluator = OntologyEvaluator(device=args.device, overrides=overrides or None)
            result = evaluator.evaluate(path)
            scores = {m: result.metrics[m].score for m in METRIC_ORDER}
            scores["overall"] = result.overall_score
        except Exception as exc:
            scores = {"error": f"{type(exc).__name__}: {exc}"}
        row = {"ablation": name, "assumption": assumption, **scores}
        if published:
            row["delta_vs_published"] = {
                m: (None if scores.get(m) is None else round(abs(scores[m] - published[m]), 3))
                for m in (*METRIC_ORDER, "overall")
                if m in published and not isinstance(scores.get(m), str)
            }
        rows.append(row)
        print(json.dumps(row, default=str))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {"ontology": args.ontology, "published": published, "rows": rows},
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        print(f"written: {args.out}")


if __name__ == "__main__":
    main()
