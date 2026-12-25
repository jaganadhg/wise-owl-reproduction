"""Embedding backends for Metric 2.

The paper names ``bert-base-uncased`` with batch size 64 and ``max_length`` 128.
It does not state the pooling strategy, so all three candidates are implemented
and ``mean`` is the documented default (B-DEF-04).

The scoring engine depends only on the :class:`EmbeddingBackend` protocol, so
unit tests inject deterministic mock embeddings instead of loading BERT.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Protocol, runtime_checkable

import numpy as np

log = logging.getLogger(__name__)

__all__ = ["BertBackend", "EmbeddingBackend", "resolve_device"]


@runtime_checkable
class EmbeddingBackend(Protocol):
    name: str
    revision: str | None
    pooling: str

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return one row per input text."""
        ...


def _cuda_can_run(torch: Any) -> bool:
    """Whether this torch build actually has kernels for the installed GPU.

    ``torch.cuda.is_available()`` reports only that a driver and a device exist.
    A build without a cubin for the device's compute capability still raises
    ``no kernel image is available for execution on the device`` at the first
    forward pass, which is far too late: the graph has already been parsed.
    Cubins are compatible within a major version and upward in minor, so the
    device can run any built arch with its major and a minor no higher.
    """
    try:
        major, minor = torch.cuda.get_device_capability()
        built = [a[3:] for a in torch.cuda.get_arch_list() if a.startswith("sm_")]
        capability = major * 10 + minor
        return any(
            int(arch) // 10 == major and int(arch) <= capability for arch in built if arch.isdigit()
        )
    except Exception:  # pragma: no cover - probing must never break a CPU run
        return False


def resolve_device(requested: str = "auto") -> str:
    """CPU, CUDA or Apple MPS. ``auto`` prefers CUDA, then MPS, then CPU.

    ``auto`` never returns a device that cannot execute. An explicit request is
    honoured as given, so ``--device cuda`` still surfaces the driver's error.
    """
    if requested != "auto":
        return requested
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a hard dependency
        return "cpu"
    if torch.cuda.is_available() and _cuda_can_run(torch):
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class CrossEncoderBackend:
    """Relevance from a cross-encoder, category C.

    The paper embeds label and definition separately and takes a cosine, so the
    two texts never meet inside the model. A cross-encoder reads them as one
    input, which lets it represent how they relate.

    Measured on Gene Ontology, that does not help. The ms-marco rerankers score
    a definition that restates its label *above* a real definition 99.8% of the
    time, and jina-reranker-v1-tiny-en 73.9%. A reranker is trained to judge
    relevance, and a restatement is maximally relevant to its own label, so the
    extra expressiveness is pointed the wrong way. See ``ZeroShotBackend`` for
    the one backend measured to rank real definitions higher.

    This is deliberately not an ``EmbeddingBackend``: there is no vector to
    return. ``score_pairs`` is the whole interface, and the presence of that
    method is what ``well_defined`` dispatches on.
    """

    def __init__(
        self,
        model_name: str,
        *,
        batch_size: int = 64,
        max_length: int = 256,
        device: str = "auto",
        seed: int = 0,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.manual_seed(seed)
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        self.name = model_name
        self.pooling = None  # no pooling: the head emits the score directly
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = resolve_device(device)
        self._torch = torch
        # Remote code is never trusted: a reranker that only defines its head in
        # its own repo (jina-reranker-v1-tiny-en) cannot be loaded here, because
        # that code imports `transformers.onnx`, removed in transformers 5. Such
        # a model loads as a base checkpoint with a random head, so fail loudly
        # instead of silently scoring with untrained weights.
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            model_name, attn_implementation="eager"
        )
        if self._model.config.architectures and not any(
            "SequenceClassification" in a for a in self._model.config.architectures
        ):
            raise ValueError(
                f"{model_name} is a base checkpoint ({self._model.config.architectures}), "
                "not a trained cross-encoder head; its score would be random"
            )
        self._model.eval()
        self._model.to(self.device)
        self.resolved_revision = getattr(self._model.config, "_commit_hash", None)
        log.info("loaded cross-encoder %s on %s", model_name, self.device)

    def score_pairs(self, left: list[str], right: list[str]) -> np.ndarray:
        """One score per (left, right) pair, in order. Higher means more related."""
        if not left:
            return np.zeros((0,), dtype=np.float64)
        torch = self._torch
        out: list[np.ndarray] = []
        for start in range(0, len(left), self.batch_size):
            stop = start + self.batch_size
            encoded = self._tokenizer(
                left[start:stop],
                right[start:stop],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                logits = self._model(**encoded).logits
            # One logit is the score; two means the relevance class is last.
            column = logits[:, -1] if logits.shape[-1] == 2 else logits[:, 0]
            out.append(column.detach().to("cpu").to(torch.float32).numpy())
        return np.concatenate(out).astype(np.float64)


class OnnxCrossEncoderBackend:
    """Cross-encoder relevance from an exported ONNX graph, category C, CPU.

    Exists because some rerankers only publish a working head in their ONNX
    export. jina-reranker-v1-tiny-en is the case in point: its PyTorch
    checkpoint is a base model whose head lives in repo-local code that imports
    ``transformers.onnx``, removed in transformers 5, so the torch path can only
    produce a random head. The ONNX file carries the trained head directly.

    Runs on CPU. Scores are deterministic and need no GPU, but a large ontology
    is slow: Gene Ontology's 48,340 definitions have not been scored this way.
    """

    def __init__(
        self,
        model_name: str,
        onnx_file: str,
        *,
        batch_size: int = 64,
        max_length: int = 256,
    ) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer

        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        self.name = f"{model_name}:{onnx_file}"
        self.pooling = None
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = "cpu"
        self.resolved_revision = None

        path = hf_hub_download(model_name, onnx_file)
        self._session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self._input_names = {i.name for i in self._session.get_inputs()}
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        log.info("loaded ONNX cross-encoder %s on cpu", self.name)

    def score_pairs(self, left: list[str], right: list[str]) -> np.ndarray:
        """One score per (left, right) pair, in order. Higher means more related."""
        if not left:
            return np.zeros((0,), dtype=np.float64)
        out: list[np.ndarray] = []
        for start in range(0, len(left), self.batch_size):
            stop = start + self.batch_size
            encoded = self._tokenizer(
                left[start:stop],
                right[start:stop],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="np",
            )
            # Exports differ in which inputs they declare; sending one the graph
            # does not name is an error, so pass only what it asks for.
            feed = {
                name: value.astype(np.int64)
                for name, value in encoded.items()
                if name in self._input_names
            }
            logits = self._session.run(["logits"], feed)[0]
            column = logits[:, -1] if logits.shape[-1] == 2 else logits[:, 0]
            out.append(np.asarray(column, dtype=np.float64))
        return np.concatenate(out)


class ZeroShotBackend:
    """Relevance from a zero-shot entailment classifier, category C.

    Every other backend here answers "are these two texts related", and a
    definition that restates its own label is maximally related to it, which is
    the defect this metric most needs to catch. A zero-shot classifier takes the
    question as an argument instead: the definition becomes the premise and a
    fixed hypothesis asks whether it explains anything.

    The hypothesis wording matters as much as the model. A positive claim
    ("gives specific detail") separates restatements from real definitions;
    the negative form ("only restates the name") carries no signal at all, so
    it is not a knob to turn casually.
    """

    #: Measured to separate restatements from real definitions on Gene Ontology
    #: 93.5% of the time with definition length held constant.
    DEFAULT_HYPOTHESIS = "This text gives specific detail about how something works."

    def __init__(
        self,
        model_name: str,
        *,
        hypothesis: str | None = None,
        batch_size: int = 64,
        max_length: int = 256,
        device: str = "auto",
        seed: int = 0,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.manual_seed(seed)
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        self.name = model_name
        self.pooling = None
        self.hypothesis = hypothesis or self.DEFAULT_HYPOTHESIS
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = resolve_device(device)
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self._model.eval()
        self._model.to(self.device)
        self.resolved_revision = getattr(self._model.config, "_commit_hash", None)

        labels = self._model.config.id2label or {}
        entail = [k for k, v in labels.items() if str(v).lower() == "entailment"]
        if not entail:
            raise ValueError(
                f"{model_name} has no 'entailment' label ({list(labels.values())}); "
                "it is not a zero-shot entailment model"
            )
        self._entail_index = entail[0]
        log.info("loaded zero-shot %s on %s", model_name, self.device)

    def score_pairs(self, left: list[str], right: list[str]) -> np.ndarray:
        """P(entailment) that each (label, definition) explains anything."""
        if not left:
            return np.zeros((0,), dtype=np.float64)
        torch = self._torch
        # The term goes in the premise so the model can see what is being
        # defined; without it "restates the name" is unanswerable.
        premises = [
            f"Term: {label}. Definition: {definition}"
            for label, definition in zip(left, right, strict=True)
        ]
        out: list[np.ndarray] = []
        for start in range(0, len(premises), self.batch_size):
            chunk = premises[start : start + self.batch_size]
            encoded = self._tokenizer(
                chunk,
                [self.hypothesis] * len(chunk),
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                probs = torch.softmax(self._model(**encoded).logits, dim=-1)
            column = probs[:, self._entail_index]
            out.append(column.detach().to("cpu").to(torch.float32).numpy())
        return np.concatenate(out).astype(np.float64)


class BertBackend:
    """``bert-base-uncased`` [A], loaded once and reused for every batch."""

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        *,
        revision: str | None = None,
        pooling: str = "mean",
        batch_size: int = 64,
        max_length: int = 128,
        device: str = "auto",
        seed: int = 0,
        cache: bool = True,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        if pooling not in ("mean", "cls", "pooler"):
            raise ValueError(f"unknown pooling strategy: {pooling}")

        torch.manual_seed(seed)
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        self.name = model_name
        self.revision = revision
        self.pooling = pooling
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = resolve_device(device)
        self._torch = torch
        self._cache: dict[str, np.ndarray] | None = {} if cache else None

        kwargs: dict[str, Any] = {"revision": revision} if revision else {}
        self._tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
        self._model = AutoModel.from_pretrained(model_name, **kwargs)
        self._model.eval()  # required: no dropout, deterministic output
        self._model.to(self.device)
        self.resolved_revision = getattr(self._model.config, "_commit_hash", None) or revision
        log.info("loaded %s on %s (pooling=%s)", model_name, self.device, pooling)

    def _pool(self, outputs, mask):  # type: ignore[no-untyped-def]
        if self.pooling == "cls":
            return outputs.last_hidden_state[:, 0, :]
        if self.pooling == "pooler":
            pooled = getattr(outputs, "pooler_output", None)
            if pooled is None:
                raise ValueError(f"{self.name} exposes no pooler_output")
            return pooled
        # Attention-mask-aware mean pooling (B-DEF-04): padding must not dilute.
        hidden = outputs.last_hidden_state
        expanded = mask.unsqueeze(-1).to(hidden.dtype)
        summed = (hidden * expanded).sum(dim=1)
        counts = expanded.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    def _embed(self, texts: list[str]) -> np.ndarray:
        """Run the model over ``texts`` in batches. One row per input."""
        if not texts:
            return np.zeros((0, self._model.config.hidden_size), dtype=np.float32)
        torch = self._torch
        out: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):  # [A] batch size 64
            chunk = texts[start : start + self.batch_size]
            encoded = self._tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=self.max_length,  # [A] 128
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                outputs = self._model(**encoded)
                pooled = self._pool(outputs, encoded["attention_mask"])
            out.append(pooled.detach().to("cpu").to(torch.float32).numpy())
        return np.concatenate(out, axis=0)

    def encode(self, texts: list[str]) -> np.ndarray:
        if self._cache is None or not texts:
            return self._embed(texts)
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        for text, vector in zip(missing, self._embed(missing), strict=True):
            self._cache[text] = vector
        return np.stack([self._cache[t] for t in texts])


#: Anything Well-Defined can take. A cross-encoder is deliberately not an
#: ``EmbeddingBackend``: it returns a pair score, never a vector.
RelevanceBackend = (
    EmbeddingBackend | CrossEncoderBackend | OnnxCrossEncoderBackend | ZeroShotBackend
)
