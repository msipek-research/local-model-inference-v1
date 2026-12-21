import json
import logging
from collections.abc import Callable, Mapping
from functools import cache
from math import fsum, hypot, isfinite
from urllib.request import Request, urlopen


Similarity = Callable[[Mapping[str, object], Mapping[str, object]], float]


def node_similarity(
    predicted: Mapping[str, object], reference: Mapping[str, object], label_similarity: Similarity,
) -> float:
    """Require equal UML node types before comparing their labels."""
    if predicted.get("type") != reference.get("type"):
        return -1.0
    return label_similarity(predicted, reference)


def exact_label_similarity(
    predicted: Mapping[str, object], reference: Mapping[str, object]
) -> float:
    """Compare node or edge labels exactly. Two unlabeled elements match."""
    return float(predicted.get("label") == reference.get("label"))


def embedding_label_similarity(
    ollama_endpoint: str, model: str, *, logger: logging.Logger | None = None
) -> Similarity:
    """Build a cosine metric that fetches each distinct label vector on demand."""
    endpoint = ollama_endpoint.rstrip("/")
    if not endpoint.endswith("/api"):
        endpoint += "/api"
    logger = logger if logger is not None else logging.getLogger(__name__)

    @cache
    def unit_embedding(label: str) -> tuple[float, ...]:
        request = Request(
            f"{endpoint}/embed",
            data=json.dumps({"model": model, "input": label}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        logger.info("Ollama embedding request (%s)\n%s", model, label)
        with urlopen(request, timeout=60) as response:
            payload = json.load(response)
        logger.info("Ollama embedding output\n%s", payload)

        embeddings = payload.get("embeddings") if isinstance(payload, dict) else None
        if not isinstance(embeddings, list) or len(embeddings) != 1:
            raise ValueError("Expected one embedding from Ollama")
        vector = embeddings[0]
        if not isinstance(vector, list) or any(type(value) not in (float, int) for value in vector):
            raise ValueError("Expected a numeric embedding from Ollama")
        norm = hypot(*vector)
        if not norm or not isfinite(norm):
            raise ValueError("Expected a finite, nonzero embedding from Ollama")
        return tuple(value / norm for value in vector)

    def similarity(predicted: Mapping[str, object], reference: Mapping[str, object]) -> float:
        left, right = predicted.get("label"), reference.get("label")
        if left == right:
            return 1.0
        if not isinstance(left, str) or not isinstance(right, str) or not left or not right:
            return 0.0
        a, b = unit_embedding(left), unit_embedding(right)
        cosine = fsum(x * y for x, y in zip(a, b, strict=True))
        return max(-1.0, min(1.0, cosine))

    return similarity
