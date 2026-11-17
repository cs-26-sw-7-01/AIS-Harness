"""The query cache: stored query templates in Qdrant.

Finding a template takes two steps. Qdrant returns stored questions that look similar to the
new one (a coarse filter), and Jev then decides whether one of their templates really fits.
"""

import os
import uuid
from functools import cache

import httpx
from pydantic import ValidationError
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

import jev
from config import PipelineConfig
from plan import OPERATORS, QueryPlan
from report import QueryReport

# The embedding service returns vectors of this length.
VECTOR_SIZE = 384


def embed(text: str) -> list[float]:
    """Turns text into a vector. Texts with a similar meaning get vectors that are close."""
    response = httpx.post(os.environ["EMBED_URL"], json={"texts": [text]}, timeout=30)
    response.raise_for_status()
    return response.json()["embeddings"][0]


@cache
def qdrant() -> QdrantClient:
    """One client for the whole process, created on first use."""
    return QdrantClient(url=os.environ["QDRANT_URL"], api_key=os.environ["QDRANT_API_KEY"])


def ensure_collection(name: str, erase: bool = False) -> None:
    """Creates the collection if it is missing. With `erase`, it is emptied first."""
    exists = qdrant().collection_exists(name)
    if exists and erase:
        qdrant().delete_collection(name)
    if not exists or erase:
        qdrant().create_collection(name, vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE))


def select_cached_template(
    question: str, embedding: list[float], config: PipelineConfig, report: QueryReport
) -> QueryPlan | None:
    """The stored template that fits the question, or None."""
    with report.stage("qdrant_search"):
        points = qdrant().query_points(
            config.qdrant_collection,
            query=embedding,
            score_threshold=config.similarity_threshold,
            limit=config.candidate_limit,
            with_payload=True,
        ).points
    report.top_similarity = max((point.score for point in points), default=None)

    # Similar questions often share one template, and Jev should see each template only once.
    templates = {}
    descriptions = {}
    seen = set()
    for index, point in enumerate(points):
        try:
            template = QueryPlan.model_validate(point.payload["query_template"])
        except (ValidationError, KeyError, TypeError):
            continue  # not a usable template
        key = template.model_dump_json()
        if not template.intent.strip() or key in seen:
            continue
        seen.add(key)
        candidate_id = f"template_{index}"
        templates[candidate_id] = template
        shape = describe_template(template, config.jev_template_detail)
        descriptions[candidate_id] = f"Intent: {template.intent}. Query shape and parameter slots: {shape}."

    report.jev_candidates = len(descriptions)
    if not descriptions:
        return None

    with report.stage("jev"):
        chosen = jev.select_candidate(question, descriptions, config.jev_timeout_secs)
    return templates[chosen] if chosen else None


def describe_template(plan: QueryPlan, detail: str) -> str:
    """How a candidate template is described to Jev, see `jev_template_detail` in config.toml."""
    columns = ", ".join(plan.select) or "*"
    if detail == "select_only":
        return f"Select {columns}"

    extractors = {parameter.name: parameter.extractor for parameter in plan.parameters}
    filters = []
    for filter in plan.filters:
        if filter.parameter is not None:
            constraint = f"{extractors.get(filter.parameter, 'missing')} parameter"
        else:
            constraint = f"literal {filter.value}"
        filters.append(f"{filter.field} {OPERATORS[filter.operator]} ({constraint})")

    order = f"{plan.order_by.field} {plan.order_by.direction}" if plan.order_by else "none"
    return (
        f"Select {columns}; filters: [{', '.join(filters)}]; count: {plan.count}; "
        f"all: {plan.all}; order: {order}; limit: {plan.effective_limit() or 'none'}"
    )


def store_template(
    question: str, corrected_question: str, embedding: list[float],
    plan: QueryPlan, config: PipelineConfig, report: QueryReport,
) -> None:
    """Saves a new template, indexed by the corrected wording of the question."""
    if corrected_question != question:
        with report.stage("store_embed"):
            embedding = embed(corrected_question)

    template = plan.reusable_template()
    payload = {
        "question": corrected_question,
        "intent": template.intent,
        "query_template": template.model_dump(exclude_none=True),
    }
    with report.stage("store_insert"):
        point = PointStruct(id=str(uuid.uuid4()), vector=embedding, payload=payload)
        qdrant().upsert(config.qdrant_collection, points=[point], wait=True)
