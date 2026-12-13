"""The query cache: stored query templates in Qdrant.

Qdrant returns stored questions that look similar to the new one; the pipeline sends usable,
unique templates to Jev to decide which, if any, fits.
"""

import os
import uuid
import logging

from functools import cache

import httpx
from pydantic import ValidationError
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.core.config import PipelineConfig
from src.sql_generation.direct import DirectTemplate
from src.sql_generation.plan import QueryPlan
from src.sql_generation.template import TemplateError
from benchmark.report import QueryReport

# The embedding service returns vectors of this length.
VECTOR_SIZE = 384

logger = logging.getLogger(__name__)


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


def find_cached_templates(
    question: str, embedding: list[float], config: PipelineConfig, report: QueryReport
) -> dict[str, QueryPlan | DirectTemplate]:
    """Return unique, usable cached templates for Jev to choose from."""

    # Get QDrant results from query. points == candidates
    with report.stage("qdrant_search"):
        points = qdrant().query_points(
            config.qdrant_collection,
            query=embedding,
            score_threshold=config.qdrant_threshold,
            limit=config.qdrant_candidate_limit,
            with_payload=True,
        ).points
    report.qdrant_candidates = len(points)
    report.qdrant_top_similarity = max((point.score for point in points), default=None)
    report.qdrant_hit = len(points) > 0

    # Similar questions often share one template, so only show each template once.
    templates = {}
    seen = set()
    for index, point in enumerate(points):
        template = parse_template((point.payload or {}).get("query_template"), config.sql_generation)
        if template is None:
            continue
        key = template.reusable_template().model_dump_json()
        if key in seen:
            continue
        seen.add(key)
        candidate_id = f"template_{index}"
        templates[candidate_id] = template

    if not templates:
        logger.info("Found no templates for '%s'", question)
        return {}

    logger.info("Found %s templates for '%s': %s", len(templates), question, templates)
    return templates


def parse_template(stored: object, sql_generation: str) -> QueryPlan | DirectTemplate | None:
    """A stored template of the kind `sql_generation` selects, or None when it is not usable.

    The cache holds one kind. Templates of the other kind (left from before a config change)
    do not parse and are skipped.
    """
    template_class = DirectTemplate if sql_generation == "direct" else QueryPlan
    try:
        template = template_class.model_validate(stored)
    except (ValidationError, TemplateError):
        return None
    if not template.intent.strip():
        return None
    return template


def store_template(
    question: str, corrected_question: str, embedding: list[float],
    template: QueryPlan | DirectTemplate, config: PipelineConfig, report: QueryReport,
) -> None:
    """Saves a new template, indexed by the corrected wording of the question."""
    if corrected_question != question:
        with report.stage("store_embed"):
            embedding = embed(corrected_question)

    # Without the values of this one question, so a later question fills in its own.
    reusable = template.reusable_template()
    payload = {
        "question": corrected_question,
        "intent": reusable.intent,
        "query_template": reusable.model_dump(exclude_none=True),
    }
    with report.stage("store_insert"):
        point = PointStruct(id=str(uuid.uuid4()), vector=embedding, payload=payload)
        qdrant().upsert(config.qdrant_collection, points=[point], wait=True)
        logger.info("Inserted this payload into Qdrant: %s", payload)
