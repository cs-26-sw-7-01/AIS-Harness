"""The query cache: stored query templates in Qdrant.

Finding a template takes two steps. Qdrant returns stored questions that look similar to the
new one (a coarse filter), and Jev then decides whether one of their templates really fits.
"""

import os
import uuid
import logging

from functools import cache

import httpx
from pydantic import ValidationError
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

import src.core.jev as jev
from src.core.config import PipelineConfig
from src.sql_generation.direct import DirectTemplate
from src.sql_generation.plan import PlanError, QueryPlan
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


def select_cached_template(
    question: str, embedding: list[float], config: PipelineConfig, report: QueryReport
) -> QueryPlan | DirectTemplate | None:
    """The stored template that fits the question, or None."""

    # Get QDrant results from query. points == candidates
    with report.stage("qdrant_search"):
        points = qdrant().query_points(
            config.qdrant_collection,
            query=embedding,
            score_threshold=config.similarity_threshold,
            limit=config.candidate_limit,
            with_payload=True,
        ).points
    report.qdrant_candidates = len(points)
    report.top_similarity = max((point.score for point in points), default=None)
    report.qdrant_hit = len(points) > 0

    # Similar questions often share one template, and Jev should see each template only once.
    templates = {}
    descriptions = {}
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
        shape = template.describe_for_jev(config.jev_template_detail)
        descriptions[candidate_id] = f"Intent: {template.intent}. Query shape and parameter slots: {shape}."

    report.jev_candidates = len(descriptions)
    if not descriptions:
        logger.info("Found no templates for '%s'", question)
        return None

    logger.info("Found %s templates for '%s': %s", len(descriptions), question, templates)

    with report.stage("jev"):
        selection = jev.select_candidate(question, descriptions, config.jev_timeout_secs)
        logger.info("JEV selected: %s", selection)
    below_min_confidence = selection.confidence < config.jev_min_confidence
    report.jev = {
        "selected": selection.choice is not None,
        "confidence": selection.confidence,
        "choice_probability": selection.choice_probability,
        "below_min_confidence": below_min_confidence,
        "input_tokens": selection.input_tokens,
        "output_tokens": selection.output_tokens,
    }

    # An uncertain selection is not reused: a wrong template gives a wrong answer without
    # any error, while generating new SQL only costs time.
    if selection.choice is None or below_min_confidence:
        reason = "no template selected" if selection.choice is None else "confidence below threshold"
        logger.info("Not reusing cached template: reason=%s choice=%s confidence=%.2f threshold=%.2f", reason, selection.choice, selection.confidence, config.jev_min_confidence)
        return None
    return templates[selection.choice]


def parse_template(stored: object, sql_generation: str) -> QueryPlan | DirectTemplate | None:
    """A stored template of the kind `sql_generation` selects, or None when it is not usable.

    The cache holds one kind. Templates of the other kind (left from before a config change)
    do not parse and are skipped.
    """
    template_class = DirectTemplate if sql_generation == "direct" else QueryPlan
    try:
        template = template_class.model_validate(stored)
    except (ValidationError, PlanError):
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
