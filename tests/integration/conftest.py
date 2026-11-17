"""Integration tests talk to the real database, Qdrant, the LLM and Jev, so they need .env."""

import dataclasses
from pathlib import Path

import pytest
from dotenv import load_dotenv

from cache import qdrant
from config import PipelineConfig, load_config

ENV_FILE = Path(__file__).parents[2] / ".env"


@pytest.fixture(scope="session", autouse=True)
def environment():
    if not ENV_FILE.exists():
        pytest.skip("integration tests need a .env file")
    load_dotenv(ENV_FILE)


@pytest.fixture
def test_pipeline_config() -> PipelineConfig:
    """The real pipeline settings, but with its own Qdrant collection that is removed afterwards."""
    config = dataclasses.replace(load_config().pipeline, qdrant_collection="sql_queries_py_test")
    yield config
    qdrant().delete_collection(config.qdrant_collection)
