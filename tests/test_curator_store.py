import importlib
import sqlite3

import numpy as np
import pytest

from agents.curator import normalize_doi, normalize_title, run_curator, strip_trailing_title_star
from coach_service.coach import is_valid_topic
from schemas.source import Source, SourceList, SourceType
import tools.faiss_index as faiss_index_module
import tools.metadata_store as metadata_store_module
from tools.metadata_store import MetadataStore


@pytest.mark.parametrize(
    ("topic", "valid"),
    [
        ("sleep", False),
        ("sleep research", True),
        ("one two three four five six seven eight", True),
        ("one two three four five six seven eight nine", False),
        ("protein research?", False),
    ],
)
def test_is_valid_topic(topic, valid):
    assert is_valid_topic(topic) is valid


@pytest.mark.parametrize(
    ("doi", "normalized"),
    [
        (None, ""),
        ("", ""),
        ("https://doi.org/10.1234/ABC", "10.1234/abc"),
        ("http://doi.org/10.5678/Test", "10.5678/test"),
    ],
)
def test_normalize_doi(doi, normalized):
    assert normalize_doi(doi) == normalized


@pytest.mark.parametrize(
    ("title", "normalized"),
    [
        (None, ""),
        ("", ""),
        ("  Muscle & Protein 2026! ", "muscleprotein2026"),
        ("Effects of Sleep—Recovery", "effectsofsleeprecovery"),
    ],
)
def test_normalize_title(title, normalized):
    assert normalize_title(title) == normalized


class FakeEmbedder:
    def encode(self, texts, is_query=False):
        vectors = np.ones((len(texts), 384), dtype=np.float32)
        if is_query:
            return vectors
        return vectors


class FakeIndex:
    def __init__(self, dimension, path="test.faiss"):
        self.dimension = dimension
        self.index = type("Index", (), {"ntotal": 0})()

    def add(self, vectors):
        self.index.ntotal += len(vectors)

    def remove_positions(self, positions):
        self.index.ntotal = max(0, self.index.ntotal - len(positions))


def source(title, url, doi=None, content=None, year=2024):
    return Source(
        title=title,
        url=url,
        content=content or f"Content for {title}",
        source_type=SourceType.ACADEMIC,
        year=year,
        venue="Test Journal",
        doi=doi,
        citation_count=25,
        pub_types=["Randomized Controlled Trial"],
    )


def test_curator_deduplicates_matching_doi(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("agents.curator.get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr("agents.curator.FaissIndex", FakeIndex)

    sources = SourceList(sources=[
        source("A", "https://one.example/paper", doi="10.1000/test"),
        source("B", "https://two.example/paper", doi="https://doi.org/10.1000/TEST"),
    ])

    assert run_curator(sources, "sleep research") == 1


def test_curator_deduplicates_matching_title(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("agents.curator.get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr("agents.curator.FaissIndex", FakeIndex)

    sources = SourceList(sources=[
        source("Effect of Sleep!", "https://one.example/paper"),
        source("Effect of Sleep", "https://two.example/paper"),
    ])

    assert run_curator(sources, "sleep research") == 1


def test_curator_deduplicates_existing_database_url(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    store = MetadataStore()
    store.insert_chunk("old", "old text", "https://existing.example/paper", "Old", "sleep", 0)

    monkeypatch.setattr("agents.curator.get_embedder", lambda: pytest.fail("Embedder should not be called"))
    monkeypatch.setattr("agents.curator.FaissIndex", lambda dimension: pytest.fail("FAISS should not be called"))

    sources = SourceList(sources=[source("New", "https://existing.example/paper")])
    assert run_curator(sources, "sleep research") == 0


def test_metadata_store_migrates_missing_chunk_columns(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    db_path = tmp_path / "state" / "metadata.db"
    monkeypatch.setenv("METADATA_DB_PATH", str(db_path))
    monkeypatch.setattr(metadata_store_module, "METADATA_DB_PATH", str(db_path))
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, text TEXT, url TEXT, title TEXT, topic TEXT, credibility_score REAL, faiss_position INTEGER)")
    conn.commit()
    conn.close()

    store = MetadataStore()
    columns = {row[1] for row in store.cursor.execute("PRAGMA table_info(chunks)").fetchall()}

    assert {"year", "venue", "doi", "citation_count", "pub_types", "source_type", "score_breakdown"} <= columns


def test_metadata_store_doi_and_title_lookup_normalized(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    db_path = tmp_path / "nested" / "metadata.db"
    monkeypatch.setenv("METADATA_DB_PATH", str(db_path))
    monkeypatch.setattr(metadata_store_module, "METADATA_DB_PATH", str(db_path))

    store = MetadataStore()
    store.insert_chunk(
        "stored", "text", "https://stored.example", "Effects of Sleep!", "sleep",
        0, doi="https://doi.org/10.1234/Test", pub_types=["Review"],
    )

    assert store.doi_exists("10.1234/test") is True
    assert store.title_exists("Effects of Sleep") is True


def test_faiss_index_path_env_var(monkeypatch, tmp_path):
    faiss_path = tmp_path / "nested" / "custom.faiss"
    monkeypatch.setenv("FAISS_INDEX_PATH", str(faiss_path))
    importlib.reload(faiss_index_module)

    index = faiss_index_module.FaissIndex(768)

    assert index.path == str(faiss_path)
    assert faiss_path.parent.is_dir()

    monkeypatch.delenv("FAISS_INDEX_PATH", raising=False)
    importlib.reload(faiss_index_module)


def test_metadata_store_path_env_var(monkeypatch, tmp_path):
    db_path = tmp_path / "nested" / "custom.db"
    monkeypatch.setenv("METADATA_DB_PATH", str(db_path))
    importlib.reload(metadata_store_module)

    store = metadata_store_module.MetadataStore()

    assert store.db_path == str(db_path)
    assert db_path.exists()

    monkeypatch.delenv("METADATA_DB_PATH", raising=False)
    importlib.reload(metadata_store_module)


def test_curator_uses_custom_metadata_store_path(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    db_path = tmp_path / "state" / "custom_metadata.db"
    monkeypatch.setenv("METADATA_DB_PATH", str(db_path))
    monkeypatch.setattr(metadata_store_module, "METADATA_DB_PATH", str(db_path))

    monkeypatch.setattr("agents.curator.get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr("agents.curator.FaissIndex", FakeIndex)

    sources = SourceList(sources=[source("New Study", "https://newstudy.example")])
    assert run_curator(sources, "sleep research") == 1

    store = MetadataStore()
    assert store.db_path == str(db_path)
    assert store.title_exists("New Study") is True


def test_answer_question_returns_clean_extracted_topic(monkeypatch):
    monkeypatch.setattr(
        "coach_service.coach.extract_topic",
        lambda query: "creatine strength trained athletes",
    )
    monkeypatch.setattr("coach_service.coach.retrieve", lambda queries, top_k=5: [])

    from coach_service.coach import answer_question

    result = answer_question(
        "what do metaanalysis say about creatine for strenth in expercined lifters",
        auto_research=False,
    )
    assert result["topic"] == "creatine strength trained athletes"


def test_topic_suggestion_does_not_fall_back_to_stored_source_topic():
    from coach_service.coach import resolve_answer_topic

    result = resolve_answer_topic(
        client_topic=None,
        research_topic_used=None,
        extracted_topic=None,
        results=[{"topic": "an unrelated old topic"}],
    )

    assert result is None


def test_answer_question_attributes_retrieval_and_llm_refusals(monkeypatch):
    import coach_service.coach as coach

    monkeypatch.setattr(coach, "extract_topic", lambda query: None)
    monkeypatch.setattr(coach, "retrieve", lambda queries, top_k=5: [])
    retrieval_result = coach.answer_question("question", auto_research=False)
    assert retrieval_result["refusal_reason"] == "no_sources"

    monkeypatch.setattr(
        coach,
        "retrieve",
        lambda queries, top_k=5: [{"title": "Study", "similarity": 1.0}],
    )
    monkeypatch.setattr(coach, "build_answer", lambda query, results: "NO_ANSWER")
    llm_result = coach.answer_question("question", auto_research=False)
    assert llm_result["refusal_reason"] == "llm_declined"


def test_subscription_lookup_is_case_insensitive(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = MetadataStore()
    store.add_subscription("Creatine Strength", "daily")

    assert store.get_subscription("creatine strength") is not None


def test_metadata_store_reports_library_counts(tmp_path, monkeypatch):
    db_path = tmp_path / "metadata.db"
    monkeypatch.setattr(metadata_store_module, "METADATA_DB_PATH", str(db_path))
    store = MetadataStore()
    store.insert_chunk("one", "text", "https://one.example", "One", "sleep", 0)
    store.insert_chunk("two", "text", "https://two.example", "Two", "sleep", 1)
    store.insert_chunk("three", "text", "https://three.example", "Three", "nutrition", 2)

    assert store.get_library_counts() == {"chunks": 3, "topics": 2}


def test_strip_trailing_title_star():
    assert strip_trailing_title_star("Meditative Therapies*") == "Meditative Therapies"
    assert strip_trailing_title_star("Protein Review ***") == "Protein Review"


def test_build_answer_normalizes_citations(monkeypatch):
    import coach_service.coach as coach

    captured = {}

    def fake_call_llm(messages, temperature=None):
        captured["temperature"] = temperature
        return "Evidence 【1†source】 and [2, 3]."

    monkeypatch.setattr(coach, "call_llm", fake_call_llm)
    answer = coach.build_answer("question", [{
        "credibility_score": 4.0,
        "title": "Test",
        "url": "https://example.com",
        "pub_types": [],
        "source_type": "academic",
        "year": 2026,
        "text": "Evidence",
        "similarity": 0.9,
    }])

    assert captured["temperature"] == 0
    assert answer == "Evidence [1] and [2][3]."


def test_build_retrieval_queries_uses_topic_and_question():
    from coach_service.coach import build_retrieval_queries

    assert build_retrieval_queries(
        "هل يحسن الكرياتين القوة؟",
        "creatine supplementation strength athletes",
    ) == ["creatine supplementation strength athletes", "هل يحسن الكرياتين القوة؟"]


def test_digest_filters_and_clean_text():
    from types import SimpleNamespace
    from digest import generate_digest

    class FakeStore:
        def __init__(self):
            self.saved = None
        def get_chunk_by_id(self, chunk_id):
            if chunk_id == "low":
                return ("low", "", "https://low", "Low \"Finding\"", 1.0, None, None, None, None, None, None, {"relevance": {"score": 0.9}})
            if chunk_id == "irrelevant":
                return ("irrelevant", "", "https://irrelevant", "Irrelevant", 4.0, None, None, None, None, None, None, {"relevance": {"score": 0.2}})
            return ("good", "", "https://good", "Good Finding", 4.5, None, None, None, None, None, None, {"relevance": {"score": 0.8}})
        def save_digest(self, topic, digest):
            self.saved = digest

    store = FakeStore()
    evaluations = [
        SimpleNamespace(chunk_id="low", score=4.9, reason="low"),
        SimpleNamespace(chunk_id="irrelevant", score=4.8, reason="irrelevant"),
        SimpleNamespace(chunk_id="good", score=4.7, reason="Good reason"),
    ]
    digest = generate_digest({"topic": "test topic", "evaluations": evaluations, "chunks_stored": 3}, store)

    assert "Low" not in digest
    assert "Irrelevant" not in digest
    assert "- Good Finding (https://good) | 4.7/5 | Good reason" in digest


def test_digest_no_qualifying_finding():
    from types import SimpleNamespace
    from digest import generate_digest

    class FakeStore:
        def get_chunk_by_id(self, chunk_id):
            return (chunk_id, "", "https://low", "Low", 1.0, None, None, None, None, None, None, {"relevance": {"score": 0.9}})
        def save_digest(self, topic, digest):
            pass

    digest = generate_digest({
        "topic": "test topic",
        "evaluations": [SimpleNamespace(chunk_id="low", score=1.0, reason="low")],
        "chunks_stored": 0,
    }, FakeStore())
    assert "No relevant new sources found" in digest


def test_answer_prompt_scope_guard_rule():
    from coach_service.coach import ANSWER_SYSTEM_PROMPT, NO_ANSWER_MARKER

    assert "different population, intervention or outcome" in ANSWER_SYSTEM_PROMPT
    assert f"reply exactly {NO_ANSWER_MARKER}" in ANSWER_SYSTEM_PROMPT


def test_answer_prompt_model_consistency_rules():
    from coach_service.coach import ANSWER_SYSTEM_PROMPT

    assert "Use advice mode only" in ANSWER_SYSTEM_PROMPT
    assert "plain evidence questions" in ANSWER_SYSTEM_PROMPT
    assert "credibility at least 3.5" in ANSWER_SYSTEM_PROMPT
    assert "population only" in ANSWER_SYSTEM_PROMPT
