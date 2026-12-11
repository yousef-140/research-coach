import hashlib
import logging
import re

import numpy as np

from schemas.source import SourceList
from tools.embedder import get_embedder
from tools.faiss_index import FaissIndex
from tools.metadata_store import MetadataStore

MIN_TOPIC_RELEVANCE = .80


def normalize_doi(doi: str | None) -> str:
    if not doi:
        return ""
    return doi.lower().replace("https://doi.org/", "").replace("http://doi.org/", "")


def normalize_title(title: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", (title or "").lower())


def metadata_count(source) -> int:
    return sum((source.year is not None, bool(source.doi), bool(source.pub_types), bool(source.venue)))


def run_curator(source_list: SourceList, topic: str) -> int:
    metadata_store = MetadataStore()

    candidates = []
    seen_ids = set()
    batch_dois = {}
    batch_titles = {}

    for source in source_list.sources:
        clean_title = strip_trailing_title_star(source.title)
        chunk_id = hashlib.md5(source.content.encode("utf-8")).hexdigest()
        doi = normalize_doi(source.doi)
        title = normalize_title(clean_title)

        if chunk_id in seen_ids:
            continue
        if metadata_store.url_exists(source.url) or metadata_store.get_chunk_by_id(chunk_id):
            continue
        if doi and metadata_store.doi_exists(source.doi):
            continue
        if title and metadata_store.title_exists(clean_title):
            continue

        existing = batch_dois.get(doi) if doi else None
        if not existing and title:
            existing = batch_titles.get(title)
        if existing:
            existing_source, existing_chunk_id = existing
            if metadata_count(source) > metadata_count(existing_source):
                candidates.remove((existing_source, existing_chunk_id))
                pair = (source, chunk_id)
                if doi:
                    batch_dois[doi] = pair
                else:
                    batch_titles[title] = pair
                candidates.append(pair)
            continue

        seen_ids.add(chunk_id)
        pair = (source, chunk_id)
        if doi:
            batch_dois[doi] = pair
        elif title:
            batch_titles[title] = pair
        candidates.append(pair)

    if not candidates:
        return 0

    embedder = get_embedder()
    topic_vector = embedder.encode([topic], is_query=True)[0]
    chunk_vectors = embedder.encode([source.content for source, _ in candidates])

    chunk_vectors = chunk_vectors / np.clip(
        np.linalg.norm(chunk_vectors, axis=1, keepdims=True), 1e-9, None
    )
    topic_vector = topic_vector / max(np.linalg.norm(topic_vector), 1e-9)
    similarities = chunk_vectors @ topic_vector

    kept = []
    for (source, chunk_id), similarity, vector in zip(candidates, similarities, chunk_vectors):
        if similarity < MIN_TOPIC_RELEVANCE:
            logging.info(f"Dropped off-topic source ({similarity:.2f}): {source.title}")
            continue
        kept.append((source, chunk_id, vector))

    if not kept:
        return 0

    faiss_index = FaissIndex(dimension=chunk_vectors.shape[1])
    starting_position = faiss_index.index.ntotal
    vectors = np.array([vector for _, _, vector in kept], dtype=np.float32)

    faiss_added = False
    try:
        metadata_store.begin_chunk_transaction()
        for offset, (source, chunk_id, _) in enumerate(kept):
            metadata_store.insert_chunk(
                chunk_id=chunk_id,
                text=source.content,
                url=source.url,
                title=strip_trailing_title_star(source.title),
                topic=topic,
                faiss_position=starting_position + offset,
                year=source.year,
                venue=source.venue,
                doi=source.doi,
                citation_count=source.citation_count,
                pub_types=source.pub_types,
                source_type=source.source_type.value,
                commit=False,
            )
        faiss_index.add(vectors)
        faiss_added = True
        metadata_store.commit_chunk_transaction()
    except Exception:
        metadata_store.rollback_chunk_transaction()
        if faiss_added:
            faiss_index.remove_positions(list(range(starting_position, starting_position + len(vectors))))
        raise

    return len(kept)


def strip_trailing_title_star(title: str | None) -> str:
    return re.sub(r"\*+\s*$", "", (title or "").strip()).strip()