from tools.metadata_store import MetadataStore
from tools.embedder import get_embedder
from tools.faiss_index import FaissIndex

EMBEDDING_DIMENSION = 384


def existing_chunks_for_topic(topic: str, metadata_store: MetadataStore, limit: int = 3):
    faiss_index = FaissIndex(dimension=EMBEDDING_DIMENSION)
    if faiss_index.index.ntotal == 0:
        return []

    query_vector = get_embedder().encode([topic], is_query=True)
    _, indices = faiss_index.search(query_vector, min(limit, faiss_index.index.ntotal))

    chunks = []
    seen = set()
    for position in indices[0]:
        position = int(position)
        if position == -1:
            continue
        chunk = metadata_store.get_chunk_by_position(position)
        if not chunk:
            continue
        chunk_id = chunk[0]
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        chunks.append(chunk)
    return chunks[:limit]


def generate_digest(results, metadata_store):
    topic = results["topic"]
    evaluations = results["evaluations"]
    chunks_stored = results["chunks_stored"]

    lines = [
        f"Research topic: {topic}",
        f"New sources stored: {chunks_stored}",
    ]
    if chunks_stored == 0:
        lines.append("No new sources were found.")

    if evaluations:
        top_evaluations = sorted(evaluations, key=lambda x: x.score, reverse=True)[:3]
        average_score = sum(e.score for e in evaluations) / len(evaluations)
        lines.extend([
            f"Evaluated chunks: {len(evaluations)}",
            f"Average credibility: {average_score:.2f}/5",
            "",
            "Top findings:",
        ])
        for evaluation in top_evaluations:
            chunk = metadata_store.get_chunk_by_id(evaluation.chunk_id)
            if chunk:
                _, _, url, title, *_ = chunk
            else:
                title, url = "Unknown source", ""
            lines.append(f"- {title} ({url}) | {evaluation.score}/5 | {evaluation.reason}")
        digest = "\n".join(lines)
        metadata_store.save_digest(topic, digest)
        return digest

    existing_chunks = existing_chunks_for_topic(topic, metadata_store)
    lines.extend([
        "Evaluated chunks: 0",
        "",
        "Existing top sources:",
    ])
    if not existing_chunks:
        lines.append("- No existing sources available for this topic.")
    else:
        for chunk in existing_chunks:
            _, _, url, title, credibility_score, *_ = chunk
            score_label = f"{credibility_score}/5" if credibility_score is not None else "not scored yet"
            lines.append(f"- {title} ({url}) | {score_label}")

    digest = "\n".join(lines)
    metadata_store.save_digest(topic, digest)
    return digest


def build_and_save_digest(results):
    metadata_store = MetadataStore()
    return generate_digest(results, metadata_store)