import logging
import numpy as np
import re
from collections import Counter
from functools import lru_cache

from dotenv import load_dotenv

from tools.llm import call_llm
from tools.metadata_store import MetadataStore
from tools.embedder import get_embedder
from tools.faiss_index import FaissIndex

load_dotenv()

EMBEDDING_DIMENSION = 384
TOP_K = 5
MIN_SIMILARITY = 0.80
MIN_GOOD_RESULTS = 2
MIN_CREDIBILITY = 2.0
SIMILARITY_WEIGHT = 0.7
CREDIBILITY_WEIGHT = 0.3
MAX_CONTEXT_CHARS_PER_SOURCE = 1200
TOPIC_MIN_WORDS = 2
TOPIC_MAX_WORDS = 8
TOPIC_ATTEMPTS = 2
CLIENT_TOPIC_MAX_CHARS = 100

NO_ANSWER_MARKER = "NO_ANSWER"
NO_ANSWER_PHRASES = (
    "do not contain",
    "does not contain",
    "do not answer",
    "does not answer",
    "not covered in the sources",
    "no information on",
)
NO_ANSWER_MAX_CHARS = 250

ANSWER_SYSTEM_PROMPT = (
    "You are a research assistant. Answer the user's question using ONLY the "
    "numbered sources provided. "
    "First judge whether the sources actually address the question asked, not "
    "merely the same general field. "
    f"If they do not address it at all, reply with exactly {NO_ANSWER_MARKER} and nothing else. "
    "Reply in the same language as the question. "
    "Start directly with the answer, with no preamble such as 'Based on the context'. "
    "Use advice mode only when the question explicitly asks for advice or actions, including "
    "phrases such as 'should I', 'how can I', 'give me advice', 'كيف أ', 'نصائح', or 'هل أتناول'. "
    "For plain evidence questions such as 'does X work', 'what do meta-analyses say', or 'هل يحسن X', "
    "return an evidence summary, not a directive to start or take X. "
    "Be practical and concise, using short paragraphs or a short list. "
    "Cite sources inline as [1], [2] matching the source numbers. "
    "Prefer higher-credibility sources, and mention credibility only when sources "
    "disagree or a claim rests on a weak source. "
    "If the sources answer only part of the question, answer that part and add one "
    "sentence saying what is missing. "
    "Never add facts that are not in the sources. "
    "When sources disagree on a number or conclusion, state the disagreement explicitly. "
    "Never combine statistics from different studies or populations in one sentence. "
    "Copy numbers exactly as written in the source and cite each number. "
    "When replying in Arabic, write clear Modern Standard Arabic. "
    "Keep technical terms and statistics in English exactly as the sources write them "
    "(meta-analysis, systematic review, RCT, SMD, CI, 1RM, p-values) instead of translating "
    "them; you may add a short Arabic gloss in parentheses on first use only. "
    "Never state a number, sample size, dose, duration or mechanism that does not appear "
    "in the cited source text. If a detail is not in the sources, leave it out. "
    "Keep the conclusion's strength equal to what the sources support: if they disagree "
    "or one source rates the evidence as low certainty, say so, in Arabic too. "
    "Base the headline on human meta-analyses or systematic reviews when present. "
    "State explicitly when evidence comes only from animals or special populations such as "
    "patients or students, and never present it as general population evidence. "
    "Do not open with a firm yes/no or words such as 'consistently' unless the highest-credibility "
    "sources agree; open with the conflict when they disagree. "
    "Describe effect sizes honestly: standardized mean differences below 0.2 are negligible to small. "
    "The word 'significant' means statistical significance only unless a practical effect is specified. "
    "If the sources concern a different population, intervention or outcome than the question, "
    f"reply exactly {NO_ANSWER_MARKER}. "
    "If a provided source with credibility at least 3.5 reports a null or opposite result to the headline, "
    "mention that result and cite the source explicitly. "
    "When a source studies adults under 50, patients, students, or another population rather than the "
    "population in the question, say that the evidence applies to that population only. "
)

TOPIC_SYSTEM_PROMPT = (
    "Turn the user's question into a short English research topic for searching "
    "academic papers and the web. "
    "The question may be in any language; the topic must always be in English. "
    "Correct spelling mistakes and typographical errors before producing the topic. "
    "Rules: 2 to 8 words; a noun phrase, not a question or a command; remove "
    "first-person words and request wording such as 'my', 'give me', 'how can I', "
    "'advice'; keep the key subject and the field or population it concerns. "
    "Reply with the topic only, on one line, with no quotes and no punctuation at the end. "
    "Examples: "
    "'how can i treat my child if he is starting teenage years' -> "
    "'parenting strategies for early adolescence'; "
    "'what do metaanalysis say about creatine for strenth in expercined lifters' -> "
    "'creatine meta-analysis strength trained athletes'; "
    "'give me some advices to be a master in making relationships' -> "
    "'interpersonal relationship building skills'."
)


def is_valid_topic(topic: str) -> bool:
    topic = " ".join((topic or "").split())
    words = topic.split()
    return TOPIC_MIN_WORDS <= len(words) <= TOPIC_MAX_WORDS and "?" not in topic


@lru_cache(maxsize=256)
def extract_topic(query: str):
    for attempt in range(TOPIC_ATTEMPTS):
        try:
            text = call_llm(
                [
                    {"role": "system", "content": TOPIC_SYSTEM_PROMPT},
                    {"role": "user", "content": query},
                ]
            )
        except Exception as e:
            logging.warning(f"Topic extraction failed: {type(e).__name__}: {e}")
            return None
        lines = text.strip().splitlines()
        topic = " ".join(lines[0].strip().strip("\"'").rstrip(".").split()) if lines else ""
        if is_valid_topic(topic):
            return topic
        logging.warning(f"Rejected extracted topic (attempt {attempt + 1}/{TOPIC_ATTEMPTS}): {topic!r}")
    return None


def cosine(a, b) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def retrieve(queries: list[str], top_k: int = TOP_K) -> list:
    faiss_index = FaissIndex(dimension=EMBEDDING_DIMENSION)
    if faiss_index.index.ntotal == 0:
        return []

    metadata_store = MetadataStore()
    vectors = get_embedder().encode(queries, is_query=True)
    distances, indices = faiss_index.search(vectors, top_k=top_k)

    positions = {int(p) for row in indices for p in row if int(p) != -1}

    results = []
    for position in positions:
        chunk_data = metadata_store.get_chunk_by_position(position)
        if not chunk_data:
            continue
        chunk_id, text, url, title, credibility_score, year, venue, doi, citation_count, pub_types, source_type, score_breakdown, topic = chunk_data
        chunk_vector = faiss_index.index.reconstruct(position)
        similarity = max(cosine(query_vector, chunk_vector) for query_vector in vectors)
        if credibility_score is not None and credibility_score < MIN_CREDIBILITY:
            continue
        neutral_score = 2.5 if credibility_score is None else credibility_score
        combined_score = SIMILARITY_WEIGHT * similarity + CREDIBILITY_WEIGHT * (neutral_score / 5)
        results.append({
            "chunk_id": chunk_id,
            "text": text,
            "url": url,
            "title": title,
            "credibility_score": credibility_score,
            "year": year,
            "venue": venue,
            "doi": doi,
            "citation_count": citation_count,
            "pub_types": pub_types,
            "source_type": source_type,
            "score_breakdown": score_breakdown,
            "topic": topic,
            "similarity": round(similarity, 3),
            "combined_score": round(combined_score, 3),
        })

    results.sort(key=lambda r: r["similarity"], reverse=True)
    return results[:top_k]


def keep_relevant(results: list) -> list:
    return [r for r in results if r["similarity"] >= MIN_SIMILARITY]


def research_topic(topic: str) -> bool:
    from pipeline import run_pipeline
    from digest import build_and_save_digest

    try:
        result = run_pipeline(topic)
        build_and_save_digest(result)
        return True
    except Exception as e:
        logging.error(f"On-demand research failed for '{topic}': {type(e).__name__}: {e}")
        return False


def build_answer(query: str, results: list) -> str:
    blocks = []
    for number, r in enumerate(results, start=1):
        score = r["credibility_score"]
        credibility = f"{score}/5" if score is not None else "not scored yet"
        year = r.get("year")
        study_type = ", ".join(r.get("pub_types") or []) if r.get("pub_types") else (r.get("source_type") or "unknown type")
        year_label = str(year) if year else "year unknown"
        blocks.append(
            f"[{number}] {r['title']} ({r['url']})\n"
            f"Year: {year_label}\n"
            f"Study type: {study_type}\n"
            f"Credibility: {credibility}\n"
            f"Content: {r['text'][:MAX_CONTEXT_CHARS_PER_SOURCE]}"
        )
    context = "\n\n".join(blocks)

    logging.info(
        "Answer sources: %s",
        [
            {
                "number": number,
                "similarity": r["similarity"],
                "credibility": r["credibility_score"],
                "title": r["title"],
            }
            for number, r in enumerate(results, start=1)
        ],
    )

    answer = call_llm([
        {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {query}\n\nSources:\n{context}"},
    ], temperature=0)
    answer = re.sub(r"【(\d+)†[^】]*】", r"[\1]", answer)
    answer = re.sub(r"【(\d+)】", r"[\1]", answer)
    answer = re.sub(r"\[(\d+)\s*,\s*(\d+(?:\s*,\s*\d+)*)\]", lambda m: "".join(f"[{number.strip()}]" for number in (m.group(1) + "," + m.group(2)).split(",")), answer)
    return answer


def is_no_answer(answer: str) -> bool:
    text = (answer or "").strip()
    if not text:
        return True
    if text.upper().startswith(NO_ANSWER_MARKER):
        return True
    lowered = text.lower()
    return len(text) <= NO_ANSWER_MAX_CHARS and any(p in lowered for p in NO_ANSWER_PHRASES)


def attempt_research(query: str, topic: str = None, extracted_topic: str = None):
    client_topic = (topic or "").strip()[:CLIENT_TOPIC_MAX_CHARS]
    if client_topic and not is_valid_topic(client_topic):
        client_topic = ""
    used_topic = client_topic or extracted_topic or extract_topic(query)

    if not used_topic:
        notice = (
            "I couldn't turn your question into a clear search topic, so I did not "
            "search for new sources. Try rephrasing, or send an explicit topic."
        )
        return None, "topic_unclear", notice, False

    if research_topic(used_topic):
        return used_topic, "researched", f"I searched for new sources on: {used_topic}", True

    notice = f"I tried to research '{used_topic}' but the search failed."
    return used_topic, "research_failed", notice, False


def resolve_answer_topic(client_topic, research_topic_used, extracted_topic, results):
    client_topic = " ".join((client_topic or "").split())[:CLIENT_TOPIC_MAX_CHARS]
    if is_valid_topic(client_topic):
        return client_topic

    research_topic_used = " ".join((research_topic_used or "").split())
    if is_valid_topic(research_topic_used):
        return research_topic_used

    extracted_topic = " ".join((extracted_topic or "").split())
    if is_valid_topic(extracted_topic):
        return extracted_topic

    source_topics = Counter(
        " ".join(str(result.get("topic") or "").split())
        for result in results
        if is_valid_topic(result.get("topic") or "")
    )
    if source_topics:
        return source_topics.most_common(1)[0][0]
    return None


def build_retrieval_queries(query: str, extracted_topic: str | None) -> list[str]:
    result = []
    for value in (extracted_topic, query):
        value = " ".join((value or "").split())
        if value and value not in result:
            result.append(value)
    return result


def answer_question(query: str, auto_research: bool = True, topic: str = None) -> dict:
    extracted_topic = extract_topic(query)
    retrieval_queries = build_retrieval_queries(query, extracted_topic)
    results = keep_relevant(retrieve(retrieval_queries))
    used_topic = None
    research_topic_used = None

    status = "not_needed"
    notice = None
    searched = False

    if len(results) < MIN_GOOD_RESULTS and auto_research:
        used_topic, status, notice, ok = attempt_research(query, topic, extracted_topic)
        research_topic_used = used_topic
        searched = True
        if ok:
            results = keep_relevant(retrieve([query, used_topic]))

    answer = build_answer(query, results) if results else None
    llm_declined = answer is not None and is_no_answer(answer)

    if llm_declined:
        answer = None
        if auto_research and not searched:
            used_topic, status, notice, ok = attempt_research(query, topic, extracted_topic)
            research_topic_used = used_topic
            searched = True
            if ok:
                results = keep_relevant(retrieve([query, used_topic]))
                if results:
                    retry = build_answer(query, results)
                    if not is_no_answer(retry):
                        answer = retry

    clean_topic = resolve_answer_topic(topic, research_topic_used, extracted_topic, results)

    if answer is None:
        if status == "researched":
            status = "searched_no_results"
            notice = f"I searched for new sources on: {used_topic}, but found nothing that answers your question."
        return {
            "answer": "I couldn't find reliable sources that answer this yet.",
            "sources": [],
            "topic": clean_topic,
            "research_status": status,
            "notice": notice,
            "refusal_reason": "llm_declined" if llm_declined else "no_sources",
        }

    return {
        "answer": answer,
        "sources": cited_sources(answer, results),
        "topic": clean_topic,
        "research_status": status,
        "notice": notice,
    }


def cited_sources(answer: str, results: list) -> list:
    cited_numbers = {int(number) for number in re.findall(r"\[(\d+)\]", answer or "")}
    if not cited_numbers:
        return results
    filtered = []
    for number, source in enumerate(results, start=1):
        if number in cited_numbers:
            source = dict(source)
            source["number"] = number
            filtered.append(source)
    return filtered


if __name__ == "__main__":
    output = answer_question("give me some advices to be a master in making relationships")
    print(output["answer"])
    print("topic:", output["topic"])
    print("status:", output["research_status"])
    print("notice:", output["notice"])
    for s in output["sources"]:
        print(f"  similarity={s['similarity']}  {s['title']}")
