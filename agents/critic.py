import json
import logging
import datetime
import re
import time
from urllib.parse import urlparse

from dotenv import load_dotenv

from schemas.source import CriticOutput, SourceEvaluation
from tools.llm import call_llm
from tools.metadata_store import MetadataStore

load_dotenv()

MAX_CHUNKS_PER_RUN = 30
MAX_CHARS_PER_CHUNK = 1200
CRITIC_CALL_DELAY = 4
CRITIC_TIMEOUT = 25
CRITIC_MAX_CONSECUTIVE_FAILURES = 3
STUDY_DESIGN_MAX = 1.5
VENUE_TRUST_MAX = 1.0
RECENCY_MAX = 0.5
VERIFIABILITY_MAX = 0.5
LLM_RELEVANCE_MAX = 1.0
LLM_BIAS_MAX = 0.5

SYSTEM_PROMPT = (
    "You are an independent source critic. Evaluate exactly one source against the "
    "research topic. Do not compare it with other sources or use outside knowledge. "
    "Return one JSON object: {\"relevance\": 0.0, \"bias\": 0.0, "
    "\"reason\": \"...\"}. relevance is 0.0-1.0 for topic relevance. bias is 0.0-0.5 "
    "for freedom from commercial or promotional bias, where 0.5 means neutral and 0 "
    "means highly promotional. Keep reason under 25 words."
)


def build_context(chunk) -> str:
    chunk_id, text, url, title, year, venue, doi, citation_count, pub_types, source_type = chunk
    return (
        f"chunk_id: {chunk_id}\n"
        f"url: {url}\n"
        f"title: {title}\n"
        f"year: {year}\n"
        f"venue: {venue}\n"
        f"doi: {doi}\n"
        f"citation_count: {citation_count}\n"
        f"publication_types: {pub_types}\n"
        f"source_type: {source_type}\n"
        f"text: {text[:MAX_CHARS_PER_CHUNK]}"
    )


def study_design_score(pub_types: list[str], title: str, text: str) -> tuple[float, str]:
    pub_text = " ".join(pub_types or []).lower()
    title_text = (title or "").lower()

    if re.search(r"\b(?:meta-analysis|systematic reviews?|systematic[- ]reviews?|network meta-analysis)\b", pub_text):
        return 1.5, "Meta-analysis or systematic review"
    if re.search(r"\b(?:randomized controlled trial|randomised controlled trial|rct)\b", pub_text):
        return 1.3, "Randomized controlled trial"
    if re.search(r"\b(?:cohort|observational|case-control|cross-sectional)\b", pub_text):
        return 0.9, "Cohort or observational study"
    if re.search(r"\b(?:news|blog|promotional|advertorial)\b", pub_text):
        return 0.2, "News, blog, or promotional content"

    if re.search(r"\b(?:meta-analysis|systematic reviews?|systematic[- ]reviews?|network meta-analysis)\b", title_text):
        return 1.5, "Meta-analysis or systematic review"
    if re.search(r"\b(?:randomized controlled trial|randomised controlled trial|rct)\b", title_text):
        return 1.3, "Randomized controlled trial"
    if re.search(r"\b(?:cohort|observational|case-control|cross-sectional)\b", title_text):
        return 0.9, "Cohort or observational study"
    if re.search(r"\b(?:news|blog|promotional|advertorial)\b", title_text):
        return 0.2, "News, blog, or promotional content"

    abstract = (text or "").lower()
    abstract_patterns = (
        r"\b(?:this (?:is )?(?:a )?|we (?:conducted|performed) (?:a )?)(?:systematic review|meta-analysis|network meta-analysis)\b",
        r"\b(?:this study (?:is|uses?)|we present) (?:a )?(?:systematic review|meta-analysis|network meta-analysis)\b",
    )
    if any(re.search(pattern, abstract) for pattern in abstract_patterns):
        return 1.5, "Meta-analysis or systematic review"

    if re.search(r"\b(?:narrative review|review)\b", pub_text) or re.search(r"\b(?:narrative review|review)\b", title_text):
        return 0.6, "Review article"

    return 0.4, "No strong study design specified"


def venue_score(url: str, venue: str | None, source_type: str | None) -> tuple[float, str]:
    host = (urlparse(url or "").hostname or "").lower()
    lower_venue = (venue or "").lower()
    if source_type == "academic":
        return 1.0, "Academic or government source"
    if host == "edu" or host.endswith(".edu") or host == "gov" or host.endswith(".gov"):
        return 1.0, "Academic or government source"
    if host == "semanticscholar.org" or host.endswith(".semanticscholar.org"):
        return 1.0, "Academic or government source"
    if lower_venue:
        return 0.7, "Named academic or professional venue"
    if source_type == "news":
        return 0.5, "Established news source"
    return 0.2, "General or unverified domain"


def recency_score(year: int | None) -> tuple[float, str]:
    current_year = datetime.datetime.now().year
    if not year:
        return 0.2, "Publication year missing"
    age = current_year - int(year)
    if age <= 2:
        return 0.5, f"Recent publication ({year})"
    if age <= 5:
        return 0.4, f"Recent publication ({year})"
    if age <= 10:
        return 0.25, f"Older publication ({year})"
    return 0.1, f"Outdated publication ({year})"


def verifiability_score(doi: str | None, citation_count: int | None) -> tuple[float, str]:
    score = 0.0
    reason = []
    if doi:
        score += 0.3
        reason.append("DOI present")
    if citation_count is not None:
        if citation_count >= 100:
            score += 0.2
            reason.append("100+ citations")
        elif citation_count >= 20:
            score += 0.1
            reason.append("20+ citations")
    if not reason:
        reason.append("No DOI or strong citation evidence")
    return min(VERIFIABILITY_MAX, score), "; ".join(reason)


def parse_llm_evaluation(text: str) -> tuple[float, float, str]:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in the model reply")
    data = json.loads(text[start:end + 1])
    relevance = max(0.0, min(LLM_RELEVANCE_MAX, float(data.get("relevance", 0))))
    bias = max(0.0, min(LLM_BIAS_MAX, float(data.get("bias", 0))))
    reason = str(data.get("reason", "")).strip()
    return relevance, bias, reason


def run_critic(topic: str) -> CriticOutput:
    metadata_store = MetadataStore()
    chunks = metadata_store.get_unscored_chunks(topic)[:MAX_CHUNKS_PER_RUN]

    if not chunks:
        return CriticOutput(evaluations=[])

    evaluations = []
    evaluation_scores = {}
    consecutive_failures = 0
    stopped = False
    for chunk_index, chunk in enumerate(chunks):
        chunk_id, text, url, title, year, venue, doi, citation_count, pub_types, source_type = chunk
        try:
            pub_types = json.loads(pub_types) if isinstance(pub_types, str) else (pub_types or [])
        except json.JSONDecodeError:
            pub_types = []

        design, design_reason = study_design_score(pub_types, title, text)
        venue_score_value, venue_reason = venue_score(url, venue, source_type)
        recency, recency_reason = recency_score(year)
        verifiability, verifiability_reason = verifiability_score(doi, citation_count)

        try:
            reply = call_llm(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Research topic: {topic}\n\nSource:\n{build_context(chunk)}"},
                ],
                retries=1,
                timeout=CRITIC_TIMEOUT,
                json_mode=True,
                temperature=0,
            )
            relevance, bias, llm_reason = parse_llm_evaluation(reply)
            consecutive_failures = 0
        except Exception as e:
            consecutive_failures += 1
            logging.warning(f"Critic skipped chunk '{chunk_id}' for '{topic}': {type(e).__name__}: {e}")
            if consecutive_failures >= CRITIC_MAX_CONSECUTIVE_FAILURES:
                stopped = True
                left_unscored = len(chunks) - chunk_index
                logging.warning(
                    f"Critic stopped after {CRITIC_MAX_CONSECUTIVE_FAILURES} consecutive failures; "
                    f"{left_unscored} chunk(s) left unscored"
                )
            if stopped:
                break
            time.sleep(CRITIC_CALL_DELAY)
            continue

        rule_score = design + venue_score_value + recency + verifiability
        final_score = rule_score + relevance + bias
        if relevance < 0.3:
            final_score = min(final_score, 1.0)
        final_score = round(max(0.0, min(5.0, final_score)), 1)

        breakdown = {
            "study_design": {"score": round(design, 1), "reason": design_reason},
            "venue_trust": {"score": round(venue_score_value, 1), "reason": venue_reason},
            "recency": {"score": round(recency, 1), "reason": recency_reason},
            "verifiability": {"score": round(verifiability, 1), "reason": verifiability_reason},
            "relevance": {"score": round(relevance, 1), "reason": llm_reason},
            "bias": {"score": round(bias, 1), "reason": llm_reason},
        }
        evaluation_scores[chunk_id] = (final_score, breakdown)
        evaluations.append(SourceEvaluation(chunk_id=chunk_id, score=final_score, reason=llm_reason or "Independent relevance and bias assessment"))
        if chunk_index + 1 < len(chunks):
            time.sleep(CRITIC_CALL_DELAY)

    metadata_store.batch_update_scores(evaluation_scores)

    return CriticOutput(evaluations=evaluations)

# Quick assert cases
assert study_design_score(["Randomized Controlled Trial"], "Meta-analysis elsewhere", "") == (1.3, "Randomized controlled trial")
assert study_design_score([], "Narrative review of protein distribution", "This article discusses meta-analysis results.") == (0.6, "Review article")
assert study_design_score([], "Protein Distribution and Muscle Protein Synthesis", "This narrative review discusses meta-analysis. We examined protein distribution.") == (0.4, "No strong study design specified")
assert study_design_score([], "Treatment Outcomes", "We conducted a systematic review of randomized trials.") == (1.5, "Meta-analysis or systematic review")