import os
import re
import time
import logging
import threading
import unicodedata
import xml.etree.ElementTree as ET
from urllib.parse import urlparse
import requests
from dotenv import load_dotenv
from schemas.source import Source, SourceList, SourceType
from tools.llm import call_llm

load_dotenv()

MAX_SOURCES_PER_QUERY = 3
MAX_CHARS_PER_SOURCE = 1200
REQUEST_TIMEOUT = 20
STRICT_ACADEMIC = os.getenv("STRICT_ACADEMIC", "1") not in ("0", "false", "no")

ACADEMIC_DOMAINS = [
    "pmc.ncbi.nlm.nih.gov", "semanticscholar.org", "frontiersin.org",
    "springer.com", "nih.gov", "edu", "sciencedirect.com", "pubmed.ncbi.nlm.nih.gov",
]
NEWS_DOMAINS = ["bbc.com", "cnn.com", "nytimes.com", "reuters.com", "forbes.com"]
TAVILY_ACADEMIC_DOMAINS = [
    "pubmed.ncbi.nlm.nih.gov", "pmc.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov",
    "semanticscholar.org", "frontiersin.org", "springer.com", "sciencedirect.com",
]


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return " ".join(text.split())


def element_text(element) -> str:
    if element is None:
        return ""
    return clean_text("".join(element.itertext()))


def classify_source_type(url: str) -> SourceType:
    host = (urlparse(url).hostname or "").lower()
    if host == "edu" or host.endswith(".edu"):
        return SourceType.ACADEMIC
    if any(host == domain or host.endswith("." + domain) for domain in ACADEMIC_DOMAINS if domain != "edu"):
        return SourceType.ACADEMIC
    if any(host == domain or host.endswith("." + domain) for domain in NEWS_DOMAINS):
        return SourceType.NEWS
    return SourceType.BLOG


def fetch_semantic_scholar(query: str) -> list[Source]:
    headers = {}
    api_key = os.getenv("SEM_API_KEY")
    if api_key:
        headers["x-api-key"] = api_key
    response = requests.get(
        "https://api.semanticscholar.org/graph/v1/paper/search",
        params={
            "query": query,
            "limit": MAX_SOURCES_PER_QUERY,
            "fields": "title,url,abstract,year,venue,citationCount,publicationTypes,externalIds",
        },
        headers=headers,
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    sources = []
    for paper in response.json().get("data", [])[:MAX_SOURCES_PER_QUERY]:
        title = paper.get("title")
        url = paper.get("url")
        abstract = paper.get("abstract")
        if not (title and url and abstract):
            continue
        external_ids = paper.get("externalIds") or {}
        sources.append(Source(
            title=clean_text(title),
            url=url,
            content=clean_text(abstract)[:MAX_CHARS_PER_SOURCE],
            source_type=SourceType.ACADEMIC,
            year=paper.get("year"),
            venue=paper.get("venue"),
            doi=external_ids.get("DOI"),
            citation_count=paper.get("citationCount"),
            pub_types=paper.get("publicationTypes") or [],
        ))
    return sources


def fetch_tavily(query: str) -> list[Source]:
    payload = {
        "query": query,
        "max_results": MAX_SOURCES_PER_QUERY,
        "api_key": os.getenv("TAVILY_API_KEY"),
    }
    if STRICT_ACADEMIC:
        payload["include_domains"] = TAVILY_ACADEMIC_DOMAINS
    response = requests.post(
        "https://api.tavily.com/search",
        json=payload,
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    sources = []
    for article in response.json().get("results", [])[:MAX_SOURCES_PER_QUERY]:
        title = article.get("title")
        url = article.get("url")
        content = article.get("content")
        if not (title and url and content):
            continue
        metadata = {}
        host = (urlparse(url).hostname or "").lower()
        if host in ("pubmed.ncbi.nlm.nih.gov", "pmc.ncbi.nlm.nih.gov"):
            try:
                metadata = resolve_ncbi_metadata(url)
            except Exception as e:
                logging.warning(f"NCBI metadata resolution failed for '{url}': {type(e).__name__}: {e}")
        sources.append(Source(
            title=clean_text(title),
            url=url,
            content=clean_text(content)[:MAX_CHARS_PER_SOURCE],
            source_type=classify_source_type(url),
            **metadata,
        ))
    return sources


def parse_pubmed_article(article) -> dict:
    """Metadata of one <PubmedArticle> element."""
    year_text = article.findtext(".//PubDate/Year") or article.findtext(".//PubDate/MedlineDate") or ""
    year_match = re.match(r"\d{4}", year_text.strip())
    # Full path: a bare .//ArticleId can match a DOI from the reference list.
    doi = article.findtext("PubmedData/ArticleIdList/ArticleId[@IdType='doi']")
    return {
        "year": int(year_match.group()) if year_match else None,
        "venue": element_text(article.find(".//Journal/Title")) or None,
        "doi": doi,
        "pub_types": [element_text(node) for node in article.findall(".//PublicationType")],
    }


def pubmed_abstract(article) -> str:
    """Join all abstract sections, keeping labels such as RESULTS."""
    parts = []
    for node in article.findall(".//Abstract/AbstractText"):
        text = element_text(node)
        if not text:
            continue
        label = node.get("Label")
        parts.append(f"{label}: {text}" if label else text)
    return " ".join(parts)


def fetch_pubmed(query: str) -> list[Source]:
    auth = {}
    if os.getenv("NCBI_API_KEY"):
        auth["api_key"] = os.getenv("NCBI_API_KEY")

    search = _ncbi_request(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        {"db": "pubmed", "term": query, "retmax": MAX_SOURCES_PER_QUERY,
         "retmode": "json", "sort": "relevance", **auth},
    )
    ids = search.json().get("esearchresult", {}).get("idlist", [])
    if not ids:
        return []

    response = _ncbi_request(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
        {"db": "pubmed", "id": ",".join(ids), "retmode": "xml", **auth},
    )
    root = ET.fromstring(response.content)

    sources = []
    for article in root.findall("PubmedArticle"):
        pmid = article.findtext("MedlineCitation/PMID")
        title = element_text(article.find(".//ArticleTitle"))
        abstract = pubmed_abstract(article)
        if not (pmid and title and abstract):
            continue
        sources.append(Source(
            title=title,
            url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            content=abstract[:MAX_CHARS_PER_SOURCE],
            source_type=SourceType.ACADEMIC,
            **parse_pubmed_article(article),
        ))
    return sources


def generate_queries(topic: str) -> list[str]:
    fallback = [f"{topic} systematic review"]
    try:
        # نداء غير حرج: محاولة واحدة لكل موديل وtimeout قصير، ولو فشل بنستخدم الـ fallback
        text = call_llm(
            [
                {"role": "system", "content": (
                    "You write web and academic search queries. Reply with exactly 2 "
                    "different search queries for the given topic, one per line, with "
                    "no numbering, no quotes and no extra text."
                )},
                {"role": "user", "content": topic},
            ],
            retries=1,
            timeout=REQUEST_TIMEOUT,
        )
        queries = [line.strip().strip('"').lstrip("-• ").strip() for line in text.splitlines()]
        queries = [q for q in queries if q and q.lower() != topic.lower()][:2]
        return queries or fallback
    except Exception as e:
        logging.warning(f"Query generation failed, using fallback: {type(e).__name__}: {e}")
        return fallback


def run_scout(topic: str) -> SourceList:
    queries = [topic] + generate_queries(topic)
    sources = []
    seen_urls = set()
    attempts = 0
    failures = 0

    for query in queries:
        for fetch in (fetch_semantic_scholar, fetch_pubmed, fetch_tavily):
            attempts += 1
            try:
                found = fetch(query)
            except Exception as e:
                failures += 1
                logging.warning(f"{fetch.__name__} failed for '{query}': {type(e).__name__}: {e}")
                found = []
            for source in found:
                if source.url in seen_urls:
                    continue
                seen_urls.add(source.url)
                sources.append(source)
            if fetch is fetch_semantic_scholar:
                time.sleep(1.1)

    if failures == attempts:
        raise RuntimeError("All search requests failed")

    return SourceList(sources=sources)


_NCBI_LAST_REQUEST = 0.0
_NCBI_LOCK = threading.Lock()


def _ncbi_request(url: str, params: dict) -> requests.Response:
    global _NCBI_LAST_REQUEST
    with _NCBI_LOCK:
        interval = 0.11 if os.getenv("NCBI_API_KEY") else 0.34
        elapsed = time.monotonic() - _NCBI_LAST_REQUEST
        if elapsed < interval:
            time.sleep(interval - elapsed)
        response = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
        _NCBI_LAST_REQUEST = time.monotonic()
    response.raise_for_status()
    return response


def resolve_ncbi_metadata(url: str) -> dict:
    """Resolve year, venue and DOI for PubMed/PMC URLs; failures return {}."""
    host = (urlparse(url).hostname or "").lower()
    pmid = None
    pmc_match = re.search(r"/articles/(PMC\d+)", url, re.I)
    pubmed_match = re.search(r"/([^/]+)/?$", url.rstrip("/"))

    if host == "pubmed.ncbi.nlm.nih.gov" and pubmed_match:
        pmid = pubmed_match.group(1)
    elif host == "pmc.ncbi.nlm.nih.gov" and pmc_match:
        pmc_id = pmc_match.group(1).upper()
        params = {"db": "pubmed", "term": f"{pmc_id}[pmcid]", "retmode": "json", "retmax": "1"}
        api_key = os.getenv("NCBI_API_KEY")
        if api_key:
            params["api_key"] = api_key
        search = _ncbi_request("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi", params)
        pmid = search.json().get("esearchresult", {}).get("idlist", [None])[0]

    if not pmid or not str(pmid).isdigit():
        return {}

    params = {"db": "pubmed", "id": str(pmid), "retmode": "xml"}
    api_key = os.getenv("NCBI_API_KEY")
    if api_key:
        params["api_key"] = api_key
    response = _ncbi_request("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi", params)
    root = ET.fromstring(response.text)
    article = root.find(".//PubmedArticle")
    if article is None:
        return {}

    return parse_pubmed_article(article)


if __name__ == "__main__":
    result = run_scout("adolescent menstrual cycle hormonal changes")
    for source in result.sources:
        print(source.source_type.value, "|", source.title, "|", source.url)