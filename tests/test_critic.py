import json

import pytest

from agents.critic import (
    parse_llm_evaluation,
    recency_score,
    study_design_score,
    venue_score,
    verifiability_score,
)


@pytest.mark.parametrize(
    ("pub_types", "title", "text", "expected_score", "expected_reason"),
    [
        (["Meta-Analysis"], "Anything", "", 1.5, "Meta-analysis or systematic review"),
        (["Randomized Controlled Trial"], "Anything", "", 1.3, "Randomized controlled trial"),
        (["Cohort"], "Anything", "", 0.9, "Cohort or observational study"),
        (["Narrative Review"], "Anything", "", 0.6, "Review article"),
        (["Blog"], "Anything", "", 0.2, "News, blog, or promotional content"),
        ([], "A systematic review of sleep", "", 1.5, "Meta-analysis or systematic review"),
        ([], "Protein outcomes", "We conducted a systematic review of trials.", 1.5, "Meta-analysis or systematic review"),
        ([], "Unspecified study", "", 0.4, "No strong study design specified"),
        (["Review"], "A Systematic Review and Network Meta-Analysis", "", 1.5, "Meta-analysis or systematic review"),
        (["Review"], "Randomized controlled trial of creatine", "", 1.3, "Randomized controlled trial"),
        (["Review"], "Protein outcomes", "The paper discusses a systematic review of trials.", 0.6, "Review article"),
        (["Review"], "Protein outcomes", "This study is a systematic review of resistance training trials.", 1.5, "Meta-analysis or systematic review"),
    ],
)
def test_study_design_score(pub_types, title, text, expected_score, expected_reason):
    assert study_design_score(pub_types, title, text) == (expected_score, expected_reason)


@pytest.mark.parametrize(
    ("url", "venue", "source_type", "expected_score", "expected_reason"),
    [
        ("https://www.harvard.edu/research", None, None, 1.0, "Academic or government source"),
        ("https://example.gov/report", None, None, 1.0, "Academic or government source"),
        ("https://example.com/article", "Journal of Nutrition", None, 0.7, "Named academic or professional venue"),
        ("https://news.example/article", None, "news", 0.5, "Established news source"),
        ("https://example.com/article", None, None, 0.2, "General or unverified domain"),
    ],
)
def test_venue_score(url, venue, source_type, expected_score, expected_reason):
    assert venue_score(url, venue, source_type) == (expected_score, expected_reason)


@pytest.mark.parametrize("year", [2026, 2025, 2024])
def test_recency_score_recent(year):
    score, reason = recency_score(year)
    assert score in (0.5, 0.4)


def test_recency_score_missing():
    assert recency_score(None) == (0.2, "Publication year missing")


def test_recency_score_old():
    import datetime
    current = datetime.datetime.now().year
    assert recency_score(current - 8)[0] == 0.25


def test_recency_score_outdated():
    import datetime
    current = datetime.datetime.now().year
    assert recency_score(current - 20)[0] == 0.1


@pytest.mark.parametrize(
    ("doi", "citations", "expected_score"),
    [
        (None, None, 0.0),
        ("10.1000/test", None, 0.3),
        (None, 20, 0.1),
        (None, 100, 0.2),
        ("10.1000/test", 100, 0.5),
    ],
)
def test_verifiability_score(doi, citations, expected_score):
    assert verifiability_score(doi, citations)[0] == expected_score


def test_parse_llm_evaluation_valid():
    assert parse_llm_evaluation('prefix {"relevance": 0.8, "bias": 0.2, "reason":"clear"} suffix') == (0.8, 0.2, "clear")


def test_parse_llm_evaluation_malformed():
    with pytest.raises((ValueError, json.JSONDecodeError)):
        parse_llm_evaluation('{"relevance": nope}')


def test_parse_llm_evaluation_out_of_range():
    assert parse_llm_evaluation('{"relevance": 9, "bias": -4}') == (1.0, 0.0, "")
