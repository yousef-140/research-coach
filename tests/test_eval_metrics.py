from scripts.eval_metrics import citation_number_checks, extract_number_tokens, unsupported_numbers


def test_number_tokens_match_only_complete_numbers():
    source_texts = ["15; 2015; 0.5; 5.5"]

    assert unsupported_numbers("5", source_texts) == ["5"]


def test_number_tokens_match_commas_arabic_digits_and_percent_spacing():
    source_text = "1000 ٥ %"

    assert extract_number_tokens("1,000 5%") == ["1000", "5%"]
    assert unsupported_numbers("1,000 5%", [source_text]) == []


def test_citation_numbers_are_checked_against_their_own_sources():
    mismatches, uncited = citation_number_checks(
        "Value 5 [1]. Another value 7 [2]. Uncited result 9.",
        [
            {"number": 1, "text": "Value 5"},
            {"number": 2, "text": "Different value 8"},
        ],
    )

    assert [(item["citation"], item["number"]) for item in mismatches] == [(2, "7")]
    assert [(item["number"], item["sentence"]) for item in uncited] == [
        ("9", "Uncited result 9.")
    ]