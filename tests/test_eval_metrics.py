from scripts.eval_metrics import extract_number_tokens, unsupported_numbers


def test_number_tokens_match_only_complete_numbers():
    source_texts = ["15; 2015; 0.5; 5.5"]

    assert unsupported_numbers("5", source_texts) == ["5"]


def test_number_tokens_match_commas_arabic_digits_and_percent_spacing():
    source_text = "1000 ٥ %"

    assert extract_number_tokens("1,000 5%") == ["1000", "5%"]
    assert unsupported_numbers("1,000 5%", [source_text]) == []