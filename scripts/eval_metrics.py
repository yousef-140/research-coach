import re


NUMBER_PATTERN = re.compile(
    r"(?<![\w,\[\]])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*%?(?!\w|,\d|\.\d|\])"
)
ARABIC_INDIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def normalize_number(value: str) -> str:
    return value.translate(ARABIC_INDIC_DIGITS).replace(",", "").replace(" ", "")


def extract_number_tokens(text: str) -> list[str]:
    return [normalize_number(match.group()) for match in NUMBER_PATTERN.finditer(text)]


def unsupported_numbers(answer: str, source_texts: list[str]) -> list[str]:
    source_numbers = set(extract_number_tokens("\n".join(source_texts)))
    return [number for number in extract_number_tokens(answer) if number not in source_numbers]


def citation_number_checks(answer: str, sources: list[dict]) -> tuple[list[dict], list[dict]]:
    source_by_number = {
        int(source.get("number") or index): str(source.get("text") or "")
        for index, source in enumerate(sources, start=1)
    }
    mismatches = []
    uncited = []
    sentences = re.split(r"(?<=[.!?])\s+|\n+", answer)
    for sentence in sentences:
        numbers = extract_number_tokens(sentence)
        if not numbers:
            continue
        citations = [int(value) for value in re.findall(r"\[(\d+)\]", sentence)]
        if not citations:
            uncited.extend({"number": number, "sentence": sentence.strip()} for number in numbers)
            continue
        for citation in citations:
            source_numbers = set(
                extract_number_tokens(source_by_number.get(citation, ""))
            )
            mismatches.extend(
                {
                    "citation": citation,
                    "number": number,
                    "sentence": sentence.strip(),
                }
                for number in numbers
                if number not in source_numbers
            )
    return mismatches, uncited