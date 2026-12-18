import re


NUMBER_PATTERN = re.compile(
    r"(?<![\w.,\[\]])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*%?(?![\w.,\[\]])"
)
ARABIC_INDIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def normalize_number(value: str) -> str:
    return value.translate(ARABIC_INDIC_DIGITS).replace(",", "").replace(" ", "")


def extract_number_tokens(text: str) -> list[str]:
    return [normalize_number(match.group()) for match in NUMBER_PATTERN.finditer(text)]


def unsupported_numbers(answer: str, source_texts: list[str]) -> list[str]:
    source_numbers = set(extract_number_tokens("\n".join(source_texts)))
    return [number for number in extract_number_tokens(answer) if number not in source_numbers]