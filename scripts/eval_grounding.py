import json
import re
from pathlib import Path

from coach_service.coach import answer_question


QUESTIONS_PATH = Path(__file__).resolve().parents[1] / "eval" / "questions.json"
CITATION_PATTERN = re.compile(r"\[(\d+)\]")
NUMBER_PATTERN = re.compile(r"(?<!\[)\b\d+(?:[.,]\d+)*\b(?!\])")


def percent(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "0.0%"
    return f"{100 * numerator / denominator:.1f}%"


def normalize_number(value: str) -> str:
    return value.replace(",", "").replace(" ", "")


def main() -> None:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))

    citation_total = 0
    citation_mapped = 0
    number_total = 0
    number_grounded = 0
    no_citation_answers = 0

    for question in questions:
        result = answer_question(question, auto_research=False)
        answer = result.get("answer") or ""
        sources = result.get("sources") or []

        citation_numbers = CITATION_PATTERN.findall(answer)
        if not citation_numbers:
            no_citation_answers += 1

        available_numbers = {
            int(source["number"])
            for source in sources
            if source.get("number") is not None
        }
        if not available_numbers:
            available_numbers = set(range(1, len(sources) + 1))

        citation_total += len(citation_numbers)
        citation_mapped += sum(int(number) in available_numbers for number in citation_numbers)

        cited_text = "\n".join(str(source.get("text") or "") for source in sources)
        normalized_cited_text = normalize_number(cited_text.lower())
        answer_numbers = NUMBER_PATTERN.findall(answer)
        number_total += len(answer_numbers)
        number_grounded += sum(
            normalize_number(number.lower()) in normalized_cited_text
            for number in answer_numbers
        )

    print(f"Citations mapped to returned sources: {percent(citation_mapped, citation_total)} ({citation_mapped}/{citation_total})")
    print(f"Numbers found in cited-source text: {percent(number_grounded, number_total)} ({number_grounded}/{number_total})")
    print(f"Answers with no citations: {no_citation_answers}")


if __name__ == "__main__":
    main()
