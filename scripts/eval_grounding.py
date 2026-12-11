import json
import re
import time
from pathlib import Path

from coach_service.coach import answer_question, is_no_answer


QUESTIONS_PATH = Path(__file__).resolve().parents[1] / "eval" / "questions.json"
CITATION_PATTERN = re.compile(r"\[(\d+)\]")
NUMBER_PATTERN = re.compile(r"(?<!\[)\b\d+(?:[.,]\d+)*\b(?!\])")
NO_SOURCES_ANSWER = "I couldn't find reliable sources that answer this yet."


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
    answered_questions = 0

    for index, question in enumerate(questions):
        try:
            result = answer_question(question, auto_research=False)
            answer = result.get("answer") or ""
            sources = result.get("sources") or []
            research_status = result.get("research_status") or "unknown"

            if not answer.strip() or answer.strip() == NO_SOURCES_ANSWER or is_no_answer(answer) or not sources:
                status = "no_answer"
            else:
                status = "answered"
                answered_questions += 1

            citation_numbers = CITATION_PATTERN.findall(answer)
            available_numbers = {
                int(source["number"])
                for source in sources
                if source.get("number") is not None
            }
            if not available_numbers:
                available_numbers = set(range(1, len(sources) + 1))

            if status == "answered":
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

            answer_preview = " ".join(answer.split())[:80]
            print(
                f"question={question} | research_status={research_status} | "
                f"sources={len(sources)} | citations={len(citation_numbers)} | "
                f"answer={answer_preview} | status={status}"
            )
        except Exception as exc:
            print(
                f"question={question} | research_status=error | sources=0 | "
                f"citations=0 | answer={type(exc).__name__}: {exc} | status=error"
            )

        if index + 1 < len(questions):
            time.sleep(3)

    print(
        f"Citations mapped to returned sources: "
        f"{percent(citation_mapped, citation_total)} ({citation_mapped}/{citation_total}) "
        f"over {answered_questions} answered questions"
    )
    print(
        f"Numbers found in cited-source text: "
        f"{percent(number_grounded, number_total)} ({number_grounded}/{number_total}) "
        f"over {answered_questions} answered questions"
    )


if __name__ == "__main__":
    main()
