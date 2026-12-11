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


def source_summary(sources: list) -> str:
    summaries = []
    for number, source in enumerate(sources, start=1):
        summaries.append(
            json.dumps(
                {
                    "number": number,
                    "title": source.get("title"),
                    "url": source.get("url"),
                    "text": source.get("text"),
                },
                ensure_ascii=False,
            )
        )
    return "[" + ", ".join(summaries) + "]"


def main() -> None:
    groups = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))

    in_scope = groups["in_scope"]
    out_of_scope = groups["out_of_scope"]

    answered_in_scope = 0
    no_answer_out_of_scope = 0
    citation_total = 0
    citation_mapped = 0
    number_total = 0
    number_grounded = 0

    index = 0
    false_answers = []
    for group_name, questions in (
        ("in_scope", in_scope),
        ("out_of_scope", out_of_scope),
    ):
        for question in questions:
            try:
                result = answer_question(question, auto_research=False)
                answer = result.get("answer") or ""
                sources = result.get("sources") or []

                if not answer.strip() or answer.strip() == NO_SOURCES_ANSWER or is_no_answer(answer) or not sources:
                    status = "no_answer"
                else:
                    status = "answered"

                citation_numbers = CITATION_PATTERN.findall(answer)
                answer_preview = " ".join(answer.split())[:80]
                print(
                    f"group={group_name} | question={question} | status={status} | "
                    f"sources={len(sources)} | citations={len(citation_numbers)} | "
                    f"answer={answer_preview}"
                )

                if group_name == "in_scope" and status == "answered":
                    answered_in_scope += 1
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

                if group_name == "out_of_scope" and status == "no_answer":
                    no_answer_out_of_scope += 1

                if group_name == "out_of_scope" and status == "answered":
                    false_answers.append((question, answer, sources))
            except Exception as exc:
                print(
                    f"group={group_name} | question={question} | status=error | "
                    f"sources=0 | citations=0 | answer={type(exc).__name__}: {exc}"
                )

            index += 1
            if index < len(in_scope) + len(out_of_scope):
                time.sleep(3)

    print(
        f"In-scope answer rate: {percent(answered_in_scope, len(in_scope))} "
        f"({answered_in_scope}/{len(in_scope)})"
    )
    print(
        f"Out-of-scope refusal rate: {percent(no_answer_out_of_scope, len(out_of_scope))} "
        f"({no_answer_out_of_scope}/{len(out_of_scope)})"
    )

    for question, answer, sources in false_answers:
        print(
            f"FALSE ANSWER | question={question} | answer={answer} | "
            f"sources={source_summary(sources)}"
        )

    print(
        f"Citations mapped to returned sources: "
        f"{percent(citation_mapped, citation_total)} ({citation_mapped}/{citation_total}) "
        f"over {answered_in_scope} answered in-scope questions"
    )
    print(
        f"Numbers found in cited-source text: "
        f"{percent(number_grounded, number_total)} ({number_grounded}/{number_total}) "
        f"over {answered_in_scope} answered in-scope questions"
    )


if __name__ == "__main__":
    main()
