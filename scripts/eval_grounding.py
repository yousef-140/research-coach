import json
import os
import re
import time
from pathlib import Path

from coach_service.coach import answer_question, is_no_answer
from scripts.eval_metrics import (
    NUMBER_PATTERN,
    extract_number_tokens,
    normalize_number,
    citation_number_checks,
    unsupported_numbers as find_unsupported_numbers,
)


QUESTIONS_PATH = Path(__file__).resolve().parents[1] / "eval" / "questions.json"
CITATION_PATTERN = re.compile(r"\[(\d+)\]")
NO_SOURCES_ANSWER = "I couldn't find reliable sources that answer this yet."


def percent(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "0.0%"
    return f"{100 * numerator / denominator:.1f}%"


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


def env_sleep_seconds() -> float:
    try:
        return max(0.0, float(os.getenv("EVAL_SLEEP", "15")))
    except ValueError:
        return 15.0


def answer_with_retries(question: str):
    for retry_index, backoff in enumerate((0, 30, 60)):
        if backoff:
            time.sleep(backoff)
        try:
            return answer_question(question, auto_research=False), None
        except Exception as exc:
            if retry_index == 2:
                return None, exc


def sentence_for_number(answer: str, number: str) -> str:
    number_positions = [
        match.start()
        for match in NUMBER_PATTERN.finditer(answer)
        if normalize_number(match.group()) == number
    ]
    if not number_positions:
        return ""
    position = number_positions[0]
    start = max(answer.rfind("\n", 0, position), answer.rfind(". ", 0, position), answer.rfind("? ", 0, position), answer.rfind("! ", 0, position))
    end_candidates = [answer.find("\n", position), answer.find(". ", position), answer.find("? ", position), answer.find("! ", position)]
    end_candidates = [value for value in end_candidates if value >= 0]
    end = min(end_candidates) + 1 if end_candidates else len(answer)
    return " ".join(answer[max(start + 1, 0):end].split())


def unsupported_numbers(answer: str, sources: list) -> list:
    source_texts = [str(source.get("text") or "") for source in sources]
    mismatches = []
    for number in find_unsupported_numbers(answer, source_texts):
        if number:
            mismatches.append({
                "number": number,
                "sentence": sentence_for_number(answer, number),
                "titles": [str(source.get("title") or "Untitled") for source in sources],
            })
    return mismatches


def main() -> None:
    from tools.metadata_store import MetadataStore

    library_counts = MetadataStore().get_library_counts()
    print(
        f"Library: chunks={library_counts['chunks']} | "
        f"distinct topics={library_counts['topics']}"
    )
    if library_counts["chunks"] == 0:
        print("Library is empty. Run scripts/seed_demo_topics.py before evaluation.")
        return

    groups = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    in_scope = groups["in_scope"]
    out_of_scope = groups["out_of_scope"]

    counts = {
        "in_scope": {"answered": 0, "no_answer": 0, "error": 0},
        "out_of_scope": {"answered": 0, "no_answer": 0, "error": 0},
    }
    refusal_counts = {"no_sources": 0, "llm_declined": 0, "unknown": 0}
    unanswered_in_scope = []
    false_answers = []
    answered_rows = []

    citation_total = 0
    citation_mapped = 0
    number_total = 0
    number_grounded = 0
    per_citation_number_total = 0
    per_citation_number_grounded = 0
    uncited_number_total = 0
    citation_number_mismatches = []
    uncited_number_rows = []

    all_questions = [("in_scope", question) for question in in_scope] + [("out_of_scope", question) for question in out_of_scope]
    sleep_seconds = env_sleep_seconds()

    for index, (group_name, question) in enumerate(all_questions):
        result, exc = answer_with_retries(question)

        if exc is not None:
            status = "error"
            answer = ""
            sources = []
            print(
                f"group={group_name} | question={question} | status=error | "
                f"sources=0 | citations=0 | answer={type(exc).__name__}: {exc}"
            )
        else:
            answer = result.get("answer") or ""
            sources = result.get("sources") or []
            if not answer.strip() or answer.strip() == NO_SOURCES_ANSWER or is_no_answer(answer) or not sources:
                status = "no_answer"
                reason = result.get("refusal_reason") or "unknown"
                refusal_counts[reason if reason in refusal_counts else "unknown"] += 1
            else:
                status = "answered"

            citation_numbers = CITATION_PATTERN.findall(answer)
            answer_preview = " ".join(answer.split())[:80]
            print(
                f"group={group_name} | question={question} | status={status} | "
                f"sources={len(sources)} | citations={len(citation_numbers)} | "
                f"answer={answer_preview}"
            )

        counts[group_name][status] += 1

        if group_name == "in_scope" and status != "answered":
            unanswered_in_scope.append((question, status))

        if status == "answered":
            answered_rows.append((group_name, question, answer, sources))

            if group_name == "out_of_scope":
                false_answers.append((question, answer, sources))

            if group_name == "in_scope":
                available_numbers = {
                    int(source["number"])
                    for source in sources
                    if source.get("number") is not None
                }
                if not available_numbers:
                    available_numbers = set(range(1, len(sources) + 1))

                citation_numbers = CITATION_PATTERN.findall(answer)
                citation_total += len(citation_numbers)
                citation_mapped += sum(int(number) in available_numbers for number in citation_numbers)

                cited_text = "\n".join(str(source.get("text") or "") for source in sources)
                source_numbers = set(extract_number_tokens(cited_text))
                answer_numbers = extract_number_tokens(answer)
                number_total += len(answer_numbers)
                number_grounded += sum(
                    number in source_numbers
                    for number in answer_numbers
                )
                number_mismatches, uncited_numbers = citation_number_checks(answer, sources)
                cited_answer_number_pairs = sum(
                    len(extract_number_tokens(sentence))
                    * len(CITATION_PATTERN.findall(sentence))
                    for sentence in re.split(r"(?<=[.!?])\s+|\n+", answer)
                    if CITATION_PATTERN.search(sentence)
                )
                per_citation_number_total += cited_answer_number_pairs
                per_citation_number_grounded += cited_answer_number_pairs - len(number_mismatches)
                uncited_number_total += len(uncited_numbers)
                citation_number_mismatches.extend((question, item) for item in number_mismatches)
                uncited_number_rows.extend((question, item) for item in uncited_numbers)

        if index + 1 < len(all_questions):
            time.sleep(sleep_seconds)

    print(
        f"in_scope rows: answered={counts['in_scope']['answered']} "
        f"no_answer={counts['in_scope']['no_answer']} "
        f"error={counts['in_scope']['error']}"
    )
    print(
        f"out_of_scope rows: answered={counts['out_of_scope']['answered']} "
        f"no_answer={counts['out_of_scope']['no_answer']} "
        f"error={counts['out_of_scope']['error']}"
    )
    print(
        "Refusals: "
        f"retrieval/no_sources={refusal_counts['no_sources']} | "
        f"LLM declined={refusal_counts['llm_declined']} | "
        f"unattributed={refusal_counts['unknown']}"
    )

    for group_name in ("in_scope", "out_of_scope"):
        print(
            f"{group_name}: errors: {counts[group_name]['error']} (excluded)"
        )

    in_scope_valid = counts["in_scope"]["answered"] + counts["in_scope"]["no_answer"]
    out_scope_valid = counts["out_of_scope"]["answered"] + counts["out_of_scope"]["no_answer"]
    print(
        f"In-scope answer rate: {percent(counts['in_scope']['answered'], in_scope_valid)} "
        f"({counts['in_scope']['answered']}/{in_scope_valid})"
    )
    print(
        f"Out-of-scope refusal rate: {percent(counts['out_of_scope']['no_answer'], out_scope_valid)} "
        f"({counts['out_of_scope']['no_answer']}/{out_scope_valid})"
    )

    total_errors = counts["in_scope"]["error"] + counts["out_of_scope"]["error"]
    if total_errors:
        print("INCOMPLETE RUN - do not compare or publish these numbers")

    for question, answer, sources in false_answers:
        print(
            f"FALSE ANSWER | question={question} | answer={answer} | "
            f"sources={source_summary(sources)}"
        )

    for question, status in unanswered_in_scope:
        print(f"IN-SCOPE NOT ANSWERED | question={question} | status={status}")

    for group_name, question, answer, sources in answered_rows:
        mismatches = unsupported_numbers(answer, sources)
        for mismatch in mismatches:
            print(
                f"UNSUPPORTED NUMBER | question={question} | number={mismatch['number']} | "
                f"sentence={mismatch['sentence']} | "
                f"cited_titles={json.dumps(mismatch['titles'], ensure_ascii=False)}"
            )

    for question, mismatch in citation_number_mismatches:
        print(
            f"CITATION NUMBER MISMATCH | question={question} | citation=[{mismatch['citation']}] | "
            f"number={mismatch['number']} | sentence={mismatch['sentence']}"
        )
    for question, item in uncited_number_rows:
        print(
            f"UNCITED NUMBER | question={question} | number={item['number']} | "
            f"sentence={item['sentence']}"
        )

    print(
        f"Citations mapped to returned sources: "
        f"{percent(citation_mapped, citation_total)} ({citation_mapped}/{citation_total}) "
        f"over {counts['in_scope']['answered']} answered in-scope questions"
    )
    print(
        f"Numbers found in any returned-source text: "
        f"{percent(number_grounded, number_total)} ({number_grounded}/{number_total}) "
        f"over {counts['in_scope']['answered']} answered in-scope questions"
    )
    print(
        f"Cited-sentence numbers found in their cited source: "
        f"{percent(per_citation_number_grounded, per_citation_number_total)} "
        f"({per_citation_number_grounded}/{per_citation_number_total})"
    )
    print(f"Numbers in uncited sentences: {uncited_number_total}")


if __name__ == "__main__":
    main()
