import argparse
import json
import sqlite3
from pathlib import Path

from agents.critic import study_design_score
from tools.metadata_store import METADATA_DB_PATH

DB_PATH = Path(METADATA_DB_PATH)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_pub_types(value):
    if not value:
        return []
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return []


def main():
    args = parse_args()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    rows = cursor.execute(
        "SELECT chunk_id, title, text, pub_types, credibility_score, score_breakdown FROM chunks WHERE score_breakdown IS NOT NULL"
    ).fetchall()

    print("chunk_id | title | before | after")
    updates = []
    for chunk_id, title, text, pub_types, old_score, raw_breakdown in rows:
        try:
            breakdown = json.loads(raw_breakdown)
        except (json.JSONDecodeError, TypeError):
            continue

        design, reason = study_design_score(load_pub_types(pub_types), title or "", text or "")
        required = ("venue_trust", "recency", "verifiability", "relevance", "bias")
        if any(name not in breakdown for name in required):
            continue

        final_score = sum(float(breakdown[name]["score"]) for name in required) + design
        relevance = float(breakdown["relevance"]["score"])
        if relevance < 0.3:
            final_score = min(final_score, 1.0)
        final_score = round(max(0.0, min(5.0, final_score)), 1)

        old_score_value = float(old_score) if old_score is not None else None
        if args.dry_run and old_score_value == final_score:
            continue
        print(f"{chunk_id} | {(title or '')[:45]} | {old_score_value} | {final_score}")

        breakdown["study_design"] = {"score": round(design, 1), "reason": reason}
        updates.append((final_score, json.dumps(breakdown), chunk_id))

    if args.apply:
        cursor.executemany(
            "UPDATE chunks SET credibility_score = ?, score_breakdown = ? WHERE chunk_id = ?",
            updates,
        )
        conn.commit()
    conn.close()


if __name__ == "__main__":
    main()
