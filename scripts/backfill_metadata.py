import argparse
import os
import sqlite3
from pathlib import Path

from agents.scout import resolve_ncbi_metadata


def main() -> int:
    parser = argparse.ArgumentParser(description="Backfill NCBI year/venue/DOI metadata for stored PMC/PubMed chunks")
    parser.add_argument("--apply", action="store_true", help="Apply changes to the metadata database")
    args = parser.parse_args()

    db_path = Path(os.getenv("METADATA_DB_PATH", "metadata.db"))
    if not db_path.exists():
        print(f"Database not found: {db_path}")
        return 1

    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT chunk_id, url, year, venue, doi FROM chunks "
        "WHERE url LIKE '%pubmed.ncbi.nlm.nih.gov%' OR url LIKE '%pmc.ncbi.nlm.nih.gov%' "
        "ORDER BY chunk_id"
    ).fetchall()

    changed = 0
    for chunk_id, url, old_year, old_venue, old_doi in rows:
        try:
            metadata = resolve_ncbi_metadata(url)
        except Exception as exc:
            print(f"SKIP {chunk_id}: {type(exc).__name__}: {exc}")
            continue

        year = metadata.get("year") or old_year
        venue = metadata.get("venue") or old_venue
        doi = metadata.get("doi") or old_doi
        if (year, venue, doi) == (old_year, old_venue, old_doi):
            continue

        changed += 1
        print(
            f"{'UPDATE' if args.apply else 'DRY-RUN'} {chunk_id}: "
            f"year={old_year}->{year}, venue={old_venue}->{venue}, doi={old_doi}->{doi}"
        )
        if args.apply:
            conn.execute(
                "UPDATE chunks SET year=?, venue=?, doi=? WHERE chunk_id=?",
                (year, venue, doi, chunk_id),
            )

    if args.apply:
        conn.commit()
    conn.close()
    print(f"{'Applied' if args.apply else 'Would update'} {changed} row(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
