import sqlite3
import datetime
import json
import os
import re
from pathlib import Path


METADATA_DB_PATH = os.getenv("METADATA_DB_PATH", "metadata.db")


class MetadataStore:
    def __init__(self):
        db_path = Path(METADATA_DB_PATH)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = str(db_path)
        connn = sqlite3.connect(db_path)
        cursor = connn.cursor()
        self.conn = connn
        self.cursor = cursor
        self.cursor.execute('''
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id TEXT PRIMARY KEY,
            text TEXT,
            url TEXT,
            title TEXT,
            topic TEXT,
            credibility_score REAL DEFAULT NULL,
            faiss_position INTEGER DEFAULT NULL
        )
    ''')
        self._ensure_chunk_columns()
        self.cursor.execute('''
        CREATE TABLE IF NOT EXISTS subscriptions (
            topic TEXT PRIMARY KEY,
            frequency TEXT,
            last_run TEXT)
    ''')
        self.conn.commit()

        self.cursor.execute('''
        CREATE TABLE IF NOT EXISTS digests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            topic TEXT,
            content TEXT,
            created_at TEXT)''')
        self.conn.commit()

        self.cursor.execute('''
        CREATE TABLE IF NOT EXISTS jobs (
            job_id TEXT PRIMARY KEY,
            topic TEXT,
            status TEXT,
            result TEXT DEFAULT NULL,
            error TEXT DEFAULT NULL,
            created_at TEXT,
            finished_at TEXT DEFAULT NULL)''')
        self.conn.commit()

    def get_library_counts(self):
        self.cursor.execute(
            "SELECT COUNT(*), COUNT(DISTINCT topic) FROM chunks"
        )
        chunk_count, topic_count = self.cursor.fetchone()
        return {"chunks": chunk_count, "topics": topic_count}

    def is_faiss_index_consistent(self, index):
        self.cursor.execute("SELECT MAX(faiss_position) FROM chunks")
        max_position = self.cursor.fetchone()[0]
        metadata_count = (max_position + 1) if max_position is not None else 0
        return metadata_count == index.ntotal

    def _ensure_chunk_columns(self):
        columns = {
            row[1]: row[1]
            for row in self.cursor.execute("PRAGMA table_info(chunks)").fetchall()
        }
        migrations = {
            "year": "INTEGER",
            "venue": "TEXT",
            "doi": "TEXT",
            "citation_count": "INTEGER",
            "pub_types": "TEXT",
            "source_type": "TEXT",
            "score_breakdown": "TEXT",
        }
        for name, column_type in migrations.items():
            if name not in columns:
                self.cursor.execute(f"ALTER TABLE chunks ADD COLUMN {name} {column_type}")
        self.conn.commit()

    def insert_chunk(self, chunk_id, text, url, title, topic, faiss_position,
                     year=None, venue=None, doi=None, citation_count=None,
                     pub_types=None, source_type=None, commit=True):
        self.cursor.execute(
            '''
            INSERT INTO chunks (
                chunk_id, text, url, title, topic, faiss_position,
                year, venue, doi, citation_count, pub_types, source_type
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''',
            (chunk_id, text, url, title, topic, faiss_position, year, venue, doi,
             citation_count, json.dumps(pub_types or []), source_type)
        )
        if commit:
            self.conn.commit()

    def url_exists(self, url):
        self.cursor.execute(
            'SELECT 1 FROM chunks WHERE url = ? LIMIT 1',
            (url,)
        )
        row = self.cursor.fetchone()
        return row is not None

    def update_score(self, chunk_id: str, score: float, score_breakdown=None):
        self.cursor.execute(
            "UPDATE chunks SET credibility_score = ?, score_breakdown = ? WHERE chunk_id = ?",
            (score, json.dumps(score_breakdown) if score_breakdown is not None else None, chunk_id)
        )
        self.conn.commit()

    def get_unscored_chunks(self, topic: str):
        self.cursor.execute(
            """SELECT chunk_id, text, url, title, year, venue, doi,
                      citation_count, pub_types, source_type
               FROM chunks WHERE topic = ? AND credibility_score IS NULL""",
            (topic,)
        )
        return self.cursor.fetchall()

    def get_chunk_by_position(self, faiss_position):
        self.cursor.execute(
            '''SELECT chunk_id, text, url, title, credibility_score,
                      year, venue, doi, citation_count, pub_types,
                      source_type, score_breakdown, topic
               FROM chunks WHERE faiss_position = ?''',
            (faiss_position,)
        )
        return self.fetchone()

    def add_subscription(self, topic, frequency):
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        self.cursor.execute(
            '''
            INSERT OR REPLACE INTO subscriptions (topic, frequency, last_run)
            VALUES (?, ?, ?)
            ''',
            (topic, frequency, now)
        )
        self.conn.commit()

    def get_due_subscriptions(self):
        self.cursor.execute("SELECT topic, frequency, last_run FROM subscriptions")
        all_subs = self.cursor.fetchall()

        frequency_days = {
            "daily": 1,
            "weekly": 7,
            "monthly": 30
        }
        now = datetime.datetime.now()
        due = []

        for topic, frequency, last_run in all_subs:
            last_run_date = datetime.datetime.strptime(last_run, "%Y-%m-%d %H:%M:%S")
            required_days = frequency_days.get(frequency, 1)
            days_passed = (now - last_run_date).days
            if days_passed >= required_days:
                due.append((topic, frequency))

        return due

    def get_subscription(self, topic):
        self.cursor.execute(
            "SELECT topic, frequency, last_run FROM subscriptions WHERE lower(topic) = lower(?)",
            (topic,),
        )
        return self.cursor.fetchone()

    def get_chunk_by_id(self, chunk_id):
        self.cursor.execute(
            '''SELECT chunk_id, text, url, title, credibility_score,
                      year, venue, doi, citation_count, pub_types,
                      source_type, score_breakdown
               FROM chunks WHERE chunk_id = ?''',
            (chunk_id,)
        )
        return self.fetchone()

    def fetchone(self):
        row = self.cursor.fetchone()
        if not row:
            return None
        values = list(row)
        if len(values) >= 12 and values[11]:
            try:
                values[11] = json.loads(values[11])
            except (json.JSONDecodeError, TypeError):
                values[11] = None
        if len(values) >= 10 and values[9]:
            try:
                values[9] = json.loads(values[9])
            except (json.JSONDecodeError, TypeError):
                values[9] = []
        return tuple(values)

    def save_digest(self, topic, content):
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.cursor.execute(
            "INSERT INTO digests (topic, content, created_at) VALUES (?, ?, ?)",
            (topic, content, now)
        )
        self.conn.commit()

    def get_latest_digest(self, topic):
        self.cursor.execute(
            "SELECT content, created_at FROM digests WHERE topic = ? ORDER BY id DESC LIMIT 1",
            (topic,)
        )
        return self.cursor.fetchone()

    def create_job(self, job_id, topic):
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.cursor.execute(
            "INSERT INTO jobs (job_id, topic, status, created_at) VALUES (?, ?, 'running', ?)",
            (job_id, topic, now)
        )
        self.conn.commit()

    def get_running_job(self, topic):
        self.cursor.execute(
            "SELECT job_id FROM jobs WHERE topic = ? AND status = 'running' LIMIT 1",
            (topic,)
        )
        row = self.cursor.fetchone()
        return row[0] if row else None

    def finish_job(self, job_id, status, result=None, error=None):
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.cursor.execute(
            "UPDATE jobs SET status = ?, result = ?, error = ?, finished_at = ? WHERE job_id = ?",
            (status, result, error, now, job_id)
        )
        self.conn.commit()

    def get_job(self, job_id):
        self.cursor.execute(
            "SELECT job_id, topic, status, result, error, created_at, finished_at FROM jobs WHERE job_id = ?",
            (job_id,)
        )
        return self.cursor.fetchone()

    def fail_stale_jobs(self):
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.cursor.execute(
            "UPDATE jobs SET status = 'failed', error = 'server restarted', finished_at = ? WHERE status = 'running'",
            (now,)
        )
        self.conn.commit()
        return self.cursor.rowcount

    def remove_subscription(self, topic):
        self.cursor.execute(
            "DELETE FROM subscriptions WHERE topic = ?",
            (topic,)
        )
        self.conn.commit()
        return self.cursor.rowcount

    def begin_chunk_transaction(self):
        self.conn.execute("BEGIN")

    def commit_chunk_transaction(self):
        self.conn.commit()

    def rollback_chunk_transaction(self):
        self.conn.rollback()

    def batch_update_scores(self, scores):
        for chunk_id, (score, score_breakdown) in scores.items():
            self.cursor.execute(
                "UPDATE chunks SET credibility_score = ?, score_breakdown = ? WHERE chunk_id = ?",
                (score, json.dumps(score_breakdown), chunk_id),
            )
        self.conn.commit()

    def doi_exists(self, doi):
        if not doi:
            return False
        normalized_doi = doi.lower().replace("https://doi.org/", "").replace("http://doi.org/", "")
        self.cursor.execute('SELECT doi FROM chunks WHERE doi IS NOT NULL')
        for (stored_doi,) in self.cursor.fetchall():
            stored_normalized = stored_doi.lower().replace("https://doi.org/", "").replace("http://doi.org/", "")
            if stored_normalized == normalized_doi:
                return True
        return False

    def title_exists(self, title):
        if not title:
            return False
        normalized_title = normalize_title(title)
        self.cursor.execute('SELECT title FROM chunks WHERE title IS NOT NULL')
        for (stored_title,) in self.cursor.fetchall():
            if normalize_title(stored_title) == normalized_title:
                return True
        return False


def normalize_title(title):
    return re.sub(r"[^a-z0-9]", "", (title or "").lower())