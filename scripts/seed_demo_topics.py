import time

from pipeline import run_pipeline

DEMO_TOPICS = (
    "creatine strength trained athletes",
    "concurrent training interference effect",
    "protein intake muscle hypertrophy",
)


def main():
    for topic_index, topic in enumerate(DEMO_TOPICS):
        print(f"Seeding: {topic}")
        result = run_pipeline(topic)
        scored = len(result["evaluations"])
        total = result["chunks_stored"]
        print(f"scored {scored} of {total} chunks")
        if topic_index + 1 < len(DEMO_TOPICS):
            time.sleep(10)


if __name__ == "__main__":
    main()
