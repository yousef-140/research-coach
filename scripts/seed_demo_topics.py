from pipeline import run_pipeline

DEMO_TOPICS = (
    "creatine strength trained athletes",
    "concurrent training interference effect",
    "protein intake muscle hypertrophy",
)


def main():
    for topic in DEMO_TOPICS:
        print(f"Seeding: {topic}")
        result = run_pipeline(topic)
        print(f"Stored: {result['chunks_stored']}, evaluated: {len(result['evaluations'])}")


if __name__ == "__main__":
    main()
