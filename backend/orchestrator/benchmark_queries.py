from semantic_retrieval import SemanticRetriever


TEST_QUERIES = [
    "What healthcare bills are proposed in Texas?",
    "What education bills are proposed in Texas?",
    "What tax bills are proposed in Texas?",
    "What housing bills are proposed in Texas?",
    "List some Texas bills.",
]


def main():
    retriever = SemanticRetriever()

    for query in TEST_QUERIES:
        print("=" * 80)
        print(f"QUERY: {query}")
        print("-" * 80)

        try:
            results = retriever.search(query, top_k=5)
        except Exception as e:
            print(f"ERROR: {e}")
            continue

        if not results:
            print("No results found.")
            continue

        for i, doc in enumerate(results, start=1):
            print(
                f"{i}. {doc.get('bill_id')} | "
                f"{doc.get('title')} | "
                f"{doc.get('policy_area')} | "
                f"score={doc.get('score')}"
            )
        print()


if __name__ == "__main__":
    main()