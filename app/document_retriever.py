import re
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent

KNOWLEDGE_DIR = PROJECT_DIR / "data" / "knowledge"

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "what", "which", "who", "how", "when", "where",
    "of", "in", "on", "to", "for", "and", "or",
    "be", "it", "this", "that", "do", "does",
    "can", "should", "must", "i", "my", "our",
    "school", "please", "tell", "me",
}


def tokenize(text):
    words = re.findall(
        r"[a-z0-9]+",
        text.lower(),
    )

    return {
        word
        for word in words
        if word not in STOP_WORDS
    }


class DocumentRetriever:
    def __init__(self, knowledge_dir=KNOWLEDGE_DIR):
        self.knowledge_dir = Path(knowledge_dir)

    def load_documents(self):
        documents = []

        for path in sorted(
            self.knowledge_dir.glob("*.txt")
        ):
            text = path.read_text(
                encoding="utf-8-sig"
            )

            paragraphs = re.split(
                r"\n\s*\n",
                text,
            )

            for index, paragraph in enumerate(
                paragraphs,
                start=1,
            ):
                paragraph = paragraph.strip()

                if not paragraph:
                    continue

                documents.append({
                    "source": path.name,
                    "chunk_id": index,
                    "text": paragraph,
                })

        return documents

    def search(self, question, limit=3):
        if type(limit) is not int or not 1 <= limit <= 10:
            raise ValueError(
                "Limit must be between 1 and 10."
            )

        query_words = tokenize(question)

        if not query_words:
            return []

        results = []

        for document in self.load_documents():
            document_words = tokenize(
                document["text"]
            )

            matched_words = (
                query_words & document_words
            )

            score = len(matched_words)

            if score == 0:
                continue

            results.append({
                **document,
                "score": score,
                "matched_words": sorted(
                    matched_words
                ),
            })

        results.sort(
            key=lambda item: item["score"],
            reverse=True,
        )

        return results[:limit]


if __name__ == "__main__":
    retriever = DocumentRetriever()

    questions = [
        "What is the minimum examination pass mark?",
        "What is the attendance requirement for examinations?",
        "Where should cybersecurity incidents be reported?",
        "Can students share passwords?",
        "What is the capital of France?",
    ]

    for question in questions:
        print("\n" + "=" * 50)
        print("Question:", question)

        results = retriever.search(
            question,
            limit=2,
        )

        if not results:
            print("No relevant evidence found.")
            continue

        for result in results:
            print("\nSource:", result["source"])
            print("Chunk:", result["chunk_id"])
            print("Relevance score:", result["score"])
            print("Evidence:", result["text"])