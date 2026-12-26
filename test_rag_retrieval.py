
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

NOTES_PATH = Path(__file__).with_name("aicup_notes.txt")

TOP_K = 3
THRESHOLD = 0.10  # Temporary experimental threshold


def load_chunks():
    text = NOTES_PATH.read_text(encoding="utf-8").strip()

    # Split by Markdown headings, keeping each heading
    # together with its corresponding content.
    sections = text.split("\n# ")

    chunks = []
    for index, section in enumerate(sections):
        section = section.strip()

        if index > 0:
            section = "# " + section

        if section:
            chunks.append(section)

    return chunks


def retrieve(question, chunks):
    vectorizer = TfidfVectorizer(
    analyzer="word",
    stop_words="english",
    ngram_range=(1, 2)
        
    )

    matrix = vectorizer.fit_transform(chunks)
    query_vector = vectorizer.transform([question])

    scores = cosine_similarity(query_vector, matrix).ravel()
    order = scores.argsort()[::-1][:TOP_K]

    return [
        (int(i) + 1, chunks[i], float(scores[i]))
        for i in order
    ]


TEST_QUESTIONS = [
    (
        "Competition labels",
        "What are the three labels used in the AI CUP solar defect submission?"
    ),
    (
        "Hotspot troubleshooting",
        "My YOLO model detects solar panels well but misses many hotspots. "
        "How can I improve hotspot detection?"
    ),
    (
        "General ML knowledge",
        "What is the purpose of the Adam optimizer?"
    ),
    (
        "Unrelated information",
        "What is the cafeteria lunch menu tomorrow?"
    ),
]


if __name__ == "__main__":
    chunks = load_chunks()

    print("Total knowledge chunks:", len(chunks))
    print("Similarity threshold:", THRESHOLD)

    for topic, question in TEST_QUESTIONS:
        print("\n" + "=" * 65)
        print("TOPIC:", topic)
        print("QUESTION:", question)

        results = retrieve(question, chunks)

        accepted = []

        for passage_id, text, score in results:
            status = (
                "ACCEPT"
                if score >= THRESHOLD
                else "REJECT"
            )

            print(
                f"\nPassage {passage_id}"
                f" | Similarity: {score:.4f}"
                f" | {status}"
            )
            print(text[:350].replace("\n", " "))

            if score >= THRESHOLD:
                accepted.append((passage_id, text, score))

        if accepted:
            print("\nDECISION: Use retrieved context as reference.")
        else:
            print("\nDECISION: No sufficiently similar passage.")
            print("Do not force the model to cite the RAG notes.")
