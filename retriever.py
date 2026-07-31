"""
Lightweight, fully-local FAQ retriever.

Uses TF-IDF + cosine similarity (scikit-learn) instead of a downloaded
embedding model. This means:
  - No external API calls, no model downloads, no cost.
  - Works fine for a focused FAQ set (tens to a few hundred Q&A pairs).
  - You can later swap this for sentence-transformers embeddings if you
    want better handling of loosely-phrased/paraphrased questions.
"""

import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class FAQRetriever:
    def __init__(self, faq_path: str = "faq_data.json"):
        self.faq_path = Path(faq_path)
        self.faqs = json.loads(self.faq_path.read_text())
        self.questions = [f["question"] for f in self.faqs]

        # Fit TF-IDF over the FAQ questions once at startup.
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(self.questions)

    def retrieve(self, query: str, top_k: int = 3, min_score: float = 0.05):
        """Return the top_k most similar FAQ entries.

        min_score is kept low on purpose: candidates are handed to the LLM
        (see app.py), which is much better at judging relevance than a
        cosine-similarity cutoff. We just need to narrow the field.
        """
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix).flatten()

        ranked = sorted(
            zip(scores, self.faqs), key=lambda x: x[0], reverse=True
        )

        results = [
            {"score": float(score), **faq}
            for score, faq in ranked[:top_k]
            if score >= min_score
        ]
        return results


if __name__ == "__main__":
    # Quick manual test
    r = FAQRetriever()
    for q in [
        "do you guys make websites?",
        "how do i get in touch with you",
        "can you help secure my company from hackers",
        "what is the weather today",
    ]:
        print(f"\nQuery: {q}")
        for res in r.retrieve(q):
            print(f"  [{res['score']:.2f}] {res['question']} -> {res['answer'][:60]}...")
