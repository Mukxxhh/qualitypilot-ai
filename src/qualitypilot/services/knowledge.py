"""Lightweight retrieval-augmented quality-manual search using TF-IDF.

The local retrieval baseline works offline. It intentionally returns source excerpts so that
operators can verify the guidance instead of treating generated text as an authority.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from qualitypilot.config import MANUAL_DIR
from qualitypilot.services.generation import synthesize_grounded_answer


@dataclass(frozen=True)
class RetrievedDocument:
    source: str
    title: str
    excerpt: str
    score: float


class QualityKnowledgeBase:
    def __init__(self, manual_dir: str | Path = MANUAL_DIR) -> None:
        self.manual_dir = Path(manual_dir)
        self.documents: list[tuple[str, str, str]] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None
        self._load_documents()

    def _load_documents(self) -> None:
        for path in sorted(self.manual_dir.glob("*.md")):
            text = path.read_text(encoding="utf-8").strip()
            title = next((line.lstrip("# ").strip() for line in text.splitlines() if line.startswith("#")), path.stem)
            body = "\n".join(line for line in text.splitlines() if not line.startswith("#")).strip()
            if body:
                self.documents.append((path.name, title, body))
        if self.documents:
            self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            self.matrix = self.vectorizer.fit_transform([f"{title}. {body}" for _, title, body in self.documents])

    def retrieve(self, question: str, top_k: int = 3) -> list[RetrievedDocument]:
        if not question.strip() or self.vectorizer is None or self.matrix is None:
            return []
        query_vector = self.vectorizer.transform([question])
        scores = cosine_similarity(query_vector, self.matrix).ravel()
        ranked = scores.argsort()[::-1][:top_k]
        results = []
        for index in ranked:
            score = float(scores[index])
            if score <= 0:
                continue
            source, title, body = self.documents[int(index)]
            excerpt = body[:700].strip()
            results.append(RetrievedDocument(source, title, excerpt, round(score, 3)))
        return results

    def answer(self, question: str, top_k: int = 3) -> dict:
        matches = self.retrieve(question, top_k=top_k)
        if not matches:
            return {
                "answer": "I could not find a relevant procedure in the local quality manuals. Escalate to a qualified quality engineer.",
                "sources": [],
                "mode": "retrieval_only",
            }
        answer, mode = synthesize_grounded_answer(question, matches)
        return {
            "answer": answer,
            "sources": [
                {"source": item.source, "title": item.title, "score": item.score}
                for item in matches
            ],
            "mode": mode,
        }
