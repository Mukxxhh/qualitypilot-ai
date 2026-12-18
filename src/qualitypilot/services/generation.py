"""Optional LLM synthesis over retrieved, local quality-manual passages."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from qualitypilot.services.knowledge import RetrievedDocument


def synthesize_grounded_answer(question: str, passages: list[RetrievedDocument]) -> tuple[str, str]:
    """Use an optional OpenAI model; fall back to source excerpts when not configured.

    The function never sends a question to a model unless OPENAI_API_KEY is explicitly set.
    Only retrieved manual excerpts are supplied as context. The caller still returns source IDs.
    """
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or not passages:
        fallback = "\n\n".join(f"**{item.title}** ({item.source}): {item.excerpt}" for item in passages)
        return (
            "Relevant guidance from the local quality manuals is listed below. Verify the current "
            "procedure revision before acting.\n\n" + fallback,
            "tfidf_retrieval",
        )

    try:
        from openai import OpenAI

        model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        client = OpenAI(api_key=api_key, timeout=20.0, max_retries=1)
        context = "\n\n".join(
            f"SOURCE: {item.source}\nTITLE: {item.title}\nPASSAGE: {item.excerpt}"
            for item in passages
        )
        response = client.responses.create(
            model=model,
            instructions=(
                "You are a careful manufacturing quality-manual assistant. Answer only from the "
                "provided passages. Do not invent standards, tolerances, or procedures. If the "
                "passages do not answer the question, say so and recommend escalation to an "
                "authorised quality engineer. Keep the answer concise and cite source filenames. "
                "State that the answer is decision support, not final product disposition."
            ),
            input=f"QUESTION:\n{question}\n\nRETRIEVED MANUAL PASSAGES:\n{context}",
        )
        answer = (response.output_text or "").strip()
        if answer:
            return answer, "llm_grounded_rag"
    except Exception:
        # Keep the service available if the optional remote model is unavailable.
        pass

    fallback = "\n\n".join(f"**{item.title}** ({item.source}): {item.excerpt}" for item in passages)
    return (
        "The optional language-model service was unavailable. Retrieved manual passages are shown "
        "below; verify the current procedure revision before acting.\n\n" + fallback,
        "tfidf_retrieval_fallback",
    )
