import math
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import Settings
from .llm import answer_with_evidence, embed_text
from .models import KnowledgeChunk


def split_text(text: str, chunk_size: int = 900, overlap: int = 120) -> list[str]:
    cleaned = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not cleaned:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        chunks.append(cleaned[start:end])
        if end == len(cleaned):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    size = min(len(left), len(right))
    if size == 0:
        return 0.0
    dot = sum(float(left[i]) * float(right[i]) for i in range(size))
    left_norm = math.sqrt(sum(float(left[i]) ** 2 for i in range(size)))
    right_norm = math.sqrt(sum(float(right[i]) ** 2 for i in range(size)))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (left_norm * right_norm)))


async def ingest_document(
    session: Session,
    source: str,
    text: str,
    metadata: dict[str, Any],
    project_id: str | None,
    settings: Settings,
) -> int:
    chunks = split_text(text)
    for index, content in enumerate(chunks):
        embedding = await embed_text(content, settings)
        session.add(
            KnowledgeChunk(
                project_id=project_id,
                source=source,
                content=content,
                metadata_json={**metadata, "chunk_index": index},
                embedding=embedding,
            )
        )
    session.commit()
    return len(chunks)


async def query_knowledge(
    session: Session,
    question: str,
    project_id: str | None,
    top_k: int,
    settings: Settings,
) -> tuple[str, list[dict[str, Any]], str]:
    query_embedding = await embed_text(question, settings)
    statement = select(KnowledgeChunk)
    if project_id:
        statement = statement.where(KnowledgeChunk.project_id == project_id)
    chunks = list(session.scalars(statement))
    ranked = sorted(
        ((chunk, _cosine_similarity(query_embedding, chunk.embedding or [])) for chunk in chunks),
        key=lambda item: item[1],
        reverse=True,
    )[:top_k]
    evidence = [
        {
            "source": chunk.source,
            "content": chunk.content,
            "score": max(0.0, min(1.0, float(score))),
        }
        for chunk, score in ranked
    ]
    answer, mode = await answer_with_evidence(question, evidence, settings)
    return answer, evidence, mode
