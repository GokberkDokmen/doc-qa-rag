"""
Core retrieval-augmented generation (RAG) logic.

Pipeline:
    document bytes -> plain text -> overlapping chunks -> embeddings (in memory)
    question -> embedding -> top-k most similar chunks -> OpenAI chat -> short answer

Kept free of any UI code so it can be reused from Streamlit, FastAPI, a CLI or tests.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np

EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
NOT_FOUND = "The document does not contain this information."

SYSTEM_PROMPT = (
    "You answer questions strictly from the provided document excerpts. "
    "Reply with ONE short, direct sentence and no extra commentary. "
    f'If the excerpts do not contain the answer, reply exactly: "{NOT_FOUND}"'
)


# --------------------------------------------------------------------------- #
# 1) Parsing
# --------------------------------------------------------------------------- #
def extract_text(filename: str, data: bytes) -> str:
    """Return the plain text of a PDF, DOCX or TXT/MD file."""
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if name.endswith(".docx"):
        import docx  # python-docx

        document = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in document.paragraphs)
    if name.endswith((".txt", ".md")):
        return data.decode("utf-8", errors="ignore")
    raise ValueError("Unsupported file type. Use PDF, DOCX or TXT.")


# --------------------------------------------------------------------------- #
# 2) Chunking
# --------------------------------------------------------------------------- #
def chunk_text(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    """
    Split text into ~`size` character chunks with `overlap` characters shared
    between neighbours, so a sentence cut at a boundary still appears whole
    in one of the chunks. Breaks on whitespace where possible.
    """
    text = " ".join(text.split())  # normalise whitespace / line breaks
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start + size // 2, end)
            if space != -1:
                end = space
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


# --------------------------------------------------------------------------- #
# 3) Index + retrieval
# --------------------------------------------------------------------------- #
@dataclass
class DocIndex:
    chunks: list[str]
    vectors: np.ndarray  # shape (n_chunks, dim), L2-normalised
    meta: dict = field(default_factory=dict)

    def search(self, query_vec: np.ndarray, k: int = 4) -> list[tuple[str, float]]:
        q = query_vec / (np.linalg.norm(query_vec) or 1.0)
        scores = self.vectors @ q  # cosine similarity (vectors are normalised)
        top = np.argsort(scores)[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in top]


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


def embed(client, texts: list[str]) -> np.ndarray:
    """Embed texts in batches of 100 (well under the API's input limit)."""
    out = []
    for i in range(0, len(texts), 100):
        resp = client.embeddings.create(model=EMBED_MODEL, input=texts[i : i + 100])
        out.extend(d.embedding for d in resp.data)
    return np.array(out, dtype=np.float32)


def build_index(client, filename: str, data: bytes) -> DocIndex:
    text = extract_text(filename, data)
    chunks = chunk_text(text)
    if not chunks:
        raise ValueError("No readable text found (is the PDF a scanned image?).")
    vectors = _normalise(embed(client, chunks))
    return DocIndex(chunks, vectors, {"filename": filename, "chars": len(text)})


# --------------------------------------------------------------------------- #
# 4) Answering
# --------------------------------------------------------------------------- #
def answer(client, index: DocIndex, question: str, k: int = 4, min_score: float = 0.2):
    """Return (answer, sources). Short-circuits to NOT_FOUND on weak matches."""
    q_vec = embed(client, [question])[0]
    hits = index.search(q_vec, k=k)
    if not hits or hits[0][1] < min_score:
        return NOT_FOUND, hits

    context = "\n\n---\n\n".join(chunk for chunk, _ in hits)
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0,
        max_tokens=120,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Excerpts:\n{context}\n\nQuestion: {question}"},
        ],
    )
    return resp.choices[0].message.content.strip(), hits
