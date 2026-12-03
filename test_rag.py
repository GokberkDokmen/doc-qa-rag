"""
Offline tests: no API key needed. A fake client stands in for OpenAI, using a
bag-of-words embedding so retrieval behaves realistically.

Run:  python -m pytest -q
"""
import re
from types import SimpleNamespace

import numpy as np

import rag

VOCAB = {}


def _vec(text):
    v = np.zeros(512, dtype=np.float32)
    for w in re.findall(r"[a-z]+", text.lower()):
        v[VOCAB.setdefault(w, len(VOCAB) % 512)] = 1.0  # word presence
    return v


class FakeClient:
    def __init__(self):
        self.last_prompt = None
        self.embeddings = SimpleNamespace(create=self._embed)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat))

    def _embed(self, model, input):
        return SimpleNamespace(data=[SimpleNamespace(embedding=_vec(t)) for t in input])

    def _chat(self, **kw):
        self.last_prompt = kw["messages"][-1]["content"]
        msg = SimpleNamespace(content="The notice period is 30 days.")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


DOC = (
    "Employment contract. The employee works remotely from Istanbul. "
    + "Filler sentence about general company policy. " * 60
    + "The notice period for termination is 30 days in writing. "
    + "More filler text about holidays and benefits. " * 60
)


def test_chunks_overlap_and_cover_text():
    chunks = rag.chunk_text(DOC, size=300, overlap=50)
    assert len(chunks) > 5
    assert all(len(c) <= 300 for c in chunks)
    assert any("notice period" in c for c in chunks)


def test_txt_extraction():
    assert "hello" in rag.extract_text("a.txt", b"hello world")


def test_retrieval_finds_relevant_chunk_and_answers():
    client = FakeClient()
    index = rag.build_index(client, "contract.txt", DOC.encode())
    reply, hits = rag.answer(client, index, "What is the notice period for termination?")
    assert "notice period" in hits[0][0]
    assert "notice period" in client.last_prompt
    assert reply == "The notice period is 30 days."


def test_unrelated_question_returns_not_found_without_calling_chat():
    client = FakeClient()
    index = rag.build_index(client, "contract.txt", DOC.encode())
    reply, _ = rag.answer(client, index, "zebra quantum volcano?")
    assert reply == rag.NOT_FOUND
    assert client.last_prompt is None
