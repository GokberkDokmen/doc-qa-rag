# Document Q&A (RAG with OpenAI)

Upload a **PDF, Word (.docx) or text** file, ask a question in plain language and get a
**one-sentence answer** taken from the document. If the answer is not in the file, it
says so instead of guessing.

Built with Python, Streamlit and the OpenAI API.

## How it works

1. **Parse**: text is extracted from the file (`pypdf`, `python-docx`).
2. **Chunk**: the text is split into ~900-character pieces that overlap by 150 characters, so no sentence is lost at a boundary.
3. **Embed**: each chunk is embedded with `text-embedding-3-small` and kept in memory.
4. **Retrieve**: the question is embedded and the 4 most similar chunks are found with cosine similarity (NumPy).
5. **Answer**: `gpt-4o-mini` answers using only those chunks, at temperature 0, in one sentence. If no chunk is relevant enough, it returns *"The document does not contain this information."* without calling the model.

The logic lives in `rag.py`, separate from the UI, so it can be put behind FastAPI or Flask without changes.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # then paste your key into .env
streamlit run app.py
```

Then open http://localhost:8501.

### Getting an OpenAI API key

1. Sign in at https://platform.openai.com.
2. Go to **API keys** and choose **Create new secret key**.
3. Put it in `.env` as `OPENAI_API_KEY=sk-...`, or paste it into the app's sidebar.

A typical question costs a fraction of a cent.

## Tests

```bash
pip install pytest
python -m pytest -q
```

The tests run offline with a fake OpenAI client, so they need no API key.

## Author

Gökberk Dökmen · https://gokberkdokmen.github.io
