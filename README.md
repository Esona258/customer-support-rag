# Customer Support RAG Assistant

A customer support assistant that uses Retrieval-Augmented Generation (RAG) to answer new customer questions using historical ticket data.

---

## What it does
- Loads historical tickets from a CSV file
- Builds embeddings and stores them in a FAISS vector index
- Retrieves the most similar tickets for a new question
- Uses the retrieved context to generate a grounded response
- Collects optional user feedback

---

## Dataset columns
`flags`, `instruction`, `category`, `intent`, `response`

---

## How to run (local)

### 1. Create and activate a virtual environment
```bash
python -m venv venv
venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add your API key

* Copy `.env.example` to `.env`
* Set:

```
OPENAI_API_KEY=your_key_here
```

---

### 4. Build the vector store (run once)

```bash
python scripts/prepare_vectors.py
```

---

### 5. Start the app

```bash
streamlit run app.py
```

---

## Project structure

* `scripts/prepare_vectors.py` — builds and saves the FAISS vector index
* `src/rag.py` — retrieval and generation logic (RAG)
* `app.py` — Streamlit user interface




