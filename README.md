# 🔍 PubMed Mini Search Engine

An Information Retrieval final project: a Streamlit app that searches PubMed through the NCBI Entrez API, preprocesses article abstracts, and builds a persistent inverted index for keyword search.

## Features

- **ID Search:** fetch a single article by its PMID (title, authors, journal, date, abstract).
- **Query Search:** search PubMed by relevance with a year range and up to 100 results, then export them as CSV.
- **Evaluation:** view Precision@k, Recall@k and F1 for each query in the session.
- **Inverted Index Search:** search indexed abstracts by keyword. Multiple terms are combined with Boolean AND.

## How It Works

```
PubMed (Entrez API) → Abstracts → Preprocessing → Inverted Index → Boolean search
```

Preprocessing steps, applied to both documents and index queries:

1. Regex tokenization
2. Lowercasing and removal of non-alphabetic tokens
3. English stopword removal (NLTK)
4. Porter stemming
5. WordNet lemmatization

The index maps each term to a set of PMIDs and is saved to `invertedIDX.pkl`, so it grows across sessions.

## Tech Stack

Python, Streamlit, Biopython, NLTK, pandas

## Getting Started

```bash
git clone https://github.com/omar-atwa16/Information-Retrieval-Final-Project.git
cd Information-Retrieval-Final-Project

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install streamlit biopython nltk pandas
streamlit run App.py
```

The app opens at `http://localhost:8501`. The required NLTK data downloads on first run.

NCBI asks API users to identify themselves, so set `Entrez.email` in `App.py` to your own address.

## Project Structure

```
├── App.py             # Preprocessing, indexing, retrieval, evaluation and UI
└── invertedIDX.pkl    # Prebuilt inverted index
```

## Limitations

- **Evaluation is illustrative only.** PubMed provides no ground truth, so every retrieved document is assumed relevant. Precision@k is therefore always 1.0, and the scores do not measure search quality.
- Index search is unranked.
- Article details are cached per session. After a restart, index search lists matching PMIDs but shows details only for articles fetched again.
- `invertedIDX.pkl` is a Python pickle. Only load index files you trust.
