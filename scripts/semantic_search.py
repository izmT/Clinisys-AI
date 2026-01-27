# scripts/semantic_search.py
#Test the semantic search with the FAISS index
from __future__ import annotations

import sys
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
#from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EMB_DIR = PROJECT_ROOT / "embeddings" / "faiss_index"


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python scripts/semantic_search.py "your question here"')
        sys.exit(1)

    query = sys.argv[1]

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vs = FAISS.load_local(
        str(EMB_DIR),
        embeddings,
        allow_dangerous_deserialization=True
    )

    docs = vs.similarity_search(query, k=3)

    print("\nQUERY:", query)
    for i, d in enumerate(docs, 1):
        print("\n" + "=" * 80)
        print(f"TOP {i} | source={d.metadata.get('source')}")
        print(d.page_content[:600])


if __name__ == "__main__":
    main()
