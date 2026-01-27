# scripts/structured_answer.py

"""This script represents an early structured approach based solely on semantic retrieval.
Its limitations motivated the introduction of a Knowledge Graph as a deterministic reasoning layer."""

from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
#from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EMB_DIR = PROJECT_ROOT / "embeddings" / "faiss_index" # Path to the FAISS index directory


# -----------------------------------------
# Filtering and extraction utilities
# -----------------------------------------


def filter_by_keyword(docs, keyword: str):
    return [d for d in docs if keyword.lower() in d.page_content.lower()]


def extract_tests_for_client(text: str, client_name: str):
    lines = text.splitlines()
    return [l.strip("- ").strip() for l in lines if "Test" in l]



def main():
    query = "Which tests does ClientA need?"
    entity = "ClientA"

    
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vs = FAISS.load_local(
        str(EMB_DIR),
        embeddings,
        allow_dangerous_deserialization=True
    )

    docs = vs.similarity_search(query, k=5)

    # 1) Filtering by keyword ( entity name )
    filtered_docs = filter_by_keyword(docs, entity)

    if not filtered_docs:
        print("No relevant information found.")
        return

    # 2) Extraction
    tests = extract_tests_for_client(filtered_docs[0].page_content, entity)

    # 3) Print structured answer
    print("\nANSWER:")
    print(f"{entity} requires the following laboratory tests:")
    for t in tests:
        print("-", t)

    # 4) Sources
    sources = {d.metadata.get("source") for d in filtered_docs}
    print("\nSOURCES:")
    for s in sources:
        print("-", s)


if __name__ == "__main__":
    main()
