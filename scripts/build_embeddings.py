# scripts/build_embeddings.py
# Construction of the FAISS vector store from text files in data
from __future__ import annotations

from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


# Racine du projet = parent du dossier scripts
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = PROJECT_ROOT / "embeddings" / "faiss_index"


def load_txt_documents(data_dir: Path) -> list[Document]:
    """Charge tous les .txt et les convertit en Documents LangChain."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Dossier introuvable: {data_dir}")

    paths = sorted(data_dir.glob("*.txt"))
    if not paths:
        raise FileNotFoundError(f"Aucun fichier .txt trouvé dans: {data_dir}")

    docs: list[Document] = []
    for p in paths:
        text = p.read_text(encoding="utf-8")
        docs.append(Document(page_content=text, metadata={"source": p.name}))
    return docs


def main() -> None:
    # 1) Charger les documents
    docs = load_txt_documents(DATA_DIR)
    print("Loaded:", [d.metadata["source"] for d in docs])

    # 2) Chunking (découpage en morceaux cohérents)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,     # taille d'un chunk
        chunk_overlap=80,   # chevauchement pour garder le contexte
    )
    chunks = splitter.split_documents(docs)
    print("Chunks:", len(chunks))

    # 3) Embeddings local : SentenceTransformers
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    # 4) Construire l'index FAISS
    vector_store = FAISS.from_documents(chunks, embeddings)

    # 5) Sauvegarder l'index
    OUT_DIR.parent.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(OUT_DIR))
    print("Saved FAISS to:", OUT_DIR)
    
if __name__ == "__main__":
    main()