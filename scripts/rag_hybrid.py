# scripts/rag_hybrid.py
from __future__ import annotations

import re
import argparse
from pathlib import Path
from typing import Any

import requests
import networkx as nx
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings  # pip install langchain-huggingface


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FAISS_DIR = PROJECT_ROOT / "embeddings" / "faiss_index"
KG_PATH = PROJECT_ROOT / "knowledge_graph" / "clinisys_kg.graphml"


# -----------------------------
# Text normalization (critical for KG validation)
# -----------------------------
def normalize(s: str) -> str:
    """
    Normalize a string for robust matching:
    - strip leading/trailing spaces
    - collapse multiple whitespaces into single spaces
    - lowercase
    - remove Windows carriage returns
    """
    if s is None:
        return ""
    s = s.replace("\r", " ")
    s = re.sub(r"\s+", " ", s.strip())
    return s.lower()


# -----------------------------
# Ollama (local LLM)
# -----------------------------
def ollama_generate(prompt: str, model: str = "llama3") -> str:
    """
    Calls the local Ollama server at http://localhost:11434
    """
    r = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": model, "prompt": prompt, "stream": False},
        timeout=180,
    )
    r.raise_for_status()
    return r.json()["response"].strip()


# -----------------------------
# Loaders
# -----------------------------
def load_vectorstore() -> tuple[FAISS, HuggingFaceEmbeddings]:
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vs = FAISS.load_local(str(FAISS_DIR), embeddings, allow_dangerous_deserialization=True)
    return vs, embeddings


def load_graph() -> nx.DiGraph:
    if not KG_PATH.exists():
        raise FileNotFoundError(f"KG not found: {KG_PATH}. Build it first: python knowledge_graph/build_kg.py")
    return nx.read_graphml(KG_PATH)


# -----------------------------
# KG entity listings (truth layer)
# -----------------------------
def kg_all_tests(G: nx.DiGraph) -> list[str]:
    """Return all test names as stored in the KG."""
    return sorted([n for n, a in G.nodes(data=True) if a.get("type") == "test"])


def kg_all_clients(G: nx.DiGraph) -> list[str]:
    """Return all client names as stored in the KG."""
    return sorted([n for n, a in G.nodes(data=True) if a.get("type") == "client"])


def kg_all_technicians(G: nx.DiGraph) -> list[str]:
    """Return all technician names as stored in the KG."""
    return sorted([n for n, a in G.nodes(data=True) if a.get("type") == "technician"])


def build_norm_map(values: list[str]) -> dict[str, str]:
    """
    Build a normalized mapping:
      norm(value) -> original_value

    This solves issues like:
    - trailing spaces
    - casing differences
    - hidden carriage returns
    """
    out: dict[str, str] = {}
    for v in values:
        out[normalize(v)] = v
    return out


def resolve_test_name(G: nx.DiGraph, raw_test: str) -> str | None:
    """
    Resolve a user-provided / LLM-provided test name against KG tests.
    Handles exact match (normalized) and keyword-based fallback.
    """
    tests = kg_all_tests(G)
    tests_map = build_norm_map(tests)

    t_norm = normalize(raw_test)
    if t_norm in tests_map:
        return tests_map[t_norm]

    # Keyword fallback (useful when LLM outputs synonyms)
    if "blood" in t_norm:
        for t in tests:
            if "blood" in normalize(t):
                return t
    if "urine" in t_norm:
        for t in tests:
            if "urine" in normalize(t):
                return t
    if "pcr" in t_norm or "covid" in t_norm:
        for t in tests:
            if "pcr" in normalize(t) or "covid" in normalize(t):
                return t

    return None


def resolve_client_name(G: nx.DiGraph, raw_client: str) -> str | None:
    """
    Resolve a user-provided / LLM-provided client name against KG clients.
    """
    clients = kg_all_clients(G)
    cmap = build_norm_map(clients)

    c_norm = normalize(raw_client)
    return cmap.get(c_norm)


# -----------------------------
# KG queries (fact extraction)
# -----------------------------
def kg_tests_for_client(G: nx.DiGraph, client: str) -> list[str]:
    tests = []
    for _, target, attrs in G.out_edges(client, data=True):
        if attrs.get("rel") == "requires_test":
            tests.append(target)
    return sorted(set(tests))


def kg_assigned_technician(G: nx.DiGraph, client: str) -> str | None:
    for _, target, attrs in G.out_edges(client, data=True):
        if attrs.get("rel") == "assigned_to":
            return target
    return None


def kg_clients_by_priority(G: nx.DiGraph, priority: str) -> list[str]:
    out = []
    for n, attrs in G.nodes(data=True):
        if attrs.get("type") == "client" and normalize(attrs.get("priority", "")) == normalize(priority):
            out.append(n)
    return sorted(out)


def kg_technicians_for_test(G: nx.DiGraph, test_name: str) -> list[str]:
    techs = []
    for u, v, attrs in G.edges(data=True):
        if attrs.get("rel") == "can_perform" and v == test_name:
            techs.append(u)
    return sorted(set(techs))


# -----------------------------
# Retrieval helpers
# -----------------------------
def format_sources(docs) -> list[str]:
    return sorted(set(d.metadata.get("source", "unknown") for d in docs))


def make_citations_snippets(docs, max_chars: int = 220) -> list[dict[str, str]]:
    """
    Produce short readable citations/snippets from retrieved chunks.
    Used both for debugging and as controlled context for the LLM.
    """
    out = []
    for d in docs:
        src = d.metadata.get("source", "unknown")
        snippet = re.sub(r"\s+", " ", d.page_content).strip()
        if len(snippet) > max_chars:
            snippet = snippet[: max_chars - 3] + "..."
        out.append({"source": src, "snippet": snippet})

    # Deduplicate by (source, snippet)
    seen = set()
    uniq = []
    for x in out:
        key = (x["source"], x["snippet"])
        if key not in seen:
            seen.add(key)
            uniq.append(x)
    return uniq


# -----------------------------
# LLM routing helpers (intent classifier)
# -----------------------------
def extract_json_object(text: str) -> dict[str, Any] | None:
    """
    Ollama may return extra text. Extract the first {...} JSON object.
    """
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        import json

        return json.loads(m.group(0))
    except Exception:
        return None


def validate_and_fix_route(route: dict[str, Any], G: nx.DiGraph) -> tuple[bool, str]:
    """
    Validate and also FIX the route against KG using normalization:
    - intent must be in allowed intents
    - client/test names are resolved to KG canonical names
    - priority is normalized to {high, medium, low} if present
    """
    intent = route.get("intent")
    valid_intents = {"client_tests", "assigned_technician", "clients_by_priority", "techs_for_test", "unknown"}
    if intent not in valid_intents:
        return False, f"Invalid intent: {intent}"

    # Normalize priority if present
    if route.get("priority"):
        pr = normalize(str(route["priority"]))
        if pr not in {"high", "medium", "low"}:
            return False, f"Invalid priority: {route['priority']}"
        route["priority"] = pr

    # Resolve client if present
    if route.get("client"):
        resolved = resolve_client_name(G, str(route["client"]))
        if not resolved:
            return False, f"Unknown client: {route['client']}. Known clients: {kg_all_clients(G)}"
        route["client"] = resolved

    # Resolve test if present
    if route.get("test"):
        resolved = resolve_test_name(G, str(route["test"]))
        if not resolved:
            return False, f"Unknown test: {route['test']}. Known tests: {kg_all_tests(G)}"
        route["test"] = resolved

    return True, ""


def llm_route_intent(query: str, G: nx.DiGraph, citations: list[dict[str, str]], model: str) -> dict[str, Any]:
    """
    Ask the LLM to output a STRICT JSON route:
    {
      "intent": "client_tests|assigned_technician|clients_by_priority|techs_for_test|unknown",
      "client": "ClientA" | null,
      "test": "Blood Test" | null,
      "priority": "high|medium|low" | null
    }

    The LLM is used ONLY for routing (intent + rough entity extraction).
    The KG validation step will enforce canonical entities.
    """
    clients = kg_all_clients(G)
    tests = kg_all_tests(G)

    prompt = f"""
You are an intent classifier. Output ONLY valid JSON (no markdown, no explanations).

Available intents:
- client_tests: user asks which tests a client needs
- assigned_technician: user asks which technician is assigned to a client
- clients_by_priority: user asks which clients have a given priority (high/medium/low)
- techs_for_test: user asks who can perform a given test
- unknown: none of the above

Known clients: {clients}
Known tests: {tests}

User question:
{query}

Retrieved context snippets (may help disambiguate, but do not invent entities not in known lists):
{citations}

Rules:
- Choose the best intent.
- If the question mentions a client, set "client" exactly as in Known clients, else null.
- If the question mentions a test or synonym, map it to the closest item in Known tests, else null.
- If priority is mentioned, set it to "high" or "medium" or "low", else null.
- If you are not sure, set intent="unknown" and keep fields null.

Return JSON with keys: intent, client, test, priority.
"""

    raw = ollama_generate(prompt, model=model)
    route = extract_json_object(raw)

    if route is None:
        return {"intent": "unknown", "client": None, "test": None, "priority": None}

    route.setdefault("intent", "unknown")
    route.setdefault("client", None)
    route.setdefault("test", None)
    route.setdefault("priority", None)
    return route


def execute_route(route: dict[str, Any], G: nx.DiGraph) -> dict[str, Any] | None:
    """
    Execute the validated route and produce a structured truth object.
    The output is always derived from KG queries.
    """
    intent = route.get("intent")

    if intent == "client_tests" and route.get("client"):
        client = route["client"]
        return {
            "intent": "client_tests",
            "client": client,
            "tests": kg_tests_for_client(G, client),
            "assigned_technician": kg_assigned_technician(G, client),
        }

    if intent == "assigned_technician" and route.get("client"):
        client = route["client"]
        return {
            "intent": "assigned_technician",
            "client": client,
            "assigned_technician": kg_assigned_technician(G, client),
        }

    if intent == "clients_by_priority" and route.get("priority"):
        prio = route["priority"]
        return {
            "intent": "clients_by_priority",
            "priority": prio,
            "clients": kg_clients_by_priority(G, prio),
        }

    if intent == "techs_for_test" and route.get("test"):
        test = route["test"]
        return {
            "intent": "techs_for_test",
            "test": test,
            "technicians": kg_technicians_for_test(G, test),
        }

    return None


# -----------------------------
# Answer rendering
# -----------------------------
def render_structured_answer(truth: dict[str, Any], sources: list[str]) -> str:
    """
    Deterministic answer format (no LLM).
    """
    intent = truth["intent"]

    if intent == "client_tests":
        client = truth["client"]
        tests = truth["tests"]
        tech = truth["assigned_technician"]
        lines = [f"ANSWER: {client} requires the following laboratory tests:"]
        lines += [f"- {t}" for t in tests] if tests else ["- (no test found in KG)"]
        lines.append("")
        lines.append(f"Assigned technician: {tech if tech else '(unknown)'}")
        lines.append("")
        lines.append("SOURCES (retrieval):")
        lines += [f"- {s}" for s in sources]
        return "\n".join(lines)

    if intent == "assigned_technician":
        client = truth["client"]
        tech = truth["assigned_technician"]
        lines = [f"ANSWER: The assigned technician for {client} is: {tech if tech else '(unknown)'}"]
        lines.append("")
        lines.append("SOURCES (retrieval):")
        lines += [f"- {s}" for s in sources]
        return "\n".join(lines)

    if intent == "clients_by_priority":
        prio = truth["priority"]
        clients = truth["clients"]
        lines = [f"ANSWER: Clients with priority '{prio}':"]
        lines += [f"- {c}" for c in clients] if clients else ["- (none)"]
        lines.append("")
        lines.append("SOURCES (retrieval):")
        lines += [f"- {s}" for s in sources]
        return "\n".join(lines)

    if intent == "techs_for_test":
        test = truth["test"]
        techs = truth["technicians"]
        lines = [f"ANSWER: Technicians who can perform '{test}':"]
        lines += [f"- {t}" for t in techs] if techs else ["- (none found in KG)"]
        lines.append("")
        lines.append("SOURCES (retrieval):")
        lines += [f"- {s}" for s in sources]
        return "\n".join(lines)

    lines = ["ANSWER: (unsupported intent)"]
    lines.append("")
    lines.append("SOURCES (retrieval):")
    lines += [f"- {s}" for s in sources]
    return "\n".join(lines)


def render_llm_answer(
    query: str,
    truth: dict[str, Any],
    citations: list[dict[str, str]],
    sources: list[str],
    model: str,
) -> str:
    """
    LLM mode: The LLM is used only for wording.
    Facts come exclusively from the KG-derived 'truth' object.
    """
    facts = truth.copy()

    prompt = f"""
You are an assistant for a clinical laboratory AI demo.

User question:
{query}

Verified facts (from the Knowledge Graph). Do NOT invent anything beyond these facts:
{facts}

Retrieved context citations (optional supporting context, do NOT invent new sources):
{citations}

Task:
- Write a clear, concise answer in English.
- Use ONLY the verified facts above as truth.
- If the question asks for something not contained in the verified facts, say it is unknown.
- Keep it professional and structured (bullet points are allowed).
"""

    text = ollama_generate(prompt, model=model)
    text += "\n\nSOURCES (retrieval):\n" + "\n".join(f"- {s}" for s in sources)
    return text


# -----------------------------
# Main pipeline
# -----------------------------
def rag_answer(query: str, vs: FAISS, G: nx.DiGraph, k: int, mode: str, model: str) -> str:
    # 1) Retrieval (FAISS)
    docs = vs.similarity_search(query, k=k)
    sources = format_sources(docs)
    citations = make_citations_snippets(docs)

    # 2) LLM routing -> strict KG validation + canonical mapping
    route = llm_route_intent(query, G, citations, model=model)
    ok, err = validate_and_fix_route(route, G)
    if not ok:
        lines = ["ANSWER: I detected an intent, but entity validation failed against the Knowledge Graph."]
        lines.append(f"DETAIL: {err}")
        lines.append("")
        lines.append("TIP: Known entities from KG:")
        lines.append(f"- Clients: {kg_all_clients(G)}")
        lines.append(f"- Tests: {kg_all_tests(G)}")
        lines.append("")
        lines.append("SOURCES (retrieval):")
        lines += [f"- {s}" for s in sources]
        return "\n".join(lines)

    truth = execute_route(route, G)

    # Route was valid but not executable (unknown intent or missing entity)
    if truth is None:
        context = "\n\n".join(d.page_content for d in docs)
        lines = ["ANSWER: Intent routing could not map the question to a supported action yet (intent='unknown' or missing entity)."]
        lines.append("")
        lines.append("TIP: Examples:")
        lines.append('- "Which tests does ClientA need?"')
        lines.append('- "Who is the technician assigned to ClientA?"')
        lines.append('- "Which clients have high priority?"')
        lines.append('- "Who can perform COVID PCR Test?"')
        lines.append("")
        lines.append("TOP CONTEXT (preview):")
        lines.append(re.sub(r"\s+", " ", context).strip()[:800] + "...")
        lines.append("")
        lines.append("SOURCES (retrieval):")
        lines += [f"- {s}" for s in sources]
        return "\n".join(lines)

    # 3) Produce answer
    if mode == "structured":
        return render_structured_answer(truth, sources)

    if mode == "llm":
        return render_llm_answer(query, truth, citations, sources, model=model)

    raise ValueError("mode must be 'structured' or 'llm'")


def main():
    parser = argparse.ArgumentParser(
        description="Hybrid RAG: FAISS retrieval + KG reasoning + LLM auto-routing (Ollama) + optional LLM wording"
    )
    parser.add_argument("query", type=str, help="User question")
    parser.add_argument("--k", type=int, default=4, help="Top-k retrieved chunks from FAISS")
    parser.add_argument("--mode", choices=["structured", "llm"], default="structured", help="Answer mode")
    parser.add_argument("--model", type=str, default="llama3", help="Ollama model name (e.g., llama3, mistral)")
    args = parser.parse_args()

    vs, _ = load_vectorstore()
    G = load_graph()

    print(rag_answer(args.query, vs, G, k=args.k, mode=args.mode, model=args.model))


if __name__ == "__main__":
    main()
