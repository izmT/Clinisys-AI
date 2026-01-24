# knowledge_graph/build_kg.py
from __future__ import annotations

from pathlib import Path
import re
import json
import networkx as nx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = PROJECT_ROOT / "knowledge_graph"

OUT_GRAPHML = OUT_DIR / "clinisys_kg.graphml"
OUT_JSON = OUT_DIR / "clinisys_kg.json"


def read_txt(filename: str) -> str:
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return path.read_text(encoding="utf-8")


def parse_clients(clients_text: str) -> list[dict]:
    """
    Extrait une structure:
    [
      {"client": "ClientA", "location":"Paris", "priority":"high",
       "tests":["Blood Test","Urine Test"], "technician":"Alice"},
      ...
    ]
    """
    # Découpe le texte en blocs par client (ClientA, ClientB, ...)
    blocks = re.split(r"(?=^Client\w+\s+is\s+)", clients_text.strip(), flags=re.MULTILINE)
    blocks = [b.strip() for b in blocks if b.strip()]

    out = []

    #Usage Regex pour extraire les infos
    for b in blocks:
        # Nom du client
        m_client = re.match(r"^(Client\w+)\s", b.strip())
        if not m_client:
            continue
        client = m_client.group(1)

        # Localisation
        m_loc = re.search(r"located in ([A-Za-zÀ-ÿ\- ]+)\.", b)
        location = m_loc.group(1).strip() if m_loc else None

       
        # Priority (spécifique au client)
        m_prio = re.search(
            rf"The priority level for {re.escape(client)} is (\w+)\.",
            b,
            flags=re.IGNORECASE
        )
        priority = m_prio.group(1).lower() if m_prio else ""

        # Technician assigné (spécifique au client)    
        m_tech = re.search(
            rf"The assigned technician for {re.escape(client)} is (\w+)\.",
            b,
            flags=re.IGNORECASE
        )
        technician = m_tech.group(1).strip() if m_tech else ""



        # Tests (lignes en "- TestName")
        tests = re.findall(r"^\-\s*(.+?)\s*$", b, flags=re.MULTILINE)
        tests = [t.strip() for t in tests]

        out.append({
            "client": client,
            "location": location,
            "priority": priority,
            "tests": tests,
            "technician": technician,
        })

    return out


def parse_technicians(tech_text: str) -> dict[str, dict]:
    blocks = re.split(r"\n\s*\n", tech_text.strip())
    techs = {}

    for b in blocks:
        first_line = b.strip().splitlines()[0].strip()

        m = re.match(
            r"^(\w+)\s+is\s+a\s+.*laboratory technician\.",
            first_line,
            flags=re.IGNORECASE
        )
        if not m:
            continue

        name = m.group(1).strip()
        techs[name] = {"name": name, "raw": b.strip()}

    return techs


def build_graph(clients: list[dict], techs: dict[str, dict]) -> nx.DiGraph:
    G = nx.DiGraph()
    
    # Ajouter tous les techniciens déclarés (depuis technicians.txt)
    for tech_name in techs.keys():
        G.add_node(tech_name, type="technician")


    # Nodes
    for c in clients:
        G.add_node(c["client"], type="client", location=c["location"], priority=c["priority"])

        if c["technician"]:
            G.add_node(c["technician"], type="technician")

        for t in c["tests"]:
            G.add_node(t, type="test")

    # Edges
    for c in clients:
        client = c["client"]

        # Client -> requires_test -> Test
        for test in c["tests"]:
            G.add_edge(client, test, rel="requires_test")

        # Client -> assigned_to -> Technician
        if c["technician"]:
            tech = c["technician"]
            G.add_edge(client, tech, rel="assigned_to")


    return G


def sanitize_graph_for_graphml(G: nx.DiGraph) -> None:
    # Nettoie les attributs nodes/edges pour éviter None
    for n, attrs in G.nodes(data=True):
        for k, v in list(attrs.items()):
            if v is None:
                attrs[k] = ""  

    for u, v, attrs in G.edges(data=True):
        for k, val in list(attrs.items()):
            if val is None:
                attrs[k] = "" 


def export_graph(G: nx.DiGraph) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        sanitize_graph_for_graphml(G)
        nx.write_graphml(G, OUT_GRAPHML)
    except Exception as e:
        print(f" GraphML export skipped: {e}")


    # JSON simple pour debug / web
    data = {
        "nodes": [{"id": n, **G.nodes[n]} for n in G.nodes],
        "edges": [{"source": u, "target": v, **G.edges[u, v]} for u, v in G.edges],
    }
    OUT_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    clients_txt = read_txt("clients.txt")
    tech_txt = read_txt("technicians.txt")

    clients = parse_clients(clients_txt)
    techs = parse_technicians(tech_txt)

    G = build_graph(clients, techs)
    export_graph(G)

    print("Knowledge Graph built!")
    print("Nodes:", G.number_of_nodes(), "| Edges:", G.number_of_edges())
    print("Saved:", OUT_GRAPHML)
    print("Saved:", OUT_JSON)


if __name__ == "__main__":
    main()
