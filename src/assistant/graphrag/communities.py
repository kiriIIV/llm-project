"""Детерминированные сообщества и сводки по фактам графа."""

import json
from collections import Counter

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы алгоритмом Лувена с фиксированным seed."""
    undirected = nx.Graph()
    undirected.add_nodes_from(sorted(graph.nodes))
    for source, target, edge in sorted(graph.edges(data=True)):
        weight = edge.get("weight", 1)
        previous = undirected.get_edge_data(source, target, {}).get("weight", 0)
        undirected.add_edge(source, target, weight=previous + weight)
    if not undirected.number_of_edges():
        groups = [{node} for node in undirected]
    else:
        groups = nx.community.louvain_communities(undirected, weight="weight", seed=42)
    return [Community(i, nodes) for i, nodes in enumerate(sorted(sorted(group) for group in groups))]


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Пишет сводку до 150 слов, передавая модели уже подсчитанные числа."""
    members = set(community.nodes)
    facts, failures = [], Counter()
    for source, target, edge in sorted(graph.edges(data=True)):
        if source not in members and target not in members:
            continue
        weight = edge.get("weight", 1)
        facts.append(f"{source} -{edge['type']}-> {target}; число чанков: {weight}")
        if edge["type"] == "FAILED":
            model = graph.nodes[source]["name"]
            component = graph.nodes[target]["name"]
            lines = [
                graph.nodes[node]["name"]
                for _, node, attrs in graph.out_edges(source, data=True)
                if attrs["type"] == "BELONGS_TO"
            ]
            for line in lines or ["линейка неизвестна"]:
                failures[(line, model, component)] += weight
    totals = Counter()
    for (line, _model, component), count in failures.items():
        totals[(line, component)] += count
    counts = [
        {"line": line, "model": model, "component": component, "count": count}
        for (line, model, component), count in sorted(failures.items())
    ]
    totals = [
        {"line": line, "component": component, "count": count} for (line, component), count in sorted(totals.items())
    ]
    frequency_parts = [f"{item['line']}, {item['component']}: {item['count']}" for item in totals]
    model_totals = Counter()
    for item in counts:
        model_totals[(item["line"], item["model"])] += item["count"]
    frequency_parts.extend(f"{line}, модель {model}: {count}" for (line, model), count in sorted(model_totals.items()))
    frequency_text = ""
    if frequency_parts:
        frequency_text = "Отказы по FAILED в фактах сообщества: " + "; ".join(frequency_parts) + ". "
    response = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "Напиши краткую сводку сообщества: какие узлы входят, как связаны, важные замены деталей. "
                    "Сохрани точные коды и направления замен. Не выдумывай причины отказов. "
                    "Программа отдельно добавит готовую статистику FAILED, поэтому в твоём тексте "
                    "не нужны подсчёты частот и арифметика. Веса IS_A, INDICATES и SUPPLIED_BY "
                    "не являются частотами отказов. Не добавляй цены или остатки. Максимум 100 слов."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Сообщество: {community.community_id}. Узлов: {len(members)}.\n"
                    f"Узлы: {', '.join(community.nodes)}\n"
                    f"Подсчёты отказов по моделям: {json.dumps(counts, ensure_ascii=False)}\n"
                    f"Подсчёты по линейкам в этих фактах: {json.dumps(totals, ensure_ascii=False)}\n"
                    "Факты:\n" + "\n".join(facts)
                ),
            },
        ]
    )
    return " ".join((frequency_text + response.content).split()[:150])
