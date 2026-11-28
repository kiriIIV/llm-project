"""Локальный поиск по путям графа и глобальный поиск по сводкам."""

import json
from itertools import combinations

import networkx as nx

from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

REFUSAL = "В базе знаний не найдено."


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отбирает пути между опорными сущностями и продолжает цепочки замен."""
    graph = kb.graph
    codes = find_codes(question)
    code_nodes = [f"{code_type(code)}:{code}" for code in codes]
    if any(node not in graph for node in code_nodes):
        return Answer(REFUSAL, refused=True)
    name_nodes = [f"{kind}:{name}" for kind, name in find_names(question, kb.vocabulary)]
    anchors = list(dict.fromkeys([*code_nodes, *(node for node in name_nodes if node in graph)]))
    if not anchors:
        return Answer(REFUSAL, refused=True)
    undirected = graph.to_undirected()
    selected = set()
    if len(anchors) == 1:
        nearby = nx.single_source_shortest_path_length(undirected, anchors[0], cutoff=2)
        selected.update(graph.subgraph(nearby).edges)
    else:
        for source, target in combinations(anchors, 2):
            for path in nx.all_simple_paths(undirected, source, target, cutoff=3):
                for left, right in zip(path, path[1:], strict=False):
                    selected.update(edge for edge in ((left, right), (right, left)) if graph.has_edge(*edge))
    frontier = {node for edge in selected for node in edge if graph.nodes[node]["type"] == "Part"}
    visited = set()
    while frontier:
        node = frontier.pop()
        if node in visited:
            continue
        visited.add(node)
        for _, target, attrs in graph.out_edges(node, data=True):
            if attrs["type"] in ("REPLACED_BY", "SUPPLIED_BY"):
                selected.add((node, target))
            if attrs["type"] == "REPLACED_BY":
                frontier.add(target)

    facts, sources = [], set()
    used_chars = 0
    for source, target in sorted(selected):
        edge = graph.edges[source, target]
        fact = f"{graph.nodes[source]['name']} -{edge['type']}-> {graph.nodes[target]['name']}"
        numbered = f"{len(facts) + 1}. {fact}\n"
        if used_chars + len(numbered) > 8000:
            continue
        used_chars += len(numbered)
        facts.append(fact)
        sources.update(chunk.split("#")[0] for chunk in edge.get("sources", []))
    if not facts:
        return Answer(REFUSAL, refused=True)
    response = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "Ответь на вопрос только по пронумерованным фактам. Если есть REPLACED_BY, "
                    "для заказа укажи последнюю деталь цепочки и объясни замену. "
                    "Цены и остатки из графа неизвестны. Если сведений нет, напиши «В базе знаний не найдено»."
                ),
            },
            {
                "role": "user",
                "content": question + "\nФакты:\n" + "\n".join(f"{i}. {fact}" for i, fact in enumerate(facts, 1)),
            },
        ]
    )
    text = response.content.strip()
    allowed = set(find_codes(question + "\n" + "\n".join(facts)))
    if not text or set(find_codes(text)) - allowed:
        return Answer(REFUSAL, sources=sorted(sources), facts=facts, refused=True)
    return Answer(text, sources=sorted(sources), facts=facts, refused="в базе знаний не найдено" in text.lower())


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Запрашивает частичные ответы по сообществам и объединяет полезные."""
    partials, sources = [], set()
    for community in kb.communities:
        if not community.summary.strip():
            continue
        response = llm.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Ответь на вопрос только по сводке. Верни JSON с answer и целым score от 0 до 10. "
                        "Если сводка не отвечает на вопрос, score равен 0."
                    ),
                },
                {"role": "user", "content": f"Вопрос: {question}\nСводка:\n{community.summary}"},
            ],
            json_schema=MAP_SCHEMA,
        )
        try:
            partial = json.loads(response.content)
            if not isinstance(partial, dict):
                continue
            score, answer = partial.get("score"), partial.get("answer")
            if type(score) is not int or not 0 < score <= 10 or not isinstance(answer, str) or not answer.strip():
                continue
        except (ValueError, TypeError):
            continue
        partials.append(answer)
        members = set(community.nodes)
        for source, target, edge in kb.graph.edges(data=True):
            if source in members or target in members:
                sources.update(chunk.split("#")[0] for chunk in edge.get("sources", []))
        for node in community.nodes:
            sources.update(chunk.split("#")[0] for chunk in kb.graph.nodes[node].get("sources", []))
    if not partials:
        return Answer(REFUSAL, refused=True)
    response = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "Объедини частичные ответы в связный ответ на вопрос. Используй только переданные сведения. "
                    "Сохраняй названия линеек, модели и узлы. Не придумывай числа."
                ),
            },
            {"role": "user", "content": f"Вопрос: {question}\nЧастичные ответы:\n" + "\n".join(partials)},
        ]
    )
    text = response.content.strip()
    return Answer(
        text or REFUSAL,
        sources=sorted(sources),
        refused=not text or "в базе знаний не найдено" in text.lower(),
    )
