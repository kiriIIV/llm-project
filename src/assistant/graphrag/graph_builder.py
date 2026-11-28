"""Объединение результатов извлечения с учётом источников и конфликтов."""

import networkx as nx

from assistant.infra.schemas import ExtractionResult


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Собирает граф и считает вес связи по различным чанкам."""
    graph = nx.DiGraph(conflicts=0)
    for result in results:
        valid = [relation for relation in result.relations if relation.matches_schema()]
        entities = [*result.entities, *(end for relation in valid for end in (relation.subject, relation.object))]
        for entity in entities:
            if entity.node_id not in graph:
                graph.add_node(entity.node_id, type=entity.type, name=entity.name, sources=[])
            node = graph.nodes[entity.node_id]
            node["sources"] = sorted(set(node["sources"]) | {result.chunk_id})
        for relation in valid:
            source, target = relation.subject.node_id, relation.object.node_id
            if not graph.has_edge(source, target):
                graph.add_edge(source, target, type=relation.type, weight=0, sources=[])
            edge = graph.edges[source, target]
            edge["sources"] = sorted(set(edge["sources"]) | {result.chunk_id})
            edge["weight"] = len(edge["sources"])

    checked = set()
    for source, target, edge in list(graph.edges(data=True)):
        pair = frozenset((source, target))
        if edge["type"] != "REPLACED_BY" or pair in checked or not graph.has_edge(target, source):
            continue
        reverse = graph.edges[target, source]
        if reverse["type"] != "REPLACED_BY":
            continue
        checked.add(pair)
        graph.graph["conflicts"] += 1
        forward_weight, backward_weight = edge["weight"], reverse["weight"]
        if forward_weight <= backward_weight:
            graph.remove_edge(source, target)
        if backward_weight <= forward_weight and graph.has_edge(target, source):
            graph.remove_edge(target, source)
    return graph
