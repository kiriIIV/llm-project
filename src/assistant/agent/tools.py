"""Описания инструментов и проверяемые обёртки над Graph RAG и ERP."""

import inspect
import re
from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.grounding import normalize_code
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

WAREHOUSES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]
_PART = {"type": "string", "pattern": "^P-[0-9]{4}[A-Z]?$"}
_WAREHOUSE = {"type": "string", "enum": WAREHOUSES}
_MODEL = {"type": "string", "pattern": "^(AR|BZ|GS)-[0-9]{3}$"}


def _schema(name, description, properties):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


TOOL_SCHEMAS: list[dict] = [
    _schema(
        "search_knowledge",
        "Найти деталь, её замену, причину ошибки или регламент по документам.",
        {"question": {"type": "string"}},
    ),
    _schema(
        "summarize_topic",
        "Получить обзор по корпусу, частотам отказов и линейкам оборудования.",
        {"question": {"type": "string"}},
    ),
    _schema(
        "check_stock",
        "Проверить остаток детали на указанном складе и discontinued.",
        {"part_id": _PART, "warehouse": _WAREHOUSE},
    ),
    _schema("get_price", "Получить цену детали в рублях и discontinued.", {"part_id": _PART}),
    _schema(
        "create_service_order",
        "Создать заказ после подтверждения человеком и уточнения количества.",
        {"part_id": _PART, "warehouse": _WAREHOUSE, "qty": {"type": "integer", "minimum": 1}, "model": _MODEL},
    ),
]


def validate_tool_args(name: str, arguments: dict) -> str | None:
    """Проверяет схему до вызова функции и любых действий в ERP."""
    schemas = {item["function"]["name"]: item["function"]["parameters"] for item in TOOL_SCHEMAS}
    if name not in schemas:
        return f"Неизвестный инструмент {name}"
    props = schemas[name]["properties"]
    if not isinstance(arguments, dict) or set(arguments) != set(props):
        return "Неверный набор аргументов"
    for key, spec in props.items():
        value = arguments[key]
        if spec["type"] == "integer":
            if type(value) is not int or value < spec.get("minimum", 0):
                return f"{key} должен быть положительным целым числом"
        elif not isinstance(value, str) or not value.strip():
            return f"{key} должен быть непустой строкой"
        if "enum" in spec and value not in spec["enum"]:
            return f"Недопустимое значение {key}"
        if "pattern" in spec and re.fullmatch(spec["pattern"], value) is None:
            return f"Неверный формат {key}"
    return None


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Создаёт пять функций. Временную недоступность ERP обрабатывает агент."""

    def search_knowledge(question):
        answer = local_search(question, kb, llm)
        return {"answer": answer.text, "facts": answer.facts, "sources": answer.sources, "refused": answer.refused}

    def summarize_topic(question):
        answer = global_search(question, kb, llm)
        return {"answer": answer.text, "sources": answer.sources, "refused": answer.refused}

    def check_stock(part_id, warehouse):
        return erp.get_stock(part_id, warehouse)

    def get_price(part_id):
        return erp.get_price(part_id)

    def create_service_order(part_id, warehouse, qty, model):
        return erp.create_order(part_id, warehouse, qty, model)

    def checked(name, function):
        def invoke(**arguments):
            error = validate_tool_args(name, arguments)
            if error:
                return {"error": error}
            for key in ("part_id", "model"):
                if key in arguments:
                    arguments[key] = normalize_code(arguments[key])
            try:
                inspect.signature(function).bind(**arguments)
                return function(**arguments)
            except ErpNotFound as exc:
                return {"error": f"Данных в ERP нет: {exc}", "kind": "not_found"}
            except ErpRejected as exc:
                return {"error": f"ERP отклонила запрос: {exc}", "kind": "rejected"}

        return invoke

    functions = [search_knowledge, summarize_topic, check_stock, get_price, create_service_order]
    return {function.__name__: checked(function.__name__, function) for function in functions}
