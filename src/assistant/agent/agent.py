"""Цикл агента с проверкой инструментов, повторов и подтверждения заказа."""

import json
import re
from collections.abc import Callable

from assistant.agent.tools import TOOL_SCHEMAS, validate_tool_args
from assistant.infra.erp_client import ErpNotFound, ErpRejected, ErpUnavailable
from assistant.infra.grounding import code_type, find_codes
from assistant.infra.llm import LLMClient, LLMResponse, ToolCall, tool_message
from assistant.infra.schemas import AgentResult, ToolStep

REFUSAL = "В базе знаний не найдено."
_NUMBER = re.compile(r"(?<![\w-])(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?![\w-])")
_ORDER_ID = re.compile(r"\bSO-\d+\b", re.IGNORECASE)


def _numbers(text):
    return {re.sub(r"\D", "", value) for value in _NUMBER.findall(text)}


def _evidence(question, steps):
    successful = [step.result for step in steps if step.result and not step.error]
    return question + "\n" + json.dumps(successful, ensure_ascii=False)


def _unsupported(text, evidence):
    extra_codes = set(find_codes(text)) - set(find_codes(evidence))
    extra_orders = set(_ORDER_ID.findall(text.upper())) - set(_ORDER_ID.findall(evidence.upper()))
    return bool(extra_codes or extra_orders or _numbers(text) - _numbers(evidence))


def _requested_quantities(question):
    lowered = question.lower()
    quantities = re.findall(r"(?<![\w-])(\d+)\s*(?:шт\w*|единиц\w*)", lowered)
    quantities += re.findall(r"количеств\w*\s*[:=]?\s*(\d+)", lowered)
    quantities += re.findall(r"(?:закаж\w*|заказ\w*|оформ\w*)\s+(\d+)\b", lowered)
    words = {"одну": 1, "одна": 1, "один": 1, "две": 2, "два": 2, "три": 3, "четыре": 4, "пять": 5}
    for word, number in words.items():
        if re.search(rf"\b{word}\s+(?:шт\w*|единиц\w*)", lowered):
            quantities.append(str(number))
    return {int(value) for value in quantities if int(value) > 0}


def _quantity_was_requested(question, qty):
    return qty in _requested_quantities(question)


def _proposed_order(question, steps):
    """Восстанавливает заказ из запроса и успешных чтений ERP, если модель просит подтверждение текстом."""
    if not re.search(r"\b(?:оформи(?:те)?|создай(?:те)?|закажи(?:те)?)\b", question.lower()):
        return None
    quantities = _requested_quantities(question)
    models = sorted({code for code in find_codes(question) if code_type(code) == "Model"})
    if len(quantities) != 1 or len(models) != 1:
        return None
    priced = {
        step.args["part_id"]
        for step in steps
        if step.tool == "get_price" and not step.error and step.result and "price_rub" in step.result
        and not step.result.get("discontinued", False)
    }
    for step in reversed(steps):
        if step.tool != "check_stock" or step.error or not step.result:
            continue
        part, warehouse = step.args.get("part_id"), step.args.get("warehouse")
        if part not in priced or not warehouse or warehouse.lower().rstrip("аь") not in question.lower():
            continue
        qty = next(iter(quantities))
        available = step.result.get("qty", 0)
        if step.result.get("discontinued", False) or type(available) is not int or available < qty:
            continue
        args = {"part_id": part, "warehouse": warehouse, "qty": qty, "model": models[0]}
        if validate_tool_args("create_service_order", args) is None:
            return args
    return None


def _known_replacement(part, steps):
    """Продолжает цепочку замен только по фактам успешного поиска."""
    replacements = {}
    for step in steps:
        if step.error or not step.result:
            continue
        for fact in step.result.get("facts") or []:
            if not isinstance(fact, str):
                continue
            left, separator, right = fact.partition(" -REPLACED_BY-> ")
            if separator:
                sources, targets = find_codes(left), find_codes(right)
                if len(sources) == len(targets) == 1 and all(code_type(code) == "Part" for code in sources + targets):
                    replacements[sources[0]] = targets[0]
    latest, visited = part, set()
    while latest in replacements:
        if latest in visited:
            return None
        visited.add(latest)
        latest = replacements[latest]
    return latest if latest != part else None


def _execute_with_retries(function, arguments):
    for attempt in range(3):
        try:
            return function(**arguments)
        except ErpUnavailable:
            if attempt == 2:
                return {"error": "Данные ERP получить не удалось после трёх попыток.", "kind": "unavailable"}
        except ErpNotFound as exc:
            return {"error": f"Данных в ERP нет: {exc}", "kind": "not_found"}
        except ErpRejected as exc:
            return {"error": f"ERP отклонила запрос: {exc}", "kind": "rejected"}
    raise RuntimeError("Неожиданное завершение повторов")


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Ведёт диалог, проверяет происхождение фактов и останавливается перед неподтверждённым заказом."""
    messages = [
        {
            "role": "system",
            "content": (
                "Ты ассистент сервисной службы. Факты бери через инструменты. "
                "Конкретная модель, ошибка, замена или поставщик: search_knowledge. "
                "Обзор и сравнение линеек: summarize_topic. Остатки: check_stock. Цена: get_price. "
                "Не придумывай номера деталей, количество, цены и остатки. "
                "Когда есть замена, используй последнюю деталь цепочки. "
                "Если пользователь просит заказ, сначала выясни актуальную деталь, цену и остаток, "
                "потом вызови create_service_order с количеством пользователя. "
                "Подтверждение проверяет программа. Не создавай заказ по собственной инициативе. "
                "При недостатке сведений сообщи «В базе знаний не найдено». "
                "Различай отсутствие данных, остаток ноль и недоступность ERP. Отвечай по-русски."
            ),
        },
        {"role": "user", "content": question},
    ]
    steps, sources, memo = [], set(), {}
    refused = False
    for _ in range(max_steps + 2):
        if len(steps) >= max_steps:
            break
        response = llm.chat(messages, tools=TOOL_SCHEMAS)
        messages.append(response.as_message())
        calls = response.tool_calls
        if not calls:
            text = response.content.strip()
            evidence = _evidence(question, steps)
            if _unsupported(text, evidence):
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "В ответе есть неподтверждённые коды или числа. Исправь ответ один раз. "
                            "Используй только вопрос и успешные результаты инструментов."
                        ),
                    }
                )
                corrected = llm.chat(messages)
                text = corrected.content.strip()
                if corrected.tool_calls or _unsupported(text, evidence):
                    return AgentResult(REFUSAL, steps, sorted(sources), refused=True)
                messages.append(corrected.as_message())
            if not text:
                text = REFUSAL
                refused = True
            if "в базе знаний не найдено" in text.lower():
                refused = True
            if (
                any(step.result and step.result.get("kind") == "unavailable" for step in steps)
                and "данные erp получить не удалось" not in text.lower()
            ):
                text += "\nДанные ERP получить не удалось."
            proposed = _proposed_order(question, steps) if not refused and "подтверд" in text.lower() else None
            if proposed and "create_service_order" in tools:
                calls = [ToolCall(f"prepared_order_{len(steps) + 1}", "create_service_order", proposed)]
                messages[-1] = LLMResponse(text, calls).as_message()
            else:
                return AgentResult(text, steps, sorted(sources), refused=refused)

        for call in calls:
            if len(steps) >= max_steps:
                break
            args = call.arguments
            error = validate_tool_args(call.name, args)
            if call.name not in tools:
                error = f"Неизвестный инструмент {call.name}"
            if not error:
                evidence_codes = set(find_codes(_evidence(question, steps)))
                for key in ("part_id", "model"):
                    if key in args and args[key] not in evidence_codes:
                        error = f"{key} не подтверждён. Сначала вызови search_knowledge."
                        break
            if not error and call.name in {"check_stock", "get_price", "create_service_order"}:
                part = args["part_id"]
                replacement = _known_replacement(part, steps)
                if replacement and part not in find_codes(question):
                    error = f"Деталь {part} заменена на {replacement}. Используй актуальную деталь."
            step = ToolStep(call.name, args)
            steps.append(step)
            if error:
                step.error = error
                step.result = {"error": error}
                messages.append(tool_message(call, step.result))
                continue
            key = (call.name, json.dumps(args, sort_keys=True, ensure_ascii=False))
            if call.name == "create_service_order" and not _quantity_was_requested(question, args["qty"]):
                step.error = "Пользователь не указал такое количество"
                return AgentResult("Сколько штук заказать? Укажите количество.", steps, sorted(sources))
            if call.name == "create_service_order" and not confirm:
                step.error = "Требуется подтверждение пользователя"
                evidence = _evidence(question, steps)
                known = "\n".join(
                    item.result["answer"]
                    for item in steps
                    if not item.error and item.result and isinstance(item.result.get("answer"), str)
                )
                erp_facts = []
                for item in steps:
                    if item.error or not item.result:
                        continue
                    if item.tool == "get_price" and "price_rub" in item.result:
                        erp_facts.append(f"Цена {item.result['part_id']}: {item.result['price_rub']} руб.")
                    if item.tool == "check_stock" and "qty" in item.result:
                        erp_facts.append(f"Склад {item.result['warehouse']}: остаток {item.result['qty']} шт.")
                known = "\n".join([known, *erp_facts]).strip()
                text = (
                    f"{known}\nПодтвердите заказ {args['part_id']}, {args['qty']} шт., "
                    f"модель {args['model']}, склад {args['warehouse']}."
                ).strip()
                if _unsupported(text, evidence):
                    text = "Для создания заказа требуется ваше подтверждение."
                return AgentResult(
                    text,
                    steps,
                    sorted(sources),
                    needs_confirmation=True,
                    pending_action={"tool": call.name, "args": dict(args)},
                )
            if key not in memo:
                try:
                    memo[key] = _execute_with_retries(tools[call.name], args)
                except (TypeError, ValueError) as exc:
                    memo[key] = {"error": f"Ошибка инструмента: {exc}"}
            result = memo[key]
            if not isinstance(result, dict):
                result = {"error": "Инструмент вернул неверный формат"}
            step.result = result
            step.error = str(result["error"]) if "error" in result else None
            if not step.error:
                sources.update(result.get("sources", []))
                refused = refused or result.get("refused", False) or result.get("kind") == "not_found"
            messages.append(tool_message(call, result))

    observations = []
    for step in steps:
        if step.error:
            observations.append(step.error)
        elif step.result:
            observations.append(json.dumps(step.result, ensure_ascii=False))
    text = "Работа прервана: достигнут лимит шагов.\n" + "\n".join(observations)
    return AgentResult(text.strip(), steps, sorted(sources), refused=refused)
