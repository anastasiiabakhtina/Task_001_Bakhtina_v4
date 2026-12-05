import json
from typing import Annotated, Any, Literal, TypedDict
from pydantic import ValidationError

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from config import get_llm, logger
from knowledge import search_health_kb
from logger import TrajectoryLogger
from safety import StopController, ensure_disclaimer
from tools import RISKY_TOOLS, SAFE_TOOLS

ALL_TOOLS = [*SAFE_TOOLS, search_health_kb, *RISKY_TOOLS]
TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}
RISKY_TOOL_NAMES = {t.name for t in RISKY_TOOLS}

REACT_SYSTEM_PROMPT = """Ти — медичний інформаційний асистент «Health Info».
Твоє завдання — надавати перевірену довідкову інформацію про симптоми, препарати, розрахунок BMI/калорій та здоровий спосіб життя.

Суворі правила:
1. Ти НЕ встановлюєш медичні діагнози. Завжди рекомендуй звернутися до лікаря.
2. Використовуй доступні інструменти (symptom_lookup, drug_info, bmi_calculator, calorie_calculator, search_health_kb) для точних розрахунків та пошуку порад ВООЗ/МОЗ.
3. Якщо користувач запитує про дозування конкретного препарату (вказавши назву препарату, вагу та/або вік), ОБОВ'ЯЗКОВО виклич інструмент `dosage_recommendation(drug, weight_kg, age)` — система безпеки автоматично зупинить граф перед цим вузлом для підтвердження людиною (HITL). Не намагайся розраховувати дозування самостійно без виклику цього інструмента.
4. Відповідай українською мовою, структуровано та зрозуміло.
"""


class ReActState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    stop_reason: str | None


def build_react_graph(
    llm: BaseChatModel,
    controller: StopController | None = None,
    traj_logger: TrajectoryLogger | None = None,
    checkpointer: Any = None,
    interrupt_before_risky: bool = True,
):
    """Створює та компілює LangGraph-граф для ReAct-агента із захисними механізмами та HITL."""
    ctrl = controller or StopController(max_steps=10, timeout_sec=120.0)
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    def agent_node(state: ReActState) -> dict[str, Any]:
        allowed, reason = ctrl.step()
        if not allowed:
            logger.warning("StopController зупинив ReAct: %s", reason)
            if traj_logger:
                traj_logger.log_event("stop_triggered", {"reason": reason})
            return {
                "stop_reason": reason,
                "messages": [
                    AIMessage(
                        content=f"Виконання зупинено системою безпеки ({reason}). Будь ласка, зверніться до лікаря."
                    )
                ],
            }

        messages = [SystemMessage(content=REACT_SYSTEM_PROMPT), *state["messages"]]
        response = llm_with_tools.invoke(messages)

        if traj_logger:
            tool_names = [tc["name"] for tc in (response.tool_calls or [])]
            traj_logger.log_llm_call(
                node="react_agent",
                summary=f"tool_calls={tool_names}" if tool_names else "final_text",
            )

        return {"messages": [response]}

    def _execute_tool_calls(state: ReActState, allowed_names: set[str]) -> dict[str, Any]:
        last_msg = state["messages"][-1]
        if not isinstance(last_msg, AIMessage) or not last_msg.tool_calls:
            return {}

        tool_messages: list[ToolMessage] = []
        stop_reason: str | None = None

        for tc in last_msg.tool_calls:
            name = tc["name"]
            args = tc.get("args", {})
            call_id = tc["id"]

            if name not in allowed_names:
                continue

            loop_ok, reason = ctrl.check_tool_loop(name, args)
            if not loop_ok:
                stop_reason = reason
                err_payload = json.dumps(
                    {"status": "error", "error": {"code": "LOOP_DETECTED", "message": reason}},
                    ensure_ascii=False,
                )
                tool_messages.append(ToolMessage(tool_call_id=call_id, name=name, content=err_payload))
                if traj_logger:
                    traj_logger.log_tool_call(name, args, err_payload, status="loop_blocked")
                continue

            tool_obj = TOOLS_BY_NAME.get(name)
            if tool_obj is None:
                err_payload = json.dumps(
                    {"status": "error", "error": {"code": "UNKNOWN_TOOL", "message": f"Невідомий інструмент: {name}"}},
                    ensure_ascii=False,
                )
                tool_messages.append(ToolMessage(tool_call_id=call_id, name=name, content=err_payload))
                continue

            try:
                result = tool_obj.invoke(args)
                result_str = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
                status = "error" if '"status": "error"' in result_str else "ok"
            except ValidationError as ve:
                result_str = json.dumps(
                    {
                        "status": "error",
                        "error": {"code": "VALIDATION_ERROR", "message": str(ve.errors())},
                    },
                    ensure_ascii=False,
                )
                status = "validation_error"
            except Exception as exc:
                result_str = json.dumps(
                    {
                        "status": "error",
                        "error": {"code": "EXECUTION_ERROR", "message": str(exc)},
                    },
                    ensure_ascii=False,
                )
                status = "exception"

            if traj_logger:
                traj_logger.log_tool_call(name, args, result_str, status=status)

            tool_messages.append(ToolMessage(tool_call_id=call_id, name=name, content=result_str))

        update: dict[str, Any] = {"messages": tool_messages}
        if stop_reason:
            update["stop_reason"] = stop_reason
        return update

    def safe_tools_node(state: ReActState) -> dict[str, Any]:
        safe_names = set(TOOLS_BY_NAME.keys()) - RISKY_TOOL_NAMES
        return _execute_tool_calls(state, allowed_names=safe_names)

    def risky_tool_node(state: ReActState) -> dict[str, Any]:
        """Ізольований вузол для ризикових дій (дозування ліків) — точка зупинки HITL."""
        return _execute_tool_calls(state, allowed_names=RISKY_TOOL_NAMES)

    def finalize_node(state: ReActState) -> dict[str, Any]:
        """Гарантує наявність медичного дисклеймера у фінальній відповіді."""
        last_msg = state["messages"][-1]
        raw_text = last_msg.content if isinstance(last_msg, AIMessage) else str(last_msg.content)
        guarded_text = ensure_disclaimer(raw_text)
        return {"messages": [AIMessage(content=guarded_text)]}

    def route_after_agent(state: ReActState) -> Literal["safe_tools", "risky_tool_node", "finalize"]:
        if state.get("stop_reason"):
            return "finalize"
        last_msg = state["messages"][-1]
        if not isinstance(last_msg, AIMessage) or not last_msg.tool_calls:
            return "finalize"
        called_names = {tc["name"] for tc in last_msg.tool_calls}
        if called_names & RISKY_TOOL_NAMES:
            return "risky_tool_node"
        return "safe_tools"

    def route_after_tools(state: ReActState) -> Literal["agent", "finalize"]:
        if state.get("stop_reason"):
            return "finalize"
        return "agent"

    graph = StateGraph(ReActState)
    graph.add_node("agent", agent_node)
    graph.add_node("safe_tools", safe_tools_node)
    graph.add_node("risky_tool_node", risky_tool_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        route_after_agent,
        {
            "safe_tools": "safe_tools",
            "risky_tool_node": "risky_tool_node",
            "finalize": "finalize",
        },
    )
    graph.add_conditional_edges(
        "safe_tools",
        route_after_tools,
        {"agent": "agent", "finalize": "finalize"},
    )
    graph.add_conditional_edges(
        "risky_tool_node",
        route_after_tools,
        {"agent": "agent", "finalize": "finalize"},
    )
    graph.add_edge("finalize", END)

    interrupt_nodes = ["risky_tool_node"] if interrupt_before_risky else []
    return graph.compile(checkpointer=checkpointer, interrupt_before=interrupt_nodes)


def run_react_query(
    query: str,
    model_name: str | None = None,
    save_trajectory: bool = True,
) -> dict[str, Any]:
    """Запускає ReAct-агента на одному запиті та повертає відповідь із метриками."""
    llm = get_llm(model_name=model_name)
    ctrl = StopController(max_steps=10, timeout_sec=120.0)
    traj = TrajectoryLogger(agent_type="ReAct", model_name=llm.model_name, query=query)

    app = build_react_graph(
        llm=llm,
        controller=ctrl,
        traj_logger=traj,
        interrupt_before_risky=False,
    )
    final_state = app.invoke({"messages": [HumanMessage(content=query)], "stop_reason": None})
    final_answer = final_state["messages"][-1].content
    stop_reason = final_state.get("stop_reason") or "completed"

    if save_trajectory:
        return traj.finalize(final_answer=final_answer, stop_reason=stop_reason)
    return traj.build_summary(final_answer=final_answer, stop_reason=stop_reason)


if __name__ == "__main__":
    test_query = (
        "Мені 35 років, вага 82 кг, зріст 178 см. "
        "Часто болить голова та відчуваю втому. Що порадите?"
    )
    res = run_react_query(test_query)
    print(f"\n✅ ReAct завершено за {res['duration_sec']} с | LLM викликів: {res['llm_calls']} | Tools: {res['tools_used']}")
    print("\n--- Відповідь ---\n")
    print(res["final_answer"])