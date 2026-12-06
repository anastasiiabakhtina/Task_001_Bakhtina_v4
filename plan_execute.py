"""
Архітектура 2: Plan-and-Execute агент на базі LangGraph:
- planner будує покроковий план із використанням виключно безпечних інструментів
  (dosage_recommendation виключено з контуру автономного виконання, оскільки розрахунок
  дозування потребує обов'язкового підтвердження людиною через HITL-граф);
- executor виконує кожен крок без дублювання медичного застереження на проміжних етапах
  (append_disclaimer=False);
- replanner оцінює прогрес і формує фінальну відповідь, до якої один раз додається ensure_disclaimer().
"""

from __future__ import annotations

import os
import time
from typing import Annotated, Any, Literal
from typing_extensions import TypedDict

from pydantic import BaseModel, Field
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from config import get_llm, logger
from knowledge import search_health_kb
from logger import TrajectoryLogger
from react_agent import build_react_agent
from safety import ensure_disclaimer
from tools import SAFE_TOOLS

EXECUTOR_TOOLS = [*SAFE_TOOLS, search_health_kb]

PLANNER_SYSTEM_PROMPT = """Ти — стратегічний планувальник медичного інформаційного асистента «Health Info».
Розбий запит користувача на чіткі послідовні кроки для збору довідкової інформації.

Доступні безпечні інструменти (інших інструментів у цьому режимі немає):
- bmi_calculator(weight_kg, height_cm, age) — розрахунок індексу маси тіла (BMI);
- calorie_calculator(age, weight_kg, height_cm, activity_level, sex) — розрахунок добової калорійності;
- symptom_lookup(symptom) — довідка щодо симптому, можливих причин і червоних прапорців;
- drug_info(drug_name) — загальна інструкційна довідка про препарат (без розрахунку доз);
- search_health_kb(query, category, k) — пошук настанов ВООЗ, МОЗ України та NIH щодо ЗСЖ, сну, води, вітамінів і фізичної активності.

Важливо:
- Не плануй виклики розрахунку дозувань ліків (це виконується лише в режимі Human-in-the-Loop).
- Поверни 2–5 конкретних кроків."""

REPLANNER_SYSTEM_PROMPT = """Ти — координатор виконання плану медичного інформаційного асистента.
Проаналізуй початковий запит користувача, початковий план та вже виконані кроки з їхніми результатами.
- Якщо зібрано достатньо інформації для повної довідкової відповіді (або всі потрібні кроки виконано) —
  встанови action='finish' і сформуй структуровану відповідь українською мовою без встановлення діагнозів,
  із переліком тривожних ознак і рекомендацією звернутися до лікаря.
- Якщо ще залишилися важливі невиконані кроки — встанови action='continue' та онови список remaining_steps."""


class Plan(BaseModel):
    steps: list[str] = Field(
        ...,
        min_length=1,
        max_length=6,
        description="Впорядкований список кроків для виконання запиту.",
    )


class ReplanDecision(BaseModel):
    action: Literal["continue", "finish"] = Field(
        ...,
        description="'continue', якщо потрібно виконати наступний крок, або 'finish', якщо даних достатньо.",
    )
    remaining_steps: list[str] = Field(
        default_factory=list,
        description="Оновлений список кроків, якщо action='continue'.",
    )
    final_response: str = Field(
        default="",
        description="Повна фінальна відповідь українською мовою, якщо action='finish'.",
    )


class PlanExecuteState(TypedDict):
    input: str
    plan: list[str]
    past_steps: list[tuple[str, str]]
    response: str
    iterations: int
    llm_calls: int
    tools_used: list[str]


def build_plan_execute_agent(
    llm: BaseChatModel | None = None,
    max_iterations: int = 6,
    trajectory_logger: TrajectoryLogger | None = None,
):
    """Створює граф Plan-and-Execute з безпечним набором інструментів та єдиним фінальним дисклеймером."""
    base_llm = llm or get_llm()
    planner_llm = base_llm.with_structured_output(Plan)
    replanner_llm = base_llm.with_structured_output(ReplanDecision)

    # Внутрішній executor працює лише з безпечними tools і БЕЗ проміжного дисклеймера
    executor_agent = build_react_agent(
        llm=base_llm,
        tools=EXECUTOR_TOOLS,
        interrupt_before_risky=False,
        max_steps=6,
        append_disclaimer=False,
        trajectory_logger=trajectory_logger,
    )

    def planner_node(state: PlanExecuteState) -> dict[str, Any]:
        logger.info("Plan-and-Execute [planner] -> побудова плану...")
        plan_obj: Plan = planner_llm.invoke(
            [
                SystemMessage(content=PLANNER_SYSTEM_PROMPT),
                HumanMessage(content=state["input"]),
            ]
        )
        llm_calls = state.get("llm_calls", 0) + 1
        if trajectory_logger:
            trajectory_logger.log_llm_call("planner", f"steps={len(plan_obj.steps)}")
            trajectory_logger.events.append(
                {
                    "type": "plan_created",
                    "steps": plan_obj.steps,
                }
            )
        return {
            "plan": plan_obj.steps,
            "past_steps": [],
            "iterations": 0,
            "llm_calls": llm_calls,
            "tools_used": [],
        }

    def executor_node(state: PlanExecuteState) -> dict[str, Any]:
        current_step = state["plan"][0]
        logger.info("Plan-and-Execute [executor] -> крок: %s", current_step)

        past_summary = "\n".join(f"- {s}: {r}" for s, r in state.get("past_steps", [])) or "Немає"
        step_prompt = (
            f"Загальний запит користувача: {state['input']}\n"
            f"Вже виконані кроки:\n{past_summary}\n\n"
            f"Виконай поточний крок і стисло підсумуй його результат: {current_step}"
        )
        sub_result = executor_agent.invoke({"messages": [HumanMessage(content=step_prompt)]})
        step_output = sub_result["messages"][-1].content

        past_steps = [*state.get("past_steps", []), (current_step, step_output)]
        tools_used = [*state.get("tools_used", []), *sub_result.get("tools_used", [])]
        llm_calls = state.get("llm_calls", 0) + sub_result.get("llm_calls", 1)

        return {
            "plan": state["plan"][1:],
            "past_steps": past_steps,
            "tools_used": tools_used,
            "llm_calls": llm_calls,
            "iterations": state.get("iterations", 0) + 1,
        }

    def replanner_node(state: PlanExecuteState) -> dict[str, Any]:
        past_formatted = "\n\n".join(
            f"Крок: {step}\nРезультат: {res}" for step, res in state.get("past_steps", [])
        )
        replan_prompt = (
            f"Запит користувача: {state['input']}\n\n"
            f"Виконані кроки:\n{past_formatted}\n\n"
            f"Залишок плану: {state.get('plan', [])}"
        )
        decision: ReplanDecision = replanner_llm.invoke(
            [
                SystemMessage(content=REPLANNER_SYSTEM_PROMPT),
                HumanMessage(content=replan_prompt),
            ]
        )
        llm_calls = state.get("llm_calls", 0) + 1
        if trajectory_logger:
            trajectory_logger.log_llm_call("replanner", f"action={decision.action}")

        if decision.action == "finish" or not decision.remaining_steps or state.get("iterations", 0) >= max_iterations:
            raw_final = decision.final_response.strip() or past_formatted
            return {
                "response": ensure_disclaimer(raw_final),
                "plan": [],
                "llm_calls": llm_calls,
            }

        return {
            "plan": decision.remaining_steps,
            "llm_calls": llm_calls,
        }

    def route_after_replanner(state: PlanExecuteState) -> Literal["executor", "__end__"]:
        if state.get("response"):
            return "__end__"
        return "executor"

    graph = StateGraph(PlanExecuteState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("replanner", replanner_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", "replanner")
    graph.add_conditional_edges("replanner", route_after_replanner)

    return graph.compile()


def run_plan_execute_query(
    query: str,
    model_name: str | None = None,
    log_trajectory: bool = True,
) -> dict[str, Any]:
    """Запускає запит через Plan-and-Execute агента та повертає відповідь і метрики."""
    active_model = model_name or os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
    traj = (
        TrajectoryLogger(agent_type="Plan-and-Execute", model=active_model, query=query)
        if log_trajectory
        else None
    )
    t0 = time.perf_counter()

    app = build_plan_execute_agent(llm=get_llm(model_name=active_model), trajectory_logger=traj)
    result = app.invoke({"input": query})
    duration = round(time.perf_counter() - t0, 3)

    final_answer = result["response"]
    llm_calls = result.get("llm_calls", 0)
    tools_used = result.get("tools_used", [])

    if traj:
        traj.finish(final_answer=final_answer, stop_reason="completed")

    return {
        "final_answer": final_answer,
        "duration_sec": duration,
        "llm_calls": llm_calls,
        "tools_used": tools_used,
        "stop_reason": "completed",
    }


if __name__ == "__main__":
    sample_query = "Мені 35 років, вага 82 кг, зріст 178 см. Часто болить голова та відчуваю втому. Що порадите?"
    out = run_plan_execute_query(sample_query)
    print(
        f"\n✅ Plan-and-Execute завершено за {out['duration_sec']} с | "
        f"LLM викликів: {out['llm_calls']} | Tools: {out['tools_used']}"
    )
    print("\n--- Відповідь ---\n")
    print(out["final_answer"])