from operator import add as op_add
from typing import Annotated, Any, Literal, TypedDict
from pydantic import BaseModel, Field

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from config import get_llm, logger
from logger import TrajectoryLogger
from react_agent import build_react_graph
from safety import StopController, ensure_disclaimer


# ==============================================================================
# 1. Pydantic-схеми для Planner та Replanner
# ==============================================================================


class Plan(BaseModel):
    """Покроковий план виконання запиту користувача."""

    steps: list[str] = Field(
        ...,
        min_length=1,
        max_length=6,
        description="Упорядкований список конкретних кроків для збору медичної довідкової інформації та розрахунків.",
    )


class ReplanDecision(BaseModel):
    """Рішення репланера після аналізу виконаних кроків."""

    action: Literal["continue", "finish"] = Field(
        ...,
        description="'finish', якщо зібрано достатньо даних для повної відповіді; 'continue', якщо потрібні додаткові кроки.",
    )
    updated_steps: list[str] = Field(
        default_factory=list,
        description="Оновлений список кроків, які ще залишилося виконати (якщо action == 'continue').",
    )
    final_response: str = Field(
        default="",
        description="Повна, структурована фінальна відповідь користувачу українською мовою (якщо action == 'finish').",
    )


# ==============================================================================
# 2. Стан та вузли графа Plan-and-Execute
# ==============================================================================


class PlanExecuteState(TypedDict):
    input: str
    plan: list[str]
    past_steps: Annotated[list[tuple[str, str]], op_add]
    response: str
    iteration: int


PLANNER_PROMPT = """Ти — модуль планування медичного інформаційного асистента «Health Info».
Розбий запит користувача на чіткі, атомарні кроки (від 2 до 5 кроків), які можна виконати за допомогою наявних інструментів:
- bmi_calculator(weight_kg, height_cm) — розрахунок індексу маси тіла;
- calorie_calculator(age, weight_kg, height_cm, activity_level) — розрахунок добової норми калорій;
- symptom_lookup(symptom) — довідка про окремий симптом (по 1 симптому за крок);
- drug_info(drug_name) — довідка про препарат;
- search_health_kb(query) — пошук рекомендацій ВООЗ, МОЗ та NIH у базі знань (сон, вода, вітаміни, фізична активність, чекап);
- dosage_recommendation(drug, weight_kg, age) — ЛИШЕ якщо користувач прямо просив дозування ліків.

Не додавай кроків без потреби. Кожен крок має описувати конкретну дію.
Запит користувача: {input}
"""

REPLANNER_PROMPT = """Ти — модуль оцінки та синтезу медичного інформаційного асистента «Health Info».
Початковий запит користувача:
{input}

Поточний список запланованих кроків (перший крок щойно виконано):
{plan}

Уже виконані кроки та отримані результати з інструментів:
{past_steps}

Правила прийняття рішення:
1. Якщо в поточному списку кроків ще залишилися невиконані кроки (крім щойно виконаного першого кроку) або ще не зібрана інформація про всі симптоми та рекомендації з бази знань (search_health_kb), ОБОВ'ЯЗКОВО встанови action='continue' та поверни в updated_steps решту невиконаних кроків.
2. Встановлюй action='finish' ЛИШЕ тоді, коли всі кроки збору даних (розрахунок показників, довідка по кожному симптому через symptom_lookup та пошук у базі знань через search_health_kb) вже присутні у past_steps.
3. Коли action='finish', сформуй вичерпну, структуровану відповідь українською мовою на основі всіх зібраних даних.
"""


def build_plan_execute_graph(
    llm: BaseChatModel,
    traj_logger: TrajectoryLogger | None = None,
    max_iterations: int = 6,
):
    """Створює та компілює LangGraph-граф Plan-and-Execute (planner -> executor -> replanner)."""
    planner_llm = llm.with_structured_output(Plan)
    replanner_llm = llm.with_structured_output(ReplanDecision)

    def planner_node(state: PlanExecuteState) -> dict[str, Any]:
        logger.info("Plan-and-Execute [planner] -> побудова плану...")
        plan_obj: Plan = planner_llm.invoke(PLANNER_PROMPT.format(input=state["input"]))
        if traj_logger:
            traj_logger.log_llm_call(node="planner", summary=f"steps={len(plan_obj.steps)}")
            traj_logger.log_event("plan_created", {"steps": plan_obj.steps})
        return {"plan": plan_obj.steps, "iteration": 0}

    def executor_node(state: PlanExecuteState) -> dict[str, Any]:
        plan = state.get("plan", [])
        if not plan:
            return {}

        current_step = plan[0]
        logger.info("Plan-and-Execute [executor] -> крок: %s", current_step)

        # Використовуємо локальний ReAct-виконавець із лімітом 4 кроки на підзадачу
        sub_controller = StopController(max_steps=4, timeout_sec=60.0)
        sub_agent = build_react_graph(
            llm=llm,
            controller=sub_controller,
            traj_logger=traj_logger,
            interrupt_before_risky=False,
        )

        step_prompt = (
            f"Контекст основного запиту користувача: {state['input']}\n"
            f"Виконай ЛИШЕ цей поточний крок плану за допомогою інструментів: {current_step}"
        )
        sub_result = sub_agent.invoke({"messages": [HumanMessage(content=step_prompt)], "stop_reason": None})
        step_output = sub_result["messages"][-1].content

        return {
            "past_steps": [(current_step, step_output)],
            "iteration": state.get("iteration", 0) + 1,
        }

    def replanner_node(state: PlanExecuteState) -> dict[str, Any]:
        past_formatted = "\n".join(
            f"{idx + 1}. Крок: {step}\n   Результат: {res}"
            for idx, (step, res) in enumerate(state.get("past_steps", []))
        )

        # Захист від зациклення планувальника
        if state.get("iteration", 0) >= max_iterations:
            logger.warning("Plan-and-Execute досяг ліміту ітерацій (%d), примусове завершення.", max_iterations)
            fallback_summary = ensure_disclaimer(
                "На основі зібраних даних:\n\n" + past_formatted
            )
            return {"response": fallback_summary}

        remaining_plan = state.get("plan", [])[1:]

        decision: ReplanDecision = replanner_llm.invoke(
            REPLANNER_PROMPT.format(
                input=state["input"],
                plan=remaining_plan,
                past_steps=past_formatted,
            )
        )

        if traj_logger:
            traj_logger.log_llm_call(node="replanner", summary=f"action={decision.action}")

        if decision.action == "finish" or not decision.updated_steps:
            final_text = ensure_disclaimer(decision.final_response or past_formatted)
            return {"response": final_text}

        return {"plan": decision.updated_steps}
    
    def should_continue(state: PlanExecuteState) -> Literal["executor", "__end__"]:
        if state.get("response"):
            return "__end__"
        if not state.get("plan"):
            return "__end__"
        return "executor"

    graph = StateGraph(PlanExecuteState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("replanner", replanner_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", "replanner")
    graph.add_conditional_edges(
        "replanner",
        should_continue,
        {"executor": "executor", "__end__": END},
    )

    return graph.compile()


def run_plan_execute_query(
    query: str,
    model_name: str | None = None,
    save_trajectory: bool = True,
) -> dict[str, Any]:
    """Запускає Plan-and-Execute агента та повертає відповідь із метриками."""
    llm = get_llm(model_name=model_name)
    traj = TrajectoryLogger(agent_type="Plan-and-Execute", model_name=llm.model_name, query=query)

    app = build_plan_execute_graph(llm=llm, traj_logger=traj)
    final_state = app.invoke(
        {
            "input": query,
            "plan": [],
            "past_steps": [],
            "response": "",
            "iteration": 0,
        }
    )

    final_answer = final_state["response"]
    if save_trajectory:
        return traj.finalize(final_answer=final_answer, stop_reason="completed")
    return traj.build_summary(final_answer=final_answer, stop_reason="completed")


if __name__ == "__main__":
    test_query = (
        "Мені 35 років, вага 82 кг, зріст 178 см. "
        "Часто болить голова та відчуваю втому. Що порадите?"
    )
    res = run_plan_execute_query(test_query)
    print(
        f"\n✅ Plan-and-Execute завершено за {res['duration_sec']} с | "
        f"LLM викликів: {res['llm_calls']} | Tools: {res['tools_used']}"
    )
    print("\n--- Відповідь ---\n")
    print(res["final_answer"])