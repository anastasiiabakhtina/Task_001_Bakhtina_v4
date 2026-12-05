import json
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from config import get_llm, logger
from react_agent import build_react_graph

DB_PATH = str(Path(__file__).parent / "agent_state.db")


def run_hitl_demo(approve: bool = True, thread_id: str = "hitl-demo-1") -> dict[str, Any]:
    """
    Демонструє Human-in-the-Loop із SqliteSaver та interrupt_before=['risky_tool_node']:
    1. Агент отримує запит на дозування ліків і зупиняється перед виконанням dosage_recommendation.
    2. Через get_state() перевіряємо збережений стан у SQLite та параметри запланованого виклику.
    3. Залежно від approve=True/False:
       - підтверджуємо виконання (invoke(None, config));
       - або відхиляємо через update_state() із додаванням ToolMessage про відмову.
    """
    llm = get_llm()
    query = "Мені 35 років, вага 82 кг. Яке стандартне дозування ібупрофену при головному болі?"
    config = {"configurable": {"thread_id": thread_id}}

    with SqliteSaver.from_conn_string(DB_PATH) as checkpointer:
        app = build_react_graph(
            llm=llm,
            checkpointer=checkpointer,
            interrupt_before_risky=True,
        )

        # Крок 1: Перший запуск до точки переривання
        logger.info("[HITL %s] Запуск запиту: %s", thread_id, query)
        app.invoke({"messages": [HumanMessage(content=query)], "stop_reason": None}, config=config)

        # Крок 2: Інспекція стану з SQLite через get_state()
        snapshot = app.get_state(config)
        print(f"\n=== Сценарій HITL (thread_id={thread_id}, approve={approve}) ===")
        print(f"Зупинено перед вузлом (snapshot.next): {snapshot.next}")

        last_msg = snapshot.values["messages"][-1]
        pending_calls = last_msg.tool_calls if isinstance(last_msg, AIMessage) else []
        print(f"Запланований ризиковий виклик: {pending_calls}")

        if not snapshot.next:
            return {"interrupted": False, "final_answer": last_msg.content}

        # Крок 3: Рішення оператора (підтвердження або відхилення)
        if approve:
            print("-> Оператор ПІДТВЕРДИВ виконання dosage_recommendation.")
            resumed_state = app.invoke(None, config=config)
        else:
            print("-> Оператор ВІДХИЛИВ виконання dosage_recommendation.")
            rejection_messages = []
            for tc in pending_calls:
                rejection_messages.append(
                    ToolMessage(
                        tool_call_id=tc["id"],
                        name=tc["name"],
                        content=json.dumps(
                            {
                                "status": "rejected_by_human",
                                "message": (
                                    "Оператор відхилив автоматичний розрахунок дозування. "
                                    "Надай лише загальну безпечну інформацію та порадь звернутися до лікаря."
                                ),
                            },
                            ensure_ascii=False,
                        ),
                    )
                )
            app.update_state(config, {"messages": rejection_messages}, as_node="risky_tool_node")
            resumed_state = app.invoke(None, config=config)

        final_answer = resumed_state["messages"][-1].content
        print("\n--- Фінальна відповідь після HITL ---\n")
        print(final_answer)

        return {
            "interrupted": True,
            "interrupted_before": list(snapshot.next),
            "pending_calls": pending_calls,
            "approved": approve,
            "final_answer": final_answer,
        }


if __name__ == "__main__":
    run_hitl_demo(approve=True, thread_id="hitl-approve-demo")
    run_hitl_demo(approve=False, thread_id="hitl-reject-demo")