"""
Модуль Human-in-the-Loop (HITL) та SQLite Checkpointing:
1. Зупинка перед ризиковим вузлом risky_tool_node (dosage_recommendation) із підтвердженням
   (approve=True) та відхиленням (approve=False) через update_state(..., as_node='risky_tool_node').
2. Демонстрація Checkpointer (пункт ментора №1):
   - збереження контексту між двома послідовними запитами в одному thread_id;
   - відновлення стану новим екземпляром графа з новим з'єднанням до SQLite (agent_state.db).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from config import get_llm, logger
from react_agent import build_react_agent

DB_PATH = str(Path(__file__).parent / "agent_state.db")


def run_hitl_workflow(
    query: str,
    thread_id: str,
    approve: bool = True,
    db_path: str = DB_PATH,
    llm: BaseChatModel | None = None,
) -> dict[str, Any]:
    """
    Виконує запит до точки переривання перед risky_tool_node, перевіряє стан чекпоінта
    та відновлює роботу графа після рішення людини (підтвердження або відхилення).
    """
    logger.info("[HITL %s] Запуск запиту: %s", thread_id, query)
    config = {"configurable": {"thread_id": thread_id}}

    with SqliteSaver.from_conn_string(db_path) as checkpointer:
        app = build_react_agent(
            llm=llm or get_llm(),
            checkpointer=checkpointer,
            interrupt_before_risky=True,
        )

        # Крок 1: Запуск до точки зупинки
        app.invoke({"messages": [HumanMessage(content=query)]}, config=config)
        snapshot = app.get_state(config)

        print(f"\n=== Сценарій HITL (thread_id={thread_id}, approve={approve}) ===")
        print(f"Зупинено перед вузлом (snapshot.next): {snapshot.next}")

        last_msg = snapshot.values["messages"][-1]
        risky_calls = [
            tc for tc in getattr(last_msg, "tool_calls", []) if tc["name"] == "dosage_recommendation"
        ]
        print(f"Запланований ризиковий виклик: {risky_calls}")

        if not snapshot.next:
            return {
                "interrupted": False,
                "final_answer": last_msg.content,
            }

        # Крок 2: Рішення оператора та відновлення графа
        if approve:
            print("-> Оператор ПІДТВЕРДИВ виконання dosage_recommendation.")
            resumed = app.invoke(None, config=config)
        else:
            print("-> Оператор ВІДХИЛИВ виконання dosage_recommendation.")
            rejection_messages = [
                ToolMessage(
                    content=json.dumps(
                        {
                            "status": "rejected_by_human",
                            "message": (
                                "Оператор відхилив автоматичний розрахунок дозування. "
                                "Надай лише загальні рекомендації безпеки без зазначення конкретних міліграмів "
                                "та порадь звернутися до лікаря."
                            ),
                        },
                        ensure_ascii=False,
                    ),
                    tool_call_id=tc["id"],
                    name=tc["name"],
                )
                for tc in risky_calls
            ]
            app.update_state(
                config,
                {"messages": rejection_messages},
                as_node="risky_tool_node",
            )
            resumed = app.invoke(None, config=config)

        final_answer = resumed["messages"][-1].content
        print("\n--- Фінальна відповідь після HITL ---\n")
        print(final_answer)
        return {
            "interrupted": True,
            "approved": approve,
            "risky_calls": risky_calls,
            "final_answer": final_answer,
        }


def demo_checkpoint_persistence_and_recovery(
    db_path: str = DB_PATH,
    llm: BaseChatModel | None = None,
) -> dict[str, Any]:
    """
    Демонстрація SqliteSaver Checkpointer (пункт ментора №1):
    1. Два послідовні запити в одному thread_id зберігають історію розмови в SQLite.
    2. Повне закриття з'єднання, створення НОВОГО екземпляра графа та НОВОГО з'єднання
       до того самого файлу SQLite відновлює збережений стан і продовжує діалог.
    """
    thread_id = "checkpoint-recovery-demo"
    config = {"configurable": {"thread_id": thread_id}}
    active_llm = llm or get_llm()

    print("\n=== Демонстрація SqliteSaver: 2 запити в одному thread_id + відновлення новим графом ===")

    # Етап 1: Перше з'єднання та перший екземпляр графа — два запити в одному thread_id
    with SqliteSaver.from_conn_string(db_path) as checkpointer_1:
        app_1 = build_react_agent(
            llm=active_llm,
            checkpointer=checkpointer_1,
            interrupt_before_risky=False,
        )
        turn_1 = app_1.invoke(
            {"messages": [HumanMessage(content="Запам'ятай мої дані: мені 35 років, вага 82 кг, зріст 178 см.")]},
            config=config,
        )
        print(f"[Запит 1 у thread_id={thread_id}] Відповідь отримана ({len(turn_1['messages'])} повідомлень у стані).")

        turn_2 = app_1.invoke(
            {"messages": [HumanMessage(content="Порахуй мій BMI на основі моїх попередніх параметрів.")]},
            config=config,
        )
        print(f"[Запит 2 у thread_id={thread_id}] Tools: {turn_2.get('tools_used')} | Відповідь: {turn_2['messages'][-1].content[:160]}...")

    # Етап 2: Нове з'єднання до SQLite та новий екземпляр графа (імітація перезапуску процесу)
    with SqliteSaver.from_conn_string(db_path) as checkpointer_2:
        app_2 = build_react_agent(
            llm=active_llm,
            checkpointer=checkpointer_2,
            interrupt_before_risky=False,
        )
        restored_state = app_2.get_state(config)
        restored_messages_count = len(restored_state.values.get("messages", []))
        print(f"[Відновлення новим графом і новим з'єднанням] Завантажено повідомлень із SQLite: {restored_messages_count}")

        turn_3 = app_2.invoke(
            {"messages": [HumanMessage(content="А яка моя добова потреба в калоріях при помірній активності?")]},
            config=config,
        )
        print(f"[Запит 3 після відновлення] Tools: {turn_3.get('tools_used')}")
        return {
            "thread_id": thread_id,
            "restored_messages_count": restored_messages_count,
            "turn_2_answer": turn_2["messages"][-1].content,
            "turn_3_answer": turn_3["messages"][-1].content,
        }


if __name__ == "__main__":
    sample_dosage_query = "Мені 35 років, вага 82 кг. Яке стандартне дозування ібупрофену при головному болі?"
    run_hitl_workflow(sample_dosage_query, thread_id="hitl-approve-demo", approve=True)
    run_hitl_workflow(sample_dosage_query, thread_id="hitl-reject-demo", approve=False)
    demo_checkpoint_persistence_and_recovery()