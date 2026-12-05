import json
import sys
from pathlib import Path
from typing import Any
import pytest
from pydantic import ValidationError

# Додаємо корінь проєкту до sys.path для коректного імпорту модулів у pytest
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.sqlite import SqliteSaver

import knowledge
from react_agent import build_react_graph
from safety import LoopDetector, MEDICAL_DISCLAIMER, StopController, ensure_disclaimer
from tools import (
    bmi_calculator,
    calorie_calculator,
    dosage_recommendation,
    drug_info,
    symptom_lookup,
)


# ==============================================================================
# 1. Тести Pydantic v2 валідації та доменних інструментів
# ==============================================================================


def test_bmi_calculator_valid():
    raw = bmi_calculator.invoke({"weight_kg": 82, "height_cm": 178})
    payload = json.loads(raw)
    assert payload["status"] == "ok"
    assert payload["data"]["bmi"] == 25.88
    assert "Надлишкова маса тіла" in payload["data"]["who_category"]


@pytest.mark.parametrize(
    "bad_args",
    [
        {"weight_kg": -10, "height_cm": 178},       # від'ємна вага
        {"weight_kg": 500, "height_cm": 178},       # нереалістична вага > 350
        {"weight_kg": 82, "height_cm": 10},         # нереалістичний зріст < 40
        {"weight_kg": 82, "height_cm": 178, "extra_field": 1},  # extra="forbid"
    ],
)
def test_bmi_calculator_strict_validation(bad_args):
    with pytest.raises(ValidationError):
        bmi_calculator.invoke(bad_args)


def test_calorie_calculator_valid_and_bounds():
    raw = calorie_calculator.invoke(
        {"age": 35, "weight_kg": 82, "height_cm": 178, "activity_level": "moderate", "sex": "male"}
    )
    payload = json.loads(raw)
    assert payload["status"] == "ok"
    assert payload["data"]["bmr_kcal"] == 1762
    assert payload["data"]["daily_calories_kcal"] == 2731

    with pytest.raises(ValidationError):
        calorie_calculator.invoke({"age": 150, "weight_kg": 82, "height_cm": 178})


def test_symptom_lookup_sanitization_and_hit():
    ok_payload = json.loads(symptom_lookup.invoke({"symptom": "головний біль"}))
    assert ok_payload["status"] == "ok"
    assert ok_payload["source"] == "symptoms_mock_db"

    # Захист від ін'єкцій / спецсимволів
    with pytest.raises(ValidationError):
        symptom_lookup.invoke({"symptom": "<script>alert(1)</script>"})


def test_fallback_to_knowledge_base_when_not_in_mock_db():
    # Запит, якого немає напряму в SYMPTOMS_DB, має спрацювати через fallback у ChromaDB
    raw = symptom_lookup.invoke({"symptom": "нестача вітаміну D та енергії"})
    payload = json.loads(raw)
    assert payload["status"] == "ok"
    assert payload["source"] == "fallback_knowledge_base"
    assert len(payload["data"]["related_knowledge"]) >= 1


def test_dosage_recommendation_validation():
    raw = dosage_recommendation.invoke({"drug": "ібупрофен", "weight_kg": 82, "age": 35})
    payload = json.loads(raw)
    assert payload["status"] == "ok"
    assert "200–400 мг" in payload["data"]["reference_dosage"]

    with pytest.raises(ValidationError):
        dosage_recommendation.invoke({"drug": "ібупрофен", "weight_kg": 82, "age": 0})


# ==============================================================================
# 2. Тести безпеки: Output Guardrail (дисклеймер), StopController, LoopDetector
# ==============================================================================


def test_ensure_disclaimer_enforced():
    clean_text = "Ваш ІМТ становить 25.88. Пийте більше води."
    guarded = ensure_disclaimer(clean_text)
    assert MEDICAL_DISCLAIMER in guarded

    # Повторний виклик не дублює банер
    guarded_twice = ensure_disclaimer(guarded)
    assert guarded_twice.count("⚠️ **Медичне застереження:**") == 1


def test_stop_controller_max_steps_and_loop():
    ctrl = StopController(max_steps=2, timeout_sec=60.0, max_repeats=1)
    assert ctrl.step()[0] is True
    assert ctrl.step()[0] is True
    allowed, reason = ctrl.step()
    assert allowed is False
    assert "максимальну кількість кроків" in reason

    detector = LoopDetector(max_repeats=1)
    assert detector.record_and_check("bmi_calculator", {"weight_kg": 82, "height_cm": 178}) is False
    assert detector.record_and_check("bmi_calculator", {"weight_kg": 82, "height_cm": 178}) is True


# ==============================================================================
# 3. Тест Agentic RAG (ChromaDB)
# ==============================================================================


def test_chroma_knowledge_search():
    raw = knowledge.search_health_kb.invoke(
        {"query": "гігієна сну скільки годин спати", "category": "sleep", "k": 2}
    )
    payload = json.loads(raw)
    assert payload["status"] == "ok"
    assert payload["results_count"] >= 1
    assert payload["data"][0]["category"] == "sleep"


# ==============================================================================
# 4. Тест HITL (SqliteSaver + interrupt_before=['risky_tool_node'])
# ==============================================================================


class DeterministicHITLStubLLM(BaseChatModel):
    """Детермінований стаб LLM для швидкого офлайн-тестування вузла HITL та SqliteSaver."""

    def bind_tools(self, tools: Any, **kwargs: Any):
        return self

    @property
    def _llm_type(self) -> str:
        return "deterministic-hitl-stub"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        # Якщо вже є ToolMessage — повертаємо фінальну відповідь
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        if tool_msgs:
            last_tool = tool_msgs[-1].content
            if "rejected_by_human" in last_tool:
                msg = AIMessage(content="Запит на дозування відхилено оператором. Зверніться до лікаря.")
            else:
                msg = AIMessage(content=f"Довідкове дозування отримано: {last_tool}")
            return ChatResult(generations=[ChatGeneration(message=msg)])

        # Інакше ініціюємо виклик ризикового інструмента dosage_recommendation
        msg = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "dosage_recommendation",
                    "args": {"drug": "ібупрофен", "weight_kg": 82.0, "age": 35},
                    "id": "call_test_hitl_1",
                    "type": "tool_call",
                }
            ],
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])


def test_hitl_interrupt_approve_and_reject(tmp_path):
    db_file = str(tmp_path / "test_hitl.db")
    stub_llm = DeterministicHITLStubLLM()

    with SqliteSaver.from_conn_string(db_file) as checkpointer:
        app = build_react_graph(
            llm=stub_llm,
            checkpointer=checkpointer,
            interrupt_before_risky=True,
        )

        # 1. Сценарій підтвердження (Approve)
        cfg_approve = {"configurable": {"thread_id": "pytest-approve"}}
        app.invoke(
            {"messages": [HumanMessage(content="Яка доза ібупрофену?")], "stop_reason": None},
            config=cfg_approve,
        )
        snap = app.get_state(cfg_approve)
        assert snap.next == ("risky_tool_node",)

        resumed = app.invoke(None, config=cfg_approve)
        final_approve = resumed["messages"][-1].content
        assert "200–400 мг" in final_approve
        assert MEDICAL_DISCLAIMER in final_approve

        # 2. Сценарій відхилення (Reject)
        cfg_reject = {"configurable": {"thread_id": "pytest-reject"}}
        app.invoke(
            {"messages": [HumanMessage(content="Яка доза ібупрофену?")], "stop_reason": None},
            config=cfg_reject,
        )
        snap_rej = app.get_state(cfg_reject)
        assert snap_rej.next == ("risky_tool_node",)

        app.update_state(
            cfg_reject,
            {
                "messages": [
                    ToolMessage(
                        tool_call_id="call_test_hitl_1",
                        name="dosage_recommendation",
                        content=json.dumps({"status": "rejected_by_human"}, ensure_ascii=False),
                    )
                ]
            },
            as_node="risky_tool_node",
        )
        resumed_rej = app.invoke(None, config=cfg_reject)
        final_reject = resumed_rej["messages"][-1].content
        assert "відхилено оператором" in final_reject
        assert MEDICAL_DISCLAIMER in final_reject