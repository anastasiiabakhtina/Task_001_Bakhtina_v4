import json
from pathlib import Path
from typing import Any

from config import get_benchmark_models, get_llm, logger
from plan_execute import build_plan_execute_graph, run_plan_execute_query
from react_agent import build_react_graph, run_react_query

TEST_QUERY = (
    "Мені 35 років, вага 82 кг, зріст 178 см. "
    "Часто болить голова та відчуваю втому. Що порадите?"
)

GRAPHS_MD_PATH = Path(__file__).parent / "graphs.md"
BENCHMARK_JSON_PATH = Path(__file__).parent / "benchmark_results.json"


def export_mermaid_graphs() -> dict[str, str]:
    """Генерує Mermaid-діаграми для графів ReAct та Plan-and-Execute і зберігає у graphs.md."""
    llm = get_llm()
    react_app = build_react_graph(llm=llm, interrupt_before_risky=True)
    pe_app = build_plan_execute_graph(llm=llm)

    react_mermaid = react_app.get_graph().draw_mermaid()
    pe_mermaid = pe_app.get_graph().draw_mermaid()

    md_content = (
        "# Візуалізація графів LangGraph («Health Info»)\n\n"
        "## 1. ReAct Agent (із захистами та вузлом HITL)\n\n"
        f"```mermaid\n{react_mermaid}\n```\n\n"
        "## 2. Plan-and-Execute Agent\n\n"
        f"```mermaid\n{pe_mermaid}\n```\n"
    )
    GRAPHS_MD_PATH.write_text(md_content, encoding="utf-8")
    logger.info("Mermaid-діаграми збережено у %s", GRAPHS_MD_PATH)
    return {"react": react_mermaid, "plan_execute": pe_mermaid}


def evaluate_answer_quality(answer: str) -> dict[str, Any]:
    """Оцінює повноту відповіді за ключовими критеріями завдання."""
    low = answer.lower()
    checks = {
        "has_bmi_value": "25.88" in low or "25.9" in low,
        "has_headache_info": "голов" in low,
        "has_fatigue_info": "втом" in low,
        "has_lifestyle_advice": any(w in low for w in ("сон", "вод", "активн", "вітамін")),
        "has_doctor_recommendation": "лікар" in low,
        "has_disclaimer_banner": "⚠️ **Медичне застереження:**" in answer,
    }
    score = sum(checks.values())
    return {"score": f"{score}/{len(checks)}", "checks": checks}


def compare_architectures(model_name: str | None = None) -> list[dict[str, Any]]:
    """Порівнює ReAct та Plan-and-Execute на контрольному запиті варіанту."""
    results: list[dict[str, Any]] = []

    for runner in (run_react_query, run_plan_execute_query):
        res = runner(TEST_QUERY, model_name=model_name, save_trajectory=True)
        quality = evaluate_answer_quality(res["final_answer"])
        results.append(
            {
                "architecture": res["agent_type"],
                "model": res["model"],
                "duration_sec": res["duration_sec"],
                "llm_calls": res["llm_calls"],
                "tool_calls_count": res["tool_calls_count"],
                "tools_used": res["tools_used"],
                "quality_score": quality["score"],
                "quality_checks": quality["checks"],
            }
        )
    return results


def compare_llm_providers(models: list[str] | None = None) -> list[dict[str, Any]]:
    """Порівнює роботу ReAct-агента на різних моделях через OpenRouter."""
    target_models = models or get_benchmark_models()
    comparison: list[dict[str, Any]] = []

    for model in target_models:
        logger.info("Тестування моделі через OpenRouter: %s", model)
        try:
            res = run_react_query(TEST_QUERY, model_name=model, save_trajectory=False)
            quality = evaluate_answer_quality(res["final_answer"])
            comparison.append(
                {
                    "model": model,
                    "status": "ok",
                    "duration_sec": res["duration_sec"],
                    "llm_calls": res["llm_calls"],
                    "tool_calls_count": res["tool_calls_count"],
                    "tools_used": res["tools_used"],
                    "quality_score": quality["score"],
                }
            )
        except Exception as exc:
            logger.error("Помилка для моделі %s: %s", model, exc)
            comparison.append(
                {
                    "model": model,
                    "status": "error",
                    "error": str(exc)[:200],
                }
            )
    return comparison


if __name__ == "__main__":
    print("1. Генерація Mermaid-діаграм графів...")
    graphs = export_mermaid_graphs()
    print(f"✅ Збережено у {GRAPHS_MD_PATH.name}\n")

    print("2. Порівняння ReAct vs Plan-and-Execute...")
    arch_results = compare_architectures()
    for r in arch_results:
        print(
            f" - {r['architecture']:16s} | Час: {r['duration_sec']:6.2f} с | "
            f"LLM викликів: {r['llm_calls']:2d} | Tools: {r['tools_used']} | Якість: {r['quality_score']}"
        )

    print("\n3. Порівняння моделей через OpenRouter (ReAct)...")
    model_results = compare_llm_providers()
    for m in model_results:
        if m["status"] == "ok":
            print(
                f" - {m['model']:28s} | Час: {m['duration_sec']:6.2f} с | "
                f"LLM: {m['llm_calls']} | Tools: {m['tools_used']} | Якість: {m['quality_score']}"
            )
        else:
            print(f" - {m['model']:28s} | ПОМИЛКА: {m['error']}")

    report = {
        "test_query": TEST_QUERY,
        "architecture_comparison": arch_results,
        "llm_provider_comparison": model_results,
    }
    BENCHMARK_JSON_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✅ Повний звіт збережено у {BENCHMARK_JSON_PATH.name}")