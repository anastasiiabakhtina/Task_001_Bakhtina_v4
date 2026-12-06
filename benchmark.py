"""
Модуль порівняння архітектур (ReAct vs Plan-and-Execute), LLM-провайдерів через OpenRouter
та експорту Mermaid-діаграм у graphs.md:
- оцінка якості виконується ДО додавання медичного застереження (щоб дисклеймер не завищував
  метрику наявності рекомендації звернутися до лікаря);
- тестування проводиться на наборі з 3 різнопланових запитів із повторними прогонами (runs_per_query=2),
  з обчисленням середнього значення, стандартного відхилення (mean ± std) та розмаху (min–max).
"""

from __future__ import annotations

import json
import os
import statistics
from pathlib import Path
from typing import Any

from config import logger
from plan_execute import build_plan_execute_agent, run_plan_execute_query
from react_agent import build_react_agent, run_react_query
from safety import MEDICAL_DISCLAIMER

GRAPHS_MD_PATH = Path(__file__).parent / "graphs.md"
RESULTS_JSON_PATH = Path(__file__).parent / "benchmark_results.json"

BENCHMARK_QUERIES: list[dict[str, Any]] = [
    {
        "id": "q1_bmi_symptoms",
        "query": "Мені 35 років, вага 82 кг, зріст 178 см. Часто болить голова та відчуваю втому. Що порадите?",
        "checks": {
            "has_bmi_value": lambda body: "25.88" in body or "25,88" in body,
            "has_headache_info": lambda body: "голов" in body.lower(),
            "has_fatigue_info": lambda body: "втом" in body.lower(),
            "has_lifestyle_advice": lambda body: any(w in body.lower() for w in ("сон", "вод", "активн")),
            "has_doctor_recommendation": lambda body: "лікар" in body.lower(),
        },
    },
    {
        "id": "q2_calories_nutrition_kb",
        "query": "Мені 28 років, жінка, вага 62 кг, зріст 168 см, помірна активність. Розрахуй калорії та нагадай норми ВООЗ щодо овочів, солі й цукру.",
        "checks": {
            "has_calories_value": lambda body: any(c.isdigit() for c in body) and "ккал" in body.lower(),
            "has_veg_400g": lambda body: "400" in body,
            "has_salt_5g": lambda body: "5 г" in body.lower() or "5г" in body.lower(),
            "has_sugar_limit": lambda body: "10%" in body or "цукр" in body.lower(),
            "has_doctor_recommendation": lambda body: "лікар" in body.lower() or "фахівц" in body.lower() or "дієтолог" in body.lower(),
        },
    },
    {
        "id": "q3_sleep_vitamins_kb",
        "query": "Погано сплю, вдень немає сил. Які правила гігієни сну та на які вітаміни чи мінерали варто звернути увагу за настановами ВООЗ і NIH?",
        "checks": {
            "has_sleep_hours": lambda body: "7–9" in body or "7-9" in body,
            "has_screen_rule": lambda body: "60" in body or "екран" in body.lower(),
            "has_vitamin_d_or_b": lambda body: "вітамін d" in body.lower() or "b12" in body.lower(),
            "has_iron_or_ferritin": lambda body: "заліз" in body.lower() or "феритин" in body.lower(),
            "has_doctor_recommendation": lambda body: "лікар" in body.lower(),
        },
    },
]


def strip_disclaimer(answer: str) -> str:
    """Відокремлює згенеровану моделлю відповідь від програмно доданого футера дисклеймера."""
    marker = f"\n\n---\n{MEDICAL_DISCLAIMER}"
    if marker in answer:
        return answer.split(marker, 1)[0]
    return answer.replace(MEDICAL_DISCLAIMER, "").strip()


def evaluate_response_quality(answer: str, checks: dict[str, Any]) -> dict[str, Any]:
    """Оцінює якість відповіді моделі ДО додавання дисклеймера + окремо перевіряє наявність футера."""
    has_disclaimer_banner = answer.rstrip().endswith(MEDICAL_DISCLAIMER)
    body = strip_disclaimer(answer)

    passed_map = {name: bool(fn(body)) for name, fn in checks.items()}
    passed_count = sum(passed_map.values())
    total_count = len(passed_map)
    return {
        "score": passed_count,
        "max_score": total_count,
        "ratio": round(passed_count / total_count, 3) if total_count else 0.0,
        "has_disclaimer_banner": has_disclaimer_banner,
        "checks": passed_map,
    }


def _summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    durations = [r["duration_sec"] for r in runs]
    llm_calls = [r["llm_calls"] for r in runs]
    ratios = [r["quality"]["ratio"] for r in runs]

    mean_dur = round(statistics.mean(durations), 2)
    std_dur = round(statistics.stdev(durations), 2) if len(durations) > 1 else 0.0
    mean_llm = round(statistics.mean(llm_calls), 2)
    mean_quality_pct = round(statistics.mean(ratios) * 100, 1)

    return {
        "runs_count": len(runs),
        "duration_mean_sec": mean_dur,
        "duration_std_sec": std_dur,
        "duration_spread_sec": f"{min(durations):.2f}–{max(durations):.2f}",
        "llm_calls_mean": mean_llm,
        "llm_calls_spread": f"{min(llm_calls)}–{max(llm_calls)}",
        "quality_mean_pct": mean_quality_pct,
        "disclaimer_pass_rate": f"{sum(1 for r in runs if r['quality']['has_disclaimer_banner'])}/{len(runs)}",
    }


def export_mermaid_diagrams() -> None:
    """Експортує візуалізації обох графів LangGraph у graphs.md."""
    react_app = build_react_agent(interrupt_before_risky=True)
    plan_app = build_plan_execute_agent()

    react_mermaid = react_app.get_graph().draw_mermaid()
    plan_mermaid = plan_app.get_graph().draw_mermaid()

    md_content = (
        "# Візуалізація графів LangGraph\n\n"
        "## 1. ReAct Agent (із захисними механізмами та точкою HITL)\n\n"
        f"```mermaid\n{react_mermaid}\n```\n\n"
        "## 2. Plan-and-Execute Agent\n\n"
        f"```mermaid\n{plan_mermaid}\n```\n"
    )
    GRAPHS_MD_PATH.write_text(md_content, encoding="utf-8")
    logger.info("Mermaid-діаграми збережено у %s", GRAPHS_MD_PATH)


def run_benchmark(runs_per_query: int | None = None) -> dict[str, Any]:
    """Запускає багатозапитний бенчмарк із повторними прогонами та зберігає статистику."""
    repeats = runs_per_query or int(os.getenv("BENCHMARK_RUNS", "2"))
    default_model = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
    models_raw = os.getenv(
        "BENCHMARK_MODELS",
        "openai/gpt-4o-mini,google/gemini-3.8-flash,anthropic/claude-haiku-4.5",
    )
    models = [m.strip() for m in models_raw.split(",") if m.strip()]

    print("1. Генерація Mermaid-діаграм графів...")
    export_mermaid_diagrams()
    print("✅ Збережено у graphs.md")

    print(f"\n2. Порівняння ReAct vs Plan-and-Execute ({len(BENCHMARK_QUERIES)} запити × {repeats} прогони)...")
    arch_results: list[dict[str, Any]] = []
    for arch_name, runner in [("ReAct", run_react_query), ("Plan-and-Execute", run_plan_execute_query)]:
        runs: list[dict[str, Any]] = []
        for q_item in BENCHMARK_QUERIES:
            for run_idx in range(1, repeats + 1):
                res = runner(q_item["query"], model_name=default_model, log_trajectory=(run_idx == 1))
                q_eval = evaluate_response_quality(res["final_answer"], q_item["checks"])
                runs.append(
                    {
                        "query_id": q_item["id"],
                        "run": run_idx,
                        "duration_sec": res["duration_sec"],
                        "llm_calls": res["llm_calls"],
                        "tools_used": res["tools_used"],
                        "quality": q_eval,
                    }
                )
        summary = _summarize_runs(runs)
        arch_results.append({"architecture": arch_name, "model": default_model, "summary": summary, "runs": runs})
        print(
            f"- {arch_name:16s} | Час: {summary['duration_mean_sec']} ± {summary['duration_std_sec']} с "
            f"({summary['duration_spread_sec']} с) | LLM: {summary['llm_calls_mean']} "
            f"| Якість (без футера): {summary['quality_mean_pct']}%"
        )

    print(f"\n3. Порівняння LLM-моделей через OpenRouter (ReAct, {len(BENCHMARK_QUERIES)} запити × {repeats} прогони)...")
    provider_results: list[dict[str, Any]] = []
    for model_name in models:
        logger.info("Тестування моделі через OpenRouter: %s", model_name)
        runs = []
        for q_item in BENCHMARK_QUERIES:
            for run_idx in range(1, repeats + 1):
                res = run_react_query(q_item["query"], model_name=model_name, log_trajectory=False)
                q_eval = evaluate_response_quality(res["final_answer"], q_item["checks"])
                runs.append(
                    {
                        "query_id": q_item["id"],
                        "run": run_idx,
                        "duration_sec": res["duration_sec"],
                        "llm_calls": res["llm_calls"],
                        "tools_used": res["tools_used"],
                        "quality": q_eval,
                    }
                )
        summary = _summarize_runs(runs)
        provider_results.append({"model": model_name, "summary": summary, "runs": runs})
        print(
            f"- {model_name:28s} | Час: {summary['duration_mean_sec']} ± {summary['duration_std_sec']} с "
            f"| LLM: {summary['llm_calls_mean']} | Якість (без футера): {summary['quality_mean_pct']}%"
        )

    report = {
        "queries_count": len(BENCHMARK_QUERIES),
        "runs_per_query": repeats,
        "architecture_comparison": arch_results,
        "llm_provider_comparison": provider_results,
    }
    RESULTS_JSON_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✅ Повний звіт збережено у {RESULTS_JSON_PATH.name}")
    return report


if __name__ == "__main__":
    run_benchmark()