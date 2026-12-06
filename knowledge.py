"""
Модуль Agentic RAG на базі ChromaDB:
- 10 курованих документів із настанов ВООЗ, МОЗ України та NIH ODS;
- опційне підвантаження свіжих рекомендацій з публічного OData API ВООЗ (cms.who.int);
- реєстрація пошуку у ChromaDB як автоматичного fallback для довідкових tools;
- підтримка ін'єкції custom embedding_function для повністю офлайн-тестів.
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.tools import StructuredTool
from langchain_chroma import Chroma

from config import get_embeddings, logger
from safety import detect_prompt_injection
from tools import register_kb_fallback

CHROMA_DIR = str(Path(__file__).parent / "chroma_health_db")
COLLECTION_NAME = "health_info_kb"

# ==============================================================================
# 1. Курована база знань (ВООЗ, МОЗ України, NIH ODS) — 10 документів
# ==============================================================================

HEALTH_DOCUMENTS: list[Document] = [
    Document(
        page_content=(
            "Рекомендації ВООЗ щодо фізичної активності для дорослих (18–64 роки): "
            "дорослим рекомендовано щонайменше 150–300 хвилин аеробної фізичної активності помірної інтенсивності "
            "на тиждень (швидка ходьба, плавання, їзда на велосипеді) або 75–150 хвилин інтенсивних навантажень. "
            "Додатково двічі на тиждень варто виконувати силові вправи для основних груп м'язів та скорочувати час сидіння."
        ),
        metadata={
            "doc_id": "who_pa_01",
            "category": "physical_activity",
            "source": "ВООЗ (WHO Guidelines on Physical Activity)",
            "title": "Фізична активність для дорослих",
        },
    ),
    Document(
        page_content=(
            "Принципи здорового харчування за рекомендаціями ВООЗ та МОЗ України: "
            "щоденний раціон має включати щонайменше 400 г (5 порцій) овочів та фруктів, цільнозернові злаки, "
            "бобові, горіхи та нежирні джерела білка. Вільні цукри мають становити менше 10% добової калорійності "
            "(оптимально до 5%), споживання солі — менше 5 г на добу (приблизно 1 чайна ложка), насичених жирів — менше 10%."
        ),
        metadata={
            "doc_id": "who_diet_02",
            "category": "healthy_lifestyle",
            "source": "ВООЗ / МОЗ України",
            "title": "Збалансоване харчування",
        },
    ),
    Document(
        page_content=(
            "Правила гігієни здорового сну: дорослій людині необхідно 7–9 годин якісного сну щоночі. "
            "Ключові правила: лягати і прокидатися в один і той самий час навіть у вихідні; відмовитися від екранів "
            "смартфонів і ноутбуків за 60 хвилин до сну; уникати кофеїну за 6–8 годин до відпочинку; підтримувати "
            "у спальні темряву, тишу та температуру 18–20 °C. Хронічне недосипання є однією з найчастіших причин "
            "денної втоми, зниження концентрації та головного болю напруги."
        ),
        metadata={
            "doc_id": "sleep_03",
            "category": "sleep",
            "source": "Настанови з медицини сну / МОЗ України",
            "title": "Гігієна та режим сну",
        },
    ),
    Document(
        page_content=(
            "Вітамін D (холекальциферол) за даними NIH Office of Dietary Supplements: бере участь у засвоєнні кальцію, "
            "роботі імунної та нервової систем, підтриманні м'язового тонусу. Дефіцит вітаміну D часто проявляється "
            "підвищеною втомлюваністю, м'язовою слабкістю та зниженням настрою. Оскільки надлишок вітаміну D токсичний, "
            "перед прийомом високих доз рекомендовано здати аналіз крові на 25(OH)D та узгодити дозування з лікарем."
        ),
        metadata={
            "doc_id": "vit_d_04",
            "category": "vitamins",
            "source": "NIH Office of Dietary Supplements",
            "title": "Вітамін D та профілактика дефіциту",
        },
    ),
    Document(
        page_content=(
            "Вітаміни групи B (B1, B2, B6, B9 фолат, B12) за даними NIH ODS: відіграють центральну роль у клітинному "
            "енергетичному метаболізмі, синтезі нейромедіаторів та кровотворенні. Дефіцит вітаміну B12 або фолієвої кислоти "
            "може спричиняти анемію, хронічну втому, запаморочення та погіршення пам'яті. Основні харчові джерела: "
            "м'ясо, риба, яйця, молочні продукти, бобові та листова зелень."
        ),
        metadata={
            "doc_id": "vit_b_05",
            "category": "vitamins",
            "source": "NIH Office of Dietary Supplements",
            "title": "Вітаміни групи B та енергетичний обмін",
        },
    ),
    Document(
        page_content=(
            "Залізо, феритин та магній при підвищеній втомлюваності (NIH ODS): залізо необхідне для транспорту кисню "
            "гемоглобіном; навіть латентний дефіцит заліза (низький феритин при нормальному гемоглобіні) викликає "
            "слабкість, головний біль і зниження толерантності до навантажень. Магній бере участь у понад 300 ферментативних "
            "реакціях, регуляції судинного тонусу та нервової збудливості. Препарати заліза приймають лише після лабораторного підтвердження."
        ),
        metadata={
            "doc_id": "minerals_06",
            "category": "vitamins",
            "source": "NIH Office of Dietary Supplements",
            "title": "Залізо, феритин та магній",
        },
    ),
    Document(
        page_content=(
            "Водний баланс та профілактика зневоднення: орієнтовна добова потреба у рідині для дорослої людини становить "
            "близько 30 мл на 1 кг маси тіла (включно з водою з напоїв та їжі), збільшуючись у спеку та під час тренувань. "
            "Навіть легка дегідратація (втрата 1–2% рідини) може провокувати головний біль, сухість у роті, сонливість "
            "і зниження когнітивної працездатності. Основним напоєм має бути чиста питна вода."
        ),
        metadata={
            "doc_id": "hydration_07",
            "category": "healthy_lifestyle",
            "source": "ВООЗ / Європейське агентство з безпечності харчових продуктів (EFSA)",
            "title": "Питний режим і головний біль",
        },
    ),
    Document(
        page_content=(
            "Контроль маси тіла за рекомендаціями ВООЗ: індекс маси тіла (BMI) від 18.5 до 24.9 кг/м² вважається нормою, "
            "25.0–29.9 кг/м² — надлишковою масою тіла. Для безпечного зниження ваги рекомендовано помірний дефіцит калорій "
            "(на 300–500 ккал нижче добової норми витрат), регулярну аеробну активність, достатнє споживання білка та клітковини "
            "й уникнення жорстких експрес-дієт."
        ),
        metadata={
            "doc_id": "weight_who_08",
            "category": "who_guidelines",
            "source": "ВООЗ (WHO Obesity and Overweight Fact Sheet)",
            "title": "Контроль маси тіла та BMI",
        },
    ),
    Document(
        page_content=(
            "Профілактика головного болю напруги та офісної перевтоми: при тривалій роботі за монітором рекомендовано "
            "правило 20-20-20 (кожні 20 хвилин дивитися на об'єкт на відстані 6 метрів протягом 20 секунд), щогодинні "
            "5-хвилинні розминки для шийно-комірцевої зони, регулярне провітрювання робочого приміщення та контроль рівня стресу."
        ),
        metadata={
            "doc_id": "ergonomics_09",
            "category": "healthy_lifestyle",
            "source": "МОЗ України / Настанови з гігієни праці",
            "title": "Ергономіка та профілактика перевтоми",
        },
    ),
    Document(
        page_content=(
            "Базовий профілактичний чекап для дорослих при скаргах на хронічну втому та регулярний головний біль: "
            "сімейний лікар зазвичай рекомендує вимірювання артеріального тиску в динаміці, загальний аналіз крові, "
            "біохімічний аналіз (глюкоза, печінкові та ниркові проби), феритин, тиреотропний гормон (ТТГ) та 25(OH)D. "
            "Самолікування знеболювальними понад 10–15 днів на місяць може спричинити абузусний (медикаментозний) головний біль."
        ),
        metadata={
            "doc_id": "checkup_10",
            "category": "who_guidelines",
            "source": "МОЗ України / Клінічні рекомендації первинної ланки",
            "title": "Профілактичний огляд та чекап",
        },
    ),
]


# ==============================================================================
# 2. Ініціалізація ChromaDB та опційне завантаження з WHO OData API
# ==============================================================================

_vectorstore: Chroma | None = None


def fetch_who_api_docs(limit: int = 3) -> list[Document]:
    """Опційно завантажує свіжі рекомендації з публічного OData API ВООЗ при створенні індексу."""
    url = f"https://cms.who.int/api/news/recommendations?$top={limit}&$select=Title,Summary,PublicationDate"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "HealthInfoRAG/1.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        docs: list[Document] = []
        for idx, item in enumerate(payload.get("value", []), start=1):
            title = (item.get("Title") or "").strip()
            raw_summary = item.get("Summary") or ""
            clean_text = re.sub(r"<[^>]+>", " ", raw_summary).strip()
            clean_text = re.sub(r"\s+", " ", clean_text)
            if title and clean_text:
                docs.append(
                    Document(
                        page_content=f"{title}: {clean_text}",
                        metadata={
                            "doc_id": f"who_api_{idx}",
                            "category": "who_guidelines",
                            "source": "ВООЗ (CMS OData API)",
                            "title": title,
                        },
                    )
                )
        logger.info("Завантажено %d документів із CMS API ВООЗ.", len(docs))
        return docs
    except Exception as exc:
        logger.warning("WHO API недоступний (%s), використовуємо локальну базу.", exc)
        return []


def configure_vectorstore(
    persist_directory: str | None = None,
    embedding_function: Embeddings | None = None,
    fetch_remote: bool = False,
) -> Chroma:
    """Створює або переініціалізує колекцію ChromaDB (зручно для ізольованих тестів)."""
    global _vectorstore
    target_dir = persist_directory or CHROMA_DIR
    emb_fn = embedding_function or get_embeddings()

    vs = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=emb_fn,
        persist_directory=target_dir,
    )

    if vs._collection.count() == 0:
        who_docs = fetch_who_api_docs(limit=3) if fetch_remote else []
        all_docs = [*HEALTH_DOCUMENTS, *who_docs]
        logger.info("Індексація %d документів у ChromaDB (%s)...", len(all_docs), target_dir)
        vs.add_documents(
            documents=all_docs,
            ids=[doc.metadata["doc_id"] for doc in all_docs],
        )
        logger.info("База знань ChromaDB успішно створена.")

    _vectorstore = vs
    return _vectorstore


def get_vectorstore() -> Chroma:
    """Повертає ініціалізовану колекцію ChromaDB."""
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore
    return configure_vectorstore(fetch_remote=True)


def query_kb_raw(
    query: str,
    k: int = 3,
    category: str | None = None,
) -> list[dict[str, Any]]:
    """Виконує семантичний пошук у ChromaDB і повертає структурований список фрагментів."""
    vs = get_vectorstore()
    search_kwargs: dict[str, Any] = {"k": k}
    if category:
        search_kwargs["filter"] = {"category": category}

    results = vs.similarity_search_with_relevance_scores(query, **search_kwargs)
    hits: list[dict[str, Any]] = []
    for doc, score in results:
        hits.append(
            {
                "title": doc.metadata.get("title", ""),
                "category": doc.metadata.get("category", ""),
                "source": doc.metadata.get("source", ""),
                "relevance": round(float(score), 3),
                "content": doc.page_content,
            }
        )
    return hits


register_kb_fallback(lambda q: query_kb_raw(q, k=2))


# ==============================================================================
# 3. Інструмент Agentic RAG для LangGraph
# ==============================================================================

class KnowledgeSearchSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(
        ...,
        min_length=2,
        max_length=200,
        description="Пошуковий запит про здоровий спосіб життя, рекомендації ВООЗ, сон, вітаміни або фізичні вправи.",
    )
    category: Literal[
        "who_guidelines",
        "physical_activity",
        "sleep",
        "vitamins",
        "healthy_lifestyle",
    ] | None = Field(
        default=None,
        description="Необов'язковий фільтр за категорією бази знань.",
    )
    k: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Кількість документів для повернення (1–5).",
    )

    @field_validator("query")
    @classmethod
    def sanitize_query(cls, v: str) -> str:
        err = detect_prompt_injection(v)
        if err:
            raise ValueError(err)
        return v


def search_health_kb_fn(
    query: str,
    category: Literal[
        "who_guidelines",
        "physical_activity",
        "sleep",
        "vitamins",
        "healthy_lifestyle",
    ]
    | None = None,
    k: int = 3,
) -> str:
    """Пошук рекомендацій ВООЗ, МОЗ та NIH ODS у локальній векторній базі знань ChromaDB."""
    logger.info("Tool call -> search_health_kb(query=%r, category=%r, k=%s)", query, category, k)
    hits = query_kb_raw(query=query, k=k, category=category)
    return json.dumps(
        {
            "status": "ok",
            "source": "chroma_health_kb",
            "query": query,
            "results_count": len(hits),
            "data": hits,
        },
        ensure_ascii=False,
    )


search_health_kb = StructuredTool.from_function(
    func=search_health_kb_fn,
    name="search_health_kb",
    description=(
        "Шукає перевірені рекомендації ВООЗ, МОЗ України та NIH у базі знань про здоровий спосіб життя, "
        "гігієну сну, вітаміни та мікронутрієнти, водний баланс, фізичні вправи і профілактичний чекап."
    ),
    args_schema=KnowledgeSearchSchema,
)


if __name__ == "__main__":
    print(search_health_kb_fn("головний біль та втома сон вода вітаміни", k=3))