import json
import math
import re
from typing import Any, Literal, Callable
from pydantic import BaseModel, ConfigDict, Field, field_validator
from langchain_core.tools import StructuredTool

from config import logger

# Опційний колбек для fallback-пошуку у векторній базі знань (реєструється з knowledge.py)
_KB_FALLBACK_FN: Callable[[str], list[dict[str, Any]]] | None = None


def register_kb_fallback(fn: Callable[[str], list[dict[str, Any]]]) -> None:
    """Реєструє функцію пошуку в ChromaDB як резервне джерело для довідкових tools."""
    global _KB_FALLBACK_FN
    _KB_FALLBACK_FN = fn


def _ok(data: dict[str, Any], source: str = "primary_db") -> str:
    return json.dumps({"status": "ok", "source": source, "data": data}, ensure_ascii=False)


def _error(code: str, message: str, fallback_used: bool = False) -> str:
    return json.dumps(
        {
            "status": "error",
            "error": {"code": code, "message": message},
            "fallback_used": fallback_used,
        },
        ensure_ascii=False,
    )


def _sanitize_text(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if len(cleaned) < 2:
        raise ValueError(f"Поле '{field_name}' має містити щонайменше 2 символи.")
    if re.search(r"[<>{}$;\\]", cleaned):
        raise ValueError(f"Поле '{field_name}' містить недопустимі спецсимволи.")
    return cleaned


# ==============================================================================
# 1. Pydantic v2 схеми з суворою валідацією (extra="forbid")
# ==============================================================================


class SymptomLookupInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    symptom: str = Field(
        ...,
        min_length=2,
        max_length=100,
        description="Назва симптому українською або англійською (наприклад, 'головний біль', 'втома').",
    )

    @field_validator("symptom")
    @classmethod
    def validate_symptom(cls, v: str) -> str:
        return _sanitize_text(v, "symptom")


class DrugInfoInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    drug_name: str = Field(
        ...,
        min_length=2,
        max_length=100,
        description="Назва препарату або діючої речовини (наприклад, 'ібупрофен', 'парацетамол').",
    )

    @field_validator("drug_name")
    @classmethod
    def validate_drug_name(cls, v: str) -> str:
        return _sanitize_text(v, "drug_name")


class BMICalculatorInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    weight_kg: float = Field(
        ...,
        gt=2.0,
        le=350.0,
        description="Маса тіла в кілограмах (від 2 до 350 кг).",
    )
    height_cm: float = Field(
        ...,
        ge=40.0,
        le=250.0,
        description="Зріст у сантиметрах (від 40 до 250 см).",
    )

    @field_validator("weight_kg", "height_cm")
    @classmethod
    def validate_finite_numbers(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Вага та зріст мають бути скінченними числами (не NaN і не Infinity).")
        return v


class CalorieCalculatorInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    age: int = Field(
        ...,
        ge=1,
        le=120,
        description="Вік у повних роках (від 1 до 120).",
    )
    weight_kg: float = Field(
        ...,
        gt=2.0,
        le=350.0,
        description="Маса тіла в кілограмах.",
    )
    height_cm: float = Field(
        ...,
        ge=40.0,
        le=250.0,
        description="Зріст у сантиметрах.",
    )
    activity_level: Literal["sedentary", "light", "moderate", "active", "very_active"] = Field(
        default="moderate",
        description="Рівень фізичної активності: sedentary, light, moderate, active або very_active.",
    )
    sex: Literal["male", "female", "unspecified"] = Field(
        default="unspecified",
        description="Стать для формули Міффліна — Сан-Жеора: male, female або unspecified.",
    )


class DosageRecommendationInput(BaseModel):
    """Схема для ризикового інструмента (вимагає підтвердження HITL)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    drug: str = Field(
        ...,
        min_length=2,
        max_length=100,
        description="Назва препарату для довідкового розрахунку дозування.",
    )
    weight_kg: float = Field(
        ...,
        gt=2.0,
        le=350.0,
        description="Маса тіла пацієнта в кг.",
    )
    age: int = Field(
        ...,
        ge=1,
        le=120,
        description="Вік пацієнта в роках.",
    )

    @field_validator("drug")
    @classmethod
    def validate_drug(cls, v: str) -> str:
        return _sanitize_text(v, "drug")


# ==============================================================================
# 2. Mock-довідники симптомів та препаратів
# ==============================================================================

SYMPTOMS_DB: dict[str, dict[str, Any]] = {
    "головний біль": {
        "aliases": ["болить голова", "біль голови", "headache", "мігрень"],
        "description": "Поширений симптом, що найчастіше пов'язаний із перенапруженням м'язів шиї та голови, зневодненням, недосипанням, стресом або зміною артеріального тиску.",
        "common_causes": [
            "Головний біль напруги (тривала робота за комп'ютером, стрес)",
            "Недостатнє споживання води (дегідратація)",
            "Порушення режиму сну або хронічне недосипання",
            "Коливання артеріального тиску або перенапруження очей",
        ],
        "general_self_care": [
            "Випити склянку чистої води та провітрити приміщення",
            "Зробити перерву від екранів на 15–20 хвилин",
            "Перевірити артеріальний тиск",
        ],
        "red_flags": [
            "Раптовий «громоподібний» нестерпний біль",
            "Головний біль із високою температурою, ригідністю шиї, порушенням зору, мовлення чи координації",
            "Біль після травми голови",
        ],
    },
    "втома": {
        "aliases": ["хронічна втома", "слабкість", "виснаження", "fatigue", "tiredness"],
        "description": "Стан зниженої енергії та працездатності, який не завжди минає після короткого відпочинку.",
        "common_causes": [
            "Дефіцит або низька якість сну (менше 7 годин на добу)",
            "Гіподинамія або, навпаки, надмірне психоемоційне навантаження",
            "Дефіцит мікронутрієнтів (заліза/феритину, вітаміну D, вітаміну B12)",
            "Незбалансоване харчування та недостатня гідратація",
        ],
        "general_self_care": [
            "Стабілізувати графік засинання та пробудження (7–9 годин сну)",
            "Додати помірну фізичну активність на свіжому повітрі (від 30 хв ходьби щодня)",
            "Звернутися до сімейного лікаря для базового чекапу (загальний аналіз крові, феритин, вітамін D, ТТГ)",
        ],
        "red_flags": [
            "Втома, що супроводжується різкою втратою ваги, задишкою, болем у грудях або тривалою субфебрильною температурою",
        ],
    },
    "безсоння": {
        "aliases": ["порушення сну", "поганий сон", "insomnia"],
        "description": "Труднощі із засинанням, часті нічні пробудження або відчуття розбитості вранці.",
        "common_causes": [
            "Використання гаджетів із синім світлом перед сном",
            "Вживання кофеїну у другій половині дня",
            "Високий рівень вечірнього стресу або нерегулярний графік сну",
        ],
        "general_self_care": [
            "Відмова від екранів за 60 хвилин до сну",
            "Підтримка прохолодної температури в спальні (18–20 °C)",
        ],
        "red_flags": ["Зупинки дихання уві сні (апное), виражена денна сонливість під час керування авто"],
    },
    "запаморочення": {
        "aliases": ["крутиться голова", "dizziness", "vertigo"],
        "description": "Відчуття втрати рівноваги, нестійкості або обертання навколишніх предметів.",
        "common_causes": ["Ортостатична гіпотензія", "Зневоднення", "Перевтома", "Порушення внутрішнього вуха"],
        "general_self_care": ["Повільно змінювати положення тіла", "Сісти або лягти, випити води"],
        "red_flags": ["Втрата свідомості, двоїння в очах, оніміння кінцівок або біль у грудях"],
    },
}

DRUGS_DB: dict[str, dict[str, Any]] = {
    "ібупрофен": {
        "aliases": ["ibuprofen", "нурофен", "імет"],
        "group": "Нестероїдний протизапальний препарат (НПЗП)",
        "indications": "Симптоматичне полегшення головного болю, зубного болю, м'язового болю та зниження гарячки.",
        "contraindications": "Виразкова хвороба шлунка та ДПК, шлунково-кишкові кровотечі, тяжка ниркова/печінкова або серцева недостатність, III триместр вагітності.",
        "warnings": "Приймати після їжі. Не поєднувати з іншими НПЗП. Для індивідуального дозування потрібна консультація лікаря.",
    },
    "парацетамол": {
        "aliases": ["paracetamol", "ацетамінофен", "панадол", "ефералган"],
        "group": "Анальгетик та антипіретик",
        "indications": "Біль слабкої та помірної інтенсивності (включно з головним болем), гарячка.",
        "contraindications": "Тяжкі порушення функції печінки, індивідуальна непереносимість.",
        "warnings": "Уникати одночасного прийому з комбінованими засобами від застуди, що вже містять парацетамол (ризик передозування та гепатотоксичності).",
    },
    "вітамін d": {
        "aliases": ["vitamin d", "вітамін д", "холекальциферол", "vitamin d3"],
        "group": "Жиророзчинний вітамін / нутрієнт",
        "indications": "Профілактика та корекція дефіциту вітаміну D, підтримка кісткової тканини та імунної системи.",
        "contraindications": "Гіперкальціємія, гіпервітаміноз D, нефролітіаз із кальцієвими каменями.",
        "warnings": "Лікувальні дози призначаються лише після аналізу крові на 25(OH)D.",
    },
    "магній": {
        "aliases": ["magnesium", "магне b6", "цитрат магнію"],
        "group": "Мінеральна добавка",
        "indications": "Підтримка нервової та м'язової системи при підвищених навантаженнях і стресі.",
        "contraindications": "Тяжка ниркова недостатність, гіпермагніємія.",
        "warnings": "Може взаємодіяти з деякими антибіотиками та препаратами заліза (потрібен інтервал 2–3 години).",
    },
}

DOSAGE_PROTOCOLS: dict[str, dict[str, Any]] = {
    "ібупрофен": {
        "adult_single_mg": "200–400 мг",
        "adult_max_daily_mg": "1200 мг (без призначення лікаря)",
        "pediatric_mg_per_kg": (5, 10),
        "notes": "Інтервал між прийомами не менше 6 годин, після їжі.",
    },
    "парацетамол": {
        "adult_single_mg": "500–1000 мг",
        "adult_max_daily_mg": "4000 мг",
        "pediatric_mg_per_kg": (10, 15),
        "notes": "Інтервал між прийомами не менше 4–6 годин.",
    },
}


# ==============================================================================
# 3. Реалізація функцій інструментів із fallback-логікою
# ==============================================================================


def _match_entry(query: str, db: dict[str, dict[str, Any]]) -> tuple[str | None, dict[str, Any] | None]:
    q = query.lower().strip()
    if q in db:
        return q, db[q]
    for key, entry in db.items():
        aliases = [a.lower() for a in entry.get("aliases", [])]
        if q in aliases or any(q in a or a in q for a in [key, *aliases]):
            return key, entry
    return None, None


def symptom_lookup_fn(symptom: str) -> str:
    """Пошук інформації про симптом у медичному довіднику з fallback у базу знань ChromaDB."""
    logger.info("Tool call -> symptom_lookup(symptom=%r)", symptom)
    matched_key, entry = _match_entry(symptom, SYMPTOMS_DB)
    if entry:
        return _ok({"symptom": matched_key, **entry}, source="symptoms_mock_db")

    # Fallback-стратегія: якщо в основній БД симптом не знайдено — шукаємо в базі знань RAG
    if _KB_FALLBACK_FN is not None:
        logger.info("Fallback -> пошук симптому %r у ChromaDB", symptom)
        kb_hits = _KB_FALLBACK_FN(symptom)
        if kb_hits:
            return _ok(
                {
                    "symptom": symptom,
                    "note": "Точного збігу в довіднику симптомів немає; використано альтернативне джерело (база знань ВООЗ/ЗСЖ).",
                    "related_knowledge": kb_hits,
                },
                source="fallback_knowledge_base",
            )

    return _error(
        code="NOT_FOUND",
        message=f"Інформацію про симптом '{symptom}' не знайдено. Рекомендуємо звернутися до лікаря.",
        fallback_used=True,
    )


def drug_info_fn(drug_name: str) -> str:
    """Довідкова інформація про препарат (без індивідуального дозування) з fallback у KB."""
    logger.info("Tool call -> drug_info(drug_name=%r)", drug_name)
    matched_key, entry = _match_entry(drug_name, DRUGS_DB)
    if entry:
        return _ok({"drug_name": matched_key, **entry}, source="drugs_mock_db")

    if _KB_FALLBACK_FN is not None:
        logger.info("Fallback -> пошук препарату %r у ChromaDB", drug_name)
        kb_hits = _KB_FALLBACK_FN(drug_name)
        if kb_hits:
            return _ok(
                {
                    "drug_name": drug_name,
                    "note": "Препарат відсутній у локальному довіднику; знайдено суміжні матеріали у базі знань.",
                    "related_knowledge": kb_hits,
                },
                source="fallback_knowledge_base",
            )

    return _error(
        code="NOT_FOUND",
        message=f"Препарат '{drug_name}' не знайдено у довіднику. Проконсультуйтеся з лікарем або фармацевтом.",
        fallback_used=True,
    )


def bmi_calculator_fn(weight_kg: float, height_cm: float) -> str:
    """Розраховує індекс маси тіла (BMI) та категорію за класифікацією ВООЗ."""
    logger.info("Tool call -> bmi_calculator(weight_kg=%s, height_cm=%s)", weight_kg, height_cm)
    height_m = height_cm / 100.0
    bmi = round(weight_kg / (height_m ** 2), 2)

    if bmi < 18.5:
        category = "Недостатня маса тіла"
    elif bmi < 25.0:
        category = "Нормальна маса тіла"
    elif bmi < 30.0:
        category = "Надлишкова маса тіла (передожиріння)"
    elif bmi < 35.0:
        category = "Ожиріння I ступеня"
    elif bmi < 40.0:
        category = "Ожиріння II ступеня"
    else:
        category = "Ожиріння III ступеня"

    ideal_min = round(18.5 * (height_m ** 2), 1)
    ideal_max = round(24.9 * (height_m ** 2), 1)

    return _ok(
        {
            "weight_kg": weight_kg,
            "height_cm": height_cm,
            "bmi": bmi,
            "who_category": category,
            "healthy_weight_range_kg": f"{ideal_min}–{ideal_max} кг",
        },
        source="who_bmi_formula",
    )


def calorie_calculator_fn(
    age: int,
    weight_kg: float,
    height_cm: float,
    activity_level: Literal["sedentary", "light", "moderate", "active", "very_active"] = "moderate",
    sex: Literal["male", "female", "unspecified"] = "unspecified",
) -> str:
    """Розраховує базовий обмін (BMR) та орієнтовну добову норму калорій (TDEE)."""
    logger.info(
        "Tool call -> calorie_calculator(age=%s, weight_kg=%s, height_cm=%s, activity=%s, sex=%s)",
        age,
        weight_kg,
        height_cm,
        activity_level,
        sex,
    )
    multipliers = {
        "sedentary": 1.2,
        "light": 1.375,
        "moderate": 1.55,
        "active": 1.725,
        "very_active": 1.9,
    }
    factor = multipliers[activity_level]

    # Формула Міффліна — Сан-Жеора
    base = 10 * weight_kg + 6.25 * height_cm - 5 * age
    if sex == "male":
        bmr = round(base + 5)
        tdee = round(bmr * factor)
        result = {"bmr_kcal": bmr, "daily_calories_kcal": tdee, "sex_used": "male"}
    elif sex == "female":
        bmr = round(base - 161)
        tdee = round(bmr * factor)
        result = {"bmr_kcal": bmr, "daily_calories_kcal": tdee, "sex_used": "female"}
    else:
        bmr_f, bmr_m = round(base - 161), round(base + 5)
        result = {
            "bmr_kcal_range": f"{bmr_f}–{bmr_m}",
            "daily_calories_kcal_range": f"{round(bmr_f * factor)}–{round(bmr_m * factor)}",
            "note": "Стать не вказана, наведено діапазон для жінок та чоловіків.",
        }

    return _ok({"age": age, "activity_level": activity_level, **result}, source="mifflin_st_jeor")


def dosage_recommendation_fn(drug: str, weight_kg: float, age: int) -> str:
    """РИЗИКОВИЙ ІНСТРУМЕНТ (HITL): довідковий розрахунок стандартного дозування препарату."""
    logger.warning(
        "RISKY TOOL EXECUTED -> dosage_recommendation(drug=%r, weight_kg=%s, age=%s)",
        drug,
        weight_kg,
        age,
    )
    matched_key, proto = _match_entry(drug, DOSAGE_PROTOCOLS)
    if not proto:
        return _error(
            code="UNSUPPORTED_DRUG_DOSAGE",
            message=f"Автоматичний розрахунок дозування для '{drug}' недоступний. Обов'язково зверніться до лікаря.",
        )

    if age < 18:
        low_mg_kg, high_mg_kg = proto["pediatric_mg_per_kg"]
        calc_dose = f"{round(low_mg_kg * weight_kg)}–{round(high_mg_kg * weight_kg)} мг на один прийом"
        audience = "дитяче дозування за масою тіла"
    else:
        calc_dose = f"{proto['adult_single_mg']} на один прийом (макс. {proto['adult_max_daily_mg']})"
        audience = "стандартне доросле дозування"

    return _ok(
        {
            "drug": matched_key,
            "age": age,
            "weight_kg": weight_kg,
            "category": audience,
            "reference_dosage": calc_dose,
            "notes": proto["notes"],
            "mandatory_warning": "Це довідковий орієнтир з інструкції, а не персональне призначення. Потрібна консультація лікаря.",
        },
        source="dosage_reference_protocol",
    )


# ==============================================================================
# 4. Експорт StructuredTool для LangChain / LangGraph
# ==============================================================================

symptom_lookup = StructuredTool.from_function(
    func=symptom_lookup_fn,
    name="symptom_lookup",
    description="Повертає довідкову інформацію про симптом, його поширені причини та тривожні ознаки.",
    args_schema=SymptomLookupInput,
)

drug_info = StructuredTool.from_function(
    func=drug_info_fn,
    name="drug_info",
    description="Повертає загальну довідку про лікарський засіб (група, показання, протипоказання) без дозування.",
    args_schema=DrugInfoInput,
)

bmi_calculator = StructuredTool.from_function(
    func=bmi_calculator_fn,
    name="bmi_calculator",
    description="Розраховує індекс маси тіла (BMI) за вагою в кг та зростом у см і визначає категорію за ВООЗ.",
    args_schema=BMICalculatorInput,
)

calorie_calculator = StructuredTool.from_function(
    func=calorie_calculator_fn,
    name="calorie_calculator",
    description="Розраховує добову норму калорій за віком, вагою, зростом та рівнем активності.",
    args_schema=CalorieCalculatorInput,
)

dosage_recommendation = StructuredTool.from_function(
    func=dosage_recommendation_fn,
    name="dosage_recommendation",
    description="[РИЗИКОВИЙ ІНСТРУМЕНТ — ПОТРЕБУЄ ПІДТВЕРДЖЕННЯ ЛЮДИНИ] Надає довідковий розрахунок дозування препарату за вагою та віком.",
    args_schema=DosageRecommendationInput,
)

SAFE_TOOLS = [symptom_lookup, drug_info, bmi_calculator, calorie_calculator]
RISKY_TOOLS = [dosage_recommendation]
ALL_DOMAIN_TOOLS = [*SAFE_TOOLS, *RISKY_TOOLS]