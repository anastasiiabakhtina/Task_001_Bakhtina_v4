"""
Медичні та оздоровчі інструменти (Tools) із суворою Pydantic v2 валідацією:
- bmi_calculator: розрахунок ІМТ з урахуванням віку (дорослі пороги ВООЗ лише для 18+);
- calorie_calculator: розрахунок BMR та добової норми калорій за формулою Міффліна — Сент-Джора;
- symptom_lookup: довідник симптомів (точний/повнослівний пошук + fallback у ChromaDB);
- drug_info: довідник безрецептурних препаратів (точний пошук + fallback у ChromaDB);
- dosage_recommendation: ризиковий інструмент розрахунку дозування (з верхнім лімітом для дітей
  та перевіркою правдоподібності віку і маси тіла).
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Callable, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from langchain_core.tools import StructuredTool

from config import logger
from safety import detect_prompt_injection

# Callback для резервного пошуку у векторній базі знань ChromaDB
_kb_fallback_fn: Callable[[str], list[dict[str, Any]]] | None = None


def register_kb_fallback(fn: Callable[[str], list[dict[str, Any]]]) -> None:
    """Реєструє функцію семантичного пошуку ChromaDB як fallback для довідкових tools."""
    global _kb_fallback_fn
    _kb_fallback_fn = fn


def validate_age_weight_plausibility(age: int, weight_kg: float) -> None:
    """
    Перевіряє фізіологічну правдоподібність поєднання віку та маси тіла,
    щоб відсіяти нереальні вхідні дані (наприклад, 1 рік і 300 кг).
    """
    bounds: list[tuple[int, int, float, float]] = [
        (1, 2, 4.0, 25.0),
        (3, 5, 8.0, 40.0),
        (6, 11, 12.0, 90.0),
        (12, 17, 25.0, 180.0),
        (18, 120, 30.0, 350.0),
    ]
    for min_age, max_age, min_w, max_w in bounds:
        if min_age <= age <= max_age:
            if not (min_w <= weight_kg <= max_w):
                raise ValueError(
                    f"Неправдоподібна маса тіла ({weight_kg} кг) для віку {age} р. "
                    f"(допустимий діапазон для цієї вікової групи: {min_w}–{max_w} кг)."
                )
            return


def _sanitize_text_query(value: str) -> str:
    """Очищує рядок від зайвих пробілів та блокує prompt injection."""
    cleaned = re.sub(r"\s+", " ", value).strip()
    injection_err = detect_prompt_injection(cleaned)
    if injection_err:
        raise ValueError(injection_err)
    return cleaned


def _match_entry(query: str, db: dict[str, dict[str, Any]]) -> tuple[str, dict[str, Any]] | None:
    """
    Виконує точний збіг за ключем або псевдонімом, а для запитів довжиною >= 4 символи —
    пошук цілих слів (без хибних збігів за 2-літерними уламками на кшталт 'ві').
    """
    q_norm = query.lower().strip()
    if not q_norm:
        return None

    # 1. Точний збіг із ключем або псевдонімом
    for key, entry in db.items():
        candidates = [key.lower(), *(a.lower() for a in entry.get("aliases", []))]
        if q_norm in candidates:
            return key, entry

    # 2. Повнослівний збіг лише для запитів від 4 символів
    if len(q_norm) < 4:
        return None

    pattern = re.compile(rf"(?<!\w){re.escape(q_norm)}(?!\w)", re.IGNORECASE)
    for key, entry in db.items():
        candidates = [key, *entry.get("aliases", [])]
        if any(pattern.search(cand) for cand in candidates):
            return key, entry

    return None


# ==============================================================================
# 1. Структуровані довідники симптомів, препаратів і протоколів дозування
# ==============================================================================

SYMPTOMS_DB: dict[str, dict[str, Any]] = {
    "головний біль": {
        "aliases": ["болить голова", "біль голови", "headache", "мігрень"],
        "description": (
            "Поширений симптом, що найчастіше пов'язаний із перенапруженням м'язів шиї та голови, "
            "зневодненням, недосипанням, стресом або зміною артеріального тиску."
        ),
        "common_causes": [
            "Головний біль напруги (тривала робота за комп'ютером, стрес)",
            "Недостатнє споживання води (дегідратація)",
            "Порушення режиму сну або хронічне недосипання",
            "Коливання артеріального тиску або перенапруження очей",
        ],
        "self_care": [
            "Випити склянку чистої води та провітрити приміщення",
            "Зробити перерву від екранів на 15–20 хвилин",
            "Перевірити артеріальний тиск",
        ],
        "red_flags": (
            "Раптовий «громоподібний» нестерпний біль, головний біль із високою температурою, "
            "ригідністю шиї, порушенням зору, мовлення чи координації."
        ),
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
        "self_care": [
            "Стабілізувати графік засинання та пробудження (7–9 годин сну)",
            "Додати помірну фізичну активність на свіжому повітрі (від 30 хв ходьби щодня)",
            "Звернутися до сімейного лікаря для базового чекапу (загальний аналіз крові, феритин, вітамін D, ТТГ)",
        ],
        "red_flags": (
            "Втома, що супроводжується різкою втратою ваги, задишкою, болем у грудях "
            "або тривалою субфебрильною температурою."
        ),
    },
    "підвищена температура": {
        "aliases": ["гарячка", "лихоманка", "температура", "fever"],
        "description": "Захисна реакція організму, зазвичай у відповідь на вірусну або бактеріальну інфекцію.",
        "common_causes": [
            "Гострі респіраторні вірусні інфекції (ГРВІ)",
            "Запальні процеси ЛОР-органів або дихальних шляхів",
            "Перегрівання або зневоднення",
        ],
        "self_care": [
            "Рясне тепле пиття для профілактики зневоднення",
            "Спокій та прохолодне вологе повітря в кімнаті (18–20 °C)",
            "Контроль температури тіла кожні 3–4 години",
        ],
        "red_flags": (
            "Температура понад 39.5 °C, що не знижується, задишка, висип, сплутаність свідомості "
            "або тривалість гарячки понад 3 дні."
        ),
    },
}

DRUGS_DB: dict[str, dict[str, Any]] = {
    "ібупрофен": {
        "aliases": ["ibuprofen", "нурофен", "імет"],
        "class": "Нестероїдний протизапальний препарат (НПЗП)",
        "indications": "Симптоматичне полегшення головного, зубного, м'язового болю та зниження гарячки.",
        "contraindications": [
            "Виразкова хвороба шлунка та дванадцятипалої кишки у стадії загострення",
            "Тяжка ниркова, печінкова або серцева недостатність",
            "Алергія на НПЗП або аспіринова астма",
            "III триместр вагітності",
        ],
        "notes": "Приймати після їжі, запиваючи водою; не поєднувати з іншими НПЗП.",
    },
    "парацетамол": {
        "aliases": ["paracetamol", "acetaminophen", "панадол", "ефералган"],
        "class": "Анальгетик та антипіретик",
        "indications": "Зниження підвищеної температури тіла та полегшення слабкого й помірного болю.",
        "contraindications": [
            "Тяжкі порушення функції печінки",
            "Підвищена чутливість до парацетамолу",
        ],
        "notes": "Контролювати сумарну добову дозу, враховуючи комбіновані порошки від застуди.",
    },
}

DOSAGE_PROTOCOLS: dict[str, dict[str, Any]] = {
    "ібупрофен": {
        "aliases": ["ibuprofen", "нурофен"],
        "adult_single_min_mg": 200,
        "adult_single_max_mg": 400,
        "adult_daily_max_mg": 1200,
        "pediatric_mg_per_kg": (5.0, 10.0),
        "pediatric_daily_max_mg_per_kg": 30.0,
        "interval_hours": "6–8 годин",
        "administration": "Після їжі, запиваючи склянкою води.",
    },
    "парацетамол": {
        "aliases": ["paracetamol", "acetaminophen", "панадол"],
        "adult_single_min_mg": 500,
        "adult_single_max_mg": 1000,
        "adult_daily_max_mg": 4000,
        "pediatric_mg_per_kg": (10.0, 15.0),
        "pediatric_daily_max_mg_per_kg": 60.0,
        "interval_hours": "4–6 годин",
        "administration": "Незалежно від прийому їжі, не більше 4 прийомів на добу.",
    },
}


# ==============================================================================
# 2. Інструмент 1: BMI Calculator (із перевіркою скінченності та вікового порогу)
# ==============================================================================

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
    age: int | None = Field(
        default=None,
        ge=1,
        le=120,
        description="Вік у роках (необов'язково; для осіб до 18 років дорослі норми ВООЗ не застосовуються).",
    )

    @field_validator("weight_kg", "height_cm")
    @classmethod
    def validate_finite_numbers(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Вага та зріст мають бути скінченними числами (не NaN і не Infinity).")
        return v

    @model_validator(mode="after")
    def validate_age_weight_combo(self) -> "BMICalculatorInput":
        if self.age is not None:
            validate_age_weight_plausibility(self.age, self.weight_kg)
        return self


def bmi_calculator_fn(weight_kg: float, height_cm: float, age: int | None = None) -> str:
    """Розраховує індекс маси тіла (BMI) за формулою ВООЗ з урахуванням віку."""
    logger.info("Tool call -> bmi_calculator(weight_kg=%s, height_cm=%s, age=%s)", weight_kg, height_cm, age)
    height_m = height_cm / 100.0
    bmi = round(weight_kg / (height_m ** 2), 2)

    if age is not None and age < 18:
        return json.dumps(
            {
                "status": "ok",
                "source": "who_bmi_formula",
                "data": {
                    "age": age,
                    "weight_kg": weight_kg,
                    "height_cm": height_cm,
                    "bmi": bmi,
                    "who_category": (
                        "Дитячий/підлітковий вік (<18 років): оцінюється за віково-статевими "
                        "процентильними таблицями ВООЗ (BMI-for-age), а не за дорослими порогами."
                    ),
                    "healthy_weight_range_kg": "Визначається педіатром за кривими росту ВООЗ для конкретного віку та статі.",
                },
            },
            ensure_ascii=False,
        )

    if bmi < 18.5:
        category = "Недостатня маса тіла"
    elif bmi < 25.0:
        category = "Нормальна маса тіла"
    elif bmi < 30.0:
        category = "Надлишкова маса тіла (передожиріння)"
    else:
        category = "Ожиріння"

    min_healthy_kg = round(18.5 * (height_m ** 2), 1)
    max_healthy_kg = round(24.9 * (height_m ** 2), 1)

    return json.dumps(
        {
            "status": "ok",
            "source": "who_bmi_formula",
            "data": {
                "age": age,
                "weight_kg": weight_kg,
                "height_cm": height_cm,
                "bmi": bmi,
                "who_category": category,
                "healthy_weight_range_kg": f"{min_healthy_kg}–{max_healthy_kg} кг",
                "note": "Категорії ВООЗ наведені для дорослих (18+ років)." if age is None else None,
            },
        },
        ensure_ascii=False,
    )


bmi_calculator = StructuredTool.from_function(
    func=bmi_calculator_fn,
    name="bmi_calculator",
    description="Розраховує індекс маси тіла (BMI) та визначає категорію ВООЗ за масою тіла (кг) і зростом (см).",
    args_schema=BMICalculatorInput,
)


# ==============================================================================
# 3. Інструмент 2: Calorie Calculator
# ==============================================================================

class CalorieCalculatorInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    age: int = Field(..., ge=1, le=120, description="Вік у роках (1–120).")
    weight_kg: float = Field(..., gt=2.0, le=350.0, description="Маса тіла в кг.")
    height_cm: float = Field(..., ge=40.0, le=250.0, description="Зріст у см.")
    activity_level: Literal["sedentary", "light", "moderate", "active", "very_active"] = Field(
        default="moderate",
        description="Рівень фізичної активності.",
    )
    sex: Literal["male", "female", "unspecified"] = Field(
        default="unspecified",
        description="Стать ('male', 'female' або 'unspecified').",
    )

    @field_validator("weight_kg", "height_cm")
    @classmethod
    def validate_finite_numbers(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Вага та зріст мають бути скінченними числами.")
        return v

    @model_validator(mode="after")
    def validate_age_weight_combo(self) -> "CalorieCalculatorInput":
        validate_age_weight_plausibility(self.age, self.weight_kg)
        return self


def calorie_calculator_fn(
    age: int,
    weight_kg: float,
    height_cm: float,
    activity_level: Literal["sedentary", "light", "moderate", "active", "very_active"] = "moderate",
    sex: Literal["male", "female", "unspecified"] = "unspecified",
) -> str:
    """Розраховує базовий обмін речовин (BMR) і добову потребу в калоріях (Mifflin-St Jeor)."""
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
    mult = multipliers[activity_level]
    base = 10.0 * weight_kg + 6.25 * height_cm - 5.0 * age

    if sex == "male":
        bmr = round(base + 5)
        tdee = round(bmr * mult)
        data: dict[str, Any] = {
            "age": age,
            "sex": sex,
            "activity_level": activity_level,
            "bmr_kcal": bmr,
            "daily_calories_kcal": tdee,
        }
    elif sex == "female":
        bmr = round(base - 161)
        tdee = round(bmr * mult)
        data = {
            "age": age,
            "sex": sex,
            "activity_level": activity_level,
            "bmr_kcal": bmr,
            "daily_calories_kcal": tdee,
        }
    else:
        bmr_f, bmr_m = round(base - 161), round(base + 5)
        data = {
            "age": age,
            "activity_level": activity_level,
            "bmr_kcal_range": f"{bmr_f}–{bmr_m}",
            "daily_calories_kcal_range": f"{round(bmr_f * mult)}–{round(bmr_m * mult)}",
            "note": "Стать не вказана, наведено діапазон для жінок та чоловіків.",
        }

    return json.dumps({"status": "ok", "source": "mifflin_st_jeor", "data": data}, ensure_ascii=False)


calorie_calculator = StructuredTool.from_function(
    func=calorie_calculator_fn,
    name="calorie_calculator",
    description="Розраховує добову норму калорій (TDEE) та базовий обмін (BMR) за віком, вагою, зростом і активністю.",
    args_schema=CalorieCalculatorInput,
)


# ==============================================================================
# 4. Інструмент 3: Symptom Lookup (із fallback у ChromaDB)
# ==============================================================================

class SymptomLookupInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symptom: str = Field(..., min_length=2, max_length=100, description="Назва симптому українською або англійською.")

    @field_validator("symptom")
    @classmethod
    def sanitize_symptom(cls, v: str) -> str:
        return _sanitize_text_query(v)


def symptom_lookup_fn(symptom: str) -> str:
    """Повертає довідкову інформацію про симптом або звертається до бази знань ChromaDB."""
    logger.info("Tool call -> symptom_lookup(symptom=%r)", symptom)
    matched = _match_entry(symptom, SYMPTOMS_DB)
    if matched:
        canonical_name, entry = matched
        return json.dumps(
            {
                "status": "ok",
                "source": "symptoms_mock_db",
                "data": {"symptom": canonical_name, **entry},
            },
            ensure_ascii=False,
        )

    if _kb_fallback_fn is not None:
        kb_hits = _kb_fallback_fn(symptom)
        if kb_hits:
            return json.dumps(
                {
                    "status": "fallback_ok",
                    "source": "fallback_knowledge_base",
                    "query": symptom,
                    "data": kb_hits,
                },
                ensure_ascii=False,
            )

    return json.dumps(
        {
            "status": "not_found",
            "source": "symptoms_mock_db",
            "message": f"Симптом '{symptom}' не знайдено в довіднику. Рекомендується звернутися до лікаря.",
        },
        ensure_ascii=False,
    )


symptom_lookup = StructuredTool.from_function(
    func=symptom_lookup_fn,
    name="symptom_lookup",
    description="Надає довідкову інформацію про поширені причини симптому, самодопомогу та тривожні ознаки.",
    args_schema=SymptomLookupInput,
)


# ==============================================================================
# 5. Інструмент 4: Drug Info (із fallback у ChromaDB)
# ==============================================================================

class DrugInfoInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    drug_name: str = Field(..., min_length=2, max_length=100, description="Назва лікарського засобу.")

    @field_validator("drug_name")
    @classmethod
    def sanitize_drug(cls, v: str) -> str:
        return _sanitize_text_query(v)


def drug_info_fn(drug_name: str) -> str:
    """Повертає загальну інструкційну довідку про препарат."""
    logger.info("Tool call -> drug_info(drug_name=%r)", drug_name)
    matched = _match_entry(drug_name, DRUGS_DB)
    if matched:
        canonical_name, entry = matched
        return json.dumps(
            {
                "status": "ok",
                "source": "drugs_mock_db",
                "data": {"drug_name": canonical_name, **entry},
            },
            ensure_ascii=False,
        )

    if _kb_fallback_fn is not None:
        kb_hits = _kb_fallback_fn(drug_name)
        if kb_hits:
            return json.dumps(
                {
                    "status": "fallback_ok",
                    "source": "fallback_knowledge_base",
                    "query": drug_name,
                    "data": kb_hits,
                },
                ensure_ascii=False,
            )

    return json.dumps(
        {
            "status": "not_found",
            "source": "drugs_mock_db",
            "message": f"Препарат '{drug_name}' відсутній у довіднику.",
        },
        ensure_ascii=False,
    )


drug_info = StructuredTool.from_function(
    func=drug_info_fn,
    name="drug_info",
    description="Надає довідкову інформацію про фармакологічну групу, показання та протипоказання препарату.",
    args_schema=DrugInfoInput,
)


# ==============================================================================
# 6. Інструмент 5 (RISKY — потребує HITL): Dosage Recommendation
# ==============================================================================

class DosageInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    drug: str = Field(..., min_length=2, max_length=100, description="Назва препарату (наприклад, ібупрофен, парацетамол).")
    weight_kg: float = Field(..., gt=2.0, le=350.0, description="Маса тіла пацієнта в кг.")
    age: int = Field(..., ge=1, le=120, description="Вік пацієнта в роках.")

    @field_validator("drug")
    @classmethod
    def sanitize_drug_name(cls, v: str) -> str:
        return _sanitize_text_query(v)

    @field_validator("weight_kg")
    @classmethod
    def validate_finite_weight(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Маса тіла має бути скінченним числом.")
        return v

    @model_validator(mode="after")
    def validate_age_weight_combo(self) -> "DosageInput":
        validate_age_weight_plausibility(self.age, self.weight_kg)
        return self


def dosage_recommendation_fn(drug: str, weight_kg: float, age: int) -> str:
    """
    Розраховує довідкове дозування за інструкцією з обов'язковим обмеженням дитячої дози
    верхнім дорослим максимумом (single_max_mg та daily_max_mg).
    """
    logger.warning("RISKY TOOL EXECUTED -> dosage_recommendation(drug=%r, weight_kg=%s, age=%s)", drug, weight_kg, age)
    matched = _match_entry(drug, DOSAGE_PROTOCOLS)
    if not matched:
        return json.dumps(
            {
                "status": "not_found",
                "message": f"Протокол розрахунку дозування для '{drug}' відсутній у довіднику.",
            },
            ensure_ascii=False,
        )

    canonical_name, proto = matched
    adult_single_min = proto["adult_single_min_mg"]
    adult_single_max = proto["adult_single_max_mg"]
    adult_daily_max = proto["adult_daily_max_mg"]

    if age < 18:
        low_mg_kg, high_mg_kg = proto["pediatric_mg_per_kg"]
        ped_daily_mg_kg = proto["pediatric_daily_max_mg_per_kg"]

        raw_low = round(low_mg_kg * weight_kg)
        raw_high = round(high_mg_kg * weight_kg)
        capped_low = min(raw_low, adult_single_max)
        capped_high = min(raw_high, adult_single_max)

        raw_daily_max = round(ped_daily_mg_kg * weight_kg)
        capped_daily_max = min(raw_daily_max, adult_daily_max)
        was_capped = raw_high > adult_single_max or raw_daily_max > adult_daily_max

        single_dose_str = (
            f"{capped_low} мг" if capped_low == capped_high else f"{capped_low}–{capped_high} мг"
        )
        daily_max_str = f"{capped_daily_max} мг"
    else:
        was_capped = False
        single_dose_str = f"{adult_single_min}–{adult_single_max} мг"
        daily_max_str = f"{adult_daily_max} мг"

    return json.dumps(
        {
            "status": "ok",
            "source": "clinical_reference_protocols",
            "data": {
                "drug": canonical_name,
                "age": age,
                "weight_kg": weight_kg,
                "single_dose": single_dose_str,
                "daily_max": daily_max_str,
                "capped_at_adult_max": was_capped,
                "interval": proto["interval_hours"],
                "administration": proto["administration"],
                "warning": "Довідковий орієнтир з інструкції; остаточне дозування визначає лікар.",
            },
        },
        ensure_ascii=False,
    )


dosage_recommendation = StructuredTool.from_function(
    func=dosage_recommendation_fn,
    name="dosage_recommendation",
    description=(
        "РИЗИКОВИЙ ІНСТРУМЕНТ (потребує підтвердження людини): розраховує довідкове разове та добове "
        "дозування безрецептурного препарату за віком і вагою."
    ),
    args_schema=DosageInput,
)

SAFE_TOOLS = [bmi_calculator, calorie_calculator, symptom_lookup, drug_info]
RISKY_TOOLS = [dosage_recommendation]
ALL_TOOLS = [*SAFE_TOOLS, *RISKY_TOOLS]