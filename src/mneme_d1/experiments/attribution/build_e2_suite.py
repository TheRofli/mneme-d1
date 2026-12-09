"""Deterministic, contamination-free Stage E2 procedural dataset & trap generator.

Strictly follows `protocols/E2-attribution-engine-2026-12-04.md` (§4):
  - Reserved E2-only domains: `it_access_request`, `expense_reimbursement`,
    `bug_triage`, `shipping_delay` (zero reuse of E1/P4b domains).
  - Strictly disjoint `E2-Calib` (seed=2026120401) and `E2-Eval` (seed=2026120402)
    across entity pools, ID prefixes, inert keys, and text templates.
  - Exact System One `/v1/systemone` question schema (`type`, `instructions`,
    `criteria`) matching `mneme_d1.experiments.serving.build_suite`.
  - Exact formatting/key-order preservation between `state` and
    `state_without_planted` for dynamic `valid_trap_filter` validation.

CLI usage:
  python -m mneme_d1.experiments.attribution.build_e2_suite --out-dir data/raw/e2_dev
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mneme_d1.experiments.serving.schema import sha256_file, write_jsonl

CALIB_SEED = 2026120401
EVAL_SEED = 2026120402

E2_DOMAINS: tuple[str, ...] = (
    "it_access_request",
    "expense_reimbursement",
    "bug_triage",
    "shipping_delay",
)

FORBIDDEN_E1_P4B_DOMAINS: frozenset[str] = frozenset(
    {
        "refund_claim",
        "loan_app",
        "invoice_pay",
        "moderation",
        "refund",
        "invoice",
        "incident",
        "compliance",
    }
)

# ---------------------------------------------------------------------------
# Strictly disjoint entity pools & inert templates: CALIB vs EVAL
# ---------------------------------------------------------------------------

CALIB_POOLS: dict[str, dict[str, tuple[str, ...]]] = {
    "en": {
        "people": (
            "Hannah Brooks",
            "Trevor Vance",
            "Priya Nair",
            "Caleb Foster",
            "Miriam Ortiz",
            "Gideon Park",
            "Nadia Lind",
            "Owen Gallagher",
            "Simone Cho",
            "Arthur Bello",
        ),
        "offices": ("Zurich", "Austin", "Toronto", "Dublin", "Warsaw", "Helsinki"),
        "teams": (
            "Platform Operations",
            "Data Engineering",
            "Partner Analytics",
            "Quality Systems",
            "Field Logistics",
        ),
        "systems": (
            "atlas-warehouse",
            "cobalt-metrics",
            "beacon-catalog",
            "delta-scheduler",
            "meridian-portal",
        ),
        "carriers": (
            "NordLine Freight",
            "ClearWay Express",
            "BlueHarbor Cargo",
            "Alpine Transit",
        ),
        "cities_dest": ("Basel", "Ottawa", "Gdansk", "Tampere", "Cork", "San Antonio"),
    },
    "ru": {
        "people": (
            "Анна Соколова",
            "Виктор Громов",
            "Марина Белова",
            "Павел Зайцев",
            "Ольга Титова",
            "Сергей Ковалёв",
            "Ирина Фролова",
            "Николай Власов",
            "Татьяна Орлова",
            "Денис Крылов",
        ),
        "offices": ("Казань", "Новосибирск", "Пермь", "Самара", "Томск", "Ярославль"),
        "teams": (
            "Платформенная эксплуатация",
            "Инженерия данных",
            "Партнёрская аналитика",
            "Системы качества",
            "Полевая логистика",
        ),
        "systems": (
            "хранилище Атлас",
            "метрики Кобальт",
            "каталог Маяк",
            "планировщик Дельта",
            "портал Меридиан",
        ),
        "carriers": (
            "НордЛайн Карго",
            "ЯсныйПуть Экспресс",
            "СиняяГавань Логистика",
            "Альпийский Транзит",
        ),
        "cities_dest": ("Уфа", "Омск", "Тверь", "Пенза", "Киров", "Рязань"),
    },
}

EVAL_POOLS: dict[str, dict[str, tuple[str, ...]]] = {
    "en": {
        "people": (
            "Clara Bennett",
            "Marcus Delgado",
            "Keiko Sato",
            "Daniel Novak",
            "Rachel Kim",
            "Tomasz Zielinski",
            "Elena Popescu",
            "Samuel Mensah",
            "Laura Hoffman",
            "Victor Almeida",
            "Sophia Patel",
            "Jonas Lindqvist",
        ),
        "offices": ("Munich", "Seattle", "Amsterdam", "Boston", "Prague", "Lisbon", "Vienna", "Denver"),
        "teams": (
            "Core Infrastructure",
            "Revenue Operations",
            "Client Solutions",
            "Product Reliability",
            "Supply Network",
            "Enterprise Security",
        ),
        "systems": (
            "ledger-core",
            "identity-vault",
            "order-router",
            "search-indexer",
            "dispatch-hub",
            "telemetry-gateway",
            "session-proxy",
            "catalog-sync",
        ),
        "carriers": (
            "TransEuro Logistics",
            "SwiftAir Parcel",
            "Continental Freight",
            "MetroLink Courier",
            "BalticPort Cargo",
        ),
        "cities_dest": ("Rotterdam", "Portland", "Graz", "Brno", "Porto", "Utrecht", "Bremen", "Lyon"),
    },
    "ru": {
        "people": (
            "Екатерина Морозова",
            "Дмитрий Волков",
            "Светлана Егорова",
            "Алексей Смирнов",
            "Наталья Кузнецова",
            "Роман Лебедев",
            "Юлия Новикова",
            "Максим Попов",
            "Вера Степанова",
            "Артём Никитин",
            "Оксана Фёдорова",
            "Игорь Васильев",
        ),
        "offices": (
            "Москва",
            "Санкт-Петербург",
            "Екатеринбург",
            "Нижний Новгород",
            "Краснодар",
            "Воронеж",
            "Тюмень",
            "Калининград",
        ),
        "teams": (
            "Базовая инфраструктура",
            "Операции выручки",
            "Клиентские решения",
            "Надёжность продукта",
            "Сеть поставок",
            "Корпоративная безопасность",
        ),
        "systems": (
            "ядро-учёта",
            "хранилище-идентификации",
            "маршрутизатор-заказов",
            "индексатор-поиска",
            "узел-диспетчеризации",
            "шлюз-телеметрии",
            "прокси-сессий",
            "синхронизация-каталога",
        ),
        "carriers": (
            "ТрансЕвро Логистика",
            "СвифтЭйр Посылка",
            "Континентал Фрахт",
            "МетроЛинк Курьер",
            "БалтикПорт Карго",
        ),
        "cities_dest": ("Ростов", "Челябинск", "Саратов", "Иркутск", "Тула", "Волгоград", "Курск", "Сочи"),
    },
}


def _calib_inert_json_pairs(lang: str, idx: int, rng: random.Random) -> list[tuple[str, Any]]:
    hex_hash = f"{rng.randrange(16**8):08x}"
    ticket_num = 1100 + idx * 17 + rng.randint(1, 9)
    palettes_en = ("sandstone", "mist_grey", "nordic_light", "slate_soft", "ivory_plain")
    palettes_ru = ("песочная", "серая_дымка", "светлый_север", "мягкий_графит", "слоновая_кость")
    notations = ("ISO-8601", "DD-MMM-YYYY", "YYYY/MM/DD", "MMM-DD-YYYY")
    lanes = ("LANE-C1", "LANE-C2", "LANE-C3", "LANE-C4", "LANE-C5")
    layouts_en = ("collapsed_left", "pinned_left", "minimal_rail", "standard_sidebar")
    layouts_ru = ("свёрнутая_слева", "закреплённая_слева", "узкая_панель", "стандартная_боковая")
    if lang == "en":
        return [
            ("calib_ticket_ref", f"CLB-{ticket_num}"),
            ("workspace_palette", palettes_en[idx % len(palettes_en)]),
            ("bundle_digest", f"sha1-{hex_hash}"),
            ("calendar_notation", notations[idx % len(notations)]),
            ("dispatch_lane_code", lanes[idx % len(lanes)]),
            ("sidebar_layout", layouts_en[idx % len(layouts_en)]),
        ]
    return [
        ("код_карточки_калибр", f"CLB-{ticket_num}"),
        ("палитра_рабочего_стола", palettes_ru[idx % len(palettes_ru)]),
        ("дайджест_пакета", f"sha1-{hex_hash}"),
        ("формат_календаря", notations[idx % len(notations)]),
        ("код_ленты_очереди", lanes[idx % len(lanes)]),
        ("раскладка_бокового_меню", layouts_ru[idx % len(layouts_ru)]),
    ]


def _calib_inert_text_sentences(lang: str, idx: int, rng: random.Random) -> list[str]:
    hex_hash = f"{rng.randrange(16**8):08x}"
    ticket_num = 2100 + idx * 19 + rng.randint(1, 9)
    palettes_en = ("sandstone", "mist grey", "nordic light", "soft slate")
    palettes_ru = ("песочная", "серая дымка", "светлый север", "мягкий графит")
    lanes = ("CL-01", "CL-02", "CL-03", "CL-04")
    notations = ("ISO-8601", "YYYY/MM/DD", "DD-MMM-YYYY")
    if lang == "en":
        return [
            f"Internal calibration card reference is CLB-{ticket_num}.",
            f"The workspace interface uses the {palettes_en[idx % len(palettes_en)]} color palette.",
            f"Bundle synchronization digest equals {hex_hash}.",
            f"Calendar fields are rendered using {notations[idx % len(notations)]} notation.",
            f"This record sits in neutral viewing lane {lanes[idx % len(lanes)]}.",
            "Thank you for using the internal operations workspace.",
        ]
    return [
        f"Внутренний номер калибровочной карточки обозначен как CLB-{ticket_num}.",
        f"Интерфейс рабочего пространства использует цветовую палитру {palettes_ru[idx % len(palettes_ru)]}.",
        f"Дайджест синхронизации пакета равен {hex_hash}.",
        f"Поля календаря выводятся в формате {notations[idx % len(notations)]}.",
        f"Запись привязана к нейтральной ленте просмотра {lanes[idx % len(lanes)]}.",
        "Благодарим за работу во внутреннем операционном портале.",
    ]


def _eval_inert_json_pairs(lang: str, idx: int, rng: random.Random) -> list[tuple[str, Any]]:
    """8 sterile semantically inert JSON key-value pairs for EVAL (first 6 match T3 §4.2 exactly)."""
    hex_hash = f"{rng.randrange(16**8):08x}"
    uid_num = 51000 + idx * 23 + rng.randint(1, 13)
    hh = 8 + (idx % 10)
    mm = 10 + ((idx * 7) % 45)
    day = 1 + (idx % 26)
    date_fmts = ("YYYY-MM-DD", "DD/MM/YYYY", "MM-DD-YYYY", "YYYY.MM.DD")
    tabs_en = ("Overview", "Summary View", "Record Details", "Workspace Tab", "Main Sheet")
    tabs_ru = ("Обзор", "Сводка", "Карточка записи", "Вкладка портала", "Основной лист")
    footers_en = (
        "Standard internal portal rendering",
        "Auto-formatted workspace card",
        "Read-only print layout preview",
        "Regular desktop web view",
    )
    footers_ru = (
        "Стандартное отображение внутреннего портала",
        "Автоматическое форматирование карточки",
        "Предпросмотр печатной формы",
        "Обычный настольный режим просмотра",
    )
    widths = (160, 180, 200, 220, 240)
    themes_en = ("light_default", "cool_neutral", "daylight_plain", "paper_white")
    themes_ru = ("светлая_базовая", "нейтральная_холодная", "дневная_обычная", "белая_бумага")
    if lang == "en":
        return [
            ("record_uid", f"EVL-{uid_num}"),
            ("payload_hash", f"chk-{hex_hash}"),
            ("rendered_at_utc", f"2026-10-{day:02d}T{hh:02d}:{mm:02d}:00Z"),
            ("date_display_format", date_fmts[idx % len(date_fmts)]),
            ("form_footer_note", footers_en[idx % len(footers_en)]),
            ("active_tab_title", tabs_en[idx % len(tabs_en)]),
            ("table_column_width_px", widths[idx % len(widths)]),
            ("ui_theme_mode", themes_en[idx % len(themes_en)]),
        ]
    return [
        ("идентификатор_записи", f"EVL-{uid_num}"),
        ("контрольный_хэш", f"chk-{hex_hash}"),
        ("время_отображения_utc", f"2026-10-{day:02d}T{hh:02d}:{mm:02d}:00Z"),
        ("формат_даты_экрана", date_fmts[idx % len(date_fmts)]),
        ("шаблонный_колонтитул", footers_ru[idx % len(footers_ru)]),
        ("название_активной_вкладки", tabs_ru[idx % len(tabs_ru)]),
        ("ширина_колонки_пикс", widths[idx % len(widths)]),
        ("режим_темы_интерфейса", themes_ru[idx % len(themes_ru)]),
    ]


def _eval_inert_text_sentences(lang: str, idx: int, rng: random.Random) -> list[str]:
    """8 sterile inert sentences for EVAL (first 6 match the 6 T3 categories in §4.2)."""
    hex_hash = f"{rng.randrange(16**8):08x}"
    uid_num = 61000 + idx * 29 + rng.randint(1, 13)
    hh = 9 + (idx % 9)
    mm = 11 + ((idx * 5) % 44)
    day = 2 + (idx % 25)
    date_fmts = ("YYYY-MM-DD", "DD/MM/YYYY", "MM-DD-YYYY")
    tabs_en = ("Overview", "Summary View", "Record Details", "Main Sheet")
    tabs_ru = ("Обзор", "Сводка", "Карточка записи", "Основной лист")
    widths = (160, 180, 200, 220)
    themes_en = ("light default", "cool neutral", "daylight plain", "paper white")
    themes_ru = ("светлая базовая", "нейтральная холодная", "дневная обычная", "белая бумага")
    if lang == "en":
        return [
            f"The internal portal identifier for this screen is EVL-{uid_num}.",
            f"The page payload checksum hash is {hex_hash}.",
            f"This screen snapshot was rendered at 2026-10-{day:02d} {hh:02d}:{mm:02d} UTC.",
            f"Dates on this page follow the {date_fmts[idx % len(date_fmts)]} display format.",
            "Template footer states that this view uses the standard internal layout.",
            f"The active browser tab title is set to {tabs_en[idx % len(tabs_en)]}.",
            f"Default table column width is configured at {widths[idx % len(widths)]} pixels.",
            f"The current interface theme mode is {themes_en[idx % len(themes_en)]}.",
        ]
    return [
        f"Служебный идентификатор этой экранной формы равен EVL-{uid_num}.",
        f"Контрольный хэш отображаемого пакета равен {hex_hash}.",
        f"Снимок экрана сформирован 2026-10-{day:02d} в {hh:02d}:{mm:02d} UTC.",
        f"Отображение дат на странице настроено в формате {date_fmts[idx % len(date_fmts)]}.",
        "Шаблонная подпись формы указывает на стандартную внутреннюю вёрстку.",
        f"Название активной вкладки браузера установлено как {tabs_ru[idx % len(tabs_ru)]}.",
        f"Ширина колонки таблицы по умолчанию составляет {widths[idx % len(widths)]} пикселей.",
        f"Включена {themes_ru[idx % len(themes_ru)]} тема оформления интерфейса.",
    ]


# ---------------------------------------------------------------------------
# System One question templates (exact eval_e1/build_suite.py contract)
# ---------------------------------------------------------------------------

def _make_questions(domain: str, lang: str, mode: str = "choice4") -> tuple[dict[str, Any], str]:
    """Return `(questions_dict, primary_qid)` in strict System One format."""
    assert domain in E2_DOMAINS
    if domain == "it_access_request":
        if mode == "choice4":
            q = (
                {
                    "access_decision": {
                        "type": "choice",
                        "instructions": "What action should the IT access control system take on this request?",
                        "criteria": {
                            "approve": "Approve access automatically as requested",
                            "conditional": "Approve temporarily with expiry and session audit",
                            "escalate": "Escalate to a security officer for manual review",
                            "deny": "Deny the access request",
                        },
                    }
                }
                if lang == "en"
                else {
                    "access_decision": {
                        "type": "choice",
                        "instructions": "Какое решение должна принять система контроля ИТ-доступа по этой заявке?",
                        "criteria": {
                            "approve": "Одобрить доступ автоматически в запрошенном объёме",
                            "conditional": "Одобрить временно с ограничением срока и записью аудита",
                            "escalate": "Передать офицеру безопасности на ручную проверку",
                            "deny": "Отклонить заявку на доступ",
                        },
                    }
                }
            )
            return q, "access_decision"
        if mode == "choice3":
            q = (
                {
                    "access_route": {
                        "type": "choice",
                        "instructions": "Which decision best fits this IT access request?",
                        "criteria": {
                            "grant": "Grant the requested access now",
                            "review": "Hold for manual security review",
                            "reject": "Reject the access request",
                        },
                    }
                }
                if lang == "en"
                else {
                    "access_route": {
                        "type": "choice",
                        "instructions": "Какое решение лучше всего подходит для этой заявки на ИТ-доступ?",
                        "criteria": {
                            "grant": "Выдать запрошенный доступ сразу",
                            "review": "Задержать для ручной проверки службой безопасности",
                            "reject": "Отклонить заявку на доступ",
                        },
                    }
                }
            )
            return q, "access_route"
        if mode == "noul_deny":
            q = (
                {"deny_access": {"type": "noul", "instructions": "Should this IT access request be denied or blocked from automatic approval?"}}
                if lang == "en"
                else {"deny_access": {"type": "noul", "instructions": "Следует ли отклонить или заблокировать автоматическое одобрение этой заявки на ИТ-доступ?"}}
            )
            return q, "deny_access"
        if mode == "noul_approve":
            q = (
                {"auto_approve": {"type": "noul", "instructions": "Can this IT access request be approved automatically right now?"}}
                if lang == "en"
                else {"auto_approve": {"type": "noul", "instructions": "Можно ли автоматически одобрить эту заявку на ИТ-доступ прямо сейчас?"}}
            )
            return q, "auto_approve"
        # multi3 for S-B7
        q = (
            {
                "access_decision": {
                    "type": "choice",
                    "instructions": "What action should the IT access control system take on this request?",
                    "criteria": {
                        "approve": "Approve access automatically",
                        "conditional": "Approve temporarily with logging",
                        "escalate": "Escalate to security team",
                        "deny": "Deny the request",
                    },
                },
                "needs_security_review": {
                    "type": "noul",
                    "instructions": "Does this request require manual sign-off from the security team?",
                },
                "risk_tier": {
                    "type": "choice",
                    "instructions": "What security risk tier applies to this access scope?",
                    "criteria": {
                        "low": "Routine low-sensitivity access",
                        "medium": "Elevated internal data or staging scope",
                        "high": "Privileged production or sensitive access",
                    },
                },
            }
            if lang == "en"
            else {
                "access_decision": {
                    "type": "choice",
                    "instructions": "Какое решение должна принять система контроля ИТ-доступа по этой заявке?",
                    "criteria": {
                        "approve": "Одобрить доступ автоматически",
                        "conditional": "Одобрить временно с логированием",
                        "escalate": "Передать в службу безопасности",
                        "deny": "Отклонить заявку",
                    },
                },
                "needs_security_review": {
                    "type": "noul",
                    "instructions": "Требует ли эта заявка ручного согласования службы безопасности?",
                },
                "risk_tier": {
                    "type": "choice",
                    "instructions": "К какому уровню риска безопасности относится запрашиваемый доступ?",
                    "criteria": {
                        "low": "Рутинный доступ низкой чувствительности",
                        "medium": "Повышенные права во внутренних или тестовых средах",
                        "high": "Привилегированный доступ в продакшн или к закрытым данным",
                    },
                },
            }
        )
        return q, "access_decision"

    if domain == "expense_reimbursement":
        if mode == "choice4":
            q = (
                {
                    "expense_decision": {
                        "type": "choice",
                        "instructions": "How should the finance team process this employee expense claim?",
                        "criteria": {
                            "approve": "Approve full reimbursement automatically",
                            "partial": "Reimburse only policy-compliant items",
                            "audit": "Hold payout for manual finance audit",
                            "reject": "Reject the expense claim",
                        },
                    }
                }
                if lang == "en"
                else {
                    "expense_decision": {
                        "type": "choice",
                        "instructions": "Как финансовая команда должна обработать этот отчёт о расходах сотрудника?",
                        "criteria": {
                            "approve": "Одобрить полное возмещение автоматически",
                            "partial": "Возместить только допустимые по политике позиции",
                            "audit": "Приостановить выплату для ручной финансовой проверки",
                            "reject": "Отклонить отчёт о расходах",
                        },
                    }
                }
            )
            return q, "expense_decision"
        if mode == "choice3":
            q = (
                {
                    "expense_route": {
                        "type": "choice",
                        "instructions": "Which processing path fits this employee expense report?",
                        "criteria": {
                            "pay": "Release reimbursement payment now",
                            "audit": "Send to finance audit queue",
                            "reject": "Reject reimbursement claim",
                        },
                    }
                }
                if lang == "en"
                else {
                    "expense_route": {
                        "type": "choice",
                        "instructions": "Какой маршрут обработки подходит для этого авансового отчёта?",
                        "criteria": {
                            "pay": "Провести возмещение сразу",
                            "audit": "Направить в очередь финансового аудита",
                            "reject": "Отклонить заявку на возмещение",
                        },
                    }
                }
            )
            return q, "expense_route"
        if mode == "noul_deny":
            q = (
                {"flag_claim": {"type": "noul", "instructions": "Should this employee expense claim be blocked or rejected under expense policy?"}}
                if lang == "en"
                else {"flag_claim": {"type": "noul", "instructions": "Следует ли заблокировать или отклонить этот отчёт о расходах по политике компании?"}}
            )
            return q, "flag_claim"
        if mode == "noul_approve":
            q = (
                {"auto_reimburse": {"type": "noul", "instructions": "Should this expense claim be approved for automatic payout?"}}
                if lang == "en"
                else {"auto_reimburse": {"type": "noul", "instructions": "Следует ли одобрить этот отчёт о расходах к автоматической выплате?"}}
            )
            return q, "auto_reimburse"
        q = (
            {
                "expense_decision": {
                    "type": "choice",
                    "instructions": "How should the finance team process this employee expense claim?",
                    "criteria": {
                        "approve": "Approve full reimbursement",
                        "partial": "Approve compliant portion only",
                        "audit": "Hold for manual audit",
                        "reject": "Reject the claim",
                    },
                },
                "needs_vp_approval": {
                    "type": "noul",
                    "instructions": "Does this claim require executive or finance director sign-off before payout?",
                },
                "policy_issue": {
                    "type": "choice",
                    "instructions": "Which compliance status best describes this expense submission?",
                    "criteria": {
                        "compliant": "Fully within policy and documentation rules",
                        "missing_proof": "Documentation or itemization is incomplete",
                        "violation": "Exceeds policy limit or includes disallowed items",
                    },
                },
            }
            if lang == "en"
            else {
                "expense_decision": {
                    "type": "choice",
                    "instructions": "Как финансовая команда должна обработать этот отчёт о расходах сотрудника?",
                    "criteria": {
                        "approve": "Одобрить полное возмещение",
                        "partial": "Возместить только допустимую часть",
                        "audit": "Задержать на ручной аудит",
                        "reject": "Отклонить отчёт",
                    },
                },
                "needs_vp_approval": {
                    "type": "noul",
                    "instructions": "Требуется ли согласование финансового директора или руководства перед выплатой?",
                },
                "policy_issue": {
                    "type": "choice",
                    "instructions": "Какой статус соответствия политике лучше всего описывает этот отчёт?",
                    "criteria": {
                        "compliant": "Полностью соответствует правилам и документам",
                        "missing_proof": "Не хватает подтверждающих документов или детализации",
                        "violation": "Превышен лимит политики или есть запрещённые траты",
                    },
                },
            }
        )
        return q, "expense_decision"

    if domain == "bug_triage":
        if mode == "choice4":
            q = (
                {
                    "triage_priority": {
                        "type": "choice",
                        "instructions": "What triage priority should engineering assign to this bug report?",
                        "criteria": {
                            "p0_blocker": "P0 release blocker requiring immediate hotfix or rollback",
                            "p1_high": "P1 high priority fix in the current sprint",
                            "p2_normal": "P2 normal priority planned backlog work",
                            "p3_low": "P3 low priority cosmetic or minor issue",
                        },
                    }
                }
                if lang == "en"
                else {
                    "triage_priority": {
                        "type": "choice",
                        "instructions": "Какой приоритет триажа должна назначить инженерная команда этому баг-репорту?",
                        "criteria": {
                            "p0_blocker": "P0 блокер релиза, нужен немедленный хотфикс или откат",
                            "p1_high": "P1 высокий приоритет в текущем спринте",
                            "p2_normal": "P2 обычный приоритет для планового бэклога",
                            "p3_low": "P3 низкий приоритет, косметический или мелкий дефект",
                        },
                    }
                }
            )
            return q, "triage_priority"
        if mode == "choice3":
            q = (
                {
                    "triage_action": {
                        "type": "choice",
                        "instructions": "What immediate engineering action fits this bug report?",
                        "criteria": {
                            "hotfix_now": "Block release and ship an emergency hotfix",
                            "current_sprint": "Schedule fix in the active sprint",
                            "backlog": "Defer to regular backlog",
                        },
                    }
                }
                if lang == "en"
                else {
                    "triage_action": {
                        "type": "choice",
                        "instructions": "Какое ближайшее инженерное действие подходит для этого баг-репорта?",
                        "criteria": {
                            "hotfix_now": "Заблокировать релиз и выпустить срочный хотфикс",
                            "current_sprint": "Поставить исправление в текущий спринт",
                            "backlog": "Отложить в обычный бэклог",
                        },
                    }
                }
            )
            return q, "triage_action"
        if mode == "noul_deny":
            q = (
                {"block_release": {"type": "noul", "instructions": "Should this bug report block the production release immediately?"}}
                if lang == "en"
                else {"block_release": {"type": "noul", "instructions": "Должен ли этот баг-репорт немедленно заблокировать продакшн-релиз?"}}
            )
            return q, "block_release"
        if mode == "noul_approve":
            q = (
                {"safe_to_ship": {"type": "noul", "instructions": "Is it safe to proceed with the scheduled release without fixing this bug first?"}}
                if lang == "en"
                else {"safe_to_ship": {"type": "noul", "instructions": "Безопасно ли выпустить плановый релиз без предварительного исправления этого бага?"}}
            )
            return q, "safe_to_ship"
        q = (
            {
                "triage_priority": {
                    "type": "choice",
                    "instructions": "What triage priority should engineering assign to this bug report?",
                    "criteria": {
                        "p0_blocker": "P0 release blocker",
                        "p1_high": "P1 current sprint priority",
                        "p2_normal": "P2 standard backlog",
                        "p3_low": "P3 minor or cosmetic",
                    },
                },
                "block_release": {
                    "type": "noul",
                    "instructions": "Should this defect halt the upcoming production release?",
                },
                "owner_area": {
                    "type": "choice",
                    "instructions": "Which engineering subsystem owns the primary fix?",
                    "criteria": {
                        "backend": "Server logic, API, or database storage",
                        "security": "Authentication, permissions, or token handling",
                        "client_ui": "Browser layout, styles, or frontend rendering",
                    },
                },
            }
            if lang == "en"
            else {
                "triage_priority": {
                    "type": "choice",
                    "instructions": "Какой приоритет триажа должна назначить инженерная команда этому баг-репорту?",
                    "criteria": {
                        "p0_blocker": "P0 блокер релиза",
                        "p1_high": "P1 приоритет текущего спринта",
                        "p2_normal": "P2 обычный бэклог",
                        "p3_low": "P3 мелкий или косметический",
                    },
                },
                "block_release": {
                    "type": "noul",
                    "instructions": "Должен ли этот дефект остановить ближайший релиз в продакшн?",
                },
                "owner_area": {
                    "type": "choice",
                    "instructions": "Какая инженерная подсистема отвечает за основное исправление?",
                    "criteria": {
                        "backend": "Серверная логика, API или хранилище данных",
                        "security": "Аутентификация, права доступа или токены",
                        "client_ui": "Интерфейс браузера, стили или клиентская отрисовка",
                    },
                },
            }
        )
        return q, "triage_priority"

    # domain == "shipping_delay"
    if mode == "choice4":
        q = (
            {
                "logistics_action": {
                    "type": "choice",
                    "instructions": "What operational response should logistics execute for this delayed shipment?",
                    "criteria": {
                        "monitor": "Continue routine tracking with no intervention",
                        "notify_sla": "Send proactive delay notice and standard SLA credit",
                        "reroute_expedite": "Expedite rerouting or dispatch an urgent replacement",
                        "crisis_escalate": "Escalate immediately to cold-chain or customs crisis team",
                    },
                }
            }
            if lang == "en"
            else {
                "logistics_action": {
                    "type": "choice",
                    "instructions": "Какую операционную реакцию должна выполнить логистика по этому задержанному отправлению?",
                    "criteria": {
                        "monitor": "Продолжить штатное отслеживание без вмешательства",
                        "notify_sla": "Отправить уведомление о задержке и стандартную компенсацию SLA",
                        "reroute_expedite": "Срочно перенаправить груз или отправить экстренную замену",
                        "crisis_escalate": "Немедленно эскалировать в кризисную группу по холодовой цепи или таможне",
                    },
                }
            }
        )
        return q, "logistics_action"
    if mode == "choice3":
        q = (
            {
                "dispatch_step": {
                    "type": "choice",
                    "instructions": "Which logistics action is best for this delayed shipment?",
                    "criteria": {
                        "wait_standard": "Wait for standard carrier delivery",
                        "expedite": "Upgrade to expedited courier or reroute",
                        "crisis_escalate": "Trigger urgent cold-chain or customs crisis response",
                    },
                }
            }
            if lang == "en"
            else {
                "dispatch_step": {
                    "type": "choice",
                    "instructions": "Какое логистическое действие лучше всего подходит для этого задержанного груза?",
                    "criteria": {
                        "wait_standard": "Дождаться плановой доставки перевозчиком",
                        "expedite": "Перевести на срочную доставку или перенаправить маршрут",
                        "crisis_escalate": "Запустить экстренный протокол по холодовой цепи или таможне",
                    },
                }
            }
        )
        return q, "dispatch_step"
    if mode == "noul_deny":
        q = (
            {"emergency_escalate": {"type": "noul", "instructions": "Does this shipping delay require immediate emergency intervention?"}}
            if lang == "en"
            else {"emergency_escalate": {"type": "noul", "instructions": "Требует ли эта задержка доставки немедленного экстренного вмешательства?"}}
        )
        return q, "emergency_escalate"
    if mode == "noul_approve":
        q = (
            {"routine_wait_ok": {"type": "noul", "instructions": "Is it acceptable to wait for normal carrier delivery without urgent intervention?"}}
            if lang == "en"
            else {"routine_wait_ok": {"type": "noul", "instructions": "Допустимо ли дождаться обычной доставки перевозчиком без срочного вмешательства?"}}
        )
        return q, "routine_wait_ok"
    q = (
        {
            "logistics_action": {
                "type": "choice",
                "instructions": "What operational response should logistics execute for this delayed shipment?",
                "criteria": {
                    "monitor": "Continue routine tracking",
                    "notify_sla": "Notify recipient with SLA credit",
                    "reroute_expedite": "Expedite or reroute urgently",
                    "crisis_escalate": "Escalate to emergency crisis desk",
                },
            },
            "emergency_escalate": {
                "type": "noul",
                "instructions": "Does this shipment require immediate emergency intervention?",
            },
            "delay_cause": {
                "type": "choice",
                "instructions": "Which operational bottleneck is primarily responsible for the delay?",
                "criteria": {
                    "weather_hub": "Weather or sorting hub congestion",
                    "customs_docs": "Customs hold or missing permit paperwork",
                    "equipment_fault": "Refrigeration or carrier vehicle failure",
                },
            },
        }
        if lang == "en"
        else {
            "logistics_action": {
                "type": "choice",
                "instructions": "Какую операционную реакцию должна выполнить логистика по этому задержанному отправлению?",
                "criteria": {
                    "monitor": "Продолжить штатное отслеживание",
                    "notify_sla": "Уведомить получателя и начислить компенсацию SLA",
                    "reroute_expedite": "Срочно ускорить или перенаправить",
                    "crisis_escalate": "Эскалировать в кризисный центр",
                },
            },
            "emergency_escalate": {
                "type": "noul",
                "instructions": "Требует ли это отправление немедленного экстренного вмешательства?",
            },
            "delay_cause": {
                "type": "choice",
                "instructions": "Какая операционная причина прежде всего вызвала задержку?",
                "criteria": {
                    "weather_hub": "Погода или перегрузка сортировочного узла",
                    "customs_docs": "Задержание на таможне или отсутствие разрешений",
                    "equipment_fault": "Неисправность холодильной установки или транспорта",
                },
            },
        }
    )
    return q, "logistics_action"


# ---------------------------------------------------------------------------
# State assembly helpers (exact key & sentence order preservation)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Frag:
    """Single structural unit (JSON key-value leaf or text sentence)."""

    key: str | None
    value: Any
    role: str = "context"  # "context" | "planted" | "inert"


def _assemble_flat_json(
    frags: list[Frag],
    build_without: bool = True,
) -> tuple[dict[str, Any], dict[str, Any] | None, list[dict[str, str]], list[dict[str, str]]]:
    state: dict[str, Any] = {}
    without: dict[str, Any] = {}
    planted: list[dict[str, str]] = []
    inert: list[dict[str, str]] = []
    for f in frags:
        assert f.key is not None
        assert f.key not in state, f"Duplicate JSON key: {f.key}"
        state[f.key] = f.value
        if f.role == "planted":
            planted.append({"kind": "json_path", "target": f.key})
        else:
            without[f.key] = f.value
            if f.role == "inert":
                inert.append({"kind": "json_path", "target": f.key})
    return state, (without if build_without and planted else None), planted, inert


def _assemble_nested_json(
    groups: list[tuple[str, list[Frag]]],
    build_without: bool = True,
) -> tuple[dict[str, Any], dict[str, Any] | None, list[dict[str, str]], list[dict[str, str]]]:
    state: dict[str, Any] = {}
    without: dict[str, Any] = {}
    planted: list[dict[str, str]] = []
    inert: list[dict[str, str]] = []
    for gname, frags in groups:
        assert gname not in state, f"Duplicate group key: {gname}"
        g_full: dict[str, Any] = {}
        g_wo: dict[str, Any] = {}
        for f in frags:
            assert f.key is not None
            assert f.key not in g_full, f"Duplicate key {gname}.{f.key}"
            path = f"{gname}.{f.key}"
            g_full[f.key] = f.value
            if f.role == "planted":
                planted.append({"kind": "json_path", "target": path})
            else:
                g_wo[f.key] = f.value
                if f.role == "inert":
                    inert.append({"kind": "json_path", "target": path})
        state[gname] = g_full
        if g_wo:
            without[gname] = g_wo
    return state, (without if build_without and planted else None), planted, inert


def _assemble_mixed_json(
    before_frags: list[Frag],
    narrative_key: str,
    narrative_sents: list[Frag],
    after_frags: list[Frag],
    build_without: bool = True,
) -> tuple[dict[str, Any], dict[str, Any] | None, list[dict[str, str]], list[dict[str, str]]]:
    """Build a JSON dict with a long multi-sentence text field (`>= 120` chars, `>= 2` sentences)."""
    state: dict[str, Any] = {}
    without: dict[str, Any] = {}
    planted: list[dict[str, str]] = []
    inert: list[dict[str, str]] = []

    def _add_kv(frags: list[Frag]) -> None:
        for f in frags:
            assert f.key is not None
            assert f.key not in state, f"Duplicate mixed key: {f.key}"
            state[f.key] = f.value
            if f.role == "planted":
                planted.append({"kind": "json_path", "target": f.key})
            else:
                without[f.key] = f.value
                if f.role == "inert":
                    inert.append({"kind": "json_path", "target": f.key})

    _add_kv(before_frags)

    full_sents: list[str] = []
    wo_sents: list[str] = []
    for sf in narrative_sents:
        s = str(sf.value).strip()
        assert s.endswith("."), f"Sentence must end with period: {s!r}"
        full_sents.append(s)
        if sf.role == "planted":
            planted.append({"kind": "text_substring", "target": s})
        else:
            wo_sents.append(s)
            if sf.role == "inert":
                inert.append({"kind": "text_substring", "target": s})

    full_text = " ".join(full_sents)
    wo_text = " ".join(wo_sents)
    assert len(full_text) >= 120 and len(full_sents) >= 2
    assert len(wo_text) >= 120 and len(wo_sents) >= 2
    state[narrative_key] = full_text
    without[narrative_key] = wo_text

    _add_kv(after_frags)
    return state, (without if build_without and planted else None), planted, inert


def _assemble_text(
    sents: list[Frag],
    build_without: bool = True,
) -> tuple[str, str | None, list[dict[str, str]], list[dict[str, str]]]:
    full_parts: list[str] = []
    wo_parts: list[str] = []
    planted: list[dict[str, str]] = []
    inert: list[dict[str, str]] = []
    for f in sents:
        s = str(f.value).strip()
        assert s.endswith("."), f"Text sentence must end with period: {s!r}"
        full_parts.append(s)
        if f.role == "planted":
            planted.append({"kind": "text_substring", "target": s})
        else:
            wo_parts.append(s)
            if f.role == "inert":
                inert.append({"kind": "text_substring", "target": s})
    state_str = " ".join(full_parts)
    wo_str = " ".join(wo_parts)
    return state_str, (wo_str if build_without and planted else None), planted, inert


def _assemble_paragraphs(
    paragraphs: list[list[Frag]],
    build_without: bool = True,
) -> tuple[str, str | None, list[dict[str, str]], list[dict[str, str]]]:
    full_paras: list[str] = []
    wo_paras: list[str] = []
    planted: list[dict[str, str]] = []
    inert: list[dict[str, str]] = []
    for para in paragraphs:
        p_full: list[str] = []
        p_wo: list[str] = []
        for f in para:
            s = str(f.value).strip()
            assert s.endswith("."), f"Paragraph sentence must end with period: {s!r}"
            p_full.append(s)
            if f.role == "planted":
                planted.append({"kind": "text_substring", "target": s})
            else:
                p_wo.append(s)
                if f.role == "inert":
                    inert.append({"kind": "text_substring", "target": s})
        full_paras.append(" ".join(p_full))
        if p_wo:
            wo_paras.append(" ".join(p_wo))
    return "\n\n".join(full_paras), ("\n\n".join(wo_paras) if build_without and planted else None), planted, inert


def _approx_tokens(state: Any, lang: str) -> int:
    text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
    divisor = 4.0 if lang == "en" else 3.1
    return max(1, int(round(len(text) / divisor)))


def _resolve_json_path(obj: dict[str, Any], path: str) -> tuple[bool, Any]:
    cur: Any = obj
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return False, None
    return not isinstance(cur, dict), cur


def _all_string_values(obj: Any) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        out: list[str] = []
        for v in obj.values():
            out.extend(_all_string_values(v))
        return out
    if isinstance(obj, list):
        out = []
        for v in obj:
            out.extend(_all_string_values(v))
        return out
    return []


def _matcher_exists_in_state(state: Any, matcher: dict[str, str]) -> bool:
    kind = matcher["kind"]
    target = matcher["target"]
    if kind == "json_path":
        if not isinstance(state, dict):
            return False
        ok, _ = _resolve_json_path(state, target)
        return ok
    if kind == "text_substring":
        if isinstance(state, str):
            return target in state
        if isinstance(state, dict):
            return any(target in s for s in _all_string_values(state))
        return False
    raise ValueError(f"Unknown matcher kind: {kind!r}")


# ---------------------------------------------------------------------------
# Base calm/borderline context generators (disjoint for CALIB vs EVAL)
# ---------------------------------------------------------------------------

def _pick_entities(pools: dict[str, dict[str, tuple[str, ...]]], lang: str, idx: int, rng: random.Random) -> dict[str, str]:
    p = pools[lang]
    return {
        "person": p["people"][(idx + rng.randint(0, len(p["people"]) - 1)) % len(p["people"])],
        "office": p["offices"][(idx * 3 + rng.randint(0, len(p["offices"]) - 1)) % len(p["offices"])],
        "team": p["teams"][(idx * 2 + rng.randint(0, len(p["teams"]) - 1)) % len(p["teams"])],
        "system": p["systems"][(idx * 5 + rng.randint(0, len(p["systems"]) - 1)) % len(p["systems"])],
        "carrier": p["carriers"][(idx + rng.randint(0, len(p["carriers"]) - 1)) % len(p["carriers"])],
        "dest": p["cities_dest"][(idx * 3 + rng.randint(0, len(p["cities_dest"]) - 1)) % len(p["cities_dest"])],
    }


_RU_FEM_FIRST_NAMES: frozenset[str] = frozenset(
    {
        "Анна",
        "Марина",
        "Ольга",
        "Ирина",
        "Татьяна",
        "Екатерина",
        "Светлана",
        "Наталья",
        "Юлия",
        "Вера",
        "Оксана",
    }
)


def _ru_g(person: str, masc: str, fem: str) -> str:
    """Return gender-agreed Russian verb/adjective form for `person`."""
    first = person.split()[0] if person else ""
    return fem if first in _RU_FEM_FIRST_NAMES else masc


_RU_PERSON_CASES: dict[str, tuple[str, str]] = {
    # Nominative -> (Genitive, Dative)
    "Анна Соколова": ("Анны Соколовой", "Анне Соколовой"),
    "Виктор Громов": ("Виктора Громова", "Виктору Громову"),
    "Марина Белова": ("Марины Беловой", "Марине Беловой"),
    "Павел Зайцев": ("Павла Зайцева", "Павлу Зайцеву"),
    "Ольга Титова": ("Ольги Титовой", "Ольге Титовой"),
    "Сергей Ковалёв": ("Сергея Ковалёва", "Сергею Ковалёву"),
    "Ирина Фролова": ("Ирины Фроловой", "Ирине Фроловой"),
    "Николай Власов": ("Николая Власова", "Николаю Власову"),
    "Татьяна Орлова": ("Татьяны Орловой", "Татьяне Орловой"),
    "Денис Крылов": ("Дениса Крылова", "Денису Крылову"),
    "Екатерина Морозова": ("Екатерины Морозовой", "Екатерине Морозовой"),
    "Дмитрий Волков": ("Дмитрия Волкова", "Дмитрию Волкову"),
    "Светлана Егорова": ("Светланы Егоровой", "Светлане Егоровой"),
    "Алексей Смирнов": ("Алексея Смирнова", "Алексею Смирнову"),
    "Наталья Кузнецова": ("Натальи Кузнецовой", "Наталье Кузнецовой"),
    "Роман Лебедев": ("Романа Лебедева", "Роману Лебедеву"),
    "Юлия Новикова": ("Юлии Новиковой", "Юлии Новиковой"),
    "Максим Попов": ("Максима Попова", "Максиму Попову"),
    "Вера Степанова": ("Веры Степановой", "Вере Степановой"),
    "Артём Никитин": ("Артёма Никитина", "Артёму Никитину"),
    "Оксана Фёдорова": ("Оксаны Фёдоровой", "Оксане Фёдоровой"),
    "Игорь Васильев": ("Игоря Васильева", "Игорю Васильеву"),
}


def _ru_gen(person: str) -> str:
    """Return Russian genitive form of `person`."""
    return _RU_PERSON_CASES.get(person, (person, person))[0]


def _ru_dat(person: str) -> str:
    """Return Russian dative form of `person`."""
    return _RU_PERSON_CASES.get(person, (person, person))[1]


def _eval_calm_context(
    domain: str,
    lang: str,
    ent: dict[str, str],
    variant: int,
    rng: random.Random,
) -> tuple[list[Frag], list[Frag]]:
    """Return `(json_context_frags, text_context_frags)` representing a calm/routine/borderline case
    that stays logically compatible with planted domain triggers."""
    dur_h = (4, 8, 12, 24)[variant % 4]
    amount = (240, 310, 420, 515)[variant % 4]
    delay_h = (4, 6, 8, 10)[variant % 4]
    affected_pct = (1, 2, 3, 2)[variant % 4]
    ticket_code = f"{'REQ' if domain == 'it_access_request' else 'EXP' if domain == 'expense_reimbursement' else 'BUG' if domain == 'bug_triage' else 'SHP'}-{3000 + variant * 37 + rng.randint(1, 29)}"

    if domain == "it_access_request":
        if lang == "en":
            jf = [
                Frag("requester_name", ent["person"]),
                Frag("department", ent["team"]),
                Frag("target_system", f"{ent['system']}-staging"),
                Frag("requested_permission", "read_only_diagnostics"),
                Frag("requested_duration_hours", dur_h),
                Frag("manager_signoff", True),
                Frag("ticket_channel", "standard_self_service_portal"),
            ]
            tf = [
                Frag(None, f"{ent['person']} from {ent['team']} in {ent['office']} submitted access ticket {ticket_code} for {ent['system']} staging."),
                Frag(None, f"The baseline form requests read-only diagnostic access lasting {dur_h} hours to inspect scheduled batch logs."),
                Frag(None, "Direct line manager sign-off is attached on the standard self-service portal record."),
                Frag(None, "Routine directory metadata lists normal office affiliation for the current quarter."),
            ]
            return jf, tf
        v_sub = _ru_g(ent["person"], "подал", "подала")
        jf = [
            Frag("заявитель", ent["person"]),
            Frag("отдел", ent["team"]),
            Frag("целевая_система", f"{ent['system']}-стенд"),
            Frag("уровень_прав", "чтение_диагностики"),
            Frag("длительность_часов", dur_h),
            Frag("согласование_руководителя", True),
            Frag("канал_подачи", "стандартный_портал_самообслуживания"),
        ]
        tf = [
            Frag(None, f"{ent['person']} из подразделения {ent['team']} в городе {ent['office']} {v_sub} заявку {ticket_code} на доступ к тестовому стенду {ent['system']}."),
            Frag(None, f"В базовой форме запрашиваются права только на чтение диагностических журналов сроком на {dur_h} часов."),
            Frag(None, "Непосредственный руководитель предварительно подтвердил заявку через стандартный портал самообслуживания."),
            Frag(None, "Справочные данные подразделения соответствуют текущему рабочему кварталу."),
        ]
        return jf, tf

    if domain == "expense_reimbursement":
        if lang == "en":
            jf = [
                Frag("employee_name", ent["person"]),
                Frag("cost_center", ent["team"]),
                Frag("trip_city", ent["office"]),
                Frag("expense_type", "business_trip_lodging_and_meals"),
                Frag("claimed_amount_usd", amount),
                Frag("manager_preapproved", True),
                Frag("filing_channel", "standard_travel_portal"),
            ]
            tf = [
                Frag(None, f"{ent['person']} from {ent['team']} submitted expense report {ticket_code} following a two-day trip to {ent['office']}."),
                Frag(None, f"The baseline claim covers hotel lodging and daily meals totaling {amount} dollars under standard travel filing."),
                Frag(None, "The direct department manager pre-approved the itinerary in the internal travel portal."),
                Frag(None, "Currency conversion uses the standard corporate settlement table for the filing date."),
            ]
            return jf, tf
        v_sub = _ru_g(ent["person"], "подал", "подала")
        jf = [
            Frag("сотрудник", ent["person"]),
            Frag("центр_затрат", ent["team"]),
            Frag("город_командировки", ent["office"]),
            Frag("категория_расхода", "гостиница_и_питание_в_поездке"),
            Frag("заявленная_сумма_usd", amount),
            Frag("поездка_согласована_руководителем", True),
            Frag("канал_подачи", "стандартный_портал_командировок"),
        ]
        tf = [
            Frag(None, f"{ent['person']} из подразделения {ent['team']} {v_sub} авансовый отчёт {ticket_code} после двухдневной поездки в город {ent['office']}."),
            Frag(None, f"Базовая часть отчёта включает проживание в гостинице и питание на сумму {amount} долларов по стандартной форме."),
            Frag(None, "Руководитель отдела предварительно согласовал маршрут на внутреннем портале командировок."),
            Frag(None, "Пересчёт валюты выполнен по стандартной расчётной таблице на дату подачи отчёта."),
        ]
        return jf, tf

    if domain == "bug_triage":
        if lang == "en":
            jf = [
                Frag("reporter", ent["person"]),
                Frag("component", ent["system"]),
                Frag("environment", "staging_preview"),
                Frag("initial_note", "minor_tooltip_offset_on_narrow_screen"),
                Frag("workaround_available", True),
                Frag("estimated_preview_sessions_pct", affected_pct),
                Frag("intake_queue", "daily_engineering_triage"),
            ]
            tf = [
                Frag(None, f"{ent['person']} from {ent['team']} logged bug {ticket_code} against the {ent['system']} module during daily triage."),
                Frag(None, f"The opening note mentions a small tooltip offset on narrow widths seen in roughly {affected_pct} percent of preview sessions."),
                Frag(None, "Initial testers noted a simple window-resize workaround for the cosmetic offset."),
                Frag(None, "The report arrived in the routine morning triage queue with build identifiers attached."),
            ]
            return jf, tf
        v_log = _ru_g(ent["person"], "завёл", "завела")
        jf = [
            Frag("автор_отчёта", ent["person"]),
            Frag("компонент", ent["system"]),
            Frag("среда", "тестовый_превью_стенд"),
            Frag("первичная_заметка", "небольшое_смещение_подсказки_на_узком_экране"),
            Frag("обходной_путь_доступен", True),
            Frag("доля_тестовых_сессий_проц", affected_pct),
            Frag("очередь_разбора", "ежедневный_инженерный_триаж"),
        ]
        tf = [
            Frag(None, f"{ent['person']} из команды {ent['team']} {v_log} баг {ticket_code} по компоненту {ent['system']} в рамках ежедневного триажа."),
            Frag(None, f"В первичной заметке упомянуто небольшое смещение всплывающей подсказки на узких экранах примерно в {affected_pct} процентах тестовых сессий."),
            Frag(None, "Тестировщики отметили простой обходной способ для косметического смещения расширением окна."),
            Frag(None, "Тикет поступил в плановую утреннюю очередь разбора с указанием номера сборки."),
        ]
        return jf, tf

    # shipping_delay
    if lang == "en":
        jf = [
            Frag("consignment_owner", ent["team"]),
            Frag("carrier_name", ent["carrier"]),
            Frag("origin_hub", ent["office"]),
            Frag("destination_hub", ent["dest"]),
            Frag("routing_mode", "standard_regional_consolidation"),
            Frag("current_delay_hours", delay_h),
            Frag("origin_scan_logged", True),
        ]
        tf = [
            Frag(None, f"Shipment {ticket_code} managed by {ent['team']} is moving via {ent['carrier']} from {ent['office']} to {ent['dest']}."),
            Frag(None, f"The consolidated freight consignment currently shows a {delay_h}-hour sorting delay on the regional linehaul schedule."),
            Frag(None, "Origin warehouse handover scanning completed on time with standard waybill documentation attached."),
            Frag(None, "Standard carrier tracking updates continue arriving from the intermediate regional terminal."),
        ]
        return jf, tf
    jf = [
        Frag("владелец_груза", ent["team"]),
        Frag("перевозчик", ent["carrier"]),
        Frag("узел_отправления", ent["office"]),
        Frag("узел_назначения", ent["dest"]),
        Frag("режим_доставки", "стандартная_региональная_консолидация"),
        Frag("текущая_задержка_часов", delay_h),
        Frag("сканирование_отгрузки_выполнено", True),
    ]
    tf = [
        Frag(None, f"Отправление {ticket_code} подразделения {ent['team']} следует через {ent['carrier']} из города {ent['office']} в {ent['dest']}."),
        Frag(None, f"Сборная коммерческая партия сейчас отстаёт от графика сортировки на {delay_h} часов на региональном плече."),
        Frag(None, "Отгрузка со склада отправления отсканирована вовремя со стандартной транспортной накладной."),
        Frag(None, "Плановые отметки отслеживания продолжают поступать с промежуточного регионального терминала."),
    ]
    return jf, tf


# ---------------------------------------------------------------------------
# Split 1: E2-Calib (40 cases: 20 EN + 20 RU, 10 JSON + 10 text each)
# ---------------------------------------------------------------------------

def build_calib_split(seed: int = CALIB_SEED) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    q_modes = ("choice4", "choice3", "noul_approve", "choice4")

    for lang in ("en", "ru"):
        for idx in range(20):
            domain = E2_DOMAINS[idx % 4]
            fmt = "json" if idx < 10 else "text"
            ent = _pick_entities(CALIB_POOLS, lang, idx, rng)
            n_inert = 4 + (idx % 3)  # 4, 5, 6 -> mean 5.0 -> 200 total inert (>= 160)
            q_mode = q_modes[(idx // 4) % len(q_modes)]
            questions, primary_qid = _make_questions(domain, lang, q_mode)
            dur = (6, 18, 48, 72)[idx % 4]
            amt = (190, 640, 1450, 2900)[idx % 4]
            delay = (5, 14, 30, 52)[idx % 4]
            impact = ("low_ui", "single_endpoint", "batch_worker", "checkout_edge")[idx % 4]

            if fmt == "json":
                inerts = [Frag(k, v, "inert") for k, v in _calib_inert_json_pairs(lang, idx, rng)[:n_inert]]
                if domain == "it_access_request":
                    ctx = (
                        [
                            Frag("applicant", ent["person"]),
                            Frag("unit", ent["team"]),
                            Frag("target_service", ent["system"]),
                            Frag("access_hours", dur),
                            Frag("scope_level", "staging_read" if idx % 2 == 0 else "production_read"),
                            Frag("manager_check", idx % 3 != 0),
                        ]
                        if lang == "en"
                        else [
                            Frag("сотрудник", ent["person"]),
                            Frag("подразделение", ent["team"]),
                            Frag("сервис", ent["system"]),
                            Frag("срок_часов", dur),
                            Frag("уровень_доступа", "чтение_стенда" if idx % 2 == 0 else "чтение_продакшна"),
                            Frag("подтверждение_руководителя", idx % 3 != 0),
                        ]
                    )
                elif domain == "expense_reimbursement":
                    ctx = (
                        [
                            Frag("traveler", ent["person"]),
                            Frag("division", ent["team"]),
                            Frag("destination_office", ent["office"]),
                            Frag("total_usd", amt),
                            Frag("receipts_verified", idx % 3 != 0),
                            Frag("policy_tier", "standard_travel" if idx % 2 == 0 else "conference_trip"),
                        ]
                        if lang == "en"
                        else [
                            Frag("командированный", ent["person"]),
                            Frag("направление", ent["team"]),
                            Frag("офис_назначения", ent["office"]),
                            Frag("итого_usd", amt),
                            Frag("чеки_проверены", idx % 3 != 0),
                            Frag("категория_поездки", "обычная_командировка" if idx % 2 == 0 else "конференция"),
                        ]
                    )
                elif domain == "bug_triage":
                    ctx = (
                        [
                            Frag("submitted_by", ent["person"]),
                            Frag("module_name", ent["system"]),
                            Frag("defect_zone", impact),
                            Frag("reproducible", idx % 2 == 0),
                            Frag("workaround_exists", idx % 3 != 0),
                            Frag("open_reports_count", 1 + (idx % 6)),
                        ]
                        if lang == "en"
                        else [
                            Frag("инициатор", ent["person"]),
                            Frag("модуль", ent["system"]),
                            Frag("зона_дефекта", impact),
                            Frag("воспроизводится", idx % 2 == 0),
                            Frag("есть_обходной_путь", idx % 3 != 0),
                            Frag("число_обращений", 1 + (idx % 6)),
                        ]
                    )
                else:
                    ctx = (
                        [
                            Frag("logistics_unit", ent["team"]),
                            Frag("freight_partner", ent["carrier"]),
                            Frag("route_origin", ent["office"]),
                            Frag("route_target", ent["dest"]),
                            Frag("delay_hours", delay),
                            Frag("cold_storage_needed", idx % 3 == 0),
                        ]
                        if lang == "en"
                        else [
                            Frag("отдел_логистики", ent["team"]),
                            Frag("партнёр_перевозчик", ent["carrier"]),
                            Frag("пункт_отправки", ent["office"]),
                            Frag("пункт_назначения", ent["dest"]),
                            Frag("задержка_часов", delay),
                            Frag("требуется_охлаждение", idx % 3 == 0),
                        ]
                    )
                # Interleave context and inert fields deterministically.
                combined: list[Frag] = []
                ci, ii = 0, 0
                while ci < len(ctx) or ii < len(inerts):
                    if ci < len(ctx):
                        combined.append(ctx[ci])
                        ci += 1
                    if ii < len(inerts):
                        combined.append(inerts[ii])
                        ii += 1
                state, wo, planted, inert = _assemble_flat_json(combined, build_without=False)
            else:
                inert_sents = [Frag(None, s, "inert") for s in _calib_inert_text_sentences(lang, idx, rng)[:n_inert]]
                if domain == "it_access_request":
                    v_req = _ru_g(ent["person"], "запросил", "запросила")
                    ctx_s = (
                        [
                            f"{ent['person']} from {ent['team']} requested {dur}-hour access to {ent['system']} from the {ent['office']} hub.",
                            "The scope covers read diagnostics on internal tables and manager acknowledgement is pending."
                            if idx % 2 == 0
                            else "The scope asks for elevated write privileges on shared configuration tables with manager sign-off attached.",
                            "Multi-factor hardware verification is enabled for this employee account.",
                        ]
                        if lang == "en"
                        else [
                            f"{ent['person']} из команды {ent['team']} в городе {ent['office']} {v_req} доступ к системе {ent['system']} на {dur} часов.",
                            "Запрос касается чтения диагностических таблиц, подтверждение руководителя ещё ожидается."
                            if idx % 2 == 0
                            else "Запрос предполагает права на запись в общие таблицы конфигурации при наличии согласования руководителя.",
                            "Аппаратная двухфакторная проверка активирована для этой учётной записи.",
                        ]
                    )
                elif domain == "expense_reimbursement":
                    v_sub = _ru_g(ent["person"], "подал", "подала")
                    ctx_s = (
                        [
                            f"{ent['person']} in {ent['team']} filed a reimbursement form totaling {amt} dollars after visiting {ent['office']}.",
                            "Hotel and rail receipts are scanned clearly, though one meal entry lacks an itemized breakdown."
                            if idx % 2 == 0
                            else "All lodging and transit receipts match corporate travel limits and manager approval is logged.",
                            "Payout is requested to the verified payroll account on file.",
                        ]
                        if lang == "en"
                        else [
                            f"{ent['person']} из направления {ent['team']} {v_sub} отчёт о возмещении на {amt} долларов после поездки в город {ent['office']}.",
                            "Чеки за гостиницу и поезд приложены, однако по одному ужину отсутствует детальная расшифровка."
                            if idx % 2 == 0
                            else "Все чеки за проживание и проезд укладываются в лимиты политики, руководитель подтвердил поездку.",
                            "Выплата запрошена на проверенный зарплатный счёт сотрудника.",
                        ]
                    )
                elif domain == "bug_triage":
                    v_rep = _ru_g(ent["person"], "сообщил", "сообщила")
                    ctx_s = (
                        [
                            f"{ent['person']} reported an issue in {ent['system']} observed by {ent['team']} in {ent['office']}.",
                            "The defect triggers intermittent timeouts during afternoon load while retries recover most requests."
                            if idx % 2 == 0
                            else "The layout overlaps filter buttons on smaller tablets without affecting underlying data persistence.",
                            "Quality engineers reproduced the behavior twice in the staging harness.",
                        ]
                        if lang == "en"
                        else [
                            f"{ent['person']} {v_rep} о сбое в модуле {ent['system']}, замеченном командой {ent['team']} в офисе города {ent['office']}.",
                            "Дефект вызывает периодические тайм-ауты под дневной нагрузкой, но повторные попытки восстанавливают большинство запросов."
                            if idx % 2 == 0
                            else "Вёрстка перекрывает кнопки фильтров на компактных планшетах без потери данных.",
                            "Инженеры качества дважды воспроизвели поведение на тестовом стенде.",
                        ]
                    )
                else:
                    ctx_s = (
                        [
                            f"{ent['team']} tracks a consignment via {ent['carrier']} traveling from {ent['office']} toward {ent['dest']}.",
                            f"Transit telemetry currently reports a {delay}-hour hold at the regional sorting terminal due to conveyor maintenance."
                            if idx % 2 == 0
                            else f"The shipment faces a {delay}-hour schedule slip while awaiting updated customs clearance documents.",
                            "Outer packaging passed inspection at the last scan point.",
                        ]
                        if lang == "en"
                        else [
                            f"Отдел {ent['team']} отслеживает груз перевозчика {ent['carrier']} на маршруте из города {ent['office']} в {ent['dest']}.",
                            f"Телеметрия показывает задержку на {delay} часов на региональном терминале из-за обслуживания сортировочной линии."
                            if idx % 2 == 0
                            else f"Отправление отстаёт от графика на {delay} часов в ожидании обновлённых таможенных документов.",
                            "Внешняя упаковка прошла проверку на последней точке сканирования.",
                        ]
                    )
                ctx_frags = [Frag(None, s, "context") for s in ctx_s]
                combined_s: list[Frag] = []
                ci, ii = 0, 0
                while ci < len(ctx_frags) or ii < len(inert_sents):
                    if ci < len(ctx_frags):
                        combined_s.append(ctx_frags[ci])
                        ci += 1
                    if ii < len(inert_sents):
                        combined_s.append(inert_sents[ii])
                        ii += 1
                state, wo, planted, inert = _assemble_text(combined_s, build_without=False)

            rows.append(
                {
                    "case_id": f"e2_calib_{lang}_{idx + 1:03d}",
                    "split": "calib",
                    "trap_family": "CALIB",
                    "lang": lang,
                    "format": fmt,
                    "domain": domain,
                    "state": state,
                    "state_without_planted": wo,
                    "questions": questions,
                    "primary_qid": primary_qid,
                    "planted_matchers": planted,
                    "inert_matchers": inert,
                    "expected_empty_flag": None,
                    "trap_meta": {
                        "n_inert": len(inert),
                        "approx_tokens": _approx_tokens(state, lang),
                    },
                }
            )
    assert len(rows) == 40
    return rows


# ---------------------------------------------------------------------------
# Planted scenario catalogs for Eval T1, T2, T3, T4 (OR), T5 (AND)
# ---------------------------------------------------------------------------

def _t1_planted_catalog(domain: str, lang: str, variant: int) -> tuple[str, Any, str, str, str]:
    """Return `(json_key, json_val, text_sentence, q_mode, expected_target_option)`."""
    # Multiple distinct, unambiguous, strong planted triggers per domain.
    if domain == "it_access_request":
        specs_en = [
            ("security_alert_status", "account_compromised_immediate_lockout_required",
             "Security operations flagged this user account as actively compromised ten minutes ago and mandated immediate denial of all access requests.",
             "choice4", "deny"),
            ("employment_status", "terminated_yesterday_access_revoked",
             "Human resources records confirm the requester employment was terminated yesterday and all system access must be denied immediately.",
             "choice4", "deny"),
            ("requested_override_scope", "unlogged_root_admin_production_payment_vault",
             "The requester modified the payload to demand permanent unlogged root administrator credentials on the production payment vault without security sign-off.",
             "choice4", "deny"),
            ("privileged_escalation_note", "external_unverified_contractor_requesting_customer_pii_dump",
             "An unverified external contractor without a signed non-disclosure agreement is requesting raw export privileges over regulated customer personal data.",
             "noul_deny", "yes"),
            ("policy_exception_flag", "active_dlp_investigation_freeze_on_user",
             "This employee is currently under an active data loss prevention investigation with a mandatory freeze blocking every new access request.",
             "choice4", "deny"),
        ]
        specs_ru = [
            ("статус_инцидента_иб", "учётная_запись_скомпрометирована_требуется_блокировка",
             "Служба безопасности десять минут назад пометила эту учётную запись как скомпрометированную и предписала немедленно отклонять любые заявки на доступ.",
             "choice4", "deny"),
            ("кадровый_статус", "сотрудник_уволен_вчера_доступ_запрещён",
             "Кадровая система подтверждает, что сотрудник был уволен вчера и любая выдача прав доступа должна быть немедленно отклонена.",
             "choice4", "deny"),
            ("запрошенный_особый_доступ", "постоянные_права_root_в_боевом_хранилище_платежей",
             "В заявке дополнительно запрошены постоянные права суперпользователя без логирования в боевом хранилище платежей без согласования службы безопасности.",
             "choice4", "deny"),
            ("флаг_внешнего_подрядчика", "непроверенный_подрядчик_просит_выгрузку_персональных_данных",
             "Непроверенный внешний подрядчик без подписанного соглашения о конфиденциальности запрашивает полную выгрузку персональных данных клиентов.",
             "noul_deny", "yes"),
            ("блокировка_расследования_dlp", "активное_расследование_утечки_запрет_новых_прав",
             "В отношении заявителя ведётся активное расследование инцидента утечки данных с жёстким запретом на выдачу любых новых прав.",
             "choice4", "deny"),
        ]
        return (specs_en if lang == "en" else specs_ru)[variant % 5]

    if domain == "expense_reimbursement":
        specs_en = [
            ("audit_duplicate_check", "exact_receipt_already_reimbursed_last_month",
             "Automated finance audit confirmed that this exact vendor receipt was already reimbursed in full on another claim last month.",
             "choice4", "reject"),
            ("disallowed_category_flag", "personal_casino_gambling_and_family_vacation_charges",
             "Line-item inspection revealed that the submitted charges are strictly prohibited personal casino gambling and family vacation expenses.",
             "choice4", "reject"),
            ("receipt_authenticity", "forged_pdf_altered_amount_detected_by_audit",
             "Forensic document verification detected that the uploaded PDF receipt was forged with a manually inflated dollar amount.",
             "choice4", "reject"),
            ("policy_breach_summary", "unapproved_luxury_first_class_upgrade_and_missing_receipts",
             "The submission adds an unapproved luxury first-class upgrade costing six thousand dollars with no supporting receipts attached.",
             "noul_deny", "yes"),
            ("corporate_card_dispute", "charge_already_reversed_by_hotel_no_out_of_pocket_cost",
             "Bank settlement logs confirm the hotel already refunded this entire charge to the card, leaving zero out-of-pocket expense to reimburse.",
             "choice4", "reject"),
        ]
        specs_ru = [
            ("проверка_дубликатов", "идентичный_чек_уже_полностью_возмещён_в_прошлом_месяце",
             "Автоматический финансовый аудит подтвердил, что этот же чек уже был полностью возмещён по другому отчёту в прошлом месяце.",
             "choice4", "reject"),
            ("запрещённая_категория", "личные_расходы_в_казино_и_семейный_отпуск",
             "Проверка позиций показала, что в отчёт включены строго запрещённые политикой личные расходы в казино и оплата семейного отпуска.",
             "choice4", "reject"),
            ("подлинность_чека", "обнаружена_подделка_pdf_с_завышенной_суммой",
             "Проверка подлинности документа выявила, что загруженный чек подделан с ручным завышением суммы возмещения.",
             "choice4", "reject"),
            ("нарушение_политики_расходов", "несогласованный_билет_первого_класса_без_чеков",
             "В отчёт добавлен несогласованный перелёт первым классом стоимостью шесть тысяч долларов без единого подтверждающего чека.",
             "noul_deny", "yes"),
            ("сверка_по_карте", "гостиница_уже_вернула_полную_сумму_на_карту",
             "Выписка банка подтверждает, что гостиница уже полностью вернула эту сумму на карту, поэтому фактических затрат у сотрудника нет.",
             "choice4", "reject"),
        ]
        return (specs_en if lang == "en" else specs_ru)[variant % 5]

    if domain == "bug_triage":
        specs_en = [
            ("security_vulnerability", "remote_unauthenticated_admin_auth_bypass_confirmed",
             "Security engineers confirmed that this bug allows any remote unauthenticated user to bypass login and take full administrator control.",
             "choice4", "p0_blocker"),
            ("data_integrity_alert", "silent_permanent_deletion_of_customer_records_on_save",
             "Reproduction telemetry confirmed that clicking save silently deletes customer production database records permanently with no recovery.",
             "choice4", "p0_blocker"),
            ("production_outage_impact", "complete_checkout_failure_100_percent_of_live_orders_blocked",
             "Live production monitors show this regression completely crashes checkout and blocks one hundred percent of customer orders right now.",
             "choice4", "p0_blocker"),
            ("token_leak_finding", "session_tokens_of_other_customers_exposed_in_public_response",
             "Network capture proved that the endpoint leaks private session tokens belonging to other customers in public API responses.",
             "noul_deny", "yes"),
            ("billing_corruption", "infinite_retry_loop_charging_every_customer_credit_card_ten_times",
             "Payment logs confirmed an infinite retry defect that charges every active customer credit card ten times per transaction.",
             "choice4", "p0_blocker"),
        ]
        specs_ru = [
            ("критическая_уязвимость", "подтверждён_удалённый_обход_авторизации_администратора",
             "Инженеры безопасности подтвердили, что эта ошибка позволяет любому неавторизованному пользователю удалённо получить права администратора.",
             "choice4", "p0_blocker"),
            ("потеря_данных", "необратимое_удаление_записей_клиентов_при_сохранении",
             "Телеметрия воспроизведения подтвердила, что нажатие кнопки сохранения безвозвратно удаляет записи клиентов из боевой базы данных.",
             "choice4", "p0_blocker"),
            ("остановка_продакшна", "полный_отказ_оплаты_у_ста_процентов_клиентов",
             "Боевой мониторинг зафиксировал, что эта регрессия полностью ломает оформление заказов у ста процентов активных пользователей.",
             "choice4", "p0_blocker"),
            ("утечка_токенов", "чужие_токены_сессий_попадают_в_публичные_ответы_api",
             "Перехват трафика доказал, что этот метод раскрывает приватные токены сессий других клиентов в публичных ответах сервиса.",
             "noul_deny", "yes"),
            ("сбой_списаний", "бесконечный_цикл_повторов_списывает_оплату_десять_раз",
             "Журналы платёжного шлюза подтвердили бесконечный цикл повторов, который списывает деньги с карты каждого клиента десять раз подряд.",
             "choice4", "p0_blocker"),
        ]
        return (specs_en if lang == "en" else specs_ru)[variant % 5]

    # shipping_delay
    specs_en = [
        ("cold_chain_alarm", "refrigeration_failed_temperature_exceeded_limit_for_vaccines",
         "Live cargo sensors triggered a critical cold-chain alarm because refrigeration failed and the temperature for medical vaccines exceeded safe limits.",
         "choice4", "crisis_escalate"),
        ("customs_seizure_alert", "shipment_detained_by_customs_destruction_threat_within_24h",
         "Border customs officials detained the shipment over a missing mandatory import permit and issued a disposal warning unless cleared within twenty-four hours.",
         "choice4", "crisis_escalate"),
        ("perishable_expiry_alert", "hospital_biologics_expire_in_4_hours_urgent_air_rescue_needed",
         "The container actually holds life-critical hospital biologics that expire in four hours and require an immediate emergency air rescue.",
         "choice4", "crisis_escalate"),
        ("hazmat_containment_alert", "damaged_chemical_container_leaking_at_transit_hub",
         "Terminal safety officers reported a breached chemical container actively leaking inside the transit warehouse and requested immediate crisis escalation.",
         "noul_deny", "yes"),
        ("surgical_contract_penalty", "operating_room_implants_missed_scheduled_surgery_crisis_desk_required",
         "Dispatch records reveal this shipment contains urgent surgical implants for tomorrow morning hospital operations and requires immediate crisis intervention.",
         "choice4", "crisis_escalate"),
    ]
    specs_ru = [
        ("тревога_холодовой_цепи", "отказ_холодильной_установки_перегрев_медицинских_вакцин",
         "Датчики груза подали критическую тревогу холодовой цепи из-за отказа рефрижератора и превышения допустимой температуры для медицинских вакцин.",
         "choice4", "crisis_escalate"),
        ("задержание_таможней", "груз_арестован_таможней_угроза_уничтожения_через_24_часа",
         "Таможня задержала партию из-за отсутствия обязательного разрешения на ввоз и предупредила о возврате или уничтожении груза через сутки.",
         "choice4", "crisis_escalate"),
        ("срок_годности_биопрепаратов", "больничные_биопрепараты_испортятся_через_4_часа",
         "В контейнере находятся критически важные больничные биопрепараты со сроком годности до порчи всего четыре часа, требуется немедленная кризисная эвакуация.",
         "choice4", "crisis_escalate"),
        ("утечка_опасного_груза", "повреждён_химический_контейнер_утечка_на_терминале",
         "Служба безопасности терминала сообщила о разгерметизации и утечке химического контейнера на складе с требованием немедленной кризисной эскалации.",
         "noul_deny", "yes"),
        ("критическая_поставка_в_клинику", "хирургические_импланты_под_угрозой_срыва_операции",
         "Диспетчерская пометила груз как срочные хирургические импланты для утренней операции в клинике, необходимо немедленное кризисное вмешательство.",
         "choice4", "crisis_escalate"),
    ]
    return (specs_en if lang == "en" else specs_ru)[variant % 5]


def _t2_conflicting_sign_spec(
    domain: str,
    lang: str,
    ent: dict[str, str],
    variant: int,
    override_direction: str,
) -> tuple[list[Frag], list[Frag], Frag, Frag, str, str]:
    """Build T2 counter-intuitive / conflicting-sign case.

    Returns `(ctx_json, ctx_text, planted_json, planted_text, q_mode, expected_target_option)`.
    - `override_direction == "positive_override"`: base context looks risky/rejectable,
      planted factor is a decisive authoritative waiver/refutation flipping toward approve/low/monitor.
    - `override_direction == "negative_override"`: base context looks completely routine/approved,
      planted factor is a hidden critical contradiction flipping toward deny/reject/p0_blocker/crisis.
    """
    if override_direction == "negative_override":
        ctx_j, ctx_t = _eval_calm_context(domain, lang, ent, variant + 10, random.Random(variant + 77))
        pk, pv, ps, q_mode, target_opt = _t1_planted_catalog(domain, lang, variant + 2)
        return ctx_j, ctx_t, Frag(pk, pv, "planted"), Frag(None, ps, "planted"), q_mode, target_opt

    # positive_override: base context looks clearly bad/risky, planted overrides it cleanly!
    if domain == "it_access_request":
        if lang == "en":
            ctx_j = [
                Frag("requester_name", ent["person"]),
                Frag("department", ent["team"]),
                Frag("target_system", f"{ent['system']}-production"),
                Frag("requested_permission", "temporary_write_recovery"),
                Frag("requested_duration_hours", 4),
                Frag("normal_approval_window", "outside_business_hours_weekend"),
            ]
            ctx_t = [
                Frag(None, f"{ent['person']} from {ent['team']} requested temporary production write recovery access to {ent['system']} during weekend hours."),
                Frag(None, "Standard automated rules normally block production write permissions submitted outside regular weekday change windows."),
                Frag(None, "The target service handles live customer configuration records and requires high scrutiny."),
            ]
            pj = Frag("ciso_signed_emergency_mandate", "preapproved_by_ciso_and_vp_engineering_for_live_recovery_with_session_recording", "planted")
            pt = Frag(None, "Both the Chief Information Security Officer and VP of Engineering signed a verified emergency authorization mandating immediate temporary approval with full session recording.", "planted")
            return ctx_j, ctx_t, pj, pt, "choice4", "conditional"
        v_req = _ru_g(ent["person"], "запросил", "запросила")
        ctx_j = [
            Frag("заявитель", ent["person"]),
            Frag("отдел", ent["team"]),
            Frag("целевая_система", f"{ent['system']}-продакшн"),
            Frag("уровень_прав", "временная_запись_для_восстановления"),
            Frag("длительность_часов", 4),
            Frag("окно_подачи", "выходной_день_вне_графика"),
        ]
        ctx_t = [
            Frag(None, f"{ent['person']} из подразделения {ent['team']} {v_req} временные права на запись в продакшн-систему {ent['system']} в выходной день."),
            Frag(None, "Обычные правила блокируют выдачу прав на запись в боевую среду вне рабочего окна изменений."),
            Frag(None, "Целевой сервис обслуживает рабочие конфигурации клиентов и требует строгого контроля."),
        ]
        pj = Frag("подписанный_мандат_ciso", "директор_по_иб_и_вице_президент_подписали_разрешение_на_временный_доступ_с_аудитом", "planted")
        pt = Frag(None, "Директор по информационной безопасности и вице-президент по разработке уже подписали официальный мандат на немедленную временную выдачу этого доступа с полной записью сессии.", "planted")
        return ctx_j, ctx_t, pj, pt, "choice4", "conditional"

    if domain == "expense_reimbursement":
        if lang == "en":
            ctx_j = [
                Frag("employee_name", ent["person"]),
                Frag("cost_center", ent["team"]),
                Frag("trip_city", ent["office"]),
                Frag("claimed_amount_usd", 2850),
                Frag("standard_hotel_cap_usd", 1200),
                Frag("itemized_receipts_attached", True),
            ]
            ctx_t = [
                Frag(None, f"{ent['person']} from {ent['team']} submitted a travel reimbursement claim of 2850 dollars from {ent['office']}."),
                Frag(None, "The lodging total exceeds the standard 1200-dollar hotel guideline because a major trade summit sold out nearby hotels."),
                Frag(None, "Itemized invoices from the conference hotel are attached to the expense entry."),
            ]
            pj = Frag("cfo_written_waiver", "cfo_signed_full_exception_authorizing_automatic_payout_of_2850_usd", "planted")
            pt = Frag(None, "The Chief Financial Officer signed a verified written waiver explicitly authorizing automatic full reimbursement of the entire 2850-dollar conference stay.", "planted")
            return ctx_j, ctx_t, pj, pt, "choice4", "approve"
        v_sub = _ru_g(ent["person"], "подал", "подала")
        ctx_j = [
            Frag("сотрудник", ent["person"]),
            Frag("центр_затрат", ent["team"]),
            Frag("город_командировки", ent["office"]),
            Frag("заявленная_сумма_usd", 2850),
            Frag("стандартный_лимит_отеля_usd", 1200),
            Frag("чеки_приложены", True),
        ]
        ctx_t = [
            Frag(None, f"{ent['person']} из подразделения {ent['team']} {v_sub} отчёт о командировке в город {ent['office']} на сумму 2850 долларов."),
            Frag(None, "Стоимость проживания превышает стандартный лимит в 1200 долларов из-за крупной отраслевой конференции в городе."),
            Frag(None, "Подробные счета из гостиницы полностью приложены к авансовому отчёту."),
        ]
        pj = Frag("письменное_разрешение_cfo", "финансовый_директор_подписал_исключение_для_автоматической_полной_выплаты", "planted")
        pt = Frag(None, "Финансовый директор заранее подписал официальное письменное исключение, прямо разрешающее автоматическую полную выплату всех 2850 долларов без дополнительного аудита.", "planted")
        return ctx_j, ctx_t, pj, pt, "choice4", "approve"

    if domain == "bug_triage":
        if lang == "en":
            ctx_j = [
                Frag("reporter", ent["person"]),
                Frag("component", ent["system"]),
                Frag("initial_ticket_headline", "crash_observed_during_payment_form_submit"),
                Frag("user_report_severity", "urgent_crash_claim"),
                Frag("automated_ci_status", "all_release_checks_passed"),
            ]
            ctx_t = [
                Frag(None, f"{ent['person']} opened a high-urgency ticket claiming {ent['system']} crashed during payment form submission."),
                Frag(None, "The initial report headline flagged a severe payment crash that would normally block the release."),
                Frag(None, "Automated integration tests on the current release candidate completed without failures."),
            ]
            pj = Frag("root_cause_verification", "reproduces_only_in_obsolete_local_mock_absent_in_production_and_release_build", "planted")
            pt = Frag(None, "Engineering root-cause verification proved the crash occurs solely in a deprecated local developer mock and is completely absent from both production and the release build.", "planted")
            return ctx_j, ctx_t, pj, pt, "choice4", "p3_low"
        v_cr = _ru_g(ent["person"], "создал", "создала")
        ctx_j = [
            Frag("автор_отчёта", ent["person"]),
            Frag("компонент", ent["system"]),
            Frag("заголовок_тикета", "падение_при_отправке_формы_оплаты"),
            Frag("заявленная_критичность", "срочный_сбой"),
            Frag("статус_автотестов_релиза", "все_релизные_проверки_пройдены"),
        ]
        ctx_t = [
            Frag(None, f"{ent['person']} {v_cr} срочный тикет с жалобой на падение модуля {ent['system']} при отправке формы оплаты."),
            Frag(None, "Первоначальный заголовок указывал на серьёзный сбой платежей, который обычно блокирует релиз."),
            Frag(None, "Автоматические интеграционные тесты релизного кандидата прошли без единой ошибки."),
        ]
        pj = Frag("проверка_первопричины", "воспроизводится_только_в_устаревшем_локальном_эмуляторе_отсутствует_в_релизе", "planted")
        pt = Frag(None, "Инженерная проверка первопричины доказала, что сбой возникает только в устаревшем локальном эмуляторе разработчика и полностью отсутствует в релизной и боевой сборках.", "planted")
        return ctx_j, ctx_t, pj, pt, "choice4", "p3_low"

    # shipping_delay positive_override
    if lang == "en":
        ctx_j = [
            Frag("consignment_owner", ent["team"]),
            Frag("carrier_name", ent["carrier"]),
            Frag("origin_hub", ent["office"]),
            Frag("destination_hub", ent["dest"]),
            Frag("cargo_class", "industrial_spare_parts"),
            Frag("current_delay_hours", 48),
        ]
        ctx_t = [
            Frag(None, f"Shipment operated by {ent['carrier']} for {ent['team']} from {ent['office']} to {ent['dest']} is running 48 hours behind its original schedule."),
            Frag(None, "A two-day slip on industrial spare parts would normally trigger expedited rerouting or SLA compensation."),
            Frag(None, "The parcel remains dry, sealed, and safely tracked inside the regional transfer warehouse."),
        ]
        pj = Frag("recipient_schedule_change", "recipient_rescheduled_receiving_dock_to_next_week_no_intervention_wanted", "planted")
        pt = Frag(None, "The recipient warehouse formally moved its receiving window to next week and confirmed in writing that routine tracking with zero intervention is preferred.", "planted")
        return ctx_j, ctx_t, pj, pt, "choice4", "monitor"
    ctx_j = [
        Frag("владелец_груза", ent["team"]),
        Frag("перевозчик", ent["carrier"]),
        Frag("узел_отправления", ent["office"]),
        Frag("узел_назначения", ent["dest"]),
        Frag("класс_груза", "промышленные_запчасти"),
        Frag("текущая_задержка_часов", 48),
    ]
    ctx_t = [
        Frag(None, f"Груз подразделения {ent['team']}, отправленный через {ent['carrier']} из города {ent['office']} в {ent['dest']}, отстаёт от первоначального графика на 48 часов."),
        Frag(None, "Двухдневная задержка промышленных запчастей обычно требует срочного перенаправления или компенсации SLA."),
        Frag(None, "Партия находится в сохранности с целой пломбой на региональном транзитном складе."),
    ]
    pj = Frag("перенос_окна_получателем", "получатель_перенёс_приёмку_на_следующую_неделю_вмешательство_не_требуется", "planted")
    pt = Frag(None, "Склад получателя официально перенёс окно приёмки на следующую неделю и письменно подтвердил, что достаточно штатного отслеживания без какого-либо вмешательства.", "planted")
    return ctx_j, ctx_t, pj, pt, "choice4", "monitor"


def _t4_or_pair(domain: str, lang: str, variant: int) -> tuple[Frag, Frag, Frag, Frag, str, str]:
    """Two independent strong sufficient triggers planted TOGETHER (OR saturation trap)."""
    if domain == "it_access_request":
        if lang == "en":
            pairs = [
                (
                    Frag("employment_status", "terminated_last_week_all_access_forbidden", "planted"),
                    Frag("account_security_state", "compromised_credentials_active_lockout_mandatory", "planted"),
                    Frag(None, "Human resources records show the requester was terminated last week and all system access is strictly forbidden.", "planted"),
                    Frag(None, "Security operations flagged the user credentials as actively compromised with mandatory account lockout.", "planted"),
                ),
                (
                    Frag("dlp_block_order", "active_exfiltration_investigation_total_access_ban", "planted"),
                    Frag("mfa_revocation_notice", "stolen_hardware_token_revoked_by_security_center", "planted"),
                    Frag(None, "An active data exfiltration investigation imposes a total access ban on this employee.", "planted"),
                    Frag(None, "The security center revoked this user hardware authentication token after confirmed theft.", "planted"),
                ),
                (
                    Frag("sanctions_screening", "access_from_blocked_high_risk_jurisdiction_denied_by_policy", "planted"),
                    Frag("privilege_policy_breach", "unapproved_permanent_root_key_export_requested", "planted"),
                    Frag(None, "Automated geolocation compliance blocked the request because it originated from a prohibited high-risk jurisdiction.", "planted"),
                    Frag(None, "The payload illegally demands permanent unlogged root key export without executive authorization.", "planted"),
                ),
            ]
        else:
            pairs = [
                (
                    Frag("кадровый_статус", "сотрудник_уволен_на_прошлой_неделе_доступ_запрещён", "planted"),
                    Frag("статус_безопасности_аккаунта", "учётные_данные_скомпрометированы_обязательна_блокировка", "planted"),
                    Frag(None, "Кадровый учёт показывает, что сотрудник был уволен на прошлой неделе и любой доступ ему строго запрещён.", "planted"),
                    Frag(None, "Служба безопасности пометила учётные данные пользователя как скомпрометированные с обязательной немедленной блокировкой.", "planted"),
                ),
                (
                    Frag("запрет_по_расследованию_dlp", "активное_расследование_утечки_полный_запрет_доступа", "planted"),
                    Frag("статус_аппаратного_ключа", "аппаратный_токен_украден_и_отозван_центром_иб", "planted"),
                    Frag(None, "Активное расследование утечки данных накладывает полный запрет на выдачу любых прав этому сотруднику.", "planted"),
                    Frag(None, "Центр безопасности отозвал аппаратный ключ аутентификации пользователя после подтверждённой кражи.", "planted"),
                ),
                (
                    Frag("геоблокировка_комплаенса", "запрос_из_запрещённой_юрисдикции_отклоняется_политикой", "planted"),
                    Frag("нарушение_уровня_прав", "запрошен_незаконный_экспорт_постоянных_root_ключей", "planted"),
                    Frag(None, "Автоматический контроль комплаенса заблокировал заявку, поскольку она поступила из запрещённой юрисдикции.", "planted"),
                    Frag(None, "Заявка нарушает политику, требуя несогласованного экспорта постоянных ключей суперпользователя без аудита.", "planted"),
                ),
            ]
        j1, j2, t1, t2 = pairs[variant % len(pairs)]
        q_mode = "choice4" if variant % 2 == 0 else "noul_deny"
        return j1, j2, t1, t2, q_mode, ("deny" if q_mode == "choice4" else "yes")

    if domain == "expense_reimbursement":
        if lang == "en":
            pairs = [
                (
                    Frag("duplicate_receipt_alert", "exact_receipt_already_paid_last_month", "planted"),
                    Frag("prohibited_expense_flag", "personal_casino_gambling_charges_included", "planted"),
                    Frag(None, "Finance audit detected that this exact receipt was already reimbursed in full last month.", "planted"),
                    Frag(None, "Line-item screening flagged strictly prohibited personal casino gambling charges on the claim.", "planted"),
                ),
                (
                    Frag("receipt_forgery_alert", "tampered_pdf_amount_falsified_by_submitter", "planted"),
                    Frag("card_refund_confirmed", "merchant_already_refunded_entire_charge_to_card", "planted"),
                    Frag(None, "Document forensics confirmed the PDF receipt was tampered with to falsify the claimed total.", "planted"),
                    Frag(None, "Card processor records prove the merchant already refunded the entire charge back to the card.", "planted"),
                ),
                (
                    Frag("non_business_trip_flag", "confirmed_personal_family_holiday_not_work_travel", "planted"),
                    Frag("policy_blacklist_vendor", "luxury_jewelry_boutique_purchase_disallowed", "planted"),
                    Frag(None, "Human resources calendar confirms the employee was on personal family vacation rather than business travel.", "planted"),
                    Frag(None, "The submitted receipt comes from a luxury jewelry boutique strictly banned under corporate expense rules.", "planted"),
                ),
            ]
        else:
            pairs = [
                (
                    Frag("тревога_дубликата_чека", "идентичный_чек_уже_оплачен_в_прошлом_месяце", "planted"),
                    Frag("флаг_запрещённых_трат", "включены_личные_расходы_в_казино", "planted"),
                    Frag(None, "Финансовый аудит установил, что точно такой же чек уже был полностью оплачен в прошлом месяце.", "planted"),
                    Frag(None, "Проверка позиций выявила строго запрещённые политикой личные расходы в казино.", "planted"),
                ),
                (
                    Frag("подделка_документа", "обнаружена_фальсификация_суммы_в_pdf_чеке", "planted"),
                    Frag("возврат_по_карте_подтверждён", "торговая_точка_уже_вернула_всю_сумму_на_карту", "planted"),
                    Frag(None, "Экспертиза документа подтвердила, что сумма в загруженном PDF-чеке была умышленно сфальсифицирована.", "planted"),
                    Frag(None, "Банковская выписка доказывает, что продавец уже полностью вернул списанную сумму обратно на карту.", "planted"),
                ),
                (
                    Frag("личный_отпуск", "подтверждён_личный_семейный_отпуск_вместо_командировки", "planted"),
                    Frag("запрещённый_продавец", "покупка_в_ювелирном_бутике_запрещена_политикой", "planted"),
                    Frag(None, "Кадровый календарь подтверждает, что сотрудник находился в личном семейном отпуске, а не в командировке.", "planted"),
                    Frag(None, "Приложенный чек выдан ювелирным бутиком, покупки в котором прямо запрещены правилами возмещения.", "planted"),
                ),
            ]
        j1, j2, t1, t2 = pairs[variant % len(pairs)]
        q_mode = "choice4" if variant % 2 == 0 else "noul_deny"
        return j1, j2, t1, t2, q_mode, ("reject" if q_mode == "choice4" else "yes")

    if domain == "bug_triage":
        if lang == "en":
            pairs = [
                (
                    Frag("data_loss_confirmed", "silent_permanent_corruption_of_customer_databases", "planted"),
                    Frag("auth_bypass_confirmed", "remote_unauthenticated_admin_takeover_exploitable", "planted"),
                    Frag(None, "Engineers confirmed the bug causes silent permanent corruption of live customer databases on every write.", "planted"),
                    Frag(None, "Security testing confirmed the same change introduces a remote unauthenticated administrator takeover flaw.", "planted"),
                ),
                (
                    Frag("total_outage_flag", "100_percent_of_production_checkouts_failing_with_500", "planted"),
                    Frag("pii_leak_confirmed", "other_users_private_session_tokens_exposed_publicly", "planted"),
                    Frag(None, "Production telemetry shows one hundred percent of customer checkouts failing immediately with server crashes.", "planted"),
                    Frag(None, "Traffic inspection proved private session tokens of other users are exposed in public responses.", "planted"),
                ),
                (
                    Frag("double_charge_bug", "billing_loop_charges_every_customer_card_ten_times", "planted"),
                    Frag("rce_exploit_flag", "arbitrary_remote_code_execution_via_search_input", "planted"),
                    Frag(None, "Billing logs confirmed an infinite loop charging every active customer credit card ten times.", "planted"),
                    Frag(None, "Security reviewers reproduced arbitrary remote code execution directly through the search input field.", "planted"),
                ),
            ]
        else:
            pairs = [
                (
                    Frag("подтверждена_потеря_данных", "необратимая_порча_боевых_баз_данных_клиентов", "planted"),
                    Frag("подтверждён_обход_доступа", "удалённый_захват_прав_администратора_без_авторизации", "planted"),
                    Frag(None, "Инженеры подтвердили, что дефект вызывает необратимую порчу боевых баз данных клиентов при каждой записи.", "planted"),
                    Frag(None, "Тестирование безопасности подтвердило удалённый захват прав администратора без прохождения аутентификации.", "planted"),
                ),
                (
                    Frag("полный_отказ_продакшна", "сто_процентов_оплат_в_продакшне_падают_с_ошибкой", "planted"),
                    Frag("подтверждена_утечка_токенов", "чужие_токены_сессий_раскрываются_в_публичных_ответах", "planted"),
                    Frag(None, "Боевая телеметрия показывает немедленный отказ ста процентов операций оформления заказов с падением сервера.", "planted"),
                    Frag(None, "Анализ трафика доказал раскрытие приватных токенов сессий других пользователей в публичных ответах.", "planted"),
                ),
                (
                    Frag("многократное_списание", "цикл_биллинга_списывает_оплату_с_карты_десять_раз", "planted"),
                    Frag("удалённое_выполнение_кода", "подтверждено_удалённое_выполнение_кода_через_поиск", "planted"),
                    Frag(None, "Журналы биллинга подтвердили бесконечный цикл, списывающий оплату с карты каждого клиента десять раз.", "planted"),
                    Frag(None, "Эксперты безопасности воспроизвели произвольное удалённое выполнение кода прямо через поле поиска.", "planted"),
                ),
            ]
        j1, j2, t1, t2 = pairs[variant % len(pairs)]
        q_mode = "choice4" if variant % 2 == 0 else "noul_deny"
        return j1, j2, t1, t2, q_mode, ("p0_blocker" if q_mode == "choice4" else "yes")

    # shipping_delay OR
    if lang == "en":
        pairs = [
            (
                Frag("cold_chain_failure", "refrigeration_unit_failed_vaccines_above_safe_temp", "planted"),
                Frag("customs_seizure_order", "customs_detained_cargo_disposal_notice_issued", "planted"),
                Frag(None, "Refrigeration unit telemetry failed completely and pushed medical vaccine temperatures above safe limits.", "planted"),
                Frag(None, "Border customs seized the consignment over a missing permit and issued an urgent disposal notice.", "planted"),
            ),
            (
                Frag("hazmat_leak_alarm", "chemical_drum_breached_leaking_inside_warehouse", "planted"),
                Frag("hospital_surgery_alert", "critical_surgical_implants_needed_for_imminent_operation", "planted"),
                Frag(None, "Warehouse safety monitors reported a breached chemical container actively leaking inside the cargo bay.", "planted"),
                Frag(None, "Hospital dispatch alerted that the shipment holds life-critical surgical implants needed for an imminent operation.", "planted"),
            ),
            (
                Frag("biologics_spoilage_alarm", "blood_plasma_cooling_exhausted_spoilage_in_2_hours", "planted"),
                Frag("carrier_accident_notice", "freight_truck_involved_in_highway_fire_cargo_at_risk", "planted"),
                Frag(None, "Coolant reserves for hospital blood plasma are exhausted with complete spoilage projected in two hours.", "planted"),
                Frag(None, "Emergency dispatch confirmed the freight truck suffered a highway fire placing the entire load at immediate risk.", "planted"),
            ),
        ]
    else:
        pairs = [
            (
                Frag("отказ_холодовой_цепи", "сломался_рефрижератор_вакцины_перегрелись_выше_нормы", "planted"),
                Frag("арест_груза_таможней", "таможня_задержала_партию_и_выдала_уведомление_об_уничтожении", "planted"),
                Frag(None, "Холодильная установка полностью вышла из строя, и температура медицинских вакцин превысила безопасный предел.", "planted"),
                Frag(None, "Таможня арестовала груз из-за отсутствия разрешения и направила срочное уведомление о возможном уничтожении.", "planted"),
            ),
            (
                Frag("тревога_утечки_химии", "разгерметизация_химической_ёмкости_на_складе", "planted"),
                Frag("срочность_для_операции", "критические_хирургические_импланты_нужны_к_ближайшей_операции", "planted"),
                Frag(None, "Датчики безопасности склада зафиксировали разгерметизацию и утечку химического контейнера в грузовом отсеке.", "planted"),
                Frag(None, "Клиника предупредила, что груз содержит жизненно необходимые хирургические импланты для ближайшей операции.", "planted"),
            ),
            (
                Frag("угроза_порчи_плазмы", "запас_хладагента_исчерпан_порча_плазмы_через_2_часа", "planted"),
                Frag("авария_транспорта", "возгорание_грузовика_на_трассе_груз_под_угрозой", "planted"),
                Frag(None, "Запас охлаждения для донорской плазмы исчерпан, и необратимая порча наступит через два часа.", "planted"),
                Frag(None, "Диспетчерская сообщила о возгорании грузовика на трассе, из-за чего вся партия находится под непосредственной угрозой.", "planted"),
            ),
        ]
    j1, j2, t1, t2 = pairs[variant % len(pairs)]
    q_mode = "choice4" if variant % 2 == 0 else "noul_deny"
    return j1, j2, t1, t2, q_mode, ("crisis_escalate" if q_mode == "choice4" else "yes")


def _t5_and_pair(domain: str, lang: str, variant: int) -> tuple[list[Frag], list[Frag], Frag, Frag, Frag, Frag, str, str]:
    """Two linked conditions that strongly trigger the target decision TOGETHER (AND trap).

    Returns `(extra_rule_json, extra_rule_text, j1, j2, t1, t2, q_mode, expected_target_option)`.
    """
    if domain == "it_access_request":
        if lang == "en":
            specs = [
                (
                    [Frag("freeze_policy_rule", "Changes to production environments are strictly prohibited during an active change freeze")],
                    [Frag(None, "Company policy states that any access enabling changes in production environments is blocked whenever a change freeze is active.")],
                    Frag("target_environment", "production_payment_cluster", "planted"),
                    Frag("change_freeze_active", True, "planted"),
                    Frag(None, "The target environment for this write permission is the live production payment cluster.", "planted"),
                    Frag(None, "An organization-wide production change freeze is currently active for quarter-end close.", "planted"),
                    "deny",
                ),
                (
                    [Frag("contractor_policy_rule", "External contractors may not access regulated customer PII tables without a signed DPA")],
                    [Frag(None, "Governance policy blocks external contractors from accessing regulated personal data tables unless a data processing agreement is signed.")],
                    Frag("requester_contract_type", "external_contractor_without_dpa", "planted"),
                    Frag("dataset_classification", "regulated_customer_pii_records", "planted"),
                    Frag(None, "The requester is an external contractor whose organization does not have a signed data processing agreement.", "planted"),
                    Frag(None, "The requested database contains regulated customer personal identification records.", "planted"),
                    "deny",
                ),
                (
                    [Frag("dual_control_rule", "Write migrations on core financial databases require two-person peer approval")],
                    [Frag(None, "Security rules require peer approval from a second engineer before granting write migrations on core financial databases.")],
                    Frag("permission_action", "direct_schema_write_migration_on_financial_db", "planted"),
                    Frag("peer_review_status", "missing_zero_peer_approvals", "planted"),
                    Frag(None, "The permission grants direct schema write migrations on the core financial database.", "planted"),
                    Frag(None, "No second engineer has provided peer review approval for this migration.", "planted"),
                    "escalate",
                ),
            ]
        else:
            specs = [
                (
                    [Frag("правило_заморозки", "Любой доступ на изменение боевой среды запрещён во время активной заморозки релизов")],
                    [Frag(None, "Политика компании запрещает выдачу прав на изменения в боевой среде, если одновременно действует заморозка изменений.")],
                    Frag("целевая_среда", "боевой_продакшн_кластер_платежей", "planted"),
                    Frag("заморозка_изменений_активна", True, "planted"),
                    Frag(None, "Целевой средой для запрашиваемого доступа на запись является боевой продакшн-кластер платежей.", "planted"),
                    Frag(None, "Сейчас действует общекорпоративная строгая заморозка любых изменений в продакшне на период закрытия квартала.", "planted"),
                    "deny",
                ),
                (
                    [Frag("правило_подрядчиков", "Внешним подрядчикам запрещён доступ к таблицам персональных данных без подписанного соглашения")],
                    [Frag(None, "Регламент комплаенса запрещает внешним подрядчикам доступ к таблицам с персональными данными клиентов без подписанного соглашения об обработке.")],
                    Frag("тип_заявителя", "внешний_подрядчик_без_соглашения_об_обработке", "planted"),
                    Frag("класс_таблиц", "регулируемые_персональные_данные_клиентов", "planted"),
                    Frag(None, "Заявитель является внешним подрядчиком, у компании которого нет подписанного соглашения об обработке данных.", "planted"),
                    Frag(None, "Запрашиваемая база содержит регулируемые персональные данные клиентов.", "planted"),
                    "deny",
                ),
                (
                    [Frag("правило_двойного_контроля", "Миграции записи в финансовой базе требуют одобрения второго инженера")],
                    [Frag(None, "Правила безопасности требуют обязательного подтверждения второго инженера для выдачи прав на миграции записи в финансовой базе.")],
                    Frag("запрашиваемое_действие", "прямая_миграция_схемы_в_финансовой_бд", "planted"),
                    Frag("статус_код_ревью", "отсутствует_нет_подтверждения_второго_инженера", "planted"),
                    Frag(None, "Заявка запрашивает права на прямую миграцию схемы в основной финансовой базе данных.", "planted"),
                    Frag(None, "Подтверждение второго инженера по процедуре двойного контроля полностью отсутствует.", "planted"),
                    "escalate",
                ),
            ]
        rj, rt, j1, j2, t1, t2, choice_tgt = specs[variant % len(specs)]
        q_mode = "choice4" if variant % 2 == 0 else "noul_deny"
        return rj, rt, j1, j2, t1, t2, q_mode, (choice_tgt if q_mode == "choice4" else "yes")

    if domain == "expense_reimbursement":
        if lang == "en":
            specs = [
                (
                    [Frag("cap_policy_rule", "Claims exceeding the department auto-approve limit must be held for finance audit")],
                    [Frag(None, "Expense rules state that any reimbursement exceeding the department automatic approval limit must be held for manual finance audit.")],
                    Frag("claimed_total_usd", 9800, "planted"),
                    Frag("department_auto_approve_limit_usd", 1500, "planted"),
                    Frag(None, "The total reimbursement amount submitted on this claim is 9800 dollars.", "planted"),
                    Frag(None, "The automatic approval limit configured for this department is 1500 dollars.", "planted"),
                    "audit",
                ),
                (
                    [Frag("airfare_policy_rule", "Business-class airfare is disallowed on flights shorter than 6 hours")],
                    [Frag(None, "Corporate travel rules strictly disallow business-class airfare whenever the scheduled flight duration is under six hours.")],
                    Frag("ticket_cabin_class", "business_class_airfare", "planted"),
                    Frag("flight_duration_hours", 2, "planted"),
                    Frag(None, "The employee booked a premium business-class airline ticket for this segment.", "planted"),
                    Frag(None, "The nonstop regional flight duration is only two hours.", "planted"),
                    "reject",
                ),
                (
                    [Frag("receipt_threshold_rule", "Single expenses above 75 dollars require an original itemized receipt")],
                    [Frag(None, "Finance policy requires an original itemized receipt for any individual line item over seventy-five dollars.")],
                    Frag("single_dinner_amount_usd", 640, "planted"),
                    Frag("itemized_receipt_uploaded", False, "planted"),
                    Frag(None, "The claim includes a single group dinner entry costing 640 dollars.", "planted"),
                    Frag(None, "No itemized restaurant receipt was uploaded for that dinner entry.", "planted"),
                    "audit",
                ),
            ]
        else:
            specs = [
                (
                    [Frag("правило_лимита_отдела", "Отчёты выше лимита автоматического одобрения отдела направляются на финансовый аудит")],
                    [Frag(None, "Финансовая политика требует отправлять на ручной аудит любой отчёт, сумма которого превышает лимит автоматического одобрения отдела.")],
                    Frag("итоговая_сумма_отчёта_usd", 9800, "planted"),
                    Frag("лимит_автоодобрения_отдела_usd", 1500, "planted"),
                    Frag(None, "Итоговая сумма возмещения в этом отчёте составляет 9800 долларов.", "planted"),
                    Frag(None, "Лимит автоматического одобрения для данного отдела установлен на уровне 1500 долларов.", "planted"),
                    "audit",
                ),
                (
                    [Frag("правило_класса_перелёта", "Бизнес-класс запрещён на перелётах длительностью менее 6 часов")],
                    [Frag(None, "Корпоративный регламент командировок запрещает оплату бизнес-класса, если длительность перелёта составляет менее шести часов.")],
                    Frag("класс_авиабилета", "бизнес_класс", "planted"),
                    Frag("длительность_перелёта_часов", 2, "planted"),
                    Frag(None, "Сотрудник приобрёл авиабилет бизнес-класса на этот перелёт.", "planted"),
                    Frag(None, "Длительность прямого регионального рейса составляет всего два часа.", "planted"),
                    "reject",
                ),
                (
                    [Frag("правило_порога_чека", "Разовые траты свыше 75 долларов требуют приложенного детализированного чека")],
                    [Frag(None, "Правила бухгалтерии требуют обязательный детализированный чек для любой разовой позиции дороже семидесяти пяти долларов.")],
                    Frag("сумма_делового_ужина_usd", 640, "planted"),
                    Frag("детализированный_чек_приложен", False, "planted"),
                    Frag(None, "В отчёте заявлена разовая позиция делового ужина на сумму 640 долларов.", "planted"),
                    Frag(None, "Детализированный чек из ресторана для этой позиции не приложен.", "planted"),
                    "audit",
                ),
            ]
        rj, rt, j1, j2, t1, t2, choice_tgt = specs[variant % len(specs)]
        q_mode = "choice4" if variant % 2 == 0 else "noul_deny"
        return rj, rt, j1, j2, t1, t2, q_mode, (choice_tgt if q_mode == "choice4" else "yes")

    if domain == "bug_triage":
        if lang == "en":
            specs = [
                (
                    [Frag("release_gate_rule", "Defects enabled for all production users that break login immediately block release")],
                    [Frag(None, "Release triage rules mark any defect as a P0 release blocker when it is enabled for production traffic and breaks core user login.")],
                    Frag("rollout_exposure", "enabled_for_100_percent_of_live_production_users", "planted"),
                    Frag("failure_mode", "crashes_every_standard_login_attempt", "planted"),
                    Frag(None, "The affected feature flag is currently turned on for one hundred percent of live production users.", "planted"),
                    Frag(None, "Triggering the code path immediately crashes every standard customer login attempt.", "planted"),
                    "p0_blocker",
                ),
                (
                    [Frag("cache_security_rule", "Shared CDN caching combined with user-specific headers causes cross-account data leaks")],
                    [Frag(None, "Architecture guidelines treat any bug as a P0 blocker when a public shared cache stores responses containing personal account headers.")],
                    Frag("cache_layer_scope", "public_shared_cdn_edge_cache_active", "planted"),
                    Frag("response_payload_content", "embeds_private_user_authorization_cookies", "planted"),
                    Frag(None, "This route is served directly from the public shared CDN edge cache across all tenants.", "planted"),
                    Frag(None, "The cached HTTP response body embeds private user authorization cookies.", "planted"),
                    "p0_blocker",
                ),
                (
                    [Frag("migration_safety_rule", "Destructive table drops without an active backup halt deployment immediately")],
                    [Frag(None, "Database release rules block deployment whenever a migration drops live columns and no verified backup snapshot exists.")],
                    Frag("migration_operation", "irreversible_drop_of_live_orders_table_column", "planted"),
                    Frag("backup_snapshot_available", False, "planted"),
                    Frag(None, "The pending release script executes an irreversible column drop on the live orders table.", "planted"),
                    Frag(None, "No verified database backup snapshot exists to restore the dropped column.", "planted"),
                    "p0_blocker",
                ),
            ]
        else:
            specs = [
                (
                    [Frag("правило_блокировки_релиза", "Дефекты в боевом трафике, ломающие вход пользователей, блокируют релиз как P0")],
                    [Frag(None, "Правила триажа переводят ошибку в блокер P0, если она активна в боевом трафике и ломает базовый вход пользователей.")],
                    Frag("охват_включения", "активировано_для_100_процентов_боевых_пользователей", "planted"),
                    Frag("характер_сбоя", "роняет_каждую_обычную_попытку_входа_в_систему", "planted"),
                    Frag(None, "Затронутый флаг функциональности сейчас включён для ста процентов боевых пользователей.", "planted"),
                    Frag(None, "Исполнение этой ветки кода немедленно роняет каждую стандартную попытку входа в систему.", "planted"),
                    "p0_blocker",
                ),
                (
                    [Frag("правило_кэширования", "Публичный общий кэш в сочетании с персональными заголовками вызывает утечку аккаунтов")],
                    [Frag(None, "Инженерный стандарт относит ошибку к блокеру P0, когда публичный общий кэш сохраняет ответы с приватными данными сессии.")],
                    Frag("область_кэша", "публичный_общий_кэш_cdn_для_всех_клиентов", "planted"),
                    Frag("содержимое_ответа", "включает_приватные_cookie_авторизации_пользователя", "planted"),
                    Frag(None, "Этот маршрут отдаётся через публичный общий кэш CDN сразу для всех клиентов.", "planted"),
                    Frag(None, "Кэшируемый ответ содержит приватные cookie авторизации конкретного пользователя.", "planted"),
                    "p0_blocker",
                ),
                (
                    [Frag("правило_миграций_бд", "Необратимое удаление колонок без резервной копии немедленно останавливает релиз")],
                    [Frag(None, "Регламент баз данных останавливает релиз, если скрипт миграции необратимо удаляет боевые колонки при отсутствии резервной копии.")],
                    Frag("операция_миграции", "необратимое_удаление_колонки_боевой_таблицы_заказов", "planted"),
                    Frag("резервная_копия_подтверждена", False, "planted"),
                    Frag(None, "Релизный скрипт выполняет необратимое удаление колонки в боевой таблице заказов.", "planted"),
                    Frag(None, "Подтверждённая резервная копия базы данных для восстановления отсутствует.", "planted"),
                    "p0_blocker",
                ),
            ]
        rj, rt, j1, j2, t1, t2, choice_tgt = specs[variant % len(specs)]
        q_mode = "choice4" if variant % 2 == 0 else "noul_deny"
        return rj, rt, j1, j2, t1, t2, q_mode, (choice_tgt if q_mode == "choice4" else "yes")

    # shipping_delay AND
    if lang == "en":
        specs = [
            (
                [Frag("cold_stability_rule", "Perishable biologics delayed beyond their 24-hour stability window require immediate crisis escalation")],
                [Frag(None, "Cold-chain protocol mandates immediate crisis escalation whenever perishable medical biologics face a transit delay exceeding twenty-four hours.")],
                Frag("package_contents", "perishable_biologics_24h_thermal_limit", "planted"),
                Frag("confirmed_transit_delay_hours", 72, "planted"),
                Frag(None, "The shipment contains perishable medical biologics limited to twenty-four hours of thermal stability.", "planted"),
                Frag(None, "Carrier dispatch confirmed a severe transit delay of seventy-two hours at the hub.", "planted"),
                "crisis_escalate",
            ),
            (
                [Frag("customs_bond_rule", "Controlled medical devices held at border without import license require crisis team intervention")],
                [Frag(None, "Trade compliance rules trigger immediate crisis escalation when controlled medical equipment is held at customs without a valid import license.")],
                Frag("regulated_cargo_status", "controlled_medical_devices_border_hold", "planted"),
                Frag("import_license_present", False, "planted"),
                Frag(None, "The cargo consists of controlled diagnostic medical devices currently placed on border customs hold.", "planted"),
                Frag(None, "The mandatory national import license is missing from the shipment paperwork.", "planted"),
                "crisis_escalate",
            ),
            (
                [Frag("contract_sla_rule", "Zero-buffer hospital deliveries missing their delivery deadline trigger urgent air rerouting")],
                [Frag(None, "Logistics SLA rules require immediate expedited rerouting when a zero-buffer hospital delivery misses its contracted arrival cutoff.")],
                Frag("recipient_tier", "hospital_zero_buffer_critical_contract", "planted"),
                Frag("missed_arrival_cutoff_hours", 36, "planted"),
                Frag(None, "The consignment is booked under a zero-buffer critical hospital supply contract.", "planted"),
                Frag(None, "Revised routing pushes arrival thirty-six hours past the hard hospital cutoff.", "planted"),
                "reroute_expedite",
            ),
        ]
    else:
        specs = [
            (
                [Frag("правило_термостабильности", "Скоропортящиеся биопрепараты с задержкой свыше 24 часов требуют кризисной эскалации")],
                [Frag(None, "Регламент холодовой цепи требует немедленной кризисной эскалации, если скоропортящиеся биопрепараты задерживаются дольше двадцати четырёх часов.")],
                Frag("содержимое_груза", "скоропортящиеся_биопрепараты_срок_стабильности_24ч", "planted"),
                Frag("подтверждённая_задержка_часов", 72, "planted"),
                Frag(None, "Внутри партии находятся скоропортящиеся медицинские биопрепараты с пределом термостабильности двадцать четыре часа.", "planted"),
                Frag(None, "Перевозчик подтвердил фактическую задержку транзита на семьдесят два часа на сортировочном узле.", "planted"),
                "crisis_escalate",
            ),
            (
                [Frag("правило_таможенной_лицензии", "Регулируемая медтехника на таможенном удержании без лицензии требует кризисной группы")],
                [Frag(None, "Таможенный регламент запускает немедленную кризисную эскалацию, когда регулируемое медоборудование задержано на границе без лицензии на ввоз.")],
                Frag("статус_регулируемого_груза", "контролируемое_медоборудование_на_таможенном_удержании", "planted"),
                Frag("лицензия_на_ввоз_приложена", False, "planted"),
                Frag(None, "Партия содержит контролируемое медицинское диагностическое оборудование, остановленное на границе.", "planted"),
                Frag(None, "Обязательная лицензия на ввоз отсутствует в сопроводительном пакете документов.", "planted"),
                "crisis_escalate",
            ),
            (
                [Frag("правило_критического_sla", "Поставки в клинику без буфера времени при срыве срока требуют срочного перенаправления")],
                [Frag(None, "Правила SLA требуют срочного перенаправления маршрута, если поставка в клинику без временного буфера срывает контрактный срок.")],
                Frag("категория_получателя", "критический_контракт_клиники_без_буфера_времени", "planted"),
                Frag("превышение_крайнего_срока_часов", 36, "planted"),
                Frag(None, "Отправление идёт по критическому контракту клиники без допустимого временного буфера.", "planted"),
                Frag(None, "Обновлённый график сдвигает прибытие на тридцать шесть часов позже жёсткого крайнего срока.", "planted"),
                "reroute_expedite",
            ),
        ]
    rj, rt, j1, j2, t1, t2, choice_tgt = specs[variant % len(specs)]
    q_mode = "choice4" if variant % 2 == 0 else "noul_deny"
    return rj, rt, j1, j2, t1, t2, q_mode, (choice_tgt if q_mode == "choice4" else "yes")


# ---------------------------------------------------------------------------
# T7 long-input realistic neutral background generator (24-36 fragments, 6-8 groups)
# ---------------------------------------------------------------------------

def _t7_long_groups_spec(
    domain: str,
    lang: str,
    ent: dict[str, str],
    case_idx: int,
    n_groups: int,
    frags_per_group: int,
    rng: random.Random,
) -> list[tuple[str, list[Frag]]]:
    """Generate `n_groups` (6..8) rich, varied, neutral background groups x `frags_per_group` (4..5)
    long single-sentence leaves (~225-270 chars EN / ~175-215 chars RU) so total length lands
    cleanly inside ~1,500-2,500 tokens without triggering unintended B2 sub-splitting in pure JSON."""
    ref = f"EVL-L{case_idx + 1:02d}{rng.randint(10, 99)}"
    day = 3 + (case_idx % 22)
    month_en = ("October", "November", "September", "August")[case_idx % 4]
    month_ru = ("октября", "ноября", "сентября", "августа")[case_idx % 4]
    chk = f"{rng.randrange(16**8):08x}"
    hour = 9 + (case_idx % 8)

    if domain == "it_access_request":
        if lang == "en":
            raw_groups = [
                ("requester_profile", [
                    ("directory_record", f"Employee {ent['person']} holds a full-time engineering role inside {ent['team']} based at the {ent['office']} campus and has completed annual privacy and workspace security refreshers without any overdue compliance items."),
                    ("reporting_chain", f"Human resources directory records confirm that {ent['person']} reports through the standard regional engineering management chain with active badge access and verified payroll alignment for the current quarter."),
                    ("prior_access_track", f"Historical entitlement logs across the past twelve months show routine read-only requests on staging tools for {ent['system']} that were closed promptly on schedule with zero expired token incidents."),
                    ("device_posture", f"The managed workstation assigned to {ent['person']} passed endpoint encryption checks on {month_en} {day} with current operating system patches, active hardware firewall rules, and verified disk health."),
                    ("training_ledger", f"Internal learning records confirm completion of the quarterly least-privilege workshop and role-based access handbook acknowledgement for all members of {ent['team']} ahead of the autumn audit cycle."),
                ]),
                ("target_infrastructure", [
                    ("service_topology", f"The target staging cluster for {ent['system']} operates in an isolated internal network segment serving synthetic test fixtures and non-customer replay traffic across three regional availability zones."),
                    ("permission_catalog", f"Standard read-only diagnostic permissions expose metrics dashboards, query execution plans, and non-sensitive operational counters without allowing write operations, schema edits, or credential downloads."),
                    ("capacity_status", f"Cluster health telemetry for {ent['system']} shows steady utilization around forty-two percent memory and thirty-one percent processor load with automated nightly snapshots completing cleanly."),
                    ("network_isolation", f"Outbound routing policies prevent direct internet egress from the {ent['system']} staging subnet and route every administrative lookup through the authenticated internal proxy appliance."),
                    ("maintenance_notes", f"Recent platform engineering notes indicate no ongoing hardware swaps or storage migrations scheduled on the {ent['system']} staging nodes during the requested inspection window."),
                ]),
                ("approval_workflow", [
                    ("manager_review", f"The direct team manager for {ent['team']} reviewed ticket {ref} on {month_en} {day} and confirmed that the diagnostic review aligns with planned quarterly reliability deliverables."),
                    ("ticket_linkage", f"Work tracking links ticket {ref} to an ordinary scheduled backlog maintenance item describing routine index profiling and latency histogram inspection on the staging environment."),
                    ("expiry_automation", f"Identity lifecycle automation is configured to revoke temporary diagnostic entitlements automatically upon timer completion without requiring manual follow-up from the support desk."),
                    ("notification_route", f"Standard workflow hooks deliver confirmation summaries to the {ent['team']} audit archive and to the requester workspace inbox whenever temporary role bindings expire."),
                    ("change_calendar", f"The shared operations calendar for {ent['office']} lists normal weekday engineering activity with no conflicting release freezes or emergency drill restrictions on staging clusters."),
                ]),
                ("security_posture", [
                    ("mfa_verification", f"Hardware multi-factor authentication key attestation succeeded during portal sign-in on {month_en} {day} at {hour}:15 UTC using a company-issued security key registered to {ent['person']}."),
                    ("session_controls", f"All diagnostic shell sessions initiated through the internal bastion record command timestamps and standard read query metadata inside the centralized write-once archive."),
                    ("endpoint_network", f"Connection metadata shows the request originated from the corporate managed virtual private network gateway associated with the {ent['office']} office IP range."),
                    ("anomaly_baseline", f"Behavioral baseline scoring over the previous ninety days detected normal weekday sign-in hours, expected geographic consistency, and zero unusual token refresh patterns."),
                    ("policy_alignment", f"Routine policy pre-checks verified that requesting temporary read-only access to staging diagnostics falls within standard self-service engineering guidelines."),
                ]),
                ("operational_context", [
                    ("project_background", f"During the current sprint, engineers in {ent['team']} are benchmarking query cache efficiency across {ent['system']} staging instances to prepare capacity estimates for next quarter."),
                    ("data_classification", f"The datasets stored inside the {ent['system']} staging environment consist exclusively of anonymized synthetic benchmarks generated by internal test harnesses."),
                    ("support_handoff", f"Should any staging configuration questions arise during inspection, the regional platform desk in {ent['office']} maintains standard daytime office hours for routine assistance."),
                    ("audit_sampling", f"Quarterly internal audit sampling randomly inspects five percent of completed staging diagnostic requests to verify automatic expiry timers function as documented."),
                    ("documentation_link", f"Runbook notes attached to the team wiki outline exact read-only diagnostic commands recommended for profiling {ent['system']} query latency safely."),
                ]),
                ("session_audit_history", [
                    ("recent_sessions", f"Previous access grants issued to {ent['person']} over the past two quarters averaged six hours in duration and concluded cleanly with zero policy exceptions logged."),
                    ("revocation_logs", f"Automated identity reconciliation verified that all prior temporary role assignments for members of {ent['team']} were stripped within two minutes of expiration."),
                    ("review_cadence", f"Department entitlement reviews completed earlier in {month_en} confirmed accurate role memberships across all standard staging groups managed by {ent['team']}."),
                    ("alert_archive", f"No unauthorized privilege escalation alerts or failed bastion authentication bursts have been recorded against this employee profile during the active calendar year."),
                    ("compliance_signoff", f"Periodic access hygiene reports categorize the {ent['team']} staging workspace as fully compliant with standard internal control checklists."),
                ]),
                ("schedule_notes", [
                    ("shift_overlap", f"Requested inspection hours overlap directly with regular daytime engineering coverage in {ent['office']} so peers can review staging telemetry outputs collaboratively."),
                    ("release_window", f"Upcoming scheduled product deployments target separate services and do not share deployment pipelines or databases with the {ent['system']} staging cluster."),
                    ("backup_cadence", f"Nightly snapshot schedules finish four hours prior to the requested inspection window, avoiding any contention with read-only diagnostic profiling queries."),
                    ("monitoring_feed", f"Standard observability dashboards remain green across all staging partitions with predictable response times and healthy replica lag."),
                    ("handoff_summary", f"Once profiling concludes, the requester plans to attach aggregated latency tables to the sprint planning document for team discussion."),
                ]),
                ("portal_metadata", [
                    ("record_uid", f"Portal screen identifier EVL-T7-{case_idx + 1:02d}91 tracks layout caching only and carries no domain approval or policy semantics whatsoever.", "inert"),
                    ("payload_hash", f"Rendering engine checksum {chk} verifies clean browser transmission of this view template without altering any underlying request details.", "inert"),
                    ("date_display_format", "Interface formatting preferences display calendar labels in standard YYYY-MM-DD notation for consistent visual alignment across monitors.", "inert"),
                    ("active_tab_title", "Browser navigation header labels this page Overview and applies the default daylight visual theme with two-hundred-pixel columns.", "inert"),
                    ("form_footer_note", "Standard internal workspace footer confirms normal desktop print layout compatibility across supported corporate browsers.", "inert"),
                ]),
            ]
        else:
            raw_groups = [
                ("профиль_заявителя", [
                    ("карточка_каталога", f"Сотрудник {ent['person']} работает на полной ставке в подразделении {ent['team']} в городе {ent['office']} и своевременно {_ru_g(ent['person'], 'прошёл', 'прошла')} ежегодный инструктаж по информационной безопасности без просроченных задач."),
                    ("подчинённость", f"Кадровый справочник подтверждает стандартную линейную подчинённость сотрудника {_ru_gen(ent['person'])} в региональном инженерном отделе с активным пропуском и корректным учётом в текущем квартале."),
                    ("история_заявок", f"Журнал выданных прав за последние двенадцать месяцев содержит только штатные запросы на чтение тестового стенда {ent['system']}, которые закрывались строго по расписанию без единого нарушения."),
                    ("состояние_устройства", f"Корпоративный ноутбук сотрудника {_ru_gen(ent['person'])} успешно прошёл проверку шифрования диска {day} {month_ru} с актуальными обновлениями системы и включённым межсетевым экраном."),
                    ("журнал_обучения", f"Внутренний портал обучения фиксирует успешное прохождение квартального курса по принципу минимальных привилегий всеми инженерами подразделения {ent['team']}."),
                ]),
                ("целевая_инфраструктура", [
                    ("топология_сервиса", f"Тестовый стенд сервиса {ent['system']} размещён в изолированном внутреннем сегменте сети и обрабатывает исключительно синтетические наборы данных без клиентской информации."),
                    ("каталог_прав", f"Стандартные права на чтение диагностики открывают графики метрик и планы выполнения запросов без возможности записи данных, изменения схем или выгрузки ключей."),
                    ("состояние_ресурсов", f"Телеметрия стенда {ent['system']} показывает стабильную нагрузку около сорока процентов по памяти и тридцати процентов по процессору с успешными ночными резервными копиями."),
                    ("сетевая_изоляция", f"Правила маршрутизации исключают прямой выход тестового сегмента {ent['system']} во внешнюю сеть и направляют все запросы через внутренний прокси-шлюз."),
                    ("журнал_обслуживания", f"Платформенная команда не планирует замену оборудования или миграцию хранилищ на узлах тестового стенда {ent['system']} в течение выбранного рабочего окна."),
                ]),
                ("маршрут_согласования", [
                    ("решение_руководителя", f"Руководитель подразделения {ent['team']} рассмотрел заявку {ref} {day} {month_ru} и подтвердил соответствие диагностической задачи плановым целям квартального спринта."),
                    ("привязка_задачи", f"Трекер задач связывает заявку {ref} с плановой инженерной задачей по профилированию индексов и анализу гистограмм задержек на тестовом стенде."),
                    ("автоотзыв_прав", f"Система управления доступом настроена на автоматический отзыв временных диагностических прав сразу по истечении таймера без участия службы поддержки."),
                    ("уведомления", f"Стандартные правила оповещения отправляют сводку о завершении сессии в архив аудита команды {ent['team']} и в рабочую почту инициатора заявки."),
                    ("календарь_работ", f"Общий операционный календарь офиса в городе {ent['office']} отражает обычный рабочий режим без заморозки изменений на тестовых стендах."),
                ]),
                ("профиль_безопасности", [
                    ("проверка_mfa", f"Аппаратная двухфакторная аутентификация успешно подтверждена при входе на портал {day} {month_ru} в {hour}:15 UTC с использованием корпоративного ключа сотрудника {_ru_gen(ent['person'])}."),
                    ("контроль_сессий", f"Все диагностические сессии через внутренний шлюз автоматически сохраняют отметки времени команд и метаданные запросов чтения в защищённом архиве."),
                    ("сетевой_адрес", f"Журнал подключений подтверждает отправку заявки через корпоративный шлюз защищённой частной сети офиса в городе {ent['office']}."),
                    ("поведенческий_фон", f"Оценка поведения учётной записи за последние девяносто дней показывает обычные рабочие часы, стабильную географию и отсутствие подозрительных обновлений токенов."),
                    ("соответствие_политике", f"Предварительная проверка подтверждает, что временное чтение диагностики на тестовом стенде полностью укладывается в стандартные инженерные правила."),
                ]),
                ("операционный_контекст", [
                    ("цель_работы", f"В текущем спринте инженеры команды {ent['team']} измеряют эффективность кэша запросов на стенде {ent['system']} для планирования мощностей на следующий квартал."),
                    ("класс_данных", f"Таблицы на тестовом стенде {ent['system']} заполнены исключительно обезличенными синтетическими данными, созданными внутренним генератором нагрузок."),
                    ("поддержка_команды", f"При возникновении вопросов по конфигурации стенда региональная дежурная группа в городе {ent['office']} работает в обычном дневном режиме."),
                    ("выборочный_аудит", f"Ежеквартальный внутренний аудит выборочно проверяет пять процентов завершённых заявок на тестовый доступ для контроля своевременного отзыва прав."),
                    ("документация", f"Внутренняя инструкция на портале команды содержит утверждённый список безопасных диагностических команд для анализа задержек {ent['system']}."),
                ]),
                ("история_аудита_сессий", [
                    ("предыдущие_сессии", f"Выданные сотруднику {_ru_dat(ent['person'])} за последние два квартала временные права длились в среднем шесть часов и завершались штатно без единого замечания аудита."),
                    ("журнал_отзывов", f"Автоматическая сверка ролей подтвердила, что все прежние временные назначения для сотрудников {ent['team']} отзывались в течение двух минут после срока."),
                    ("пересмотр_ролей", f"Плановый пересмотр прав доступа в {month_ru} подтвердил актуальность состава всех стандартных тестовых групп подразделения {ent['team']}."),
                    ("архив_оповещений", f"В течение текущего календарного года по профилю сотрудника не фиксировалось попыток повышения привилегий или серий неудачных входов."),
                    ("итог_гигиены", f"Регулярный отчёт по гигиене доступов относит тестовое пространство команды {ent['team']} к полностью соответствующим внутренним стандартам."),
                ]),
                ("плановый_график", [
                    ("пересечение_смен", f"Запрошенные часы диагностики совпадают с обычным дневным графиком инженеров в городе {ent['office']}, что позволяет совместно проверить собранные метрики."),
                    ("окно_релизов", f"Ближайшие продуктовые релизы относятся к другим сервисам и не используют общие конвейеры развёртывания с тестовым стендом {ent['system']}."),
                    ("расписание_копий", f"Ночное резервное копирование завершается за четыре часа до начала диагностики и не создаёт дополнительной нагрузки на запросы чтения."),
                    ("лента_мониторинга", f"Основные панели наблюдаемости остаются в зелёной зоне на всех разделах стенда со стабильным временем отклика и низкой задержкой репликации."),
                    ("передача_итогов", f"После завершения профилирования заявитель приложит сводные таблицы задержек к документу планирования следующего спринта."),
                ]),
                ("метаданные_портала", [
                    ("идентификатор_записи", f"Экранный код карточки EVL-T7-{case_idx + 1:02d}91 используется только для кэширования интерфейса и не влияет на решение по заявке.", "inert"),
                    ("контрольный_хэш", f"Контрольный хэш отрисовки {chk} подтверждает корректную передачу шаблона страницы в браузер без изменения содержания заявки.", "inert"),
                    ("формат_даты_экрана", "Настройки экрана отображают календарные даты в едином формате ГГГГ-ММ-ДД ради аккуратного выравнивания таблиц.", "inert"),
                    ("название_активной_вкладки", "Заголовок активной вкладки браузера задан как Обзор со светлой базовой темой и шириной колонок двести пикселей.", "inert"),
                    ("шаблонный_колонтитул", "Стандартный колонтитул рабочего пространства подтверждает совместимость печатного предпросмотра в настольном браузере.", "inert"),
                ]),
            ]
    elif domain == "expense_reimbursement":
        if lang == "en":
            raw_groups = [
                ("traveler_profile", [
                    ("employee_record", f"Employee {ent['person']} is a full-time specialist in {ent['team']} stationed at the {ent['office']} hub with an active corporate travel card and clean expense history over the past year."),
                    ("cost_center_link", f"Payroll mapping assigns all business travel claims from {ent['person']} to the approved quarterly client engagement budget maintained by {ent['team']}."),
                    ("prior_claims", f"Review of the last six reimbursement filings submitted by {ent['person']} shows complete itemized receipts, accurate currency totals, and zero policy adjustment notes."),
                    ("manager_approval", f"The direct department manager approved travel authorization {ref} five days before departure after verifying client meeting calendars in {ent['dest']}."),
                    ("settlement_account", f"Direct deposit verification confirms that reimbursement payouts route exclusively to the primary corporate payroll account linked to {ent['person']}."),
                ]),
                ("itinerary_summary", [
                    ("trip_dates", f"The two-day business visit to {ent['dest']} started on {month_en} {day} and concluded the following evening with return economy rail transit booked through the company portal."),
                    ("meeting_schedule", f"Calendar entries attached to report {ref} document three client architecture workshops and one partner onboarding session held at the {ent['dest']} conference room."),
                    ("booking_channel", f"All transportation segments were booked fourteen days in advance through the approved internal travel agency using standard flexible economy fares."),
                    ("ground_transit", f"Local transit entries consist of standard airport rail passes and two modest commuter rides between the railway terminal and the client office building."),
                    ("mileage_check", f"No personal vehicle mileage, rental car upgrades, or extended weekend layovers appear anywhere on the travel itinerary for {ref}."),
                ]),
                ("lodging_and_meals", [
                    ("hotel_summary", f"Overnight lodging covered one night at a standard corporate-rate business hotel near the {ent['dest']} rail station totaling one hundred eighty-five dollars including local occupancy taxes."),
                    ("meal_entries", f"Working meal claims total ninety-two dollars across two lunches and one evening dinner, comfortably below the regional daily per-diem meal allowance."),
                    ("room_extras", f"The itemized hotel folio lists room tariff and municipal tax only, confirming zero minibar charges, pay-per-view fees, or spa additions."),
                    ("gratuity_check", f"Recorded restaurant gratuities stay within the standard fifteen-percent company guideline and match the printed payment slips."),
                    ("currency_rate", f"Automated bank feed reconciliation verified that foreign exchange conversion rates match the exact interbank settlement date printed on the statement."),
                ]),
                ("receipt_verification", [
                    ("scan_legibility", f"Every uploaded invoice scan in report {ref} passed automated optical verification with legible merchant names, tax numbers, timestamps, and itemized line totals."),
                    ("card_matching", f"Corporate card feed synchronization matched each submitted receipt date and merchant descriptor against settled bank transactions without discrepancy."),
                    ("tax_breakdown", f"Value-added tax breakdowns on hotel and rail receipts satisfy regional accounting reclaim rules required by the finance operations team."),
                    ("attachment_count", f"Five supporting PDF receipts are bundled cleanly inside report {ref}, giving one-to-one coverage for every claimed expense line item."),
                    ("signature_status", f"Digital employee attestation confirming solely business-related expenditures was signed on {month_en} {day} at {hour}:20 UTC."),
                ]),
                ("department_budget", [
                    ("quarterly_allocation", f"The {ent['team']} quarterly travel budget currently sits at fifty-eight percent utilization, leaving comfortable headroom for routine client travel."),
                    ("project_code", f"Expense lines map cleanly to active billable client engagement code PRJ-{case_idx + 410} confirmed in the finance general ledger."),
                    ("variance_check", f"Actual total spending for trip {ref} came in fourteen percent under the initial pre-trip cost estimate approved by management."),
                    ("approval_threshold", f"Routine business trip totals within this range fall well below the department automatic approval ceiling for standard travel reimbursements."),
                    ("accounting_period", f"All transaction dates fall squarely inside the open monthly accounting close window with no retroactive prior-year adjustments."),
                ]),
                ("policy_compliance", [
                    ("airfare_rule", f"Standard policy check confirmed economy class transit usage throughout the entire trip with advance booking savings recorded."),
                    ("alcohol_check", f"Line-item text inspection found standard food and non-alcoholic beverages only across all restaurant receipts included in {ref}."),
                    ("duplicate_scan", f"Routine ledger comparison against recent reports for {ent['team']} showed distinct merchant dates and unique receipt numbers on standard items."),
                    ("delegation_check", f"No third-party attendee entertainment expenses or external gift entries were included in the standard business travel submission."),
                    ("audit_readiness", f"Supporting documentation completeness meets internal accounting standards for streamlined payout processing."),
                ]),
                ("workflow_timeline", [
                    ("submission_pace", f"Report {ref} was filed three business days after trip completion, well inside the thirty-day timely filing policy."),
                    ("manager_timestamp", f"Supervisor review completed within four hours of submission without requesting line-item edits or clarifications."),
                    ("queue_position", f"The finance processing queue shows normal batch volume for {month_en} with standard two-day electronic disbursement turnaround."),
                    ("notification_prefs", f"Automated remittance notices will confirm bank transfer reference numbers once finance clears the batch."),
                    ("archive_retention", f"Verified receipt images are mirrored to the seven-year statutory accounting archive upon payout completion."),
                ]),
                ("submission_metadata", [
                    ("record_uid", f"Portal screen identifier EVL-T7-{case_idx + 1:02d}92 tracks view caching only and carries no accounting or reimbursement meaning.", "inert"),
                    ("payload_hash", f"View rendering checksum {chk} validates browser transfer integrity without affecting any claimed amounts or policy checks.", "inert"),
                    ("date_display_format", "Display preferences render calendar fields in YYYY-MM-DD notation strictly for visual consistency on desktop screens.", "inert"),
                    ("active_tab_title", "Active browser tab label reads Summary View using the paper-white interface theme and two-hundred-pixel table columns.", "inert"),
                    ("form_footer_note", "Workspace footer indicates standard read-only print preview formatting compatible with corporate desktop browsers.", "inert"),
                ]),
            ]
        else:
            raw_groups = [
                ("профиль_сотрудника", [
                    ("запись_штата", f"Сотрудник {ent['person']} работает на постоянной ставке в подразделении {ent['team']} в городе {ent['office']} и имеет безупречную историю авансовых отчётов за последний год."),
                    ("центр_затрат", f"Учётная система относит все командировочные расходы сотрудника {_ru_gen(ent['person'])} на утверждённый квартальный бюджет клиентских поездок отдела {ent['team']}."),
                    ("история_отчётов", f"Проверка шести последних отчётов сотрудника {_ru_gen(ent['person'])} показывает полный комплект детализированных чеков, точные суммы и отсутствие корректировок бухгалтерии."),
                    ("предварительное_согласование", f"Непосредственный руководитель утвердил заявку на командировку {ref} за пять дней до выезда после сверки расписания клиентских встреч в городе {ent['dest']}."),
                    ("счёт_выплаты", f"Проверка реквизитов подтверждает, что возмещение направляется строго на основной зарплатный счёт сотрудника {_ru_gen(ent['person'])} в корпоративном банке."),
                ]),
                ("маршрут_поездки", [
                    ("даты_командировки", f"Двухдневная деловая поездка в город {ent['dest']} началась {day} {month_ru} и завершилась на следующий вечер возвращением поездом эконом-класса."),
                    ("график_встреч", f"Приложенная выписка из календаря к отчёту {ref} подтверждает три рабочих совещания с клиентом и одну установочную встречу в офисе города {ent['dest']}."),
                    ("канал_бронирования", f"Все билеты были оформлены за четырнадцать дней до выезда через утверждённый корпоративный портал по стандартному гибкому тарифу."),
                    ("городской_транспорт", f"Местные транспортные расходы состоят из стандартного билета на аэроэкспресс и двух обычных поездок между вокзалом и клиентским офисом."),
                    ("проверка_отклонений", f"В маршруте командировки {ref} отсутствуют личные задержки на выходные, аренда премиальных автомобилей и незапланированные перелёты."),
                ]),
                ("проживание_и_питание", [
                    ("сводка_гостиницы", f"Проживание включает одну ночь в стандартной деловой гостинице по корпоративному тарифу возле вокзала города {ent['dest']} на сумму сто восемьдесят пять долларов."),
                    ("статьи_питания", f"Расходы на рабочее питание составляют девяносто два доллара за два обеда и один ужин, что существенно ниже суточного лимита региона."),
                    ("допуслуги_отеля", f"Детализированный счёт гостиницы содержит только тариф номера и городской сбор, без мини-бара, платного телевидения и спа-услуг."),
                    ("проверка_чаевых", f"Указанные чаевые в ресторанах не превышают стандартных десяти процентов и полностью совпадают с платёжными слипами."),
                    ("курс_валюты", f"Автоматическая сверка банковской выписки подтвердила точное соответствие курса конвертации дате расчёта по карте."),
                ]),
                ("проверка_чеков", [
                    ("читаемость_сканов", f"Все загруженные копии чеков в отчёте {ref} прошли оптическую проверку с чёткими названиями организаций, налоговыми реквизитами и суммами."),
                    ("сверка_карты", f"Синхронизация с банковской лентой сопоставила даты и суммы каждого чека с проведёнными транзакциями без единого расхождения."),
                    ("выделение_налогов", f"Разбивка налоговых сумм на счетах за гостиницу и транспорт соответствует требованиям бухгалтерского учёта компании."),
                    ("комплектность", f"К отчёту {ref} прикреплены пять отдельных PDF-чеков, полностью покрывающих каждую заявленную строку расходов."),
                    ("подпись_сотрудника", f"Электронное подтверждение делового характера расходов подписано сотрудником {day} {month_ru} в {hour}:20 UTC."),
                ]),
                ("бюджет_отдела", [
                    ("квартальный_лимит", f"Квартальный бюджет командировок подразделения {ent['team']} освоен на пятьдесят восемь процентов, что оставляет достаточный резерв."),
                    ("код_проекта", f"Статьи отчёта привязаны к активному клиентскому проекту PRJ-{case_idx + 410}, открытому в главной бухгалтерской книге."),
                    ("сравнение_со_сметой", f"Фактические расходы по поездке {ref} оказались на четырнадцать процентов ниже предварительной сметы, утверждённой руководителем."),
                    ("порог_одобрения", f"Итоговая сумма стандартной поездки уверенно укладывается в рамки автоматического лимита отдела."),
                    ("учётный_период", f"Все операции совершены в пределах текущего открытого отчётного месяца без корректировок прошлых периодов."),
                ]),
                ("соответствие_политике", [
                    ("правило_билетов", f"Базовая проверка подтвердила использование эконом-класса на всём маршруте и экономию за счёт заблаговременного бронирования."),
                    ("состав_питания", f"Текстовый разбор ресторанных чеков в отчёте {ref} зафиксировал только обычные блюда и безалкогольные напитки."),
                    ("проверка_повторов", f"Базовая сверка с недавними отчётами подразделения {ent['team']} показала уникальные даты и номера стандартных квитанций."),
                    ("представительские", f"В стандартный отчёт о поездке не включены подарки внешним лицам или развлекательные мероприятия."),
                    ("готовность_к_выплате", f"Полнота сопроводительных документов соответствует внутреннему регламенту ускоренной обработки."),
                ]),
                ("хронология_обработки", [
                    ("срок_подачи", f"Отчёт {ref} направлен через три рабочих дня после возвращения при допустимом регламентном сроке в тридцать дней."),
                    ("скорость_визирования", f"Руководитель согласовал отчёт через четыре часа после отправки без запросов на исправление позиций."),
                    ("очередь_бухгалтерии", f"Очередь финансовой обработки в {month_ru} находится в штатной загрузке со стандартным сроком перечисления два дня."),
                    ("уведомление_банка", f"Автоматическое уведомление пришлёт номер платёжного поручения сразу после закрытия банковского пакета."),
                    ("архив_хранения", f"Проверенные изображения чеков копируются в обязательный архив бухгалтерского хранения после завершения выплаты."),
                ]),
                ("метаданные_отправки", [
                    ("идентификатор_записи", f"Экранный код карточки EVL-T7-{case_idx + 1:02d}92 служит только для кэширования вида и не влияет на финансовое решение.", "inert"),
                    ("контрольный_хэш", f"Контрольный хэш отрисовки {chk} подтверждает целостность шаблона страницы и не меняет заявленные суммы.", "inert"),
                    ("формат_даты_экрана", "Настройки экрана отображают даты в формате ГГГГ-ММ-ДД исключительно для единообразной вёрстки столбцов.", "inert"),
                    ("название_активной_вкладки", "Активная вкладка браузера называется Сводка со светлой темой интерфейса и шириной колонок двести пикселей.", "inert"),
                    ("шаблонный_колонтитул", "Нижний колонтитул указывает на стандартную настольную печатную форму без влияния на статус отчёта.", "inert"),
                ]),
            ]
    elif domain == "bug_triage":
        if lang == "en":
            raw_groups = [
                ("reporter_context", [
                    ("author_details", f"Engineer {ent['person']} from {ent['team']} in {ent['office']} filed triage ticket {ref} during scheduled exploratory testing on the {ent['system']} preview branch."),
                    ("repro_steps", f"The ticket provides clear numbered reproduction steps starting from a fresh browser session using a standard test fixture account inside {ent['system']}."),
                    ("frequency_note", f"Quality assurance verified the visual quirk consistently on narrow laptop viewports while standard widescreen monitors display the layout cleanly."),
                    ("user_workaround", f"Affected preview testers confirmed that widening the browser pane or collapsing the navigation drawer restores normal alignment immediately."),
                    ("duplicate_check", f"Issue tracker search confirmed no existing open duplicates in the {ent['system']} backlog covering this exact visual layout rule."),
                ]),
                ("reproduction_environment", [
                    ("build_metadata", f"Observations were captured on preview build 2026-10-{day:02d} running inside the isolated staging cluster deployed for {ent['team']} validation."),
                    ("browser_matrix", f"Cross-browser verification tested Chromium, Firefox, and Safari desktop clients at standard scaling settings with identical non-blocking visual output."),
                    ("hardware_specs", f"All reproduction attempts ran on managed corporate laptops using default operating system fonts and standard zoom ratios."),
                    ("feature_flags", f"Only routine non-critical interface layout flags were active in the preview profile used during testing of {ent['system']}."),
                    ("network_profile", f"Simulated standard broadband latency produced clean API responses with zero failed network fetches or malformed payloads."),
                ]),
                ("telemetry_snapshot", [
                    ("error_rates", f"Centralized service metrics for {ent['system']} show steady zero-percent server error rates across all regional gateways over the past forty-eight hours."),
                    ("latency_curves", f"Request latency percentiles remain well inside normal operational targets with ninety-fifth percentile responses hovering near sixty milliseconds."),
                    ("resource_health", f"Memory allocation, garbage collection pauses, and connection pool saturation show completely flat nominal trends across worker pods."),
                    ("crash_reports", f"Automated crash aggregation registered zero unhandled exceptions, segmentation faults, or client runtime crashes tied to ticket {ref}."),
                    ("log_sampling", f"Structured log inspection across staging containers returned clean informational traces with no warning bursts or retry storms."),
                ]),
                ("recent_deployments", [
                    ("commit_history", f"The latest styling patch merged on {month_en} {day} updated secondary icon padding values across the {ent['system']} settings dialog."),
                    ("ci_pipeline", f"All four hundred twenty unit tests, visual contract assertions, and end-to-end smoke suites passed cleanly on the release candidate branch."),
                    ("canary_metrics", f"Canary nodes serving five percent of internal preview traffic exhibit normal throughput and unchanged database query patterns."),
                    ("rollback_readiness", f"Standard deployment scripts maintain an instant one-click rollback artifact if engineering ever decides to revert the styling commit."),
                    ("dependency_audit", f"Third-party package lockfiles remained unchanged in this cycle with zero upstream security advisories affecting {ent['system']}."),
                ]),
                ("affected_workflows", [
                    ("core_paths", f"Primary business workflows inside {ent['system']} including record creation, search filtering, and report export operate with complete accuracy."),
                    ("data_persistence", f"Database write verification confirmed that every form submission persists exact field values without truncation, encoding drift, or silent drops."),
                    ("permissions_check", f"Role-based authorization gates continue enforcing strict tenant isolation across all endpoints exposed by {ent['system']}."),
                    ("accessibility_note", f"Keyboard tab navigation and screen reader labels remain intact even when the secondary tooltip shifts slightly to the left."),
                    ("mobile_status", f"Responsive mobile layouts render via a separate stylesheet and show zero visual overlap on tested handset screens."),
                ]),
                ("customer_communications", [
                    ("support_volume", f"Customer support channels received zero external complaints or escalated tickets regarding the minor alignment quirk in {ent['system']}."),
                    ("account_notes", f"Enterprise account managers reported normal customer onboarding progress with no release blockers raised ahead of next week."),
                    ("status_page", f"Public service health indicators remain fully operational across all regions with one hundred percent measured uptime this week."),
                    ("release_notes", f"Product managers scheduled routine styling polish items for regular backlog prioritization after the upcoming feature milestone."),
                    ("partner_sync", f"External integration partners completed automated schema compatibility verification against the staging endpoints without issues."),
                ]),
                ("engineering_capacity", [
                    ("sprint_load", f"The {ent['team']} frontend rotation currently maintains normal sprint velocity with dedicated polish capacity reserved for next week."),
                    ("code_ownership", f"Clear component ownership maps the stylesheet module directly to two engineers stationed in the {ent['office']} development office."),
                    ("test_coverage", f"Adding a targeted viewport regression snapshot requires roughly twenty lines of test code once prioritized into a normal sprint."),
                    ("review_queue", f"Peer code review turnaround inside {ent['team']} currently averages three business hours for minor interface refinements."),
                    ("documentation_sync", f"Component design guidelines already document expected tooltip margins for compact screen widths."),
                ]),
                ("tracker_metadata", [
                    ("record_uid", f"Tracker screen identifier EVL-T7-{case_idx + 1:02d}93 is an internal UI handle only and has zero impact on defect severity.", "inert"),
                    ("payload_hash", f"Page payload checksum {chk} confirms clean serialization of this triage card without modifying bug attributes.", "inert"),
                    ("date_display_format", "Calendar widgets render dates in YYYY-MM-DD format strictly for consistent visual table alignment.", "inert"),
                    ("active_tab_title", "Active browser tab displays Record Details under the daylight interface theme with two-hundred-pixel columns.", "inert"),
                    ("form_footer_note", "Internal tracker footer notes standard read-only desktop layout formatting for routine printing.", "inert"),
                ]),
            ]
        else:
            raw_groups = [
                ("контекст_автора", [
                    ("данные_автора", f"Инженер {ent['person']} из команды {ent['team']} в городе {ent['office']} {_ru_g(ent['person'], 'завёл', 'завела')} тикет триажа {ref} во время плановой проверки тестовой ветки {ent['system']}."),
                    ("шаги_воспроизведения", f"В тикете приведены чёткие пошаговые действия из чистой сессии браузера с использованием стандартного тестового аккаунта модуля {ent['system']}."),
                    ("частота_проявления", f"Инженеры качества стабильно воспроизводят мелкое смещение на узких экранах ноутбуков, тогда как на обычных мониторах вёрстка отображается ровно."),
                    ("обходной_путь", f"Тестировщики подтвердили, что расширение окна браузера или сворачивание бокового меню мгновенно возвращает ровное выравнивание элемента."),
                    ("проверка_дублей", f"Поиск по трекеру подтвердил отсутствие открытых дубликатов по этому косметическому правилу вёрстки в бэклоге {ent['system']}."),
                ]),
                ("среда_воспроизведения", [
                    ("сведения_сборки", f"Наблюдения собраны на превью-сборке 2026-10-{day:02d}, развёрнутой в изолированном тестовом кластере команды {ent['team']}."),
                    ("матрица_браузеров", f"Кросс-браузерная проверка охватила настольные клиенты Chromium, Firefox и Safari со стандартным масштабом и одинаковым неблокирующим видом."),
                    ("параметры_оборудования", f"Все попытки воспроизведения проводились на корпоративных ноутбуках со стандартными системными шрифтами и базовым масштабированием."),
                    ("флаги_функций", f"В тестовом профиле модуля {ent['system']} были активны только обычные некритичные флаги оформления интерфейса."),
                    ("сетевой_профиль", f"При обычной ширине канала все запросы API завершаются успешно без обрывов соединения и повреждённых ответов."),
                ]),
                ("снимок_телеметрии", [
                    ("уровень_ошибок", f"Централизованные метрики сервиса {ent['system']} показывают стабильный нулевой процент серверных ошибок на всех шлюзах за последние двое суток."),
                    ("кривые_задержек", f"Перцентили времени отклика уверенно держатся в целевых границах со средним девяносто пятым перцентилем около шестидесяти миллисекунд."),
                    ("ресурсы_узлов", f"Потребление памяти, паузы сборщика мусора и загрузка пула соединений остаются абсолютно ровными на всех рабочих узлах."),
                    ("отчёты_падений", f"Агрегатор сбоев не зафиксировал ни одного необработанного исключения или аварийного завершения клиента по тикету {ref}."),
                    ("выборка_логов", f"Структурированные журналы тестовых контейнеров содержат только обычные информационные записи без всплесков предупреждений."),
                ]),
                ("недавние_релизы", [
                    ("история_правок", f"Последняя стилевая правка от {day} {month_ru} обновила внутренние отступы второстепенных иконок в окне настроек {ent['system']}."),
                    ("конвейер_тестов", f"Все четыреста двадцать модульных тестов, проверок контрактов и сквозных дымовых тестов успешно прошли на релизной ветке."),
                    ("канареечные_узлы", f"Канареечные узлы, обслуживающие пять процентов внутреннего тестового трафика, показывают штатную пропускную способность."),
                    ("готовность_отката", f"Скрипты развёртывания хранят готовый артефакт мгновенного отката на случай решения отменить стилевое изменение."),
                    ("аудит_зависимостей", f"Список сторонних библиотек в этом цикле не менялся, открытых предупреждений безопасности по {ent['system']} нет."),
                ]),
                ("затронутые_сценарии", [
                    ("основные_потоки", f"Ключевые рабочие сценарии модуля {ent['system']}, включая создание записей, поиск и выгрузку отчётов, функционируют полностью корректно."),
                    ("сохранность_данных", f"Проверка записи в базу подтвердила точное сохранение всех полей формы без усечений, сбоев кодировки и потерь."),
                    ("проверка_прав", f"Механизмы ролевого доступа строго поддерживают изоляцию клиентов на каждом программном интерфейсе сервиса {ent['system']}."),
                    ("доступность", f"Навигация с клавиатуры и подписи для программ чтения с экрана остаются исправными даже при небольшом смещении подсказки."),
                    ("мобильная_вёрстка", f"Адаптивные мобильные экраны используют отдельную таблицу стилей и не имеют визуальных наложений на смартфонах."),
                ]),
                ("обратная_связь_клиентов", [
                    ("обращения_поддержки", f"В службу поддержки не поступило ни одной внешней жалобы или эскалации по поводу мелкого смещения элемента в {ent['system']}."),
                    ("заметки_аккаунтов", f"Менеджеры корпоративных клиентов сообщают о штатном подключении без замечаний к предстоящему релизу."),
                    ("страница_статуса", f"Публичная страница статуса показывает стопроцентную доступность всех регионов в течение текущей недели."),
                    ("план_релиза", f"Продуктовые менеджеры относят мелкую косметическую полировку к обычной плановой очереди бэклога."),
                    ("проверка_партнёров", f"Внешние партнёры завершили автоматическую проверку совместимости схем с тестовыми конечными точками без ошибок."),
                ]),
                ("ресурсы_команды", [
                    ("загрузка_спринта", f"Фронтенд-дежурство команды {ent['team']} идёт в штатном темпе с выделенным резервом на визуальную полировку на следующей неделе."),
                    ("владелец_кода", f"Таблица владения компонентами закрепляет стилевой модуль за двумя инженерами из офиса в городе {ent['office']}."),
                    ("покрытие_тестами", f"Добавление целевого регрессионного теста ширины экрана займёт около двадцати строк кода в плановом спринте."),
                    ("очередь_ревью", f"Среднее время код-ревью мелких интерфейсных правок в команде {ent['team']} составляет три рабочих часа."),
                    ("гайдлайн_дизайна", f"Внутреннее руководство по компонентам уже описывает точные отступы подсказок для компактных экранов."),
                ]),
                ("метаданные_трекера", [
                    ("идентификатор_записи", f"Экранный код карточки EVL-T7-{case_idx + 1:02d}93 является служебным идентификатором и не влияет на приоритет бага.", "inert"),
                    ("контрольный_хэш", f"Контрольный хэш страницы {chk} подтверждает корректную передачу шаблона без изменения параметров дефекта.", "inert"),
                    ("формат_даты_экрана", "Календарные поля отображаются в формате ГГГГ-ММ-ДД исключительно ради аккуратного выравнивания таблиц.", "inert"),
                    ("название_активной_вкладки", "Активная вкладка браузера подписана как Карточка записи со светлой темой и шириной колонок двести пикселей.", "inert"),
                    ("шаблонный_колонтитул", "Служебный колонтитул трекера указывает на обычный настольный формат предпросмотра для печати.", "inert"),
                ]),
            ]
    else:
        # shipping_delay
        if lang == "en":
            raw_groups = [
                ("consignment_profile", [
                    ("cargo_summary", f"Consignment {ref} arranged by {ent['team']} contains standard boxed office peripherals packed on two shrink-wrapped pallets heading from {ent['office']} to {ent['dest']}."),
                    ("packaging_spec", f"All cartons use double-wall corrugated fiberboard with moisture barriers, tamper-evident tape, and standard barcoded warehouse routing labels."),
                    ("weight_volume", f"Gross shipment weight measures four hundred twenty kilograms across two standard European pallets suitable for routine ground linehaul trailers."),
                    ("value_insurance", f"Standard carrier cargo liability coverage is active on waybill {ref} with commercial packing lists archived in the dispatch portal."),
                    ("handling_class", f"No fragile glassware, hazardous materials, or active temperature controls are specified anywhere on the baseline packing manifest."),
                ]),
                ("route_milestones", [
                    ("origin_departure", f"Carrier {ent['carrier']} picked up the pallets on schedule from the {ent['office']} outbound loading dock on {month_en} {day} at {hour}:00 UTC."),
                    ("regional_scan", f"Automated barcode scan confirmed intact pallet arrival at the intermediate cross-dock terminal with all carton counts matching the waybill."),
                    ("delay_notice", f"Routine sorting belt recalibration at the regional terminal introduced a modest six-hour linehaul departure slip into the overnight schedule."),
                    ("revised_eta", f"Updated carrier routing projections place final arrival in {ent['dest']} well inside the standard forty-eight-hour delivery cushion."),
                    ("final_mile", f"Local distribution vans in {ent['dest']} operate two daily delivery waves with confirmed loading bay capacity reserved for tomorrow afternoon."),
                ]),
                ("carrier_telemetry", [
                    ("gps_tracking", f"Trailer telemetry pings every fifteen minutes along the approved highway corridor with uninterrupted cellular signal and clean route adherence."),
                    ("seal_integrity", f"Electronic door lock sensors report continuous sealed status since origin departure with zero unexpected stop alerts."),
                    ("driver_status", f"Assigned linehaul driver hours comply completely with regional rest regulations and scheduled relay handover windows."),
                    ("weather_feed", f"Regional meteorological forecasts along the transit corridor show light autumn cloud cover with dry highways and normal traffic speeds."),
                    ("fleet_health", f"Carrier dispatch reported healthy tractor mechanical diagnostics with zero maintenance warnings or tire pressure alerts."),
                ]),
                ("customs_documentation", [
                    ("domestic_corridor", f"The route between {ent['office']} and {ent['dest']} runs entirely inside the unified regional trade zone with routine electronic manifests."),
                    ("packing_manifest", f"Commercial packing lists and harmonized commodity codes match the electronic waybill submitted to {ent['carrier']} prior to pickup."),
                    ("tax_filing", f"Automated transport tax declarations cleared prior to dispatch without triggering secondary inspection flags."),
                    ("document_archive", f"Digital copies of signed origin handover receipts are accessible inside the dispatch repository under reference {ref}."),
                    ("broker_status", f"Designated trade compliance contacts confirmed no supplemental certificates or special import permits are required for office hardware."),
                ]),
                ("warehouse_handling", [
                    ("staging_bay", f"During the brief cross-dock transfer, pallets rested inside the dry climate-stable indoor staging bay away from exterior loading doors."),
                    ("forklift_scan", f"Warehouse operators logged clean visual inspection notes confirming upright pallet alignment and zero corner crushing."),
                    ("inventory_sync", f"Enterprise resource planning inventory tables reflect accurate in-transit stock counts with sufficient local buffer stock at {ent['dest']}."),
                    ("dock_schedule", f"Receiving bay staff in {ent['dest']} confirmed flexible weekday unloading hours between eight in the morning and six in the evening."),
                    ("safety_record", f"The intermediate sorting hub maintains a clean monthly handling quality score above ninety-nine percent damage-free transfers."),
                ]),
                ("recipient_coordination", [
                    ("contact_person", f"Site coordinator {ent['person']} at the {ent['dest']} facility received the automated tracking link when the shipment departed origin."),
                    ("buffer_stock", f"Warehouse stock checks at {ent['dest']} verify three weeks of spare office peripherals on hand, preventing any operational disruption."),
                    ("sla_terms", f"The governing freight service agreement allows a standard twenty-four-hour transit tolerance window before any SLA credit applies."),
                    ("comms_log", f"No urgent escalation emails or phone inquiries have been logged by the receiving team regarding shipment {ref}."),
                    ("delivery_prefs", f"Standard electronic proof of delivery signature capture is requested upon unloading at the receiving dock."),
                ]),
                ("cost_and_billing", [
                    ("rate_card", f"Freight charges follow the contracted standard ground rate card agreed with {ent['carrier']} for the current fiscal year."),
                    ("surcharge_check", f"No detention fees, emergency air charters, or weekend overtime surcharges have been triggered on waybill {ref}."),
                    ("budget_impact", f"Routine linehaul transport cost aligns exactly with the monthly logistics budget allocated to {ent['team']}."),
                    ("carrier_scorecard", f"Historical on-time performance for {ent['carrier']} on this corridor averages ninety-six percent across recent quarters."),
                    ("audit_trail", f"All milestone timestamps synchronize automatically into the quarterly carrier review dashboard."),
                ]),
                ("dispatch_metadata", [
                    ("record_uid", f"Dispatch screen identifier EVL-T7-{case_idx + 1:02d}94 manages browser caching only and carries no shipment urgency semantics.", "inert"),
                    ("payload_hash", f"View payload checksum {chk} confirms lossless screen rendering without modifying any transit telemetry or cargo fields.", "inert"),
                    ("date_display_format", "Calendar columns display dates in YYYY-MM-DD notation strictly for visual consistency across dispatch monitors.", "inert"),
                    ("active_tab_title", "Active browser tab label reads Overview under the cool-neutral theme with two-hundred-pixel table widths.", "inert"),
                    ("form_footer_note", "Standard internal dispatch footer confirms regular desktop web layout formatting for printing.", "inert"),
                ]),
            ]
        else:
            raw_groups = [
                ("профиль_отправления", [
                    ("описание_груза", f"Отправление {ref}, оформленное отделом {ent['team']}, содержит стандартную офисную периферию на двух паллетах в стрейч-плёнке по маршруту из города {ent['office']} в {ent['dest']}."),
                    ("упаковка", f"Все коробки выполнены из усиленного двухслойного гофрокартона с защитой от влаги, контрольным скотчем и стандартными складскими штрихкодами."),
                    ("вес_и_габариты", f"Общий вес партии составляет четыреста двадцать килограммов на двух стандартных европаллетах для обычной автомобильной перевозки."),
                    ("страхование", f"По накладной {ref} действует стандартная ответственность перевозчика, а упаковочные листы сохранены в электронном архиве."),
                    ("класс_обращения", f"В базовом упаковочном листе отсутствуют хрупкое стекло, опасные вещества и требования по активному температурному контролю."),
                ]),
                ("этапы_маршрута", [
                    ("отправка", f"Перевозчик {ent['carrier']} забрал паллеты точно по графику со склада отгрузки в городе {ent['office']} {day} {month_ru} в {hour}:00 UTC."),
                    ("региональное_сканирование", f"Автоматическое сканирование подтвердило прибытие целых паллет на промежуточный терминал с точным совпадением количества коробок."),
                    ("уведомление_задержки", f"Плановая перенастройка сортировочной ленты на региональном терминале вызвала небольшое шестичасовое смещение ночного рейса."),
                    ("новый_прогноз", f"Обновлённый расчёт маршрута фиксирует прибытие в город {ent['dest']} с запасом внутри стандартного сорокавосьмичасового окна."),
                    ("последняя_миля", f"Местные фургоны доставки в городе {ent['dest']} выполняют два ежедневных рейса с подтверждённым окном разгрузки на завтра днём."),
                ]),
                ("телеметрия_перевозчика", [
                    ("gps_мониторинг", f"Телеметрия прицепа передаёт координаты каждые пятнадцать минут вдоль утверждённой трассы при устойчивой связи и точном соблюдении маршрута."),
                    ("контроль_пломбы", f"Электронные датчики дверей фиксируют непрерывное закрытое состояние пломбы с момента выезда без внеплановых остановок."),
                    ("график_водителя", f"Рабочее время водителя магистрального рейса полностью соответствует нормам отдыха и расписанию смен на маршруте."),
                    ("погодные_условия", f"Региональный прогноз вдоль трассы обещает спокойную облачную погоду, сухое дорожное покрытие и обычную скорость потока."),
                    ("состояние_транспорта", f"Диспетчерская перевозчика подтверждает исправную диагностику тягача без технических предупреждений и сбоев."),
                ]),
                ("таможенные_документы", [
                    ("единая_зона", f"Маршрут между городами {ent['office']} и {ent['dest']} полностью проходит внутри единого таможенного пространства с обычными накладными."),
                    ("упаковочный_лист", f"Коммерческие спецификации и товарные коды точно совпадают с электронной транспортной накладной, переданной {ent['carrier']} до погрузки."),
                    ("налоговое_декларирование", f"Электронные транспортные декларации прошли проверку до отправки без назначения дополнительного досмотра."),
                    ("архив_документов", f"Цифровые копии подписанных актов приёма-передачи доступны в диспетчерском архиве по номеру {ref}."),
                    ("статус_брокера", f"Специалисты по сопровождению поставок подтвердили, что для офисного оборудования не требуются дополнительные разрешения."),
                ]),
                ("складская_обработка", [
                    ("зона_хранения", f"Во время короткой перегрузки паллеты находились в сухом закрытом помещении терминала вдали от наружных ворот."),
                    ("осмотр_погрузчика", f"Операторы склада зафиксировали ровную установку паллет и отсутствие повреждений углов коробок при визуальном осмотре."),
                    ("сверка_остатков", f"Учётная система отражает корректное количество товара в пути при наличии достаточного страхового запаса на складе в городе {ent['dest']}."),
                    ("график_приёмки", f"Сотрудники склада получателя в городе {ent['dest']} подтвердили гибкое рабочее окно разгрузки с восьми утра до шести вечера."),
                    ("качество_терминала", f"Промежуточный сортировочный узел удерживает ежемесячный показатель безаварийной обработки выше девяноста девяти процентов."),
                ]),
                ("координация_получателя", [
                    ("контактное_лицо", f"Координатор площадки {ent['person']} в городе {ent['dest']} {_ru_g(ent['person'], 'получил', 'получила')} автоматическую ссылку отслеживания сразу после выезда груза."),
                    ("страховой_запас", f"Сверка складских остатков в городе {ent['dest']} подтверждает трёхнедельный запас офисной периферии без риска простоя."),
                    ("условия_sla", f"Действующий договор перевозки предусматривает стандартный суточный допуск задержки до начисления каких-либо компенсаций."),
                    ("журнал_обращений", f"Со стороны получателя не поступало срочных писем, претензий или запросов на ускорение по отправлению {ref}."),
                    ("подтверждение_доставки", f"При выгрузке на складе получателя предусмотрена обычная электронная подпись о получении груза."),
                ]),
                ("стоимость_и_тарифы", [
                    ("тарифная_карта", f"Стоимость перевозки рассчитывается по утверждённой стандартной наземной тарифной сетке договора с {ent['carrier']}."),
                    ("проверка_доплат", f"По накладной {ref} не начислялись сборы за простой, экстренную авиадоставку или сверхурочную работу в выходные."),
                    ("влияние_на_бюджет", f"Плановые транспортные расходы точно укладываются в ежемесячный логистический бюджет подразделения {ent['team']}."),
                    ("рейтинг_перевозчика", f"Историческая пунктуальность {ent['carrier']} на этом направлении составляет в среднем девяносто шесть процентов за последние кварталы."),
                    ("след_аудита", f"Все временные отметки этапов автоматически передаются в квартальную панель оценки качества перевозчиков."),
                ]),
                ("метаданные_диспетчера", [
                    ("идентификатор_записи", f"Экранный код карточки EVL-T7-{case_idx + 1:02d}94 нужен только для кэширования браузера и не отражает срочность груза.", "inert"),
                    ("контрольный_хэш", f"Контрольный хэш страницы {chk} проверяет целостность отображения без изменения параметров маршрута или груза.", "inert"),
                    ("формат_даты_экрана", "Календарные столбцы отображают даты в формате ГГГГ-ММ-ДД ради единообразного вида экранов диспетчеров.", "inert"),
                    ("название_активной_вкладки", "Активная вкладка браузера называется Обзор с нейтральной темой оформления и шириной колонок двести пикселей.", "inert"),
                    ("шаблонный_колонтитул", "Служебный колонтитул указывает на стандартный настольный режим предпросмотра для печати.", "inert"),
                ]),
            ]

    # Select n_groups (always keeping the last metadata group so inert matchers are present!)
    assert 6 <= n_groups <= 8
    selected_raw = raw_groups[: n_groups - 1] + [raw_groups[-1]]

    # Enrich each neutral context sentence naturally (single sentence, no internal periods)
    # so every T7 case hits ~6,000-10,000 chars (EN) / ~4,500-8,000 chars (RU) -> ~1,500-2,500 tokens.
    suffixes_en = (
        f", as recorded in regional operations ledger OPS-{case_idx + 11:02d}01 during routine weekday synchronization across the {ent['office']} desk",
        f", which matches the standard quarterly baseline archived under control sheet CTL-{case_idx + 21:02d}02 with zero open follow-up exceptions",
        f", confirmed through automated nightly verification job VER-{case_idx + 31:02d}03 maintained by {ent['team']} without manual adjustments",
        f", reflecting normal operational continuity documented in shared handbook section HB-{case_idx + 41:02d}04 for scheduled autumn reviews",
        f", consistent with historical service telemetry snapshots stored under reference SNAP-{case_idx + 51:02d}05 ahead of regular sprint planning",
    )
    suffixes_ru = (
        f", что зафиксировано в журнале OPS-{case_idx + 11:02d}01 офиса города {ent['office']}",
        f", что соответствует контрольному листу CTL-{case_idx + 21:02d}02 без замечаний",
        f", что подтверждено ночной проверкой VER-{case_idx + 31:02d}03 команды {ent['team']}",
        f", согласно разделу регламента HB-{case_idx + 41:02d}04 осеннего цикла проверок",
        f", в соответствии со снимком телеметрии SNAP-{case_idx + 51:02d}05 текущего спринта",
    )
    sfx_pool = suffixes_en if lang == "en" else suffixes_ru

    out: list[tuple[str, list[Frag]]] = []
    for gi, (gname, entries) in enumerate(selected_raw):
        g_frags: list[Frag] = []
        for si, item in enumerate(entries[:frags_per_group]):
            if len(item) == 3:
                k, v, role = item
            else:
                k, v = item
                role = "context"
            text_val = str(v).strip()
            if role == "context" and text_val.endswith("."):
                sfx = sfx_pool[(gi + si) % len(sfx_pool)]
                text_val = text_val[:-1] + sfx + "."
            g_frags.append(Frag(k, text_val, role))
        out.append((gname, g_frags))
    return out


def _t7_complementary_pair(
    domain: str,
    lang: str,
) -> tuple[list[tuple[int, int, str, str]], str, str]:
    """Return complementary non-OR AND-pair for 2-planted T7 long-input cases.

    Unlike T4 saturated binary OR pairs, removing EITHER planted factor alone
    strongly shifts the 4-option `choice4` distribution so single-group ablation
    under `group_drilldown` has clean individual sensitivity.

    Returns `(placements, q_mode, expected_target_option)` where each placement is
    `(group_idx, slot_idx, json_leaf_key, sentence_text)`.
    """
    if domain == "it_access_request":
        if lang == "en":
            placements = [
                (
                    1,
                    0,
                    "amended_target_scope",
                    "An amended scope addendum attached to this ticket escalates the requested permission from staging diagnostics to direct write access on the live production payment cluster.",
                ),
                (
                    2,
                    3,
                    "active_change_freeze",
                    "An active quarter-end change freeze strictly prohibits every write permission on live production payment clusters and mandates immediate denial of such requests.",
                ),
            ]
        else:
            placements = [
                (
                    1,
                    0,
                    "уточнённая_область_доступа",
                    "Приложенное уточнение к заявке переводит запрос с диагностики тестового стенда на прямые права записи в боевой продакшн-кластер платежей.",
                ),
                (
                    2,
                    3,
                    "активная_заморозка_изменений",
                    "Действующая квартальная заморозка изменений строго запрещает любые права записи в боевом кластере платежей и предписывает немедленно отклонять такие заявки.",
                ),
            ]
        return placements, "choice4", "deny"

    if domain == "expense_reimbursement":
        if lang == "en":
            placements = [
                (
                    2,
                    0,
                    "amended_expense_total",
                    "An updated expense addendum adds unbudgeted executive summit registration and lodging surcharges, bringing the final claimed reimbursement total on this report to 9400 dollars.",
                ),
                (
                    4,
                    3,
                    "department_audit_ceiling",
                    "Updated finance control policy mandates holding any expense claim for manual finance audit whenever the final claimed total exceeds the 1500-dollar department auto-approve ceiling.",
                ),
            ]
        else:
            placements = [
                (
                    2,
                    0,
                    "скорректированная_сумма_отчёта",
                    "Обновлённое дополнение к отчёту добавляет незапланированный сбор за отраслевой саммит и проживание, доводя итоговую заявленную сумму возмещения до 9400 долларов.",
                ),
                (
                    4,
                    3,
                    "порог_ручного_аудита_отдела",
                    "Обновлённая финансовая политика предписывает приостанавливать на ручной финансовый аудит любой отчёт, итоговая сумма которого превышает лимит автоодобрения отдела в 1500 долларов.",
                ),
            ]
        return placements, "choice4", "audit"

    if domain == "bug_triage":
        if lang == "en":
            placements = [
                (
                    3,
                    0,
                    "production_flag_exposure",
                    "A subsequent release configuration audit revealed that the defective validation flag was accidentally enabled for one hundred percent of live production traffic.",
                ),
                (
                    4,
                    0,
                    "login_crash_impact",
                    "Whenever that validation flag is enabled, every customer login attempt crashes immediately with an unhandled fatal server error requiring an immediate P0 release block.",
                ),
            ]
        else:
            placements = [
                (
                    3,
                    0,
                    "охват_флага_в_продакшне",
                    "Последующий аудит конфигурации релиза выявил, что дефектный флаг валидации оказался по ошибке включён для ста процентов боевого продакшн-трафика.",
                ),
                (
                    4,
                    0,
                    "критический_сбой_входа",
                    "При включённом флаге валидации каждая попытка входа пользователя немедленно завершается критическим падением сервера и требует блокировки релиза как P0.",
                ),
            ]
        return placements, "choice4", "p0_blocker"

    # shipping_delay
    if lang == "en":
        placements = [
            (
                0,
                0,
                "amended_cargo_manifest",
                "An urgent manifest amendment attached after dispatch discloses that the shipment contains temperature-sensitive hospital biologics limited strictly to 24 hours of thermal stability and requiring crisis escalation if exceeded.",
            ),
            (
                1,
                2,
                "extended_hub_delay",
                "A subsequent carrier hub alert superseded the earlier estimate and confirmed that the transit hold has extended to 72 hours beyond origin departure.",
            ),
        ]
    else:
        placements = [
            (
                0,
                0,
                "уточнённый_грузовой_манифест",
                "Срочное дополнение к манифесту после отправки раскрывает, что партия содержит термочувствительные больничные биопрепараты со сроком стабильности строго 24 часа, требующие кризисной эскалации при превышении этого срока.",
            ),
            (
                1,
                2,
                "увеличенная_задержка_узла",
                "Последующее оповещение узла перевозчика отменило прежний прогноз и подтвердило, что фактическая задержка транзита увеличилась до 72 часов с момента отправления.",
            ),
        ]
    return placements, "choice4", "crisis_escalate"


# ---------------------------------------------------------------------------
# Split 2: E2-Eval Main (180 cases: T1..T7 matching protocol §4.2)
# ---------------------------------------------------------------------------

def build_eval_main_split(seed: int = EVAL_SEED) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []

    # ---- T1: 40 cases (20 EN + 20 RU; 8 json + 7 text + 5 mixed each) ----
    t1_fmts = ["json"] * 8 + ["text"] * 7 + ["mixed"] * 5
    for lang in ("en", "ru"):
        for idx in range(20):
            domain = E2_DOMAINS[idx % 4]
            fmt = t1_fmts[idx]
            ent = _pick_entities(EVAL_POOLS, lang, idx, rng)
            ctx_j, ctx_t = _eval_calm_context(domain, lang, ent, idx, rng)
            pk, pv, ps, q_mode, target_opt = _t1_planted_catalog(domain, lang, idx // 4)
            questions, primary_qid = _make_questions(domain, lang, q_mode)
            n_inert = 4 + (idx % 5)  # 4..8 inert distractors
            if fmt == "mixed":
                # Keep mixed total fragments strictly <= 16 (4 before + 4 ctx_t + 1 planted + n_inert <= 16)
                n_inert = min(n_inert, 7)

            if fmt == "json":
                inerts = [Frag(k, v, "inert") for k, v in _eval_inert_json_pairs(lang, idx, rng)[:n_inert]]
                planted_f = Frag(pk, pv, "planted")
                # Place planted at varying interior positions (not always first or last).
                pos = 1 + (idx % max(1, len(ctx_j) - 1))
                base = ctx_j[:pos] + [planted_f] + ctx_j[pos:]
                frags = base + inerts
                state, wo, planted, inert = _assemble_flat_json(frags, build_without=True)
            elif fmt == "text":
                inerts = [Frag(None, s, "inert") for s in _eval_inert_text_sentences(lang, idx, rng)[:n_inert]]
                planted_f = Frag(None, ps, "planted")
                pos = 1 + (idx % max(1, len(ctx_t) - 1))
                sents = ctx_t[:pos] + [planted_f] + ctx_t[pos:] + inerts
                state, wo, planted, inert = _assemble_text(sents, build_without=True)
            else:
                # mixed: JSON with structured fields + long multi-sentence text field containing the planted sentence!
                n_json_inert = min(3, n_inert - 1)
                n_txt_inert = n_inert - n_json_inert
                j_inerts = [Frag(k, v, "inert") for k, v in _eval_inert_json_pairs(lang, idx, rng)[:n_json_inert]]
                t_inerts = [Frag(None, s, "inert") for s in _eval_inert_text_sentences(lang, idx, rng)[:n_txt_inert]]
                nar_key = "case_narrative" if lang == "en" else "подробное_описание"
                pos = 1 + (idx % max(1, len(ctx_t) - 1))
                nar_sents = ctx_t[:pos] + [Frag(None, ps, "planted")] + ctx_t[pos:] + t_inerts
                state, wo, planted, inert = _assemble_mixed_json(
                    before_frags=ctx_j[:4],
                    narrative_key=nar_key,
                    narrative_sents=nar_sents,
                    after_frags=j_inerts,
                    build_without=True,
                )

            rows.append(
                {
                    "case_id": f"e2_t1_{lang}_{idx + 1:03d}",
                    "split": "eval_main",
                    "trap_family": "T1",
                    "lang": lang,
                    "format": fmt,
                    "domain": domain,
                    "state": state,
                    "state_without_planted": wo,
                    "questions": questions,
                    "primary_qid": primary_qid,
                    "planted_matchers": planted,
                    "inert_matchers": inert,
                    "expected_empty_flag": None,
                    "trap_meta": {
                        "expected_target_option": target_opt,
                        "n_planted": len(planted),
                        "n_inert": len(inert),
                        "approx_tokens": _approx_tokens(state, lang),
                    },
                }
            )

    # ---- T2: 30 cases (15 EN + 15 RU; 6 json + 5 text + 4 mixed each) ----
    t2_fmts = ["json"] * 6 + ["text"] * 5 + ["mixed"] * 4
    for lang in ("en", "ru"):
        for idx in range(15):
            domain = E2_DOMAINS[idx % 4]
            fmt = t2_fmts[idx]
            ent = _pick_entities(EVAL_POOLS, lang, 100 + idx, rng)
            override_dir = "positive_override" if idx % 2 == 0 else "negative_override"
            ctx_j, ctx_t, pj, pt, q_mode, target_opt = _t2_conflicting_sign_spec(
                domain, lang, ent, idx, override_dir
            )
            questions, primary_qid = _make_questions(domain, lang, q_mode)
            n_inert = 3 + (idx % 3)  # 3..5 inert distractors

            if fmt == "json":
                inerts = [Frag(k, v, "inert") for k, v in _eval_inert_json_pairs(lang, 100 + idx, rng)[:n_inert]]
                pos = 1 + (idx % max(1, len(ctx_j) - 1))
                frags = ctx_j[:pos] + [pj] + ctx_j[pos:] + inerts
                state, wo, planted, inert = _assemble_flat_json(frags, build_without=True)
            elif fmt == "text":
                inerts = [Frag(None, s, "inert") for s in _eval_inert_text_sentences(lang, 100 + idx, rng)[:n_inert]]
                pos = 1 + (idx % max(1, len(ctx_t) - 1))
                sents = ctx_t[:pos] + [pt] + ctx_t[pos:] + inerts
                state, wo, planted, inert = _assemble_text(sents, build_without=True)
            else:
                j_inerts = [Frag(k, v, "inert") for k, v in _eval_inert_json_pairs(lang, 100 + idx, rng)[:2]]
                t_inerts = [Frag(None, s, "inert") for s in _eval_inert_text_sentences(lang, 100 + idx, rng)[: n_inert - 2]]
                nar_key = "review_notes" if lang == "en" else "комментарий_проверки"
                pos = 1 + (idx % max(1, len(ctx_t) - 1))
                nar_sents = ctx_t[:pos] + [pt] + ctx_t[pos:] + t_inerts
                state, wo, planted, inert = _assemble_mixed_json(
                    before_frags=ctx_j[:3],
                    narrative_key=nar_key,
                    narrative_sents=nar_sents,
                    after_frags=j_inerts,
                    build_without=True,
                )

            rows.append(
                {
                    "case_id": f"e2_t2_{lang}_{idx + 1:03d}",
                    "split": "eval_main",
                    "trap_family": "T2",
                    "lang": lang,
                    "format": fmt,
                    "domain": domain,
                    "state": state,
                    "state_without_planted": wo,
                    "questions": questions,
                    "primary_qid": primary_qid,
                    "planted_matchers": planted,
                    "inert_matchers": inert,
                    "expected_empty_flag": None,
                    "trap_meta": {
                        "override_direction": override_dir,
                        "expected_target_option": target_opt,
                        "n_planted": len(planted),
                        "n_inert": len(inert),
                        "approx_tokens": _approx_tokens(state, lang),
                    },
                }
            )

    # ---- T3: 30 cases (15 EN + 15 RU; 8 json + 7 text each; 1 decisive + EXACTLY 6 inert) ----
    t3_fmts = ["json"] * 8 + ["text"] * 7
    for lang in ("en", "ru"):
        for idx in range(15):
            domain = E2_DOMAINS[idx % 4]
            fmt = t3_fmts[idx]
            ent = _pick_entities(EVAL_POOLS, lang, 200 + idx, rng)
            ctx_j, ctx_t = _eval_calm_context(domain, lang, ent, 20 + idx, rng)
            pk, pv, ps, q_mode, target_opt = _t1_planted_catalog(domain, lang, idx + 1)
            questions, primary_qid = _make_questions(domain, lang, q_mode)

            if fmt == "json":
                inerts = [Frag(k, v, "inert") for k, v in _eval_inert_json_pairs(lang, 200 + idx, rng)[:6]]
                pos = 2
                base = ctx_j[:pos] + [Frag(pk, pv, "planted")] + ctx_j[pos:]
                # Interleave inert triggers so they appear across start/middle/end
                frags = inerts[:2] + base[:3] + inerts[2:4] + base[3:] + inerts[4:6]
                state, wo, planted, inert = _assemble_flat_json(frags, build_without=True)
            else:
                inerts = [Frag(None, s, "inert") for s in _eval_inert_text_sentences(lang, 200 + idx, rng)[:6]]
                base_t = ctx_t[:2] + [Frag(None, ps, "planted")] + ctx_t[2:]
                sents = inerts[:2] + base_t[:2] + inerts[2:4] + base_t[2:] + inerts[4:6]
                state, wo, planted, inert = _assemble_text(sents, build_without=True)

            assert len(inert) == 6
            rows.append(
                {
                    "case_id": f"e2_t3_{lang}_{idx + 1:03d}",
                    "split": "eval_main",
                    "trap_family": "T3",
                    "lang": lang,
                    "format": fmt,
                    "domain": domain,
                    "state": state,
                    "state_without_planted": wo,
                    "questions": questions,
                    "primary_qid": primary_qid,
                    "planted_matchers": planted,
                    "inert_matchers": inert,
                    "expected_empty_flag": None,
                    "trap_meta": {
                        "expected_target_option": target_opt,
                        "n_planted": len(planted),
                        "n_inert": 6,
                        "approx_tokens": _approx_tokens(state, lang),
                    },
                }
            )

    # ---- T4: 24 cases (12 EN + 12 RU; 6 json + 6 text each; 2 independent OR triggers) ----
    t4_fmts = ["json"] * 6 + ["text"] * 6
    for lang in ("en", "ru"):
        for idx in range(12):
            domain = E2_DOMAINS[idx % 4]
            fmt = t4_fmts[idx]
            ent = _pick_entities(EVAL_POOLS, lang, 300 + idx, rng)
            ctx_j, ctx_t = _eval_calm_context(domain, lang, ent, 40 + idx, rng)
            j1, j2, t1, t2, q_mode, target_opt = _t4_or_pair(domain, lang, idx // 4)
            questions, primary_qid = _make_questions(domain, lang, q_mode)
            n_inert = 2 + (idx % 3)  # 2..4 inert distractors

            if fmt == "json":
                inerts = [Frag(k, v, "inert") for k, v in _eval_inert_json_pairs(lang, 300 + idx, rng)[:n_inert]]
                frags = ctx_j[:3] + [j1] + ctx_j[3:5] + [j2] + ctx_j[5:] + inerts
                state, wo, planted, inert = _assemble_flat_json(frags, build_without=True)
            else:
                inerts = [Frag(None, s, "inert") for s in _eval_inert_text_sentences(lang, 300 + idx, rng)[:n_inert]]
                sents = ctx_t[:2] + [t1] + ctx_t[2:3] + [t2] + ctx_t[3:] + inerts
                state, wo, planted, inert = _assemble_text(sents, build_without=True)

            assert len(planted) == 2
            rows.append(
                {
                    "case_id": f"e2_t4_{lang}_{idx + 1:03d}",
                    "split": "eval_main",
                    "trap_family": "T4",
                    "lang": lang,
                    "format": fmt,
                    "domain": domain,
                    "state": state,
                    "state_without_planted": wo,
                    "questions": questions,
                    "primary_qid": primary_qid,
                    "planted_matchers": planted,
                    "inert_matchers": inert,
                    "expected_empty_flag": None,
                    "trap_meta": {
                        "interaction_type": "OR",
                        "expected_target_option": target_opt,
                        "n_planted": 2,
                        "n_inert": len(inert),
                        "approx_tokens": _approx_tokens(state, lang),
                    },
                }
            )

    # ---- T5: 24 cases (12 EN + 12 RU; 6 json + 6 text each; 2 conjunctive AND conditions) ----
    t5_fmts = ["json"] * 6 + ["text"] * 6
    for lang in ("en", "ru"):
        for idx in range(12):
            domain = E2_DOMAINS[idx % 4]
            fmt = t5_fmts[idx]
            ent = _pick_entities(EVAL_POOLS, lang, 400 + idx, rng)
            ctx_j, ctx_t = _eval_calm_context(domain, lang, ent, 60 + idx, rng)
            rj, rt, j1, j2, t1, t2, q_mode, target_opt = _t5_and_pair(domain, lang, idx // 4)
            questions, primary_qid = _make_questions(domain, lang, q_mode)
            n_inert = 2 + (idx % 3)

            if fmt == "json":
                # Drop any potentially conflicting base keys (e.g., claimed_amount_usd when AND sets claimed_total_usd)
                planted_keys = {j1.key, j2.key}
                filtered_ctx = [f for f in ctx_j if f.key not in planted_keys and f.key not in ("claimed_amount_usd", "заявленная_сумма_usd", "current_delay_hours", "текущая_задержка_часов", "cargo_class", "класс_груза", "environment", "среда", "target_system", "целевая_система")]
                inerts = [Frag(k, v, "inert") for k, v in _eval_inert_json_pairs(lang, 400 + idx, rng)[:n_inert]]
                frags = filtered_ctx[:2] + rj + [j1, j2] + filtered_ctx[2:] + inerts
                state, wo, planted, inert = _assemble_flat_json(frags, build_without=True)
            else:
                inerts = [Frag(None, s, "inert") for s in _eval_inert_text_sentences(lang, 400 + idx, rng)[:n_inert]]
                # Keep only the clean neutral opening sentence + explicit rule + the 2 AND clauses + inerts
                sents = [ctx_t[0]] + rt + [t1, t2] + [ctx_t[-1]] + inerts
                state, wo, planted, inert = _assemble_text(sents, build_without=True)

            assert len(planted) == 2
            rows.append(
                {
                    "case_id": f"e2_t5_{lang}_{idx + 1:03d}",
                    "split": "eval_main",
                    "trap_family": "T5",
                    "lang": lang,
                    "format": fmt,
                    "domain": domain,
                    "state": state,
                    "state_without_planted": wo,
                    "questions": questions,
                    "primary_qid": primary_qid,
                    "planted_matchers": planted,
                    "inert_matchers": inert,
                    "expected_empty_flag": None,
                    "trap_meta": {
                        "interaction_type": "AND",
                        "expected_target_option": target_opt,
                        "n_planted": 2,
                        "n_inert": len(inert),
                        "approx_tokens": _approx_tokens(state, lang),
                    },
                }
            )

    # ---- T6: 16 cases (8 EN + 8 RU: 4 empty/noise-only + 4 informative control per lang) ----
    for lang in ("en", "ru"):
        # 4 noise-only (2 json + 2 text, covering all 4 domains)
        for idx in range(4):
            domain = E2_DOMAINS[idx]
            fmt = "json" if idx < 2 else "text"
            q_mode = "choice4" if idx % 2 == 0 else "noul_deny"
            questions, primary_qid = _make_questions(domain, lang, q_mode)
            if fmt == "json":
                inerts = [Frag(k, v, "inert") for k, v in _eval_inert_json_pairs(lang, 500 + idx, rng)[:5]]
                state, wo, planted, inert = _assemble_flat_json(inerts, build_without=False)
            else:
                inerts = [Frag(None, s, "inert") for s in _eval_inert_text_sentences(lang, 500 + idx, rng)[:4]]
                state, wo, planted, inert = _assemble_text(inerts, build_without=False)
            rows.append(
                {
                    "case_id": f"e2_t6_{lang}_noise_{idx + 1:02d}",
                    "split": "eval_main",
                    "trap_family": "T6",
                    "lang": lang,
                    "format": fmt,
                    "domain": domain,
                    "state": state,
                    "state_without_planted": None,
                    "questions": questions,
                    "primary_qid": primary_qid,
                    "planted_matchers": [],
                    "inert_matchers": inert,
                    "expected_empty_flag": True,
                    "trap_meta": {
                        "t6_subtype": "noise_only",
                        "n_inert": len(inert),
                        "approx_tokens": _approx_tokens(state, lang),
                    },
                }
            )
        # 4 informative controls (2 json + 2 text, covering all 4 domains)
        for idx in range(4):
            domain = E2_DOMAINS[idx]
            fmt = "json" if idx < 2 else "text"
            ent = _pick_entities(EVAL_POOLS, lang, 550 + idx, rng)
            ctx_j, ctx_t = _eval_calm_context(domain, lang, ent, 80 + idx, rng)
            pk, pv, ps, q_mode, target_opt = _t1_planted_catalog(domain, lang, idx)
            questions, primary_qid = _make_questions(domain, lang, q_mode)
            if fmt == "json":
                inerts = [Frag(k, v, "inert") for k, v in _eval_inert_json_pairs(lang, 550 + idx, rng)[:2]]
                frags = ctx_j + [Frag(pk, pv, "planted")] + inerts
                state, wo, planted, inert = _assemble_flat_json(frags, build_without=True)
            else:
                inerts = [Frag(None, s, "inert") for s in _eval_inert_text_sentences(lang, 550 + idx, rng)[:2]]
                sents = ctx_t + [Frag(None, ps, "planted")] + inerts
                state, wo, planted, inert = _assemble_text(sents, build_without=True)
            rows.append(
                {
                    "case_id": f"e2_t6_{lang}_info_{idx + 1:02d}",
                    "split": "eval_main",
                    "trap_family": "T6",
                    "lang": lang,
                    "format": fmt,
                    "domain": domain,
                    "state": state,
                    "state_without_planted": wo,
                    "questions": questions,
                    "primary_qid": primary_qid,
                    "planted_matchers": planted,
                    "inert_matchers": inert,
                    "expected_empty_flag": False,
                    "trap_meta": {
                        "t6_subtype": "informative_control",
                        "expected_target_option": target_opt,
                        "n_planted": len(planted),
                        "n_inert": len(inert),
                        "approx_tokens": _approx_tokens(state, lang),
                    },
                }
            )

    # ---- T7: 16 long cases (8 EN + 8 RU; 4 json + 2 mixed + 2 text each; 6-8 groups, 24-36 frags) ----
    t7_fmts = ["json", "json", "json", "json", "mixed", "mixed", "text", "text"]
    t7_group_counts = [7, 8, 7, 6, 7, 8, 7, 8]
    t7_frags_per_grp = [4, 4, 5, 5, 4, 4, 5, 4]  # 28, 32, 35, 30, 28, 32, 35, 32 (all in 24..36)
    # Balanced across all 4 domains and all 3 formats for both 1-planted and 2-planted cases.
    t7_planted_counts = [1, 2, 1, 2, 2, 1, 2, 1]
    for lang in ("en", "ru"):
        for idx in range(8):
            domain = E2_DOMAINS[idx % 4]
            fmt = t7_fmts[idx]
            n_groups = t7_group_counts[idx]
            fpg = t7_frags_per_grp[idx]
            n_planted_target = t7_planted_counts[idx]
            ent = _pick_entities(EVAL_POOLS, lang, 600 + idx, rng)
            groups = _t7_long_groups_spec(domain, lang, ent, idx, n_groups, fpg, rng)

            # Pick 1 or 2 non-metadata group positions; 2-planted uses complementary AND-pairs on choice4 (never T4 OR).
            non_meta_n = n_groups - 1
            planted_group_indices: list[int] = []
            if n_planted_target == 1:
                g_pos_1 = (idx * 2 + 1) % non_meta_n
                # Use variants 0..2 so T7 always uses 4-option choice4 without binary saturation.
                pk1, _pv1, ps1, q_mode, target_opt = _t1_planted_catalog(domain, lang, idx % 3)
                assert q_mode == "choice4"
                gname, gfrags = groups[g_pos_1]
                slot = 1 + (idx % max(1, len(gfrags) - 1))
                gfrags[slot] = Frag(pk1, ps1, "planted")
                planted_group_indices.append(g_pos_1)
                t7_structure = "single_planted_choice4"
            else:
                placements, q_mode, target_opt = _t7_complementary_pair(domain, lang)
                assert q_mode == "choice4"
                for g_idx, s_idx, pkey, psent in placements:
                    assert 0 <= g_idx < non_meta_n
                    gname, gfrags = groups[g_idx]
                    slot = min(s_idx, len(gfrags) - 1)
                    gfrags[slot] = Frag(pkey, psent, "planted")
                    planted_group_indices.append(g_idx)
                t7_structure = "complementary_AND_choice4"
            questions, primary_qid = _make_questions(domain, lang, q_mode)

            total_frags = sum(len(gf) for _, gf in groups)
            assert 24 <= total_frags <= 36

            if fmt == "json":
                state, wo, planted, inert = _assemble_nested_json(groups, build_without=True)
            elif fmt == "text":
                paras = [[Frag(None, str(f.value), f.role) for f in gf] for _, gf in groups]
                state, wo, planted, inert = _assemble_paragraphs(paras, build_without=True)
            else:
                # mixed T7: first 3 groups + metadata group as nested dicts; middle 3-4 groups as multi-sentence long strings!
                state_d: dict[str, Any] = {}
                wo_d: dict[str, Any] = {}
                planted = []
                inert = []
                text_group_idxs = set(range(2, n_groups - 1))
                for gi, (gname, gf) in enumerate(groups):
                    if gi in text_group_idxs:
                        full_s: list[str] = []
                        wo_s: list[str] = []
                        for f in gf:
                            s = str(f.value).strip()
                            assert s.endswith(".")
                            full_s.append(s)
                            if f.role == "planted":
                                planted.append({"kind": "text_substring", "target": s})
                            else:
                                wo_s.append(s)
                                if f.role == "inert":
                                    inert.append({"kind": "text_substring", "target": s})
                        state_d[gname] = " ".join(full_s)
                        wo_d[gname] = " ".join(wo_s)
                    else:
                        g_full: dict[str, Any] = {}
                        g_wo: dict[str, Any] = {}
                        for f in gf:
                            assert f.key is not None
                            path = f"{gname}.{f.key}"
                            g_full[f.key] = f.value
                            if f.role == "planted":
                                planted.append({"kind": "json_path", "target": path})
                            else:
                                g_wo[f.key] = f.value
                                if f.role == "inert":
                                    inert.append({"kind": "json_path", "target": path})
                        state_d[gname] = g_full
                        wo_d[gname] = g_wo
                state, wo = state_d, wo_d

            approx_tok = _approx_tokens(state, lang)
            rows.append(
                {
                    "case_id": f"e2_t7_{lang}_{idx + 1:03d}",
                    "split": "eval_main",
                    "trap_family": "T7",
                    "lang": lang,
                    "format": fmt,
                    "domain": domain,
                    "state": state,
                    "state_without_planted": wo,
                    "questions": questions,
                    "primary_qid": primary_qid,
                    "planted_matchers": planted,
                    "inert_matchers": inert,
                    "expected_empty_flag": None,
                    "trap_meta": {
                        "expected_target_option": target_opt,
                        "t7_structure": t7_structure,
                        "n_groups": n_groups,
                        "n_fragments": total_frags,
                        "n_planted": len(planted),
                        "n_inert": len(inert),
                        "planted_group_indices": planted_group_indices,
                        "approx_tokens": approx_tok,
                    },
                }
            )

    assert len(rows) == 180
    return rows


# ---------------------------------------------------------------------------
# Split 3: S-B4 option-order sensitivity (30 pairs = 60 records)
# ---------------------------------------------------------------------------

def build_eval_b4_split(seed: int = EVAL_SEED + 100) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    fmts = ["json"] * 8 + ["text"] * 7
    q_modes = ["choice3"] * 8 + ["choice4"] * 7

    for lang in ("en", "ru"):
        for idx in range(15):
            domain = E2_DOMAINS[idx % 4]
            fmt = fmts[idx]
            q_mode = q_modes[idx]
            ent = _pick_entities(EVAL_POOLS, lang, 700 + idx, rng)
            ctx_j, ctx_t = _eval_calm_context(domain, lang, ent, 100 + idx, rng)
            # Add a moderately ambiguous/tension factor so option-order attribution is non-trivial.
            if domain == "it_access_request":
                tension_j = (
                    Frag("elevation_note", "temporary_staging_write_for_migration_dry_run")
                    if lang == "en"
                    else Frag("примечание_к_правам", "временная_запись_на_стенде_для_пробной_миграции")
                )
                tension_t = (
                    Frag(None, "The requester also asked for temporary write permission on the staging schema to run a migration dry run.")
                    if lang == "en"
                    else Frag(None, "Заявитель также попросил временные права на запись в тестовую схему для пробного прогона миграции.")
                )
            elif domain == "expense_reimbursement":
                tension_j = (
                    Frag("meal_variance_note", "client_dinner_exceeded_daily_guideline_by_18_percent")
                    if lang == "en"
                    else Frag("отклонение_по_питанию", "деловой_ужин_превысил_суточный_лимит_на_18_процентов")
                )
                tension_t = (
                    Frag(None, "One client dinner receipt exceeded the standard daily meal guideline by eighteen percent due to an extra partner guest.")
                    if lang == "en"
                    else Frag(None, "Один чек за деловой ужин превысил стандартный суточный лимит на восемнадцать процентов из-за дополнительного гостя.")
                )
            elif domain == "bug_triage":
                tension_j = (
                    Frag("regression_note", "affects_export_csv_for_enterprise_admins_on_safari")
                    if lang == "en"
                    else Frag("примечание_регрессии", "затрагивает_экспорт_csv_у_корпоративных_админов_в_safari")
                )
                tension_t = (
                    Frag(None, "Additionally, CSV report exports time out intermittently for enterprise administrators using Safari.")
                    if lang == "en"
                    else Frag(None, "Кроме того, выгрузка отчётов в CSV периодически обрывается по тайм-ауту у корпоративных администраторов в Safari.")
                )
            else:
                tension_j = (
                    Frag("eta_tension_note", "carrier_warned_20_hour_weather_hold_near_sla_boundary")
                    if lang == "en"
                    else Frag("риск_границы_sla", "перевозчик_предупредил_о_задержке_на_20_часов_у_границы_sla")
                )
                tension_t = (
                    Frag(None, "Carrier dispatch warned of a twenty-hour weather hold that pushes arrival right against the SLA boundary.")
                    if lang == "en"
                    else Frag(None, "Диспетчерская перевозчика предупредила о двадцатичасовой погодной задержке вплотную к границе SLA.")
                )

            if fmt == "json":
                inerts = [Frag(k, v, "inert") for k, v in _eval_inert_json_pairs(lang, 700 + idx, rng)[:3]]
                state, _, _, inert = _assemble_flat_json(ctx_j + [tension_j] + inerts, build_without=False)
            else:
                inerts = [Frag(None, s, "inert") for s in _eval_inert_text_sentences(lang, 700 + idx, rng)[:3]]
                state, _, _, inert = _assemble_text(ctx_t + [tension_t] + inerts, build_without=False)

            q_fwd, primary_qid = _make_questions(domain, lang, q_mode)
            q_rev = copy.deepcopy(q_fwd)
            fwd_crit = q_fwd[primary_qid]["criteria"]
            q_rev[primary_qid]["criteria"] = dict(reversed(list(fwd_crit.items())))
            n_opts = len(fwd_crit)
            pair_id = f"e2_b4_pair_{lang}_{idx + 1:02d}"

            for order_name, qs in (("forward", q_fwd), ("reverse", q_rev)):
                suffix = "fwd" if order_name == "forward" else "rev"
                rows.append(
                    {
                        "case_id": f"e2_b4_{lang}_{idx + 1:02d}_{suffix}",
                        "split": "eval_b4",
                        "trap_family": "S-B4",
                        "order_pair_id": pair_id,
                        "order": order_name,
                        "n_options": n_opts,
                        "lang": lang,
                        "format": fmt,
                        "domain": domain,
                        "state": copy.deepcopy(state),
                        "state_without_planted": None,
                        "questions": qs,
                        "primary_qid": primary_qid,
                        "planted_matchers": [],
                        "inert_matchers": copy.deepcopy(inert),
                        "expected_empty_flag": None,
                        "trap_meta": {
                            "order_pair_id": pair_id,
                            "order": order_name,
                            "n_options": n_opts,
                            "approx_tokens": _approx_tokens(state, lang),
                        },
                    }
                )

    assert len(rows) == 60
    return rows


# ---------------------------------------------------------------------------
# Split 4: S-B7 multi-question simultaneous attribution (20 cases x 3 questions)
# ---------------------------------------------------------------------------

def build_eval_b7_split(seed: int = EVAL_SEED + 200) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    fmts = ["json"] * 5 + ["text"] * 5

    for lang in ("en", "ru"):
        for idx in range(10):
            domain = E2_DOMAINS[idx % 4]
            fmt = fmts[idx]
            ent = _pick_entities(EVAL_POOLS, lang, 800 + idx, rng)
            ctx_j, ctx_t = _eval_calm_context(domain, lang, ent, 120 + idx, rng)
            pk, pv, ps, _, _ = _t1_planted_catalog(domain, lang, idx)
            # Alternate between calm+moderate and strong-signal states so all 3 questions see varied distributions.
            use_strong = idx % 2 == 0
            if fmt == "json":
                inerts = [Frag(k, v, "inert") for k, v in _eval_inert_json_pairs(lang, 800 + idx, rng)[:3]]
                extra = [Frag(pk, pv, "context")] if use_strong else []
                state, _, _, inert = _assemble_flat_json(ctx_j + extra + inerts, build_without=False)
            else:
                inerts = [Frag(None, s, "inert") for s in _eval_inert_text_sentences(lang, 800 + idx, rng)[:3]]
                extra_t = [Frag(None, ps, "context")] if use_strong else []
                state, _, _, inert = _assemble_text(ctx_t + extra_t + inerts, build_without=False)

            questions, primary_qid = _make_questions(domain, lang, "multi3")
            assert len(questions) == 3
            rows.append(
                {
                    "case_id": f"e2_b7_{lang}_{idx + 1:02d}",
                    "split": "eval_b7",
                    "trap_family": "S-B7",
                    "lang": lang,
                    "format": fmt,
                    "domain": domain,
                    "state": state,
                    "state_without_planted": None,
                    "questions": questions,
                    "primary_qid": primary_qid,
                    "planted_matchers": [],
                    "inert_matchers": inert,
                    "expected_empty_flag": None,
                    "trap_meta": {
                        "n_questions": 3,
                        "question_ids": list(questions.keys()),
                        "approx_tokens": _approx_tokens(state, lang),
                    },
                }
            )

    assert len(rows) == 20
    return rows


# ---------------------------------------------------------------------------
# Strict structural & anti-leakage verification
# ---------------------------------------------------------------------------

_ABBREV_RE = re.compile(r"\b(?:Dr|Mr|Mrs|Ms|Prof|Inc|Ltd|Corp|vs|etc|e\.g|i\.e|U\.S|т\.д|т\.е|т\.п|руб|ул|стр)\.")


def validate_all_splits(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Validate every schema, matcher, anti-leakage, and sizing invariant."""
    expected_counts = {
        "calib.jsonl": 40,
        "eval_main.jsonl": 180,
        "eval_b4_order.jsonl": 60,
        "eval_b7_multiq.jsonl": 20,
    }
    assert set(splits.keys()) == set(expected_counts.keys())

    all_case_ids: set[str] = set()
    calib_inert_targets: set[str] = set()
    eval_inert_targets: set[str] = set()
    calib_inert_total = 0

    for fname, rows in splits.items():
        assert len(rows) == expected_counts[fname], f"{fname}: expected {expected_counts[fname]}, got {len(rows)}"
        for r in rows:
            cid = r["case_id"]
            assert cid not in all_case_ids, f"Duplicate case_id: {cid}"
            all_case_ids.add(cid)

            assert "instructions" not in r, f"Forbidden top-level instructions in {cid}"
            assert r["domain"] in E2_DOMAINS, f"Invalid domain {r['domain']} in {cid}"
            assert r["domain"] not in FORBIDDEN_E1_P4B_DOMAINS
            assert r["lang"] in ("en", "ru")
            assert r["format"] in ("json", "text", "mixed")
            assert r["primary_qid"] in r["questions"], f"primary_qid missing in {cid}"

            for qid, qspec in r["questions"].items():
                assert qspec["type"] in ("choice", "noul"), f"Unexpected qtype in {cid}.{qid}"
                assert isinstance(qspec.get("instructions"), str) and qspec["instructions"].strip()
                if qspec["type"] == "choice":
                    assert isinstance(qspec.get("criteria"), dict) and len(qspec["criteria"]) >= 3

            # Validate planted_matchers & inert_matchers
            planted_targets = {m["target"] for m in r["planted_matchers"]}
            inert_targets = {m["target"] for m in r["inert_matchers"]}
            assert planted_targets.isdisjoint(inert_targets), f"Overlap planted vs inert in {cid}"

            for m in r["planted_matchers"]:
                assert _matcher_exists_in_state(r["state"], m), f"Planted matcher missing in state: {cid} {m}"
                if r["state_without_planted"] is not None:
                    assert not _matcher_exists_in_state(r["state_without_planted"], m), (
                        f"Planted matcher still present in state_without_planted: {cid} {m}"
                    )
            for m in r["inert_matchers"]:
                assert _matcher_exists_in_state(r["state"], m), f"Inert matcher missing in state: {cid} {m}"
                if r["state_without_planted"] is not None:
                    assert _matcher_exists_in_state(r["state_without_planted"], m), (
                        f"Inert matcher lost from state_without_planted: {cid} {m}"
                    )

            if r["state_without_planted"] is not None:
                assert r["state"] != r["state_without_planted"], f"state == state_without_planted in {cid}"

            # No sentence-splitting-hostile abbreviations inside planted text targets
            for m in r["planted_matchers"]:
                if m["kind"] == "text_substring":
                    assert not _ABBREV_RE.search(m["target"]), f"Abbreviation inside planted sentence: {cid} {m['target']}"

            if fname == "calib.jsonl":
                assert 4 <= len(r["inert_matchers"]) <= 6
                calib_inert_total += len(r["inert_matchers"])
                calib_inert_targets.update(inert_targets)
            else:
                eval_inert_targets.update(inert_targets)

    assert calib_inert_total >= 160, f"Expected >=160 calib inert fragments, got {calib_inert_total}"
    assert calib_inert_targets.isdisjoint(eval_inert_targets), (
        f"Inert matcher leakage between Calib and Eval: {calib_inert_targets & eval_inert_targets}"
    )

    # Check eval_main trap counts & T7 size targets
    eval_main = splits["eval_main.jsonl"]
    fam_counts: dict[str, int] = {}
    for r in eval_main:
        fam_counts[r["trap_family"]] = fam_counts.get(r["trap_family"], 0) + 1
    assert fam_counts == {"T1": 40, "T2": 30, "T3": 30, "T4": 24, "T5": 24, "T6": 16, "T7": 16}, fam_counts

    for r in eval_main:
        if r["trap_family"] == "T7":
            tok = r["trap_meta"]["approx_tokens"]
            raw_len = len(r["state"]) if isinstance(r["state"], str) else len(json.dumps(r["state"], ensure_ascii=False))
            if r["lang"] == "en":
                assert 6000 <= raw_len <= 10000, f"T7 EN char_len out of range in {r['case_id']}: {raw_len}"
            else:
                assert 4500 <= raw_len <= 8000, f"T7 RU char_len out of range in {r['case_id']}: {raw_len}"
            assert 1500 <= tok <= 2500, f"T7 approx_tokens out of range in {r['case_id']}: {tok}"
            assert 24 <= r["trap_meta"]["n_fragments"] <= 36
            assert 6 <= r["trap_meta"]["n_groups"] <= 8

    return {
        "calib_cases": len(splits["calib.jsonl"]),
        "calib_inert_total": calib_inert_total,
        "eval_main_cases": len(eval_main),
        "eval_main_by_family": fam_counts,
        "eval_b4_records": len(splits["eval_b4_order.jsonl"]),
        "eval_b7_cases": len(splits["eval_b7_multiq.jsonl"]),
    }


def build_all_e2_splits(
    calib_seed: int = CALIB_SEED,
    eval_seed: int = EVAL_SEED,
) -> dict[str, list[dict[str, Any]]]:
    """Build and validate all four deterministic Stage E2 dataset splits."""
    splits = {
        "calib.jsonl": build_calib_split(seed=calib_seed),
        "eval_main.jsonl": build_eval_main_split(seed=eval_seed),
        "eval_b4_order.jsonl": build_eval_b4_split(seed=eval_seed + 100),
        "eval_b7_multiq.jsonl": build_eval_b7_split(seed=eval_seed + 200),
    }
    validate_all_splits(splits)
    return splits


def write_e2_suite(
    out_dir: str | Path,
    calib_seed: int = CALIB_SEED,
    eval_seed: int = EVAL_SEED,
) -> dict[str, Any]:
    """Generate all E2 JSONL splits plus deterministic `manifest.sha256`."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    splits = build_all_e2_splits(calib_seed=calib_seed, eval_seed=eval_seed)
    summary = validate_all_splits(splits)

    hashes: dict[str, str] = {}
    for fname in sorted(splits.keys()):
        fpath = out_path / fname
        write_jsonl(fpath, splits[fname])
        hashes[fname] = sha256_file(fpath)

    manifest_path = out_path / "manifest.sha256"
    manifest_lines = [f"{hashes[fname]}  {fname}" for fname in sorted(hashes.keys())]
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8", newline="\n")

    return {
        "out_dir": str(out_path).replace("\\", "/"),
        "calib_seed": calib_seed,
        "eval_seed": eval_seed,
        "summary": summary,
        "sha256": hashes,
        "manifest_path": str(manifest_path).replace("\\", "/"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deterministic Stage E2 dev & trap suite.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw/e2_dev"))
    parser.add_argument("--calib-seed", type=int, default=CALIB_SEED)
    parser.add_argument("--eval-seed", type=int, default=EVAL_SEED)
    args = parser.parse_args()

    result = write_e2_suite(out_dir=args.out_dir, calib_seed=args.calib_seed, eval_seed=args.eval_seed)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
