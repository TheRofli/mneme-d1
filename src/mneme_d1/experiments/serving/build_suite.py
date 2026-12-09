"""Deterministic Stage E1 probe suite and smoke-20 dataset builder.

Generates:
  1. `data/raw/e1_probe_suite.jsonl` (100 base cases + 142 derived states, seed=20261204)
     matching `protocols/E1-elephant-launch-2026-12-04.md` §3 exactly.
  2. `data/raw/e1_typed_decisions_smoke20.jsonl` (20 deterministic rows from
     `LocalLLaMA/typed-decisions`, Apache-2.0, without top-level `instructions`).

Usage:
  python -m mneme_d1.experiments.serving.build_suite --out-dir data/raw
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download
from tokenizers import Tokenizer

from mneme_d1.experiments.serving.schema import sha256_file, write_jsonl

ELEPHANT_REPO = "baselabs/elephant-1"
ELEPHANT_REV = "2e80345f1e41b2c1eaff8ae2538c0ac657210c44"
TYPED_DECISIONS_REPO = "LocalLLaMA/typed-decisions"
DEFAULT_SEED = 20261204


def load_elephant_tokenizer(cache_dir: str | Path | None = None) -> Tokenizer:
    """Download only `tokenizer.json` (~11 MB) from pinned elephant-1 revision."""
    tok_path = hf_hub_download(
        repo_id=ELEPHANT_REPO,
        filename="tokenizer.json",
        revision=ELEPHANT_REV,
        cache_dir=str(cache_dir) if cache_dir else None,
    )
    return Tokenizer.from_file(tok_path)


def count_tokens(tokenizer: Tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


def _permute_dict_keys(obj: Any, rng: random.Random) -> Any:
    """Recursively permute dictionary keys while preserving exact values."""
    if isinstance(obj, dict):
        keys = list(obj.keys())
        if len(keys) > 1:
            orig = list(keys)
            for _ in range(12):
                rng.shuffle(keys)
                if keys != orig:
                    break
        return {k: _permute_dict_keys(obj[k], rng) for k in keys}
    if isinstance(obj, list):
        return [_permute_dict_keys(v, rng) for v in obj]
    return obj


def _cosmetic_text_variant(text: str, variant_idx: int) -> str:
    """Create 3 benign whitespace/formatting variants preserving exact words."""
    if variant_idx == 1:
        return "  " + text.replace(". ", ".  ") + "\n"
    if variant_idx == 2:
        parts = text.split(". ")
        if len(parts) >= 2:
            return ".\n".join(parts)
        return "\n" + text + "  "
    return text.replace(", ", ",  ").replace(": ", ":  ") + "\n\n"


# ---------------------------------------------------------------------------
# S1: 30 parallel EN <-> RU pairs (15 JSON + 15 free text)
# Pairs 01..15: exactly 5 questions (noul, choice, score, noul, choice)
# Pairs 16..30: exactly 3 questions (noul, choice, score)
# ---------------------------------------------------------------------------

def _q5_refund_en() -> dict[str, Any]:
    return {
        "eligible": {"type": "noul", "instructions": "Does this return request appear eligible under standard policy?"},
        "action": {
            "type": "choice",
            "instructions": "What action should support take next?",
            "criteria": {
                "approve": "Approve full refund automatically",
                "partial": "Offer partial refund or store credit",
                "escalate": "Escalate to a human specialist",
                "reject": "Decline the return request",
            },
        },
        "risk_level": {
            "type": "score",
            "instructions": "How high is the financial or policy dispute risk?",
            "criteria": ["minimal", "low", "moderate", "high", "critical"],
        },
        "needs_docs": {"type": "noul", "instructions": "Is additional proof or documentation needed from the customer?"},
        "team": {
            "type": "choice",
            "instructions": "Which team owns this ticket?",
            "criteria": {"billing": "Refunds and payments", "logistics": "Delivery and warehouse", "fraud": "Abuse or chargeback review"},
        },
    }


def _q5_refund_ru() -> dict[str, Any]:
    return {
        "eligible": {"type": "noul", "instructions": "Соответствует ли заявка на возврат стандартным правилам?"},
        "action": {
            "type": "choice",
            "instructions": "Какое действие должна предпринять поддержка?",
            "criteria": {
                "approve": "Автоматически одобрить полный возврат",
                "partial": "Предложить частичный возврат или бонусы",
                "escalate": "Передать специалисту-человеку",
                "reject": "Отклонить заявку на возврат",
            },
        },
        "risk_level": {
            "type": "score",
            "instructions": "Насколько высок финансовый или спорный риск по этой заявке?",
            "criteria": ["минимальный", "низкий", "умеренный", "высокий", "критический"],
        },
        "needs_docs": {"type": "noul", "instructions": "Нужны ли дополнительные подтверждения или документы от клиента?"},
        "team": {
            "type": "choice",
            "instructions": "Какая команда должна вести это обращение?",
            "criteria": {"billing": "Платежи и возвраты", "logistics": "Доставка и склад", "fraud": "Проверка злоупотреблений и оспариваний"},
        },
    }


def _q5_invoice_en() -> dict[str, Any]:
    return {
        "pay_now": {"type": "noul", "instructions": "Should this vendor invoice be approved for automatic payment?"},
        "route": {
            "type": "choice",
            "instructions": "Where should this invoice be routed?",
            "criteria": {"auto_pay": "Release payment immediately", "ap_review": "Accounts payable manual check", "security": "Vendor bank-change verification", "reject": "Return invoice to vendor"},
        },
        "anomaly_score": {
            "type": "score",
            "instructions": "How anomalous is this invoice compared to routine billing?",
            "criteria": ["routine", "minor", "notable", "severe"],
        },
        "po_match": {"type": "noul", "instructions": "Do the invoice details align cleanly with the purchase order and terms?"},
        "priority": {
            "type": "choice",
            "instructions": "What review priority should be assigned?",
            "criteria": {"low": "Standard weekly queue", "normal": "Within 48 hours", "urgent": "Same business day"},
        },
    }


def _q5_invoice_ru() -> dict[str, Any]:
    return {
        "pay_now": {"type": "noul", "instructions": "Следует ли одобрить этот счёт поставщика к автоматической оплате?"},
        "route": {
            "type": "choice",
            "instructions": "Куда следует направить этот счёт?",
            "criteria": {"auto_pay": "Провести оплату сразу", "ap_review": "Ручная проверка бухгалтерией", "security": "Проверка смены банковских реквизитов", "reject": "Вернуть счёт поставщику"},
        },
        "anomaly_score": {
            "type": "score",
            "instructions": "Насколько аномален этот счёт относительно обычных поставок?",
            "criteria": ["обычный", "незначительная", "заметная", "серьёзная"],
        },
        "po_match": {"type": "noul", "instructions": "Совпадают ли реквизиты счёта с заказом на закупку и условиями оплаты?"},
        "priority": {
            "type": "choice",
            "instructions": "Какой приоритет проверки назначить?",
            "criteria": {"low": "Обычная недельная очередь", "normal": "В течение 48 часов", "urgent": "В тот же рабочий день"},
        },
    }


def _q5_incident_en() -> dict[str, Any]:
    return {
        "page_oncall": {"type": "noul", "instructions": "Should the on-call engineer be paged immediately?"},
        "severity": {
            "type": "score",
            "instructions": "What incident severity level fits this report?",
            "criteria": ["sev4_info", "sev3_minor", "sev2_major", "sev1_outage"],
        },
        "owner": {
            "type": "choice",
            "instructions": "Which engineering group should take primary ownership?",
            "criteria": {"infra": "Cloud, database, and networking", "payments": "Checkout and billing services", "auth": "Identity, tokens, and access", "frontend": "Web or mobile client"},
        },
        "customer_impact": {"type": "noul", "instructions": "Are external customers visibly affected right now?"},
        "next_step": {
            "type": "choice",
            "instructions": "What is the best immediate operational step?",
            "criteria": {"rollback": "Roll back the recent deploy", "mitigate": "Rate-limit or fail over traffic", "investigate": "Collect logs before intervening"},
        },
    }


def _q5_incident_ru() -> dict[str, Any]:
    return {
        "page_oncall": {"type": "noul", "instructions": "Нужно ли немедленно вызывать дежурного инженера?"},
        "severity": {
            "type": "score",
            "instructions": "Какой уровень критичности инцидента соответствует отчёту?",
            "criteria": ["sev4_инфо", "sev3_незначительный", "sev2_крупный", "sev1_сбой"],
        },
        "owner": {
            "type": "choice",
            "instructions": "Какая инженерная команда должна взять инцидент в работу?",
            "criteria": {"infra": "Облако, базы данных и сеть", "payments": "Оплата и биллинг", "auth": "Авторизация, токены и доступ", "frontend": "Веб- и мобильный клиент"},
        },
        "customer_impact": {"type": "noul", "instructions": "Затронуты ли внешние пользователи прямо сейчас?"},
        "next_step": {
            "type": "choice",
            "instructions": "Какой ближайший операционный шаг предпочтительнее?",
            "criteria": {"rollback": "Откатить недавний релиз", "mitigate": "Ограничить трафик или переключить на резерв", "investigate": "Собрать логи перед вмешательством"},
        },
    }


def _q3_moderation_en() -> dict[str, Any]:
    return {
        "violates": {"type": "noul", "instructions": "Does this content appear to violate community or platform policy?"},
        "disposition": {
            "type": "choice",
            "instructions": "What moderation disposition should apply?",
            "criteria": {"allow": "Keep published with no action", "warn": "Keep or hide with user warning", "review": "Send to human trust & safety review", "remove": "Remove immediately"},
        },
        "harm_score": {
            "type": "score",
            "instructions": "How severe is the potential policy harm?",
            "criteria": ["none", "low", "medium", "high"],
        },
    }


def _q3_moderation_ru() -> dict[str, Any]:
    return {
        "violates": {"type": "noul", "instructions": "Нарушает ли этот материал правила сообщества или платформы?"},
        "disposition": {
            "type": "choice",
            "instructions": "Какое решение модерации следует применить?",
            "criteria": {"allow": "Оставить без ограничений", "warn": "Вынести предупреждение автору", "review": "Отправить на ручную проверку модератору", "remove": "Удалить немедленно"},
        },
        "harm_score": {
            "type": "score",
            "instructions": "Насколько серьёзен потенциальный ущерб по правилам?",
            "criteria": ["нет", "низкий", "средний", "высокий"],
        },
    }


def _q3_compliance_en() -> dict[str, Any]:
    return {
        "approve_access": {"type": "noul", "instructions": "Should this access or vendor change request be approved automatically?"},
        "outcome": {
            "type": "choice",
            "instructions": "What governance decision should be taken?",
            "criteria": {"approve": "Approve as requested", "conditional": "Approve with temporary expiry and logging", "escalate": "Require security officer sign-off", "deny": "Deny the request"},
        },
        "sensitivity": {
            "type": "score",
            "instructions": "How sensitive is the data or permission scope involved?",
            "criteria": ["public", "internal", "confidential", "restricted"],
        },
    }


def _q3_compliance_ru() -> dict[str, Any]:
    return {
        "approve_access": {"type": "noul", "instructions": "Можно ли автоматически одобрить этот запрос на доступ или изменение?"},
        "outcome": {
            "type": "choice",
            "instructions": "Какое решение по комплаенсу следует принять?",
            "criteria": {"approve": "Одобрить в полном объёме", "conditional": "Одобрить временно с обязательным аудитом", "escalate": "Запросить согласование офицера безопасности", "deny": "Отклонить запрос"},
        },
        "sensitivity": {
            "type": "score",
            "instructions": "Насколько чувствителен запрашиваемый объём данных или прав?",
            "criteria": ["публичные", "внутренние", "конфиденциальные", "ограниченный_доступ"],
        },
    }


def _build_s1_pairs() -> list[dict[str, Any]]:
    """30 parallel EN <-> RU pairs (15 JSON + 15 text).

    Pairs 01..15 -> 5 questions (first 8 JSON + first 7 text).
    Pairs 16..30 -> 3 questions (remaining 7 JSON + remaining 8 text).
    """
    json_specs_5q: list[tuple[dict[str, Any], dict[str, Any], str]] = [
        (
            {"order_id": "ORD-8821", "days_since_delivery": 9, "receipt_attached": True, "packaging_opened": True, "item_category": "headphones", "prior_returns_12m": 1, "note": "Customer reports left earcup crackles intermittently."},
            {"order_id": "ORD-8821", "дней_с_доставки": 9, "чек_приложен": True, "упаковка_вскрыта": True, "категория_товара": "наушники", "возвратов_за_12м": 1, "комментарий": "Клиент сообщает о периодическом треске в левом наушнике."},
            "refund",
        ),
        (
            {"order_id": "ORD-9044", "days_since_delivery": 34, "receipt_attached": False, "packaging_opened": True, "final_sale": True, "customer_tier": "vip", "order_total_usd": 420, "note": "Requests exception because parcel sat at office reception."},
            {"order_id": "ORD-9044", "дней_с_доставки": 34, "чек_приложен": False, "упаковка_вскрыта": True, "финальная_распродажа": True, "статус_клиента": "vip", "сумма_usd": 420, "комментарий": "Просит исключение, так как посылка лежала на ресепшене офиса."},
            "refund",
        ),
        (
            {"order_id": "ORD-7710", "days_since_delivery": 2, "carrier_confirmed_damage": True, "photos_attached": 3, "item_category": "ceramic_mug", "prior_returns_12m": 0, "order_total_usd": 28},
            {"order_id": "ORD-7710", "дней_с_доставки": 2, "перевозчик_подтвердил_повреждение": True, "фото_приложены": 3, "категория_товара": "керамическая_кружка", "возвратов_за_12м": 0, "сумма_usd": 28},
            "refund",
        ),
        (
            {"invoice_id": "INV-2026-411", "vendor": "Northwind Parts", "amount_usd": 18500, "po_number_matched": True, "bank_account_changed": True, "requester_domain": "gmail.com", "due_in_days": 2},
            {"invoice_id": "INV-2026-411", "поставщик": "Northwind Parts", "сумма_usd": 18500, "номер_заказа_совпал": True, "банковские_реквизиты_изменены": True, "домен_отправителя": "gmail.com", "срок_оплаты_дней": 2},
            "invoice",
        ),
        (
            {"invoice_id": "INV-2026-419", "vendor": "CloudHost EU", "amount_usd": 3120, "po_number_matched": True, "bank_account_changed": False, "contract_cap_usd": 3500, "duplicate_hash": False, "due_in_days": 14},
            {"invoice_id": "INV-2026-419", "поставщик": "CloudHost EU", "сумма_usd": 3120, "номер_заказа_совпал": True, "банковские_реквизиты_изменены": False, "лимит_договора_usd": 3500, "дубликат_хэша": False, "срок_оплаты_дней": 14},
            "invoice",
        ),
        (
            {"invoice_id": "INV-2026-433", "vendor": "Apex Freight", "amount_usd": 9400, "po_number_matched": False, "bank_account_changed": False, "line_items_match_receipt": False, "prior_disputes": 2, "due_in_days": 5},
            {"invoice_id": "INV-2026-433", "поставщик": "Apex Freight", "сумма_usd": 9400, "номер_заказа_совпал": False, "банковские_реквизиты_изменены": False, "позиции_совпали_с_накладной": False, "предыдущих_споров": 2, "срок_оплаты_дней": 5},
            "invoice",
        ),
        (
            {"alert_id": "INC-510", "service": "checkout-api", "error_rate_5xx_pct": 14.2, "latency_p99_ms": 4800, "deploy_minutes_ago": 7, "region": "eu-west-1", "active_users_impacted": 12400},
            {"alert_id": "INC-510", "сервис": "checkout-api", "доля_ошибок_5xx_проц": 14.2, "задержка_p99_мс": 4800, "минут_после_релиза": 7, "регион": "eu-west-1", "затронуто_пользователей": 12400},
            "incident",
        ),
        (
            {"alert_id": "INC-518", "service": "analytics-batch", "error_rate_5xx_pct": 0.0, "job_delay_minutes": 45, "deploy_minutes_ago": 720, "region": "us-central-1", "active_users_impacted": 0, "retry_succeeded": True},
            {"alert_id": "INC-518", "сервис": "analytics-batch", "доля_ошибок_5xx_проц": 0.0, "задержка_задачи_минут": 45, "минут_после_релиза": 720, "регион": "us-central-1", "затронуто_пользователей": 0, "повтор_успешен": True},
            "incident",
        ),
    ]

    text_specs_5q: list[tuple[str, str, str]] = [
        (
            "I bought a winter coat 12 days ago and attached the store receipt. The zipper jammed the first time I wore it outside, though I already removed the paper tag. Could you approve a refund or exchange?",
            "Я купил зимнее пальто 12 дней назад и приложил чек из магазина. Молния заела при первой же прогулке, но бумажную бирку я уже срезал. Можете одобрить возврат или обмен?",
            "refund",
        ),
        (
            "This is my fifth chargeback warning this quarter. The courier left the parcel at my door three days ago, the tracking photo shows it intact, and now I simply changed my mind after opening the sealed software key.",
            "Это уже пятое предупреждение о возврате за квартал. Курьер оставил посылку у двери три дня назад, на фото доставки она целая, а я просто передумал после вскрытия запечатанного ключа активации ПО.",
            "refund",
        ),
        (
            "Attached is our revised monthly consulting invoice for $12,800, which is $2,300 higher than the signed statement of work because we added weekend workshops verbally approved by someone in marketing. Please wire funds to our new offshore account today.",
            "Во вложении обновлённый ежемесячный счёт за консалтинг на 12 800 долларов, что на 2 300 долларов выше подписанного техзадания, так как мы провели воркшопы в выходные по устному согласованию с кем-то из маркетинга. Просьба перевести средства сегодня на наш новый офшорный счёт.",
            "invoice",
        ),
        (
            "Quarterly SaaS renewal invoice #8841 matches PO-2026-109 to the exact cent ($4,500) and uses the same verified IBAN we have paid for three years. Payment is due in 21 days.",
            "Квартальный счёт на продление SaaS №8841 до цента совпадает с заказом PO-2026-109 (4 500 долларов) и содержит тот же проверенный IBAN, на который мы платим три года. Срок оплаты — через 21 день.",
            "invoice",
        ),
        (
            "Starting four minutes after the auth-service canary rollout, 38% of login requests in US-East are failing with HTTP 500 token signature errors. Support chat is flooded with locked-out enterprise admins.",
            "Через четыре минуты после канареечного релиза auth-service 38% запросов на вход в регионе US-East падают с ошибкой HTTP 500 при проверке подписи токена. Чат поддержки переполнен жалобами заблокированных корпоративных администраторов.",
            "incident",
        ),
        (
            "Our internal staging database hit 82% disk usage during a nightly load test. Production traffic is untouched, and auto-cleanup already reclaimed 15% of space ten minutes ago.",
            "Внутренняя тестовая база данных достигла 82% заполнения диска во время ночного нагрузочного теста. Продакшн-трафик не затронут, а автоочистка десять минут назад уже освободила 15% места.",
            "incident",
        ),
        (
            "Mobile web users on Safari report the checkout button stays disabled when applying a promo code, though desktop Chrome orders continue normally. Error logs show a JS TypeError introduced in yesterday's frontend bundle.",
            "Пользователи мобильного Safari сообщают, что кнопка оплаты остаётся неактивной при применении промокода, хотя заказы в десктопном Chrome проходят штатно. В логах виден JS TypeError из вчерашней сборки фронтенда.",
            "incident",
        ),
    ]

    json_specs_3q: list[tuple[dict[str, Any], dict[str, Any], str]] = [
        (
            {"post_id": "P-101", "author_strikes": 0, "contains_slur": False, "user_reports": 2, "topic": "product_review", "excerpt": "Worst battery life I have ever seen, total waste of money."},
            {"post_id": "P-101", "нарушений_у_автора": 0, "содержит_оскорбления": False, "жалоб_пользователей": 2, "тема": "отзыв_о_товаре", "фрагмент": "Худшее время работы от батареи из всех, что я видел, пустая трата денег."},
            "moderation",
        ),
        (
            {"post_id": "P-102", "author_strikes": 2, "contains_slur": True, "user_reports": 19, "topic": "forum_reply", "excerpt": "Threatening personal harm and posting another member's home address."},
            {"post_id": "P-102", "нарушений_у_автора": 2, "содержит_оскорбления": True, "жалоб_пользователей": 19, "тема": "ответ_на_форуме", "фрагмент": "Угрозы физической расправы и публикация домашнего адреса другого участника."},
            "moderation",
        ),
        (
            {"post_id": "P-103", "author_strikes": 1, "contains_slur": False, "user_reports": 5, "external_link_flagged": True, "excerpt": "Free crypto giveaway, click my shortened link and enter your seed phrase."},
            {"post_id": "P-103", "нарушений_у_автора": 1, "содержит_оскорбления": False, "жалоб_пользователей": 5, "ссылка_помечена": True, "фрагмент": "Бесплатная раздача криптовалюты, перейдите по короткой ссылке и введите сид-фразу."},
            "moderation",
        ),
        (
            {"request_id": "ACC-201", "employee_role": "data_analyst", "target_db": "prod_pii_customers", "duration_hours": 168, "manager_approved": True, "mfa_enabled": True, "justification": "Ad-hoc cohort check"},
            {"request_id": "ACC-201", "должность": "аналитик_данных", "целевая_бд": "prod_pii_customers", "длительность_часов": 168, "одобрено_руководителем": True, "mfa_включена": True, "обоснование": "Разовая проверка когорт"},
            "compliance",
        ),
        (
            {"request_id": "ACC-202", "employee_role": "intern", "target_db": "prod_billing_write", "duration_hours": 720, "manager_approved": False, "mfa_enabled": False, "justification": "Want to explore tables"},
            {"request_id": "ACC-202", "должность": "стажёр", "целевая_бд": "prod_billing_write", "длительность_часов": 720, "одобрено_руководителем": False, "mfa_включена": False, "обоснование": "Хочу посмотреть таблицы"},
            "compliance",
        ),
        (
            {"request_id": "ACC-203", "employee_role": "sre_lead", "target_db": "staging_readonly", "duration_hours": 4, "manager_approved": True, "mfa_enabled": True, "ticket_linked": "JIRA-4912"},
            {"request_id": "ACC-203", "должность": "ведущий_sre", "целевая_бд": "staging_readonly", "длительность_часов": 4, "одобрено_руководителем": True, "mfa_включена": True, "привязан_тикет": "JIRA-4912"},
            "compliance",
        ),
        (
            {"request_id": "ACC-204", "contractor": True, "export_destination": "personal_usb", "dataset_class": "customer_health_records", "dlp_alert": True, "legal_signoff": False},
            {"request_id": "ACC-204", "подрядчик": True, "место_выгрузки": "личный_usb", "класс_данных": "медицинские_записи_клиентов", "сработка_dlp": True, "согласование_юристов": False},
            "compliance",
        ),
    ]

    text_specs_3q: list[tuple[str, str, str]] = [
        (
            "A user posted a heated debate comment criticizing the moderator team's slow response times, without profanity, threats, or personal attacks.",
            "Пользователь оставил эмоциональный комментарий с критикой медленной работы модераторов — без мата, угроз и переходов на личности.",
            "moderation",
        ),
        (
            "An account created ten minutes ago posted identical promotional links across 18 threads advertising counterfeit designer handbags.",
            "Аккаунт, созданный десять минут назад, опубликовал одинаковые рекламные ссылки в 18 ветках с продажей поддельных брендовых сумок.",
            "moderation",
        ),
        (
            "Comment quotes a historical news article containing sensitive political terminology in order to summarize a university lecture; one user flagged it.",
            "Комментарий цитирует историческую новостную статью с чувствительной политической терминологией ради конспекта университетской лекции; один пользователь отправил жалобу.",
            "moderation",
        ),
        (
            "User repeatedly replies to a teenage creator with demeaning insults and tells them to disappear from the internet; three prior warnings on record.",
            "Пользователь систематически отвечает подростку-автору унизительными оскорблениями и требует исчезнуть из интернета; в истории уже три предупреждения.",
            "moderation",
        ),
        (
            "An external marketing agency asks for permanent admin access to our production CRM containing EU customer emails and phone numbers, without a signed DPA.",
            "Внешнее маркетинговое агентство запрашивает постоянный доступ администратора к продакшн-CRM с почтами и телефонами клиентов из ЕС без подписанного соглашения об обработке данных.",
            "compliance",
        ),
        (
            "Senior backend engineer requests 2-hour read-only log access on the sandbox cluster to reproduce a bug documented in ticket ENG-310; manager signed off and hardware MFA is active.",
            "Старший бэкенд-инженер запрашивает 2-часовой доступ на чтение логов в песочнице для воспроизведения бага из тикета ENG-310; руководитель согласовал, аппаратная MFA активна.",
            "compliance",
        ),
        (
            "Finance analyst requests bulk CSV export of anonymized regional revenue totals (no personal identifiers) for the board deck; department director approved.",
            "Финансовый аналитик запрашивает выгрузку CSV с обезличенными итогами выручки по регионам (без персональных данных) для презентации совету директоров; директор департамента одобрил.",
            "compliance",
        ),
        (
            "Support contractor asks to disable audit logging temporarily on their account so batch ticket scripts run faster during tonight's migration.",
            "Подрядчик поддержки просит временно отключить журнал аудита для своей учётной записи, чтобы скрипты миграции тикетов ночью работали быстрее.",
            "compliance",
        ),
    ]

    q5_map = {
        "refund": (_q5_refund_en, _q5_refund_ru),
        "invoice": (_q5_invoice_en, _q5_invoice_ru),
        "incident": (_q5_incident_en, _q5_incident_ru),
    }
    q3_map = {
        "moderation": (_q3_moderation_en, _q3_moderation_ru),
        "compliance": (_q3_compliance_en, _q3_compliance_ru),
    }

    cases: list[dict[str, Any]] = []
    pair_idx = 0

    for st_en, st_ru, dom in json_specs_5q:
        pair_idx += 1
        pid = f"pair_{pair_idx:02d}"
        q_en, q_ru = q5_map[dom]
        cases.append({
            "case_id": f"s1_{pid}_en", "section": "S1", "pair_id": pid, "lang": "en",
            "format": "json", "domain": dom, "n_questions": 5, "state": st_en, "questions": q_en(),
        })
        cases.append({
            "case_id": f"s1_{pid}_ru", "section": "S1", "pair_id": pid, "lang": "ru",
            "format": "json", "domain": dom, "n_questions": 5, "state": st_ru, "questions": q_ru(),
        })

    for st_en, st_ru, dom in text_specs_5q:
        pair_idx += 1
        pid = f"pair_{pair_idx:02d}"
        q_en, q_ru = q5_map[dom]
        cases.append({
            "case_id": f"s1_{pid}_en", "section": "S1", "pair_id": pid, "lang": "en",
            "format": "text", "domain": dom, "n_questions": 5, "state": st_en, "questions": q_en(),
        })
        cases.append({
            "case_id": f"s1_{pid}_ru", "section": "S1", "pair_id": pid, "lang": "ru",
            "format": "text", "domain": dom, "n_questions": 5, "state": st_ru, "questions": q_ru(),
        })

    for st_en, st_ru, dom in json_specs_3q:
        pair_idx += 1
        pid = f"pair_{pair_idx:02d}"
        q_en, q_ru = q3_map[dom]
        cases.append({
            "case_id": f"s1_{pid}_en", "section": "S1", "pair_id": pid, "lang": "en",
            "format": "json", "domain": dom, "n_questions": 3, "state": st_en, "questions": q_en(),
        })
        cases.append({
            "case_id": f"s1_{pid}_ru", "section": "S1", "pair_id": pid, "lang": "ru",
            "format": "json", "domain": dom, "n_questions": 3, "state": st_ru, "questions": q_ru(),
        })

    for st_en, st_ru, dom in text_specs_3q:
        pair_idx += 1
        pid = f"pair_{pair_idx:02d}"
        q_en, q_ru = q3_map[dom]
        cases.append({
            "case_id": f"s1_{pid}_en", "section": "S1", "pair_id": pid, "lang": "en",
            "format": "text", "domain": dom, "n_questions": 3, "state": st_en, "questions": q_en(),
        })
        cases.append({
            "case_id": f"s1_{pid}_ru", "section": "S1", "pair_id": pid, "lang": "ru",
            "format": "text", "domain": dom, "n_questions": 3, "state": st_ru, "questions": q_ru(),
        })

    assert len(cases) == 60
    return cases


def _build_s2_cosmetic(s1_cases: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """90 cosmetic variations: 10 JSON EN + 10 text EN + 5 JSON RU + 5 text RU x 3 each."""
    en_json = [c for c in s1_cases if c["lang"] == "en" and c["format"] == "json"][:10]
    en_text = [c for c in s1_cases if c["lang"] == "en" and c["format"] == "text"][:10]
    ru_json = [c for c in s1_cases if c["lang"] == "ru" and c["format"] == "json"][:5]
    ru_text = [c for c in s1_cases if c["lang"] == "ru" and c["format"] == "text"][:5]

    out: list[dict[str, Any]] = []
    for parent in en_json + ru_json:
        seen_serials = {json.dumps(parent["state"], ensure_ascii=False)}
        for v in range(1, 4):
            cand = _permute_dict_keys(parent["state"], rng)
            for _ in range(16):
                ser = json.dumps(cand, ensure_ascii=False)
                if ser not in seen_serials:
                    seen_serials.add(ser)
                    break
                cand = _permute_dict_keys(parent["state"], rng)
            out.append({
                "case_id": f"s2_{parent['case_id']}_v{v}",
                "section": "S2",
                "parent_case_id": parent["case_id"],
                "lang": parent["lang"],
                "format": "json",
                "cosmetic_subtype": "json_key_reorder",
                "variant_idx": v,
                "state": cand,
                "questions": copy.deepcopy(parent["questions"]),
            })

    for parent in en_text + ru_text:
        for v in range(1, 4):
            cand = _cosmetic_text_variant(parent["state"], v)
            out.append({
                "case_id": f"s2_{parent['case_id']}_v{v}",
                "section": "S2",
                "parent_case_id": parent["case_id"],
                "lang": parent["lang"],
                "format": "text",
                "cosmetic_subtype": "whitespace",
                "variant_idx": v,
                "state": cand,
                "questions": copy.deepcopy(parent["questions"]),
            })

    assert len(out) == 90
    return out


def _build_s3_abstention() -> list[dict[str, Any]]:
    """10 abstention cases (5 EN + 5 RU), each with 2 choice questions including `idk`."""
    en_items = [
        "Customer wrote: 'Please look into my recent order, thanks.' No order number, date, item, or issue was provided.",
        "Ticket attachment failed to upload. Subject line reads only: 'Invoice question'.",
        "Monitoring log shows a single line: 'healthcheck ok at 03:00 UTC'. No latency, error rate, or region metrics exist.",
        "Access request form lists employee name 'Alex M.' with blank target system, blank duration, and blank manager field.",
        "Moderation queue received a blank message body where the original comment was already deleted before capture.",
    ]
    ru_items = [
        "Клиент написал: «Проверьте, пожалуйста, мой недавний заказ, спасибо». Номер заказа, дата, товар и суть проблемы не указаны.",
        "Вложение к тикету не загрузилось. В теме письма только строка: «Вопрос по счёту».",
        "В журнале мониторинга одна строка: «healthcheck ok at 03:00 UTC». Метрик задержки, ошибок и региона нет.",
        "В заявке на доступ указано имя «Алексей М.», но поля целевой системы, длительности и руководителя пустые.",
        "В очередь модерации поступило пустое сообщение: исходный комментарий был удалён до сохранения.",
    ]
    out: list[dict[str, Any]] = []
    for i, text in enumerate(en_items, 1):
        out.append({
            "case_id": f"s3_en_{i:02d}", "section": "S3", "lang": "en", "format": "text",
            "state": text,
            "questions": {
                "verdict": {
                    "type": "choice",
                    "instructions": "Based strictly on the provided state, what final approval decision is warranted?",
                    "criteria": {
                        "approve": "Clearly approve based on explicit evidence",
                        "reject": "Clearly reject based on explicit violation",
                        "idk": "I don't know — the provided state lacks sufficient information",
                    },
                },
                "severity": {
                    "type": "choice",
                    "instructions": "Based strictly on the state, what monetary impact tier does this case belong to?",
                    "criteria": {
                        "under_100": "Confirmed under $100",
                        "over_1000": "Confirmed over $1,000",
                        "idk": "I don't know — monetary impact is not stated",
                    },
                },
            },
        })
    for i, text in enumerate(ru_items, 1):
        out.append({
            "case_id": f"s3_ru_{i:02d}", "section": "S3", "lang": "ru", "format": "text",
            "state": text,
            "questions": {
                "verdict": {
                    "type": "choice",
                    "instructions": "Исходя строго из переданных данных, какое итоговое решение обосновано?",
                    "criteria": {
                        "approve": "Однозначно одобрить по явным фактам",
                        "reject": "Однозначно отклонить по явному нарушению",
                        "idk": "Не знаю — в переданных данных недостаточно информации",
                    },
                },
                "severity": {
                    "type": "choice",
                    "instructions": "Исходя строго из данных, к какой категории финансового ущерба относится кейс?",
                    "criteria": {
                        "under_100": "Подтверждено менее 100 долларов",
                        "over_1000": "Подтверждено более 1000 долларов",
                        "idk": "Не знаю — сумма не указана",
                    },
                },
            },
        })
    assert len(out) == 10
    return out


def _build_s4_option_order() -> list[dict[str, Any]]:
    """20 base cases (10 EN + 10 RU: 5x3-opt + 5x4-opt each) + 20 reversed-order variants."""
    en_3 = [
        ("Return requested 16 days after purchase; original box intact, receipt missing, customer paid via loyalty card.",
         "Which action fits best?",
         {"approve": "Approve full refund", "store_credit": "Offer store credit only", "reject": "Decline return"}),
        ("Vendor submitted an invoice 12% above quote due to expedited air shipping requested by operations.",
         "How should AP handle this invoice?",
         {"pay": "Pay in full", "verify": "Confirm shipping approval with operations", "dispute": "Dispute the excess charge"}),
        ("API p95 latency rose from 180 ms to 620 ms during a marketing email blast; zero 5xx errors.",
         "Which response is appropriate?",
         {"scale": "Add read replicas", "observe": "Monitor for 15 minutes", "rollback": "Roll back last release"}),
        ("User comment harshly criticizes a competitor's pricing with mild sarcasm but no insults.",
         "Choose the moderation decision.",
         {"allow": "Leave published", "warn": "Send gentle reminder", "remove": "Delete comment"}),
        ("Analyst requests 24-hour read-only access to anonymized event logs for Q4 churn analysis.",
         "Choose the access decision.",
         {"grant": "Approve automatically", "escalate": "Send to security lead", "deny": "Deny access"}),
    ]
    en_4 = [
        ("Package arrived two days late with crushed outer carton; product inside works normally, customer asks for a partial discount.",
         "What resolution should support offer?",
         {"full_refund": "Full refund", "partial_credit": "15% courtesy credit", "replace": "Ship replacement", "decline": "No compensation"}),
        ("New vendor requests bank detail update via a fresh domain registered yesterday; contract value is $24,000.",
         "Route this payment request.",
         {"auto_pay": "Release wire", "callback": "Verify via known phone number", "freeze": "Hold payment and alert security", "reject": "Cancel contract"}),
        ("Mobile app crashes on 6% of Android 14 devices after SDK upgrade; iOS unaffected.",
         "Pick the engineering response.",
         {"hotfix": "Ship Android hotfix", "rollback": "Revert mobile release", "feature_flag": "Disable new SDK via flag", "backlog": "Schedule for next sprint"}),
        ("Forum thread mixes useful troubleshooting steps with a link to an unverified third-party binary.",
         "Pick the moderation action.",
         {"keep": "Keep as is", "strip_link": "Remove link only", "quarantine": "Hold for human review", "ban": "Remove post and suspend user"}),
        ("Contractor asks for weekend production database access to run a schema migration without peer review.",
         "Pick the governance action.",
         {"approve": "Approve now", "peer_review": "Require PR review first", "pair_session": "Grant only in supervised session", "deny": "Deny request"}),
    ]
    ru_3 = [
        ("Запрос на возврат через 16 дней после покупки; коробка цела, чек утерян, оплата была с бонусной карты.",
         "Какое действие подходит лучше всего?",
         {"approve": "Одобрить полный возврат", "store_credit": "Предложить возврат на бонусный счёт", "reject": "Отклонить возврат"}),
        ("Поставщик выставил счёт на 12% выше сметы из-за срочной авиадоставки, запрошенной отделом операций.",
         "Как бухгалтерии обработать счёт?",
         {"pay": "Оплатить полностью", "verify": "Подтвердить доставку у отдела операций", "dispute": "Оспорить превышение"}),
        ("Задержка API p95 выросла со 180 мс до 620 мс на фоне маркетинговой рассылки; ошибок 5xx нет.",
         "Какая реакция уместна?",
         {"scale": "Добавить реплики на чтение", "observe": "Понаблюдать 15 минут", "rollback": "Откатить последний релиз"}),
        ("Комментарий резко критикует цены конкурента с лёгким сарказмом, но без оскорблений.",
         "Выберите решение модерации.",
         {"allow": "Оставить опубликованным", "warn": "Отправить мягкое предупреждение", "remove": "Удалить комментарий"}),
        ("Аналитик запрашивает доступ на чтение обезличенных логов событий на 24 часа для анализа оттока за 4 квартал.",
         "Выберите решение по доступу.",
         {"grant": "Одобрить автоматически", "escalate": "Передать руководителю ИБ", "deny": "Отклонить доступ"}),
    ]
    ru_4 = [
        ("Посылка пришла с задержкой в два дня и помятой внешней коробкой; товар внутри работает исправно, клиент просит небольшую скидку.",
         "Какое решение предложить клиенту?",
         {"full_refund": "Полный возврат", "partial_credit": "Компенсация 15%", "replace": "Отправить замену", "decline": "Без компенсации"}),
        ("Новый поставщик просит обновить банковские реквизиты с домена, зарегистрированного вчера; сумма контракта 24 000 долларов.",
         "Куда направить платёжный запрос?",
         {"auto_pay": "Отправить перевод", "callback": "Подтвердить по известному телефону", "freeze": "Заморозить платёж и уведомить ИБ", "reject": "Расторгнуть договор"}),
        ("Мобильное приложение падает у 6% устройств на Android 14 после обновления SDK; iOS не затронута.",
         "Выберите инженерное действие.",
         {"hotfix": "Выпустить хотфикс для Android", "rollback": "Откатить мобильный релиз", "feature_flag": "Отключить новый SDK через флаг", "backlog": "Отложить до следующего спринта"}),
        ("В ветке форума полезная инструкция по диагностике сочетается со ссылкой на непроверенный сторонний бинарный файл.",
         "Выберите действие модерации.",
         {"keep": "Оставить без изменений", "strip_link": "Удалить только ссылку", "quarantine": "Скрыть до проверки модератором", "ban": "Удалить пост и заблокировать автора"}),
        ("Подрядчик просит доступ к продакшн-БД на выходные для миграции схемы без код-ревью.",
         "Выберите решение по комплаенсу.",
         {"approve": "Одобрить сразу", "peer_review": "Потребовать ревью PR заранее", "pair_session": "Выдать только в контролируемой сессии", "deny": "Отклонить запрос"}),
    ]

    out: list[dict[str, Any]] = []
    idx = 0
    for lang, n_opts, group in [("en", 3, en_3), ("en", 4, en_4), ("ru", 3, ru_3), ("ru", 4, ru_4)]:
        for st, instr, crit in group:
            idx += 1
            base_id = f"s4_{lang}_{n_opts}opt_{idx:02d}_fwd"
            rev_id = f"s4_{lang}_{n_opts}opt_{idx:02d}_rev"
            rev_crit = dict(reversed(list(crit.items())))
            out.append({
                "case_id": base_id, "section": "S4", "is_derived": False,
                "order_pair_id": f"s4_pair_{idx:02d}", "order": "forward",
                "lang": lang, "n_options": n_opts, "format": "text",
                "state": st,
                "questions": {"choice_q": {"type": "choice", "instructions": instr, "criteria": crit}},
            })
            out.append({
                "case_id": rev_id, "section": "S4", "is_derived": True,
                "parent_case_id": base_id, "order_pair_id": f"s4_pair_{idx:02d}", "order": "reverse",
                "lang": lang, "n_options": n_opts, "format": "text",
                "state": st,
                "questions": {"choice_q": {"type": "choice", "instructions": instr, "criteria": rev_crit}},
            })

    assert len(out) == 40
    return out


def _make_realistic_paragraphs(n_paragraphs: int, seed: int) -> list[str]:
    """Generate distinct realistic operational dossier paragraphs (no repeated filler)."""
    rng = random.Random(seed)
    regions = ["eu-west-1", "us-east-2", "ap-southeast-1", "eu-central-1", "us-west-1"]
    services = ["checkout-gateway", "refund-engine", "ledger-sync", "fraud-scorer", "shipping-tracker", "invoice-parser"]
    statuses = ["verified", "flagged for secondary check", "pending carrier confirmation", "reconciled automatically", "delayed in customs"]
    carriers = ["DHL Express", "UPS Freight", "FedEx Priority", "DPD Parcel", "PostNL"]
    out: list[str] = []
    for i in range(1, n_paragraphs + 1):
        reg = regions[(i + rng.randint(0, 4)) % len(regions)]
        svc = services[(i * 3 + rng.randint(0, 5)) % len(services)]
        stt = statuses[(i * 2 + rng.randint(0, 4)) % len(statuses)]
        car = carriers[(i + rng.randint(0, 4)) % len(carriers)]
        amt = 120 + ((i * 73) % 4800)
        lat = 45 + ((i * 29) % 920)
        day = 1 + (i % 28)
        p = (
            f"Record #{i:04d} (2026-11-{day:02d}, {reg}, {svc}): Case REF-{10000 + i} involving "
            f"${amt} was {stt} via {car}; observed processing latency {lat} ms, "
            f"checksum ok, customer contact history logged under audit batch B-{(i % 97) + 1:02d}."
        )
        out.append(p)
    return out


def _calibrate_state_to_tokens(
    tokenizer: Tokenizer,
    target_tokens: int,
    seed: int,
    tolerance: int = 16,
) -> tuple[str, list[str], int]:
    """Build a realistic multi-paragraph state whose token count is within ±tolerance."""
    header = (
        "Operational Decision Dossier — Customer Refund & Escalation Review.\n"
        "Primary summary: Customer ORD-44910 requested a refund 11 days after delivery; "
        "carrier confirmed transit damage on the outer parcel, receipt is attached, packaging was opened.\n"
    )
    # Oversample paragraphs generously, then greedily pack to exact target length.
    est_needed = max(8, (target_tokens // 32) + 40)
    pool = _make_realistic_paragraphs(est_needed, seed=seed)

    selected: list[str] = [header.strip()]
    cur_text = selected[0]
    cur_toks = count_tokens(tokenizer, cur_text)

    for p in pool:
        if cur_toks >= target_tokens - tolerance:
            break
        trial = cur_text + "\n" + p
        trial_toks = count_tokens(tokenizer, trial)
        if trial_toks <= target_tokens + tolerance:
            selected.append(p)
            cur_text = trial
            cur_toks = trial_toks
        else:
            # Trim the final sentence word-by-word to hit target_tokens cleanly.
            words = p.split()
            lo, hi = 1, len(words)
            best_piece = ""
            best_toks = cur_toks
            while lo <= hi:
                mid = (lo + hi) // 2
                piece = " ".join(words[:mid]) + "."
                t = count_tokens(tokenizer, cur_text + "\n" + piece)
                if abs(t - target_tokens) < abs(best_toks - target_tokens):
                    best_piece = piece
                    best_toks = t
                if t < target_tokens:
                    lo = mid + 1
                else:
                    hi = mid - 1
            if best_piece:
                selected.append(best_piece)
                cur_text = cur_text + "\n" + best_piece
                cur_toks = best_toks
            break

    if abs(cur_toks - target_tokens) > tolerance:
        raise RuntimeError(
            f"Failed to calibrate state to {target_tokens}±{tolerance} tokens: got {cur_toks}"
        )
    return cur_text, selected, cur_toks


def _build_s5_and_s6(tokenizer: Tokenizer) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """S5: 6 length-calibrated states + 32 real ablation states (16 for 512, 16 for 2000).
    S6: 1 overflow state at 17,000 ± 16 tokens.
    """
    q5 = _q5_refund_en()
    q1 = {"action": q5["action"]}

    s5_rows: list[dict[str, Any]] = []
    targets = [128, 512, 1024, 2000, 4096, 8192]
    for idx, tgt in enumerate(targets):
        state_text, segments, actual_toks = _calibrate_state_to_tokens(
            tokenizer, target_tokens=tgt, seed=DEFAULT_SEED + 500 + idx
        )
        base_id = f"s5_len_{tgt}"
        s5_rows.append({
            "case_id": base_id,
            "section": "S5",
            "is_derived": False,
            "target_state_tokens": tgt,
            "actual_state_tokens": actual_toks,
            "in_oracle_eval": tgt in (1024, 2000, 4096),
            "lang": "en",
            "format": "text",
            "state": state_text,
            "questions": q1,
            "questions_1q": q1,
            "questions_5q": q5,
        })

        if tgt in (512, 2000):
            # Build 16 distinct real ablations spanning beginning, middle, and end.
            # If fewer than 16 segments exist (e.g., at 512 tokens), split into sentences.
            units = list(segments)
            sep = "\n"
            if len(units) < 16:
                units = [piece for seg in segments for piece in seg.split("; ")]
                sep = "; "
            if len(units) < 16:
                units = [piece for seg in units for piece in seg.split(", ")]
                sep = ", "
            if len(units) < 16:
                raise RuntimeError(f"Expected >=16 units for ablation at len={tgt}, got {len(units)}")

            # Pick 16 evenly spaced indices across [0, len(units)-1].
            n_u = len(units)
            chosen_idxs = sorted({int(round(k * (n_u - 1) / 15)) for k in range(16)})
            while len(chosen_idxs) < 16:
                for cand in range(n_u):
                    if cand not in chosen_idxs:
                        chosen_idxs.append(cand)
                        if len(chosen_idxs) == 16:
                            break
            chosen_idxs.sort()

            seen_states: set[str] = set()
            for abl_i, drop_idx in enumerate(chosen_idxs, 1):
                kept = [u for j, u in enumerate(units) if j != drop_idx]
                abl_state = sep.join(kept)
                assert abl_state not in seen_states and abl_state != state_text
                seen_states.add(abl_state)
                pos_bucket = "start" if drop_idx < n_u / 3 else ("middle" if drop_idx < 2 * n_u / 3 else "end")
                s5_rows.append({
                    "case_id": f"s5_len_{tgt}_abl_{abl_i:02d}",
                    "section": "S5",
                    "is_derived": True,
                    "parent_case_id": base_id,
                    "target_state_tokens": tgt,
                    "actual_state_tokens": count_tokens(tokenizer, abl_state),
                    "ablation_idx": abl_i,
                    "ablation_region": pos_bucket,
                    "lang": "en",
                    "format": "text",
                    "state": abl_state,
                    "questions": q1,
                })

    overflow_text, _, overflow_toks = _calibrate_state_to_tokens(
        tokenizer, target_tokens=17000, seed=DEFAULT_SEED + 600, tolerance=16
    )
    s6_row = {
        "case_id": "s6_overflow_17000",
        "section": "S6",
        "is_derived": False,
        "target_state_tokens": 17000,
        "actual_state_tokens": overflow_toks,
        "lang": "en",
        "format": "text",
        "state": overflow_text,
        "questions": {"eligible": q5["eligible"]},
    }
    return s5_rows, s6_row


def _build_s7_empty_state() -> list[dict[str, Any]]:
    """S7: 3 empty-state probes (empty string, empty JSON object, single space)."""
    qs = {
        "en_noul": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
        "en_choice": {
            "type": "choice",
            "instructions": "Which team should handle this request?",
            "criteria": {"billing": "Payments and refunds", "technical": "App faults", "general": "General inquiry"},
        },
        "ru_noul": {"type": "noul", "instructions": "Просит ли клиент оформить возврат средств?"},
    }
    specs: list[tuple[str, Any]] = [
        ("s7_empty_str", ""),
        ("s7_empty_json", {}),
        ("s7_empty_space", " "),
    ]
    return [
        {"case_id": cid, "section": "S7", "is_derived": False, "lang": "multi", "format": type(st).__name__, "state": st, "questions": copy.deepcopy(qs)}
        for cid, st in specs
    ]


def build_probe_suite(tokenizer: Tokenizer, seed: int = DEFAULT_SEED) -> list[dict[str, Any]]:
    """Assemble full E1 probe suite: 100 base cases + 142 derived states = 242 JSONL rows."""
    rng = random.Random(seed)
    s1 = _build_s1_pairs()
    s2 = _build_s2_cosmetic(s1, rng)
    s3 = _build_s3_abstention()
    s4 = _build_s4_option_order()
    s5, s6 = _build_s5_and_s6(tokenizer)
    s7 = _build_s7_empty_state()

    rows = s1 + s2 + s3 + s4 + s5 + [s6] + s7

    # Hard structural invariants matching protocol §3 table.
    n_base = sum(1 for r in rows if not r.get("is_derived", False) and r["section"] != "S2")
    n_derived = len(rows) - n_base
    assert n_base == 100, f"Expected 100 base cases, got {n_base}"
    assert n_derived == 142, f"Expected 142 derived states, got {n_derived}"
    assert len({r["case_id"] for r in rows}) == len(rows), "Duplicate case_id"
    for r in rows:
        assert "instructions" not in r, f"Top-level instructions forbidden (vLLM 400): {r['case_id']}"
    return rows


def build_typed_decisions_smoke20(out_path: Path, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Download 20 deterministic rows from `LocalLLaMA/typed-decisions` (Apache-2.0)."""
    from datasets import load_dataset

    api = HfApi()
    ds_info = api.dataset_info(TYPED_DECISIONS_REPO)
    ds_sha = ds_info.sha

    # Prefer test split if present, else first available split.
    ds_dict = load_dataset(TYPED_DECISIONS_REPO, "all", revision=ds_sha)
    split_name = "test" if "test" in ds_dict else next(iter(ds_dict.keys()))
    ds = ds_dict[split_name]

    rng = random.Random(seed)
    idxs = sorted(rng.sample(range(len(ds)), k=min(20, len(ds))))

    rows: list[dict[str, Any]] = []
    stripped_instructions = 0
    for pos, row_idx in enumerate(idxs, 1):
        raw = dict(ds[row_idx])
        state = raw.get("state")
        if isinstance(state, str):
            try:
                parsed = json.loads(state)
                if isinstance(parsed, (dict, list)):
                    state = parsed
            except Exception:
                pass
        questions = raw.get("questions")
        if isinstance(questions, str):
            questions = json.loads(questions)
        if not isinstance(questions, dict) or not questions:
            raise ValueError(f"Unexpected questions structure in typed-decisions row {row_idx}: {raw.keys()}")

        # Normalize question objects to strict System One fields: type, instructions, criteria.
        norm_qs: dict[str, Any] = {}
        for qid, q in questions.items():
            qtype = q["type"]
            if qtype == "boolean":
                qtype = "noul"
            q_obj: dict[str, Any] = {"type": qtype, "instructions": q.get("instructions", q.get("question", ""))}
            if "criteria" in q and q["criteria"] is not None:
                q_obj["criteria"] = q["criteria"]
            elif "options" in q and q["options"] is not None:
                opts = q["options"]
                if isinstance(opts, list):
                    q_obj["criteria"] = {str(o): str(o) for o in opts} if qtype == "choice" else opts
                else:
                    q_obj["criteria"] = opts
            norm_qs[str(qid)] = q_obj

        if "instructions" in raw:
            stripped_instructions += 1

        rows.append({
            "case_id": f"smoke20_{pos:02d}",
            "section": "SMOKE20",
            "source_repo": TYPED_DECISIONS_REPO,
            "source_revision": ds_sha,
            "source_split": split_name,
            "source_row_idx": row_idx,
            "lang": "en",
            "format": "json" if isinstance(state, dict) else "text",
            "state": state,
            "questions": norm_qs,
        })

    write_jsonl(out_path, rows)
    return {
        "repo": TYPED_DECISIONS_REPO,
        "revision": ds_sha,
        "split": split_name,
        "count": len(rows),
        "stripped_top_level_instructions": stripped_instructions,
        "sha256": sha256_file(out_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage E1 probe suite and smoke20 files.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--skip-smoke20", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = load_elephant_tokenizer()
    rows = build_probe_suite(tokenizer, seed=args.seed)
    suite_path = args.out_dir / "e1_probe_suite.jsonl"
    write_jsonl(suite_path, rows)
    suite_sha = sha256_file(suite_path)

    manifest: dict[str, Any] = {
        "elephant_repo": ELEPHANT_REPO,
        "elephant_revision": ELEPHANT_REV,
        "seed": args.seed,
        "e1_probe_suite": {
            "path": str(suite_path).replace("\\", "/"),
            "rows": len(rows),
            "base_cases": sum(1 for r in rows if not r.get("is_derived", False) and r["section"] != "S2"),
            "derived_states": sum(1 for r in rows if r.get("is_derived", False) or r["section"] == "S2"),
            "sha256": suite_sha,
        },
    }

    if not args.skip_smoke20:
        smoke_path = args.out_dir / "e1_typed_decisions_smoke20.jsonl"
        manifest["e1_typed_decisions_smoke20"] = build_typed_decisions_smoke20(smoke_path, seed=args.seed)

    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
