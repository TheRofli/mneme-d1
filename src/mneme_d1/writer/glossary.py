"""Deterministic 6-language business/technical glossary for `mneme-d1` writer (`Э4-B`).

Covers documented P4b/P6 translation failures and the 10 isolated `E4-Train` domains ONLY.
STRICT ANTI-OVERFITTING RULE (`protocols/E4-writer-lora-2026-12-05.md` §3.2):
- ZERO terms specific to held-out new eval domains (`patent_screening`, `fleet_maintenance`)
  or quarantined `E3-Test` domains (`insurance_claim`, `clinical_triage`, `procurement_approval`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from mneme_d1.writer.format_v2 import SUPPORTED_LANGS

# Forbidden terms belonging to held-out new eval domains or E3-Test quarantine.
# Verified by unit tests to NEVER appear in `GLOSSARY_ENTRIES`.
FORBIDDEN_HELD_OUT_GLOSSARY_TERMS: frozenset[str] = frozenset(
    {
        # patent_screening (held-out new eval domain)
        "prior_art",
        "cpc_class",
        "patent",
        "patent_claim",
        "office_action",
        "novelty_score",
        "examiner_search",
        "filing_priority",
        # fleet_maintenance (held-out new eval domain)
        "fleet",
        "odometer",
        "brake_pad",
        "engine_code",
        "preventive_maintenance",
        "tire_tread",
        "hydraulic_pressure",
        "vehicle_grounding",
        # E3-Test quarantine domains (insurance_claim, clinical_triage, procurement_approval)
        "deductible",
        "adjuster",
        "policy_lapsed",
        "repudiate",
        "clinical_triage",
        "discharge_window",
        "nurse_callback",
        "requisition",
        "purchase_order",
        "cfo_review",
    }
)


@dataclass(frozen=True)
class GlossaryEntry:
    term: str
    aliases: tuple[str, ...]
    canonical: dict[str, str]
    bad_patterns: dict[str, tuple[str, ...]]


def _entry(
    term: str,
    aliases: tuple[str, ...],
    *,
    en: str,
    ru: str,
    es: str,
    de: str,
    fr: str,
    zh: str,
    bad_ru: tuple[str, ...] = (),
    bad_es: tuple[str, ...] = (),
    bad_de: tuple[str, ...] = (),
    bad_fr: tuple[str, ...] = (),
    bad_zh: tuple[str, ...] = (),
    bad_en: tuple[str, ...] = (),
) -> GlossaryEntry:
    return GlossaryEntry(
        term=term,
        aliases=aliases,
        canonical={"en": en, "ru": ru, "es": es, "de": de, "fr": fr, "zh": zh},
        bad_patterns={
            "en": bad_en,
            "ru": bad_ru,
            "es": bad_es,
            "de": bad_de,
            "fr": bad_fr,
            "zh": bad_zh,
        },
    )


# 40 deterministic entries strictly scoped to P4b/P6 failure modes + 10 E4-Train domains.
_RAW_ENTRIES: tuple[GlossaryEntry, ...] = (
    # --- P4b / P6 documented failure terms ---
    _entry(
        "final_sale",
        ("final_sale", "final sale", "is_final_sale"),
        en="final-sale item (non-returnable)",
        ru="товар без права возврата (невозвратный товар)",
        es="artículo de venta final (sin devolución)",
        de="vom Umtausch ausgeschlossener Artikel",
        fr="article en vente ferme (non remboursable)",
        zh="不可退换商品（最终销售条款）",
        bad_ru=(
            r"финальн\w*\s+распродаж\w*",
            r"окончательн\w*\s+распродаж\w*",
            r"\bраспродаж\w*\b",
            r"\bfinal[\s_]+sale\b",
        ),
        bad_es=(r"\bfinal[\s_]+sale\b",),
        bad_de=(r"\bfinal[\s_]+sale\b",),
        bad_fr=(r"\bfinal[\s_]+sale\b",),
        bad_zh=(r"最终大促|清仓甩卖", r"\bfinal[\s_]+sale\b"),
    ),
    _entry(
        "strikes",
        ("strikes", "prior_strikes", "policy_strikes", "violation_strikes"),
        en="confirmed policy strikes / warnings",
        ru="подтверждённые нарушения / предупреждения",
        es="infracciones o advertencias confirmadas",
        de="bestätigte Regelverstöße / Verwarnungen",
        fr="avertissements ou infractions confirmés",
        zh="已确认的违规警告次数",
        bad_ru=(
            r"\bstrikes?\b",
            r"\b\d+\s+строк\b",
            r"\bстрок[аи]?\b",
            r"\bзабастов\w*\b",
            r"\bударов\b",
        ),
        bad_es=(r"\bstrikes?\b", r"\bhuelgas?\b"),
        bad_de=(r"\bstrikes?\b", r"\bstreiks?\b"),
        bad_fr=(r"\bstrikes?\b", r"\bgrèves?\b"),
        bad_zh=(r"\bstrikes?\b", r"罢工"),
    ),
    _entry(
        "payslip",
        ("payslip", "pay_slip", "verified_by_payslip", "salary_slip"),
        en="payslip / earnings statement",
        ru="расчётный лист (справка о доходах)",
        es="nómina o comprobante salarial",
        de="Gehaltsabrechnung / Lohnzettel",
        fr="bulletin de paie",
        zh="工资单（收入证明）",
        bad_ru=(
            r"плат[её]жн\w*\s+slip",
            r"\bslip\b",
            r"\bслип\w*\b",
            r"\bpayslip\b",
        ),
        bad_es=(r"\bpayslip\b",),
        bad_de=(r"\bpayslip\b",),
        bad_fr=(r"\bpayslip\b",),
        bad_zh=(r"\bpayslip\b",),
    ),
    _entry(
        "payment_to_income",
        ("payment_to_income", "payment-to-income", "pti_ratio"),
        en="payment-to-income ratio",
        ru="отношение платежа к доходу",
        es="relación pago-ingreso",
        de="Verhältnis von Rate zu Einkommen",
        fr="ratio paiement sur revenu",
        zh="还款收入比",
        bad_ru=(
            r"доход\w*\s+на\s+погашение\s+долга",
            r"\bpayment[\s_-]+to[\s_-]+income\b",
        ),
        bad_es=(r"\bpayment[\s_-]+to[\s_-]+income\b",),
        bad_de=(r"\bpayment[\s_-]+to[\s_-]+income\b",),
        bad_fr=(r"\bpayment[\s_-]+to[\s_-]+income\b",),
        bad_zh=(r"\bpayment[\s_-]+to[\s_-]+income\b",),
    ),
    _entry(
        "account_age_days",
        ("account_age_days", "account_age"),
        en="account age in days (0 means newly created today)",
        ru="возраст учётной записи в днях (0 дней — новая запись, созданная сегодня)",
        es="antigüedad de la cuenta en días (0 indica cuenta recién creada hoy)",
        de="Kontoalter in Tagen (0 bedeutet heute neu erstelltes Konto)",
        fr="ancienneté du compte en jours (0 signifie compte créé aujourd'hui)",
        zh="账户注册天数（0天表示今日新注册账户）",
        bad_ru=(
            r"у\s+автора\s+аккаунта\s+0\s+дней",
            r"\bсч[её]тчик\w*\b",
            r"\baccount[\s_]+age\b",
        ),
        bad_es=(r"\baccount[\s_]+age\b",),
        bad_de=(r"\baccount[\s_]+age\b",),
        bad_fr=(r"\baccount[\s_]+age\b",),
        bad_zh=(r"\baccount[\s_]+age\b",),
    ),
    _entry(
        "invoice",
        ("invoice", "tax_invoice", "invoice_matched", "due_date_matches_terms"),
        en="invoice",
        ru="счёт на оплату",
        es="factura",
        de="Rechnung",
        fr="facture",
        zh="发票（账单）",
        bad_ru=(r"\binvoice\b",),
        bad_es=(r"\binvoice\b",),
        bad_de=(r"\binvoice\b",),
        bad_fr=(r"\binvoice\b",),
        bad_zh=(r"\binvoice\b",),
    ),
    _entry(
        "webmail_address",
        ("webmail_address", "webmail", "free_webmail"),
        en="free webmail address",
        ru="адрес бесплатной почтовой службы",
        es="dirección de correo web gratuito",
        de="kostenlose Webmail-Adresse",
        fr="adresse de messagerie web gratuite",
        zh="免费网页邮箱地址",
        bad_ru=(r"веб-?адрес\w*", r"\bwebmail\b"),
        bad_es=(r"\bwebmail\b",),
        bad_fr=(r"\bwebmail\b",),
    ),
    # --- service_refund & commerce ---
    _entry(
        "chargeback",
        ("chargeback", "chargeback_count", "prior_chargeback", "chargeback_filed"),
        en="chargeback / payment dispute",
        ru="возвратный платёж (оспаривание платежа)",
        es="contracargo (disputa de pago)",
        de="Rückbuchung (Zahlungseinwand)",
        fr="rétrofacturation (contestation de paiement)",
        zh="拒付（交易争议退款）",
        bad_ru=(r"\bchargeback\w*\b",),
        bad_es=(r"\bchargeback\w*\b",),
        bad_de=(r"\bchargeback\w*\b",),
        bad_fr=(r"\bchargeback\w*\b",),
        bad_zh=(r"\bchargeback\w*\b",),
    ),
    _entry(
        "return_window",
        ("return_window", "within_return_window", "return_window_days"),
        en="return window",
        ru="срок возврата",
        es="plazo de devolución",
        de="Rückgabefrist",
        fr="délai de retour",
        zh="退货期限",
        bad_ru=(r"\breturn[\s_]+window\b", r"окно\s+возврата"),
        bad_es=(r"\breturn[\s_]+window\b",),
        bad_de=(r"\breturn[\s_]+window\b",),
        bad_fr=(r"\breturn[\s_]+window\b",),
        bad_zh=(r"\breturn[\s_]+window\b",),
    ),
    _entry(
        "refund_count",
        ("refund_count", "prior_refunds", "refunds_12m"),
        en="number of prior refunds",
        ru="число прежних возвратов",
        es="número de reembolsos previos",
        de="Anzahl früherer Erstattungen",
        fr="nombre de remboursements antérieurs",
        zh="历史退款次数",
        bad_ru=(r"\brefund[\s_]+count\b", r"не\s+было\s+отказов"),
        bad_es=(r"\brefund[\s_]+count\b",),
        bad_de=(r"\brefund[\s_]+count\b",),
        bad_fr=(r"\brefund[\s_]+count\b",),
        bad_zh=(r"\brefund[\s_]+count\b",),
    ),
    _entry(
        "warranty",
        ("warranty", "warranty_active", "under_warranty", "warranty_expired"),
        en="warranty coverage",
        ru="гарантия (гарантийное покрытие)",
        es="garantía vigente",
        de="Garantieabdeckung",
        fr="couverture de garantie",
        zh="保修服务（质保期）",
        bad_ru=(r"\bwarranty\b",),
        bad_es=(r"\bwarranty\b",),
        bad_de=(r"\bwarranty\b",),
        bad_fr=(r"\bwarranty\b",),
        bad_zh=(r"\bwarranty\b",),
    ),
    _entry(
        "serial_match",
        ("serial_match", "serial_number_match"),
        en="serial number match",
        ru="совпадение серийного номера",
        es="coincidencia del número de serie",
        de="Übereinstimmung der Seriennummer",
        fr="correspondance du numéro de série",
        zh="序列号匹配情况",
        bad_ru=(r"\bserial[\s_]+match\b",),
        bad_es=(r"\bserial[\s_]+match\b",),
        bad_de=(r"\bserial[\s_]+match\b",),
        bad_fr=(r"\bserial[\s_]+match\b",),
        bad_zh=(r"\bserial[\s_]+match\b",),
    ),
    _entry(
        "tampered_seal",
        ("tampered_seal", "seal_tampered", "broken_seal"),
        en="tampered security seal",
        ru="повреждённая защитная пломба",
        es="precinto de seguridad manipulado",
        de="manipuliertes Sicherheitssiegel",
        fr="scellé de sécurité altéré",
        zh="防拆封条遭破坏",
        bad_ru=(r"\btampered\b", r"\bseal\b"),
        bad_es=(r"\btampered\b",),
        bad_de=(r"\btampered\b",),
        bad_fr=(r"\btampered\b",),
        bad_zh=(r"\btampered\b",),
    ),
    # --- vendor_onboarding ---
    _entry(
        "onboarding_tier",
        ("onboarding_tier", "vendor_tier"),
        en="vendor onboarding tier",
        ru="уровень подключения поставщика",
        es="nivel de alta del proveedor",
        de="Lieferanten-Aufnahmestufe",
        fr="niveau d'intégration fournisseur",
        zh="供应商准入等级",
        bad_ru=(r"\bonboarding[\s_]+tier\b",),
        bad_es=(r"\bonboarding[\s_]+tier\b",),
        bad_de=(r"\bonboarding[\s_]+tier\b",),
        bad_fr=(r"\bonboarding[\s_]+tier\b",),
        bad_zh=(r"\bonboarding[\s_]+tier\b",),
    ),
    _entry(
        "kyc_verified",
        ("kyc_verified", "kyc_passed", "kyc_status"),
        en="KYC identity verification",
        ru="проверка благонадёжности контрагента (KYC)",
        es="verificación de identidad KYC",
        de="KYC-Identitätsprüfung",
        fr="vérification d'identité KYC",
        zh="客户身份合规核验（KYC）",
        bad_ru=(r"\bkyc_verified\b",),
        bad_es=(r"\bkyc_verified\b",),
        bad_de=(r"\bkyc_verified\b",),
        bad_fr=(r"\bkyc_verified\b",),
        bad_zh=(r"\bkyc_verified\b",),
    ),
    _entry(
        "sanctions_hit",
        ("sanctions_hit", "sanctions_match", "watchlist_hit"),
        en="sanctions watchlist match",
        ru="совпадение со списком санкций",
        es="coincidencia en lista de sanciones",
        de="Treffer auf einer Sanktionsliste",
        fr="correspondance sur une liste de sanctions",
        zh="命中制裁名单",
        bad_ru=(r"\bsanctions[\s_]+hit\b",),
        bad_es=(r"\bsanctions[\s_]+hit\b",),
        bad_de=(r"\bsanctions[\s_]+hit\b",),
        bad_fr=(r"\bsanctions[\s_]+hit\b",),
        bad_zh=(r"\bsanctions[\s_]+hit\b",),
    ),
    # --- it_access_request ---
    _entry(
        "root_access",
        ("root_access", "admin_root", "privileged_root"),
        en="root / superuser access",
        ru="привилегированный доступ администратора",
        es="acceso privilegiado de superusuario",
        de="privilegierter Root-Administratorzugriff",
        fr="accès privilégié superutilisateur",
        zh="超级管理员根权限",
        bad_ru=(r"\broot[\s_]+access\b",),
        bad_es=(r"\broot[\s_]+access\b",),
        bad_de=(r"\broot[\s_]+access\b",),
        bad_fr=(r"\broot[\s_]+access\b",),
        bad_zh=(r"\broot[\s_]+access\b",),
    ),
    _entry(
        "mfa_enabled",
        ("mfa_enabled", "mfa_active", "two_factor_enabled"),
        en="multi-factor authentication enabled",
        ru="включена многофакторная аутентификация",
        es="autenticación multifactor habilitada",
        de="Multi-Faktor-Authentifizierung aktiviert",
        fr="authentification multifacteur activée",
        zh="已启用多因素认证",
        bad_ru=(r"\bmfa_enabled\b",),
        bad_es=(r"\bmfa_enabled\b",),
        bad_de=(r"\bmfa_enabled\b",),
        bad_fr=(r"\bmfa_enabled\b",),
        bad_zh=(r"\bmfa_enabled\b",),
    ),
    # --- expense_reimbursement ---
    _entry(
        "receipt_attached",
        ("receipt_attached", "has_receipt", "itemized_receipt"),
        en="itemized receipt attached",
        ru="приложен кассовый чек (квитанция)",
        es="recibo detallado adjunto",
        de="detaillierter Beleg beigefügt",
        fr="justificatif détaillé joint",
        zh="已附明细消费收据",
        bad_ru=(r"\breceipt\b", r"\bписьм[оае]\b"),
        bad_es=(r"\breceipt\b",),
        bad_de=(r"\breceipt\b",),
        bad_fr=(r"\breceipt\b",),
        bad_zh=(r"\breceipt\b",),
    ),
    _entry(
        "per_diem_exceeded",
        ("per_diem_exceeded", "per_diem", "daily_allowance_exceeded"),
        en="daily per-diem limit exceeded",
        ru="превышение лимита суточных расходов",
        es="límite de dietas diarias superado",
        de="Tagespauschale überschritten",
        fr="plafond d'indemnités journalières dépassé",
        zh="超出每日差旅津贴上限",
        bad_ru=(r"\bper[\s_]+diem\b",),
        bad_es=(r"\bper[\s_]+diem\b",),
        bad_de=(r"\bper[\s_]+diem\b",),
        bad_fr=(r"\bper[\s_]+diem\b",),
        bad_zh=(r"\bper[\s_]+diem\b",),
    ),
    _entry(
        "cost_center_valid",
        ("cost_center_valid", "cost_center"),
        en="valid cost center code",
        ru="действующий центр затрат",
        es="centro de coste válido",
        de="gültige Kostenstelle",
        fr="centre de coûts valide",
        zh="成本中心编号有效",
        bad_ru=(r"\bcost[\s_]+center\b",),
        bad_es=(r"\bcost[\s_]+center\b",),
        bad_de=(r"\bcost[\s_]+center\b",),
        bad_fr=(r"\bcost[\s_]+center\b",),
        bad_zh=(r"\bcost[\s_]+center\b",),
    ),
    # --- bug_triage ---
    _entry(
        "severity_level",
        ("severity_level", "bug_severity"),
        en="defect severity level",
        ru="уровень критичности дефекта",
        es="nivel de gravedad del fallo",
        de="Schweregrad des Fehlers",
        fr="niveau de gravité du défaut",
        zh="缺陷严重等级",
        bad_ru=(r"\bseverity[\s_]+level\b",),
        bad_es=(r"\bseverity[\s_]+level\b",),
        bad_de=(r"\bseverity[\s_]+level\b",),
        bad_fr=(r"\bseverity[\s_]+level\b",),
        bad_zh=(r"\bseverity[\s_]+level\b",),
    ),
    _entry(
        "repro_confirmed",
        ("repro_confirmed", "reproducible", "repro_steps"),
        en="reproduction confirmed",
        ru="воспроизведение ошибки подтверждено",
        es="reproducción del error confirmada",
        de="Reproduzierbarkeit bestätigt",
        fr="reproduction du défaut confirmée",
        zh="已确认可复现",
        bad_ru=(r"\brepro\b", r"\brepro_confirmed\b"),
        bad_es=(r"\brepro\b",),
        bad_de=(r"\brepro\b",),
        bad_fr=(r"\brepro\b",),
        bad_zh=(r"\brepro\b",),
    ),
    _entry(
        "regression_flag",
        ("regression_flag", "is_regression"),
        en="software regression indicator",
        ru="признак регрессии после обновления",
        es="indicador de regresión en el código",
        de="Regressionshinweis nach Änderung",
        fr="indicateur de régression logicielle",
        zh="版本回退缺陷标记",
        bad_ru=(r"\bregression[\s_]+flag\b",),
        bad_es=(r"\bregression[\s_]+flag\b",),
        bad_de=(r"\bregression[\s_]+flag\b",),
        bad_fr=(r"\bregression[\s_]+flag\b",),
        bad_zh=(r"\bregression[\s_]+flag\b",),
    ),
    # --- shipping_delay ---
    _entry(
        "days_late",
        ("days_late", "delay_days", "transit_delay_days"),
        en="days late in transit",
        ru="дней опоздания доставки",
        es="días de retraso en la entrega",
        de="Tage Lieferverzug",
        fr="jours de retard de livraison",
        zh="运输延误天数",
        bad_ru=(r"\bdays[\s_]+late\b",),
        bad_es=(r"\bdays[\s_]+late\b",),
        bad_de=(r"\bdays[\s_]+late\b",),
        bad_fr=(r"\bdays[\s_]+late\b",),
        bad_zh=(r"\bdays[\s_]+late\b",),
    ),
    _entry(
        "cold_chain_breach",
        ("cold_chain_breach", "temperature_excursion"),
        en="cold-chain temperature breach",
        ru="нарушение температурного режима доставки",
        es="ruptura de la cadena de frío",
        de="Unterbrechung der Kühlkette",
        fr="rupture de la chaîne du froid",
        zh="冷链温控超标",
        bad_ru=(r"\bcold[\s_]+chain\b",),
        bad_es=(r"\bcold[\s_]+chain\b",),
        bad_de=(r"\bcold[\s_]+chain\b",),
        bad_fr=(r"\bcold[\s_]+chain\b",),
        bad_zh=(r"\bcold[\s_]+chain\b",),
    ),
    _entry(
        "customs_hold",
        ("customs_hold", "customs_clearance_hold"),
        en="customs inspection hold",
        ru="задержка на таможенном контроле",
        es="retención en aduanas",
        de="Zollzurückhaltung",
        fr="blocage en douane",
        zh="海关扣留查验",
        bad_ru=(r"\bcustoms[\s_]+hold\b",),
        bad_es=(r"\bcustoms[\s_]+hold\b",),
        bad_de=(r"\bcustoms[\s_]+hold\b",),
        bad_fr=(r"\bcustoms[\s_]+hold\b",),
        bad_zh=(r"\bcustoms[\s_]+hold\b",),
    ),
    # --- hr_leave_approval ---
    _entry(
        "pto_balance_days",
        ("pto_balance_days", "pto_balance", "leave_balance_days"),
        en="paid time off (PTO) balance in days",
        ru="остаток дней оплачиваемого отпуска",
        es="saldo de días de vacaciones pagadas",
        de="Resturlaubsanspruch in Tagen",
        fr="solde de jours de congés payés",
        zh="带薪休假剩余天数",
        bad_ru=(r"\bpto\b", r"\bpto_balance\b"),
        bad_es=(r"\bpto\b",),
        bad_de=(r"\bpto\b",),
        bad_fr=(r"\bpto\b",),
        bad_zh=(r"\bpto\b",),
    ),
    _entry(
        "backfill_ready",
        ("backfill_ready", "coverage_backfill", "backup_assigned"),
        en="backfill coverage arranged",
        ru="замещающий сотрудник назначен",
        es="cobertura de reemplazo asignada",
        de="Vertretung organisiert",
        fr="remplacement de poste assuré",
        zh="岗位替补人员已就位",
        bad_ru=(r"\bbackfill\b",),
        bad_es=(r"\bbackfill\b",),
        bad_de=(r"\bbackfill\b",),
        bad_fr=(r"\bbackfill\b",),
        bad_zh=(r"\bbackfill\b",),
    ),
    _entry(
        "probation",
        ("probation", "on_probation", "probation_period"),
        en="probation period",
        ru="испытательный срок",
        es="período de prueba",
        de="Probezeit",
        fr="période d'essai",
        zh="试用期",
        bad_ru=(r"\bprobation\b",),
        bad_es=(r"\bprobation\b",),
        bad_de=(r"\bprobation\b",),
        bad_fr=(r"\bprobation\b",),
        bad_zh=(r"\bprobation\b",),
    ),
    _entry(
        "blackout_period",
        ("blackout_period", "leave_blackout"),
        en="leave blackout period",
        ru="период ограничений на отпуска",
        es="período restringido para permisos",
        de="Urlaubssperrzeit",
        fr="période de restriction de congés",
        zh="休假限制窗口期",
        bad_ru=(r"\bblackout\b", r"блэкаут"),
        bad_es=(r"\bblackout\b",),
        bad_de=(r"\bblackout\b",),
        bad_fr=(r"\bblackout\b",),
        bad_zh=(r"\bblackout\b",),
    ),
    # --- warehouse_allocation ---
    _entry(
        "stock_level",
        ("stock_level", "on_hand_stock", "available_units"),
        en="on-hand inventory stock level",
        ru="текущий складской остаток",
        es="nivel de existencias en almacén",
        de="aktueller Lagerbestand",
        fr="niveau de stock disponible",
        zh="当前仓库库存量",
        bad_ru=(r"\bstock[\s_]+level\b",),
        bad_es=(r"\bstock[\s_]+level\b",),
        bad_de=(r"\bstock[\s_]+level\b",),
        bad_fr=(r"\bstock[\s_]+level\b",),
        bad_zh=(r"\bstock[\s_]+level\b",),
    ),
    _entry(
        "safety_stock",
        ("safety_stock", "min_safety_stock", "buffer_stock"),
        en="safety stock reserve",
        ru="страховой запас на складе",
        es="inventario de seguridad",
        de="Sicherheitsbestand",
        fr="stock de sécurité",
        zh="安全库存警戒线",
        bad_ru=(r"\bsafety[\s_]+stock\b",),
        bad_es=(r"\bsafety[\s_]+stock\b",),
        bad_de=(r"\bsafety[\s_]+stock\b",),
        bad_fr=(r"\bsafety[\s_]+stock\b",),
        bad_zh=(r"\bsafety[\s_]+stock\b",),
    ),
    _entry(
        "lead_time_days",
        ("lead_time_days", "replenishment_lead_days", "lead_time"),
        en="replenishment lead time in days",
        ru="срок пополнения поставки в днях",
        es="plazo de reposición en días",
        de="Wiederbeschaffungszeit in Tagen",
        fr="délai de réapprovisionnement en jours",
        zh="补货交付周期（天）",
        bad_ru=(r"\blead[\s_]+time\b",),
        bad_es=(r"\blead[\s_]+time\b",),
        bad_de=(r"\blead[\s_]+time\b",),
        bad_fr=(r"\blead[\s_]+time\b",),
        bad_zh=(r"\blead[\s_]+time\b",),
    ),
    # --- support_tier_routing ---
    _entry(
        "sla_breach",
        ("sla_breach", "sla_violated", "sla_remaining_mins"),
        en="service-level agreement (SLA) breach",
        ru="нарушение срока обслуживания по SLA",
        es="incumplimiento del acuerdo de nivel de servicio (SLA)",
        de="Verletzung der Service-Level-Vereinbarung (SLA)",
        fr="dépassement de l'engagement de niveau de service (SLA)",
        zh="服务等级协议（SLA）违约",
        bad_ru=(r"\bsla[\s_]+breach\b",),
        bad_es=(r"\bsla[\s_]+breach\b",),
        bad_de=(r"\bsla[\s_]+breach\b",),
        bad_fr=(r"\bsla[\s_]+breach\b",),
        bad_zh=(r"\bsla[\s_]+breach\b",),
    ),
    _entry(
        "priority_tier",
        ("priority_tier", "support_tier"),
        en="support priority tier",
        ru="уровень приоритета поддержки",
        es="nivel de prioridad de soporte",
        de="Support-Prioritätsstufe",
        fr="niveau de priorité du support",
        zh="技术支持优先级",
        bad_ru=(r"\bpriority[\s_]+tier\b",),
        bad_es=(r"\bpriority[\s_]+tier\b",),
        bad_de=(r"\bpriority[\s_]+tier\b",),
        bad_fr=(r"\bpriority[\s_]+tier\b",),
        bad_zh=(r"\bpriority[\s_]+tier\b",),
    ),
    _entry(
        "escalation",
        ("escalation", "escalation_requested", "prior_escalations"),
        en="support escalation",
        ru="эскалация обращения на старшую линию",
        es="escalado del caso a nivel superior",
        de="Eskalation an die nächsthöhere Stufe",
        fr="escalade vers le niveau supérieur",
        zh="工单升级至高级支持",
        bad_ru=(r"\bescalation\b",),
        bad_es=(r"\bescalation\b",),
        bad_de=(r"\bescalation\b",),
        bad_fr=(r"\bescalation\b",),
        bad_zh=(r"\bescalation\b",),
    ),
    # --- contract_renewal ---
    _entry(
        "auto_renew",
        ("auto_renew", "auto_renewal", "auto_renew_enabled"),
        en="automatic contract renewal",
        ru="автоматическое продление договора",
        es="renovación automática del contrato",
        de="automatische Vertragsverlängerung",
        fr="renouvellement automatique du contrat",
        zh="合同自动续签条款",
        bad_ru=(r"\bauto[\s_-]+renew\w*\b",),
        bad_es=(r"\bauto[\s_-]+renew\w*\b",),
        bad_de=(r"\bauto[\s_-]+renew\w*\b",),
        bad_fr=(r"\bauto[\s_-]+renew\w*\b",),
        bad_zh=(r"\bauto[\s_-]+renew\w*\b",),
    ),
    _entry(
        "churn_risk",
        ("churn_risk", "churn_score", "attrition_risk"),
        en="customer churn risk",
        ru="риск оттока клиента",
        es="riesgo de baja del cliente",
        de="Abwanderungsrisiko des Kunden",
        fr="risque de résiliation client",
        zh="客户流失风险",
        bad_ru=(r"\bchurn\b", r"\bchurn[\s_]+risk\b"),
        bad_es=(r"\bchurn\b",),
        bad_de=(r"\bchurn\b",),
        bad_fr=(r"\bchurn\b",),
        bad_zh=(r"\bchurn\b",),
    ),
    _entry(
        "discount_cap",
        ("discount_cap", "max_discount_pct", "discount_limit"),
        en="maximum allowed discount cap",
        ru="предельно допустимая скидка",
        es="tope máximo de descuento autorizado",
        de="maximal zulässige Rabattobergrenze",
        fr="plafond maximal de remise autorisée",
        zh="最高允许折扣上限",
        bad_ru=(r"\bdiscount[\s_]+cap\b",),
        bad_es=(r"\bdiscount[\s_]+cap\b",),
        bad_de=(r"\bdiscount[\s_]+cap\b",),
        bad_fr=(r"\bdiscount[\s_]+cap\b",),
        bad_zh=(r"\bdiscount[\s_]+cap\b",),
    ),
    # --- Iteration 2/3 general cross-domain IT/SRE/moderation/finance/SLA terms
    # (STRICTLY minimal literal translations — zero unstated qualifiers, ZERO terms from
    # held-out `patent_screening`, `fleet_maintenance`, or `E3-Test`) ---
    _entry(
        "sandbox_cluster",
        ("sandbox", "sandbox_cluster", "isolated_sandbox", "isolated_sandbox_cluster", "sandbox_env"),
        en="isolated sandbox cluster",
        ru="изолированная тестовая среда (песочница)",
        es="clúster aislado de pruebas (sandbox)",
        de="isolierter Test-Cluster (Sandbox)",
        fr="cluster de test isolé (bac à sable)",
        zh="隔离测试集群（沙盒环境）",
        bad_ru=(r"песочн\w*\s+кластер", r"\bsandbox\b"),
        bad_es=(r"arena", r"est[aá]\s+activ"),
        bad_de=(r"Sandkasten", r"\bist\s+aktiv\b"),
        bad_fr=(r"\bsandbox\b", r"op[eé]rationnel"),
        bad_zh=(r"处于启用状态",),
    ),
    _entry(
        "canary_rollback",
        ("canary_rollback", "canary_rollback_done", "canary_release"),
        en="canary deployment rollback",
        ru="откат канареечного релиза",
        es="reversión del despliegue canario",
        de="Rollback der Canary-Bereitstellung",
        fr="retour en arrière du déploiement canari",
        zh="灰度发布回滚",
        bad_ru=(r"канаринк\w*", r"\bcanary\b"),
        bad_fr=(r"\bcanard\b",),
        bad_es=(r"\bcanary\b",),
        bad_de=(r"\bcanary[\s_]+rollback\b",),
    ),
    _entry(
        "failover_healthy",
        ("failover_healthy", "failover_ready", "backup_failover_healthy"),
        en="failover system is healthy",
        ru="система аварийного переключения исправна",
        es="el sistema de conmutación por error funciona correctamente",
        de="das Failover-System ist funktionsfähig",
        fr="le système de basculement de secours fonctionne normalement",
        zh="故障转移系统运行正常",
        bad_en=(r"\band\s+ready\b",),
        bad_ru=(r"прошло\s+успешно", r"прош[её]л\s+успешно", r"\bfailover\b"),
        bad_es=(r"conmutador\s+por\s+fallo\s+saludable", r"\by\s+listo\b", r"\bfailover\b"),
        bad_fr=(r"\bet\s+pr[eê]t\b", r"\bfailover\b"),
        bad_zh=(r"且就绪",),
    ),
    _entry(
        "enterprise_tenants",
        ("enterprise_tenants", "affected_tenants_count", "enterprise_tenants_down", "tenants_affected"),
        en="enterprise customers (tenants)",
        ru="корпоративные клиенты (тенанты)",
        es="clientes empresariales (inquilinos de la plataforma)",
        de="Unternehmenskunden (Mandanten)",
        fr="clients professionnels (locataires de plateforme)",
        zh="企业级租户客户",
        bad_ru=(r"\bарендатор\w*\b", r"\btenants?\b", r"не\s+недоступ\w*"),
        bad_de=(r"\btenants?\b",),
        bad_fr=(r"\btenants?\b",),
    ),
    _entry(
        "untagged_graphic_media",
        ("untagged_graphic_media", "untagged_media", "graphic_media", "untagged_attachment"),
        en="untagged graphic media",
        ru="непомеченные графические материалы",
        es="contenido gráfico sin etiquetar",
        de="ungekennzeichnete grafische Medieninhalte",
        fr="contenu graphique non étiqueté",
        zh="未标记的图像媒体内容",
        bad_en=(r"sensitivity\s+warning", r"without\s+a\s+warning"),
        bad_ru=(r"неозначен\w*", r"графическая\s+медиаконтент", r"натуралистичн\w*", r"без\s+предупреждения", r"\buntagged\b"),
        bad_es=(r"\buntagged\b", r"de\s+advertencia"),
        bad_de=(r"\buntagged\b", r"\bdrastisch\w*"),
        bad_fr=(r"\buntagged\b", r"sans\s+avertissement"),
        bad_zh=(r"血腥|露骨|敏感标记",),
    ),
    _entry(
        "brigade_ratio",
        ("brigade_ratio", "coordinated_brigade", "brigading_ratio"),
        en="brigading ratio",
        ru="коэффициент бригадинга",
        es="ratio de brigading",
        de="Brigading-Verhältnis",
        fr="ratio de brigading",
        zh="brigading 比例",
        bad_en=(r"\bshare\s+brigading\b", r"\bshare\s+coordination\b"),
        bad_ru=(r"коэффициент\s+бригад(?:ы|у|е|ой)?\b", r"доля\s+бригад(?:ы|у|е|ой)?\b", r"скоординированн\w+\s+жалоб", r"\bbrigade(?:_ratio)?\b"),
        bad_es=(r"\bbrigada\b", r"reportes\s+coordinados"),
        bad_de=(r"\bBrigade\b", r"Meldekampagnen"),
        bad_fr=(r"\bbrigade\b", r"signalements\s+coordonn[eé]s"),
        bad_zh=(r"协同刷举报",),
    ),
    _entry(
        "dti_ratio",
        ("dti_ratio", "debt_to_income", "debt_to_income_ratio"),
        en="debt-to-income (DTI) ratio",
        ru="отношение долга к доходу",
        es="relación deuda-ingreso (DTI)",
        de="Verhältnis von Schulden zu Einkommen (DTI)",
        fr="ratio dette sur revenu (DTI)",
        zh="债务收入比（DTI）",
        bad_ru=(r"\bdti[\s_]+ratio\b",),
        bad_de=(r"Schuldenzinsquote", r"\bdti[\s_]+ratio\b"),
        bad_es=(r"\bdti[\s_]+ratio\b",),
        bad_fr=(r"\bdti[\s_]+ratio\b",),
    ),
    _entry(
        "buyer_concentration",
        ("buyer_concentration_pct", "client_concentration_pct", "customer_concentration_pct"),
        en="buyer concentration (%)",
        ru="концентрация покупателей (%)",
        es="concentración de compradores (%)",
        de="Käuferkonzentration (%)",
        fr="concentration d'acheteurs (%)",
        zh="买家集中度（%）",
        bad_en=(r"revenue\s+concentration",),
        bad_ru=(r"доля\s+покупателя\s+в\s+(?:кредите|займе)", r"концентраци\w*\s+выручк", r"\bbuyer[\s_]+concentration\b"),
        bad_es=(r"\bbuyer[\s_]+concentration\b", r"concentraci[oó]n\s+de\s+ventas"),
        bad_de=(r"\bbuyer[\s_]+concentration\b", r"Umsatzkonzentration"),
        bad_fr=(r"\bbuyer[\s_]+concentration\b", r"chiffre\s+d['’]affaires"),
        bad_zh=(r"营收集中度",),
    ),
    _entry(
        "overdue_days",
        ("overdue_days", "days_overdue", "overdue_audit_days", "overdue_check_days"),
        en="overdue by N days past the scheduled deadline",
        ru="просрочка планового срока на N дней",
        es="retraso de N días respecto al plazo programado",
        de="Überschreitung der planmäßigen Frist um N Tage",
        fr="retard de N jours par rapport à l'échéance prévue",
        zh="超出计划期限的天数",
        bad_ru=(r"не\s+обслуживал\w*\s+\d+", r"\boverdue[\s_]+(?:audit|check)?[\s_]*days\b"),
        bad_es=(r"\boverdue[\s_]+days\b",),
        bad_de=(r"\boverdue[\s_]+days\b",),
        bad_fr=(r"\boverdue[\s_]+days\b",),
    ),
    _entry(
        "annual_compliance_valid",
        ("annual_compliance_valid", "annual_audit_valid", "annual_cert_valid", "annual_check_valid"),
        en="valid annual compliance / safety certificate",
        ru="действующий ежегодный сертификат проверки",
        es="certificado anual de cumplimiento vigente",
        de="gültiges jährliches Prüfzertifikat",
        fr="certificat de contrôle annuel valide",
        zh="年度合规检查证书有效",
        bad_ru=(r"годовой\s+срок\s+безопасности", r"\bannual[\s_]+compliance\b"),
        bad_fr=(r"\ben\s+cours\b",),
        bad_es=(r"\bannual[\s_]+compliance\b",),
        bad_de=(r"\bannual[\s_]+compliance\b",),
    ),
    _entry(
        "primary_db_pool_pct",
        ("primary_db_pool_pct", "db_pool_pct", "pool_utilization_pct"),
        en="primary database connection pool utilization (%)",
        ru="загрузка основного пула подключений базы данных (%)",
        es="ocupación del pool principal de conexiones de base de datos (%)",
        de="Auslastung des primären Datenbank-Verbindungspools (%)",
        fr="taux d'occupation du pool principal de connexions de base de données (%)",
        zh="主数据库连接池使用率（%）",
        bad_ru=(r"осталось\s+\d+%", r"\bdb[\s_]+pool\b"),
        bad_fr=(r"\bpiscine\b",),
        bad_es=(r"\bdb[\s_]+pool\b",),
        bad_de=(r"\bdb[\s_]+pool\b",),
    ),
    _entry(
        "verified_news_quote",
        ("verified_news_quote", "verified_source_quote", "verified_citation"),
        en="verified news quote",
        ru="подтверждённая новостная цитата",
        es="cita de noticias verificada",
        de="verifiziertes Nachrichtenzitat",
        fr="citation d'actualité vérifiée",
        zh="经核实的新闻引文",
        bad_en=(r"\baccredited\b",),
        bad_de=(r"Nachrichtenbericht", r"gepr[uü]ften\s+Quelle", r"\bverified[\s_]+news[\s_]+quote\b"),
        bad_ru=(r"\bverified[\s_]+news[\s_]+quote\b",),
        bad_es=(r"\bacreditad[oa]\b", r"\bverified[\s_]+news[\s_]+quote\b"),
        bad_fr=(r"m[eé]dia\s+reconnu", r"\bverified[\s_]+news[\s_]+quote\b"),
        bad_zh=(r"可信新闻来源",),
    ),
)

GLOSSARY_ENTRIES: dict[str, GlossaryEntry] = {e.term: e for e in _RAW_ENTRIES}

# Trailing raw boolean artifact caught in P4b Gemma outputs (`...: true` / `...: false`)
_TRAILING_BOOL_RE = re.compile(r":\s*(?:true|false)\s*[.。]?\s*$", re.IGNORECASE | re.MULTILINE)


def _iter_card_spans(writer_card: dict[str, Any]) -> list[str]:
    spans: list[str] = []
    for sec in ("for", "against"):
        for item in writer_card.get(sec) or []:
            fact = item.get("fact") if isinstance(item, dict) else None
            if isinstance(fact, str) and fact.strip():
                spans.append(fact)
    md = writer_card.get("main_difference")
    if isinstance(md, dict) and isinstance(md.get("fact"), str) and md["fact"].strip():
        spans.append(md["fact"])
    return spans


def _alias_matches_span(alias: str, span_lower: str) -> bool:
    """Match an alias cleanly along token / key separators (`.`, `_`, `-`, whitespace, `:`)."""
    escaped = re.escape(alias.lower())
    pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
    if re.search(pattern, span_lower) is not None:
        return True
    # Also match inside dot/underscore composite keys like `order.final_sale: true`
    sub_pattern = rf"(?<![a-z0-9])(?:[a-z0-9]+[_.-])*{escaped}(?:[_.-][a-z0-9]+)*(?![a-z0-9])"
    return re.search(sub_pattern, span_lower) is not None


def match_glossary_terms(writer_card: dict[str, Any]) -> list[str]:
    """Return ordered deduplicated canonical glossary term keys matched in `writer_card`."""
    spans_lower = [s.lower() for s in _iter_card_spans(writer_card)]
    if not spans_lower:
        return []
    matched: list[str] = []
    for entry in _RAW_ENTRIES:
        if any(
            _alias_matches_span(alias, span_low)
            for span_low in spans_lower
            for alias in entry.aliases
        ):
            matched.append(entry.term)
    return matched


def get_glossary_hints_for_card(writer_card: dict[str, Any], lang: str) -> list[str]:
    """Return compact deterministic terminology hints for teacher prompting (`Qwen3.5-27B`).

    Only emits hints for terms that actually appear in `writer_card` fact spans.
    """
    if lang not in SUPPORTED_LANGS:
        raise ValueError(f"Unsupported glossary language: {lang!r} (expected one of {SUPPORTED_LANGS})")
    matched_terms = match_glossary_terms(writer_card)
    hints: list[str] = []
    for term in matched_terms:
        entry = GLOSSARY_ENTRIES[term]
        hints.append(f"{term} -> {entry.canonical[lang]}")
    return hints


def _strip_headers_and_options(text: str, writer_card: dict[str, Any]) -> str:
    """Strip structural headers and verbatim option names so checks inspect prose only."""
    lines: list[str] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith("DECISION:") or s in ("FOR:", "AGAINST:", "NOTE:"):
            continue
        if s.startswith("WHY ") and s.endswith(":"):
            continue
        if s.lower() in ("- none", "- none."):
            continue
        # Strip leading "- [Fk] "
        body = re.sub(r"^-\s*(?:\[F\d+\]\s*)?", "", s)
        lines.append(body)
    joined = "\n".join(lines)
    for opt_key in ("decision", "runner_up"):
        opt = str(writer_card.get(opt_key) or "").strip()
        if opt:
            joined = joined.replace(opt, " ")
    return joined


def check_glossary_compliance(
    writer_card: dict[str, Any],
    text: str,
    lang: str,
) -> dict[str, Any]:
    """Check generated writer output against documented bad calques and raw-token leaks.

    Returns `{compliant, matched_terms, violations, n_violations}`.
    """
    if lang not in SUPPORTED_LANGS:
        raise ValueError(f"Unsupported glossary language: {lang!r} (expected one of {SUPPORTED_LANGS})")

    matched_terms = match_glossary_terms(writer_card)
    prose = _strip_headers_and_options(text, writer_card)
    violations: list[dict[str, str]] = []

    for term in matched_terms:
        entry = GLOSSARY_ENTRIES[term]
        for pat in entry.bad_patterns.get(lang, ()):
            m = re.search(pat, prose, flags=re.IGNORECASE)
            if m is not None:
                violations.append(
                    {
                        "term": term,
                        "pattern": pat,
                        "match": m.group(0),
                        "canonical": entry.canonical[lang],
                    }
                )
                break  # 1 violation entry per matched term

    # Check global trailing `: true` / `: false` artifact from P4b
    bool_m = _TRAILING_BOOL_RE.search(prose)
    if bool_m is not None:
        violations.append(
            {
                "term": "trailing_boolean_artifact",
                "pattern": _TRAILING_BOOL_RE.pattern,
                "match": bool_m.group(0).strip(),
                "canonical": "rewrite boolean into natural prose without trailing ': true' / ': false'",
            }
        )

    return {
        "compliant": len(violations) == 0,
        "matched_terms": matched_terms,
        "violations": violations,
        "n_violations": len(violations),
    }
