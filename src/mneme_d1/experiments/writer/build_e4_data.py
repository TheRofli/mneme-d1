"""Deterministic, domain-isolated Stage Э4-B data generator (`E4-Train`, `E4-Val`, `E4-Eval`).

Implements `protocols/E4-writer-lora-2026-12-05.md` §§3.1–3.2 (commit `b9b7cf0`):
- **10 isolated Train/Val domains** (`vendor_onboarding`, `service_refund`, `it_access_request`,
  `expense_reimbursement`, `bug_triage`, `shipping_delay`, `hr_leave_approval`,
  `warehouse_allocation`, `support_tier_routing`, `contract_renewal`).
- **5 strictly held-out Eval domains**:
  - 3 from `E3-Dev`: `loan_underwriting`, `content_moderation`, `incident_response`
  - 2 brand-new held-out: `patent_screening`, `fleet_maintenance`
- **Quarantine `E3-Test`:** NEVER opens or reads `data/frozen/e3_v0/test.jsonl`,
  `tabular_test.jsonl`, or `test_gt_elephant1.jsonl`!
- **Zero span leakage by construction:** Train, Val, and Eval use strictly disjoint
  entity pools, distinct JSON key namespaces, and distinct localized phrasing templates
  across all 6 languages (`en, ru, es, de, fr, zh`), verified automatically via
  `verify_staging_dir()`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mneme_d1.experiments.writer.verify_e4_splits import (
    E3_TEST_QUARANTINE_DOMAINS,
    E4_EVAL_DEV_DOMAINS,
    E4_EVAL_DOMAINS,
    E4_EVAL_NEW_DOMAINS,
    E4_TRAIN_DOMAINS,
    read_jsonl,
    sha256_file,
    verify_staging_dir,
    write_jsonl,
)
from mneme_d1.measure.fragments import fragment_state
from mneme_d1.writer.format_v2 import SUPPORTED_LANGS, build_writer_card_v2

# Deterministic seeds (independent per language via LANG_SEED_STRIDE)
E4_REAL_TRAIN_SEED = 2026120511
E4_REAL_VAL_SEED = 2026120512
E4_REAL_EVAL_SEED = 2026120513
E4_PROC_TRAIN_SEED = 2026120521
E4_PROC_VAL_SEED = 2026120522
E4_PROC_EVAL_SEED = 2026120523
LANG_SEED_STRIDE = 100003

# Exact target counts from protocol §3.1 + prompt specification
REAL_INPUTS_TRAIN_PER_LANG = 380  # 2,280 total (+240 reused = 2,520 >= 2,400)
REAL_INPUTS_VAL_PER_LANG = 44     # 264 total (buffer for 240)
REAL_INPUTS_EVAL_PER_LANG = 240   # 1,440 total (+360 reused = 1,800 = 30.0% of 6,000)
PROC_TRAIN_PER_LANG = 920         # 5,520 total (+15% buffer for 4,800)
PROC_VAL_PER_LANG = 70            # 420 total (+16% buffer for 360)
PROC_EVAL_PER_LANG = 700          # 4,200 total (140/lang/domain -> 6,000 total Eval)

# Default repo paths to already-measured E3 real cards (NEVER touches E3-Test!)
DEFAULT_CALIB_E3_RAW = Path("runs/2026-12-05_E3_benchmark_a100/raw/calib_e3.jsonl")
DEFAULT_DEV_E3_RAW = Path("runs/2026-12-05_E3_benchmark_a100_r2/raw/dev_e3.jsonl")


# ---------------------------------------------------------------------------
# 3 strictly disjoint entity pools (`train` vs `val` vs `eval`) x 6 languages
# ---------------------------------------------------------------------------

E4_ENTITY_POOLS: dict[str, dict[str, dict[str, tuple[str, ...]]]] = {
    "train": {
        "en": {
            "people": ("Owen Bradshaw", "Tessa Lind", "Malcolm Grant", "Sonia Patel-Roy", "Victor Hale", "Nora Gallagher", "Grant Whitaker", "claire_unused"),
            "orgs": ("Northstar Freight", "Redwood Cloud", "Cinderworks Labs", "Bayside Apparel", "Keystone Supply", "Harborline Logistics"),
            "cities": ("Portland", "Denver", "Halifax", "Belfast", "Cardiff", "Adelaide"),
        },
        "ru": {
            "people": ("Артём Белов", "Полина Громова", "Денис Фролов", "Ксения Титова", "Максим Орлов", "Дарья Власова"),
            "orgs": ("СеверЛогистик", "КедрОблако", "БазальтТех", "БухтаТекстиль", "ОпораСнаб", "ПричалЭкспресс"),
            "cities": ("Пермь", "Воронеж", "Тюмень", "Саратов", "Барнаул", "Томск"),
        },
        "es": {
            "people": ("Mateo Lozano", "Lucía Pardo", "Andrés Ibáñez", "Valeria Moya", "Hugo Ferrer", "Sofía Benítez"),
            "orgs": ("Carga Norte", "Nube Roble", "Laboratorios Ceniza", "Textil Bahía", "Suministros Clave", "Envíos Muelle"),
            "cities": ("Zaragoza", "Málaga", "Murcia", "Valladolid", "Córdoba", "Vigo"),
        },
        "de": {
            "people": ("Lukas Brenner", "Hannah Vogt", "Jonas Baumann", "Miriam Seidel", "Tobias Richter", "Katja Albrecht"),
            "orgs": ("Nordstern Fracht", "Rotbuche Cloud", "Basalt Werk", "Bucht Mode", "Eckstein Lager", "Hafenlinie Paket"),
            "cities": ("Bremen", "Dresden", "Hannover", "Nürnberg", "Kiel", "Rostock"),
        },
        "fr": {
            "people": ("Bastien Moreau", "Camille Laurent", "Thomas Girard", "Pauline Mercier", "Nicolas Faure", "Manon Robin"),
            "orgs": ("Fret Boréal", "Nuage Séquoia", "Labo Basalte", "Mode Baie", "Fournitures Socle", "Ligne Quai"),
            "cities": ("Nantes", "Toulouse", "Strasbourg", "Rennes", "Reims", "Dijon"),
        },
        "zh": {
            "people": ("陈志明", "林思远", "周婉清", "吴嘉诚", "郑雨欣", "黄子轩"),
            "orgs": ("北星货运", "红杉云科", "玄武研发", "海湾服饰", "基石仓储", "港线速运"),
            "cities": ("杭州", "南京", "成都", "武汉", "青岛", "厦门"),
        },
    },
    "val": {
        "en": {
            "people": ("Caleb Thornton", "Naomi Brooks", "Trevor McKay", "Priya Deshmukh", "Simon Dalton", "Hanna Sterling"),
            "orgs": ("Alderfield Trade", "Silverpine Systems", "Copperleaf Retail", "Westport Couriers", "Ironbridge Goods", "Crestview Hosting"),
            "cities": ("Tacoma", "Boulder", "Moncton", "Aberdeen", "Swindon", "Geelong"),
        },
        "ru": {
            "people": ("Кирилл Захаров", "Алина Морозова", "Степан Егоров", "Вера Семёнова", "Фёдор Волков", "Ольга Романова"),
            "orgs": ("ОльхаТрейд", "СереброСофт", "МедьРитейл", "ВестПорт Курьер", "МостСнаб", "ГребеньХост"),
            "cities": ("Кемерово", "Рязань", "Липецк", "Киров", "Пенза", "Тверь"),
        },
        "es": {
            "people": ("Adrián Soler", "Paula Velasco", "Rubén Cuesta", "Nuria Salas", "Óscar Prieto", "Irene Durán"),
            "orgs": ("Comercio Aliso", "Sistemas Pino", "Minorista Cobre", "Mensajería Oeste", "Bienes Puente", "Alojamiento Cumbre"),
            "cities": ("Alicante", "Granada", "Oviedo", "Pamplona", "Santander", "Burgos"),
        },
        "de": {
            "people": ("Moritz Lindner", "Sabine Hartmann", "Philipp Kästner", "Nadine Scholz", "Fabian Krüger", "Tanja Brandt"),
            "orgs": ("Erlenfeld Handel", "Silberkiefer IT", "Kupferblatt Shop", "Westport Kurier", "Eisenbrücke Waren", "Kammblick Host"),
            "cities": ("Augsburg", "Bochum", "Freiburg", "Kassel", "Lübeck", "Mainz"),
        },
        "fr": {
            "people": ("Quentin Barbier", "Élodie Carpentier", "Romain Chevalier", "Aurélie Garnier", "Damien Gauthier", "Céline Perrin"),
            "orgs": ("Négoce Aulne", "Systèmes Pin", "Boutique Cuivre", "Courrier Ouest", "Biens Passerelle", "Hébergement Crête"),
            "cities": ("Angers", "Brest", "Caen", "Limoges", "Metz", "Tours"),
        },
        "zh": {
            "people": ("徐明哲", "孙雅雯", "朱浩然", "马诗涵", "胡俊杰", "郭欣怡"),
            "orgs": ("赤杨商贸", "银松系统", "铜叶零售", "西港速递", "铁桥货品", "峰景托管"),
            "cities": ("苏州", "无锡", "宁波", "合肥", "长沙", "郑州"),
        },
    },
    "eval": {
        "en": {
            "people": ("Eleanor Vance", "Marcus Okafor", "Gideon Frost", "Lydia Chang-Bell", "Rowan Kemp", "Beatrice Novak"),
            "orgs": ("Meridian Credit", "CivicPulse Board", "Helios Telemetry", "Veritas Patents", "Atlas Fleet Ops", "Solstice Transit"),
            "cities": ("Savannah", "Madison", "Saskatoon", "Dundee", "Norwich", "Canberra"),
        },
        "ru": {
            "people": ("Борис Чернышёв", "Татьяна Ковалёва", "Игорь Панин", "Надежда Беляева", "Валерий Сафронов", "Юлия Мельникова"),
            "orgs": ("МеридианКредит", "ИмпульсФорум", "ГелиосТелеметрия", "ВеритасПатент", "АтласАвтопарк", "СолнцеТранзит"),
            "cities": ("Калуга", "Смоленск", "Вологда", "Саранск", "Курган", "Мурманск"),
        },
        "es": {
            "people": ("Rodrigo Fuentes", "Beatriz Molina", "Esteban Cabrera", "Carmen Delgado", "Marcos Herrera", "Teresa Aguilar"),
            "orgs": ("Crédito Meridiano", "Foro Pulso", "Telemetría Helios", "Patentes Veritas", "Flota Atlas", "Tránsito Solsticio"),
            "cities": ("Almería", "Cádiz", "Salamanca", "Tarragona", "León", "Logroño"),
        },
        "de": {
            "people": ("Stefan Hofstetter", "Claudia Wegner", "Andreas Köster", "Petra Busch", "Martin Reimann", "Silke Jäger"),
            "orgs": ("Meridian Kredit", "BürgerPuls Forum", "Helios Telemetrie", "Veritas Patente", "Atlas Fuhrpark", "Sonnwend Transit"),
            "cities": ("Erfurt", "Heidelberg", "Jena", "Oldenburg", "Potsdam", "Ulm"),
        },
        "fr": {
            "people": ("Olivier Renard", "Sandrine Dupuy", "Vincent Marchand", "Nathalie Aubry", "Sébastien Colin", "Valérie Lemoine"),
            "orgs": ("Crédit Méridien", "Forum Élan", "Télémétrie Hélios", "Brevets Véritas", "Flotte Atlas", "Transit Solstice"),
            "cities": ("Amiens", "Besançon", "Clermont", "Grenoble", "Orléans", "Poitiers"),
        },
        "zh": {
            "people": ("何建国", "罗舒婷", "高文涛", "梁嘉欣", "谢志远", "唐语嫣"),
            "orgs": ("子午信贷", "民声社区", "赫利俄斯遥测", "维理专利所", "阿特拉斯车队", "至日运输"),
            "cities": ("大连", "沈阳", "济南", "福州", "昆明", "珠海"),
        },
    },
}

E4_ENTITY_POOLS["train"]["en"]["people"] = (
    "Owen Bradshaw", "Tessa Lind", "Malcolm Grant", "Sonia Patel-Roy", "Victor Hale", "Nora Gallagher",
)

# ---------------------------------------------------------------------------
# 15 domains (10 Train/Val + 5 Held-out Eval): 60 unique 4-option choice criteria
# ---------------------------------------------------------------------------

DOMAIN_SPECS: dict[str, dict[str, Any]] = {
    # ==================== 10 E4-TRAIN / E4-VAL DOMAINS ====================
    "vendor_onboarding": {
        "qid": "onboarding_decision",
        "options": ("onboard_fast", "onboard_capped", "compliance_hold", "decline_vendor"),
        "train_prefix": "vendor",
        "val_prefix": "supplier_profile",
        "questions": {
            "en": "Which vendor onboarding decision should supplier operations apply?",
            "ru": "Какое решение по подключению поставщика должен принять отдел закупок?",
            "es": "¿Qué decisión de alta de proveedor debe aplicar operaciones de compras?",
            "de": "Welche Lieferanten-Aufnahmeentscheidung soll der Einkauf treffen?",
            "fr": "Quelle décision d'intégration fournisseur les achats doivent-ils appliquer ?",
            "zh": "供应商运营部门应对该准入申请执行哪项决策？",
        },
        "criteria": {
            "onboard_fast": "Approve immediate standard onboarding",
            "onboard_capped": "Onboard with a spending cap and probation",
            "compliance_hold": "Place on compliance hold for document verification",
            "decline_vendor": "Decline vendor onboarding",
        },
    },
    "service_refund": {
        "qid": "refund_resolution",
        "options": ("full_repay", "credit_voucher", "billing_check", "refuse_refund"),
        "train_prefix": "order",
        "val_prefix": "item_record",
        "questions": {
            "en": "How should subscription billing resolve this refund request?",
            "ru": "Какое решение должен принять отдел биллинга по запросу на возврат?",
            "es": "¿Cómo debe resolver facturación esta solicitud de reembolso?",
            "de": "Wie soll die Abrechnung diese Erstattungsanfrage lösen?",
            "fr": "Comment la facturation doit-elle traiter cette demande de remboursement ?",
            "zh": "账单部门应如何处理这份退款申请？",
        },
        "criteria": {
            "full_repay": "Issue a full cash refund immediately",
            "credit_voucher": "Offer a prorated account credit voucher",
            "billing_check": "Route to manual billing and usage audit",
            "refuse_refund": "Refuse the refund under policy terms",
        },
    },
    "it_access_request": {
        "qid": "access_action",
        "options": ("grant_direct", "grant_scoped", "security_audit", "deny_access"),
        "train_prefix": "access",
        "val_prefix": "intake_perm",
        "questions": {
            "en": "What access control action should IT security apply to this request?",
            "ru": "Какое решение должна принять служба ИБ по этому запросу доступа?",
            "es": "¿Qué acción de control de acceso debe aplicar seguridad informática?",
            "de": "Welche Zugriffsentscheidung soll die IT-Sicherheit treffen?",
            "fr": "Quelle décision de contrôle d'accès la sécurité IT doit-elle prendre ?",
            "zh": "IT安全团队应对该权限申请采取哪项控制操作？",
        },
        "criteria": {
            "grant_direct": "Grant full requested access directly",
            "grant_scoped": "Grant time-limited least-privilege access",
            "security_audit": "Hold pending security engineering review",
            "deny_access": "Deny the access request",
        },
    },
    "expense_reimbursement": {
        "qid": "expense_outcome",
        "options": ("pay_full", "pay_partial", "finance_review", "reject_expense"),
        "train_prefix": "expense",
        "val_prefix": "reimbursement_item",
        "questions": {
            "en": "How should finance process this employee expense reimbursement claim?",
            "ru": "Какое решение должен принять финансовый отдел по авансовому отчёту?",
            "es": "¿Cómo debe procesar finanzas esta solicitud de reembolso de gastos?",
            "de": "Wie soll die Finanzabteilung diese Spesenabrechnung bearbeiten?",
            "fr": "Comment la finance doit-elle traiter cette note de frais ?",
            "zh": "财务部门应如何审批这份员工费用报销申请？",
        },
        "criteria": {
            "pay_full": "Approve and reimburse the full claimed amount",
            "pay_partial": "Reimburse only policy-compliant line items",
            "finance_review": "Escalate for manager and audit sign-off",
            "reject_expense": "Reject the expense reimbursement claim",
        },
    },
    "bug_triage": {
        "qid": "triage_route",
        "options": ("defer_backlog", "schedule_sprint", "assign_hotfix", "trigger_rollback"),
        "train_prefix": "bug",
        "val_prefix": "defect_entry",
        "questions": {
            "en": "Which engineering triage action fits this reported software bug?",
            "ru": "Какую категорию триажа инженерии следует назначить этому дефекту?",
            "es": "¿Qué acción de clasificación técnica corresponde a este error de software?",
            "de": "Welche Triage-Maßnahme passt zu diesem gemeldeten Softwarefehler?",
            "fr": "Quelle action de triage technique convient à ce bogue logiciel ?",
            "zh": "研发分诊团队应对该软件缺陷执行哪项处置动作？",
        },
        "criteria": {
            "defer_backlog": "Log and defer to future backlog",
            "schedule_sprint": "Schedule fix in the next standard sprint",
            "assign_hotfix": "Assign an immediate out-of-band hotfix",
            "trigger_rollback": "Trigger an immediate release rollback",
        },
    },
    "shipping_delay": {
        "qid": "shipment_remedy",
        "options": ("close_normal", "issue_coupon", "reship_express", "refund_shipment"),
        "train_prefix": "delivery",
        "val_prefix": "parcel_log",
        "questions": {
            "en": "Which customer remedy should logistics apply to this delayed shipment?",
            "ru": "Какую меру компенсации должна применить логистика по задержанной доставке?",
            "es": "¿Qué compensación debe aplicar logística a este envío retrasado?",
            "de": "Welche Maßnahme soll die Logistik bei dieser verzögerten Sendung ergreifen?",
            "fr": "Quel recours la logistique doit-elle appliquer à cet envoi retardé ?",
            "zh": "物流客服应对这笔延误包裹采取哪项补救方案？",
        },
        "criteria": {
            "close_normal": "Keep tracking open with no extra compensation",
            "issue_coupon": "Issue a modest delivery-delay voucher",
            "reship_express": "Dispatch an express replacement shipment",
            "refund_shipment": "Refund the full order and shipping cost",
        },
    },
    "hr_leave_approval": {
        "qid": "leave_decision",
        "options": ("approve_leave", "approve_split", "manager_checkin", "defer_leave"),
        "train_prefix": "leave",
        "val_prefix": "absence_req",
        "questions": {
            "en": "What decision should HR and team ops take on this leave request?",
            "ru": "Какое решение должен принять HR-отдел по заявке на отпуск?",
            "es": "¿Qué decisión debe tomar recursos humanos sobre esta solicitud de permiso?",
            "de": "Welche Entscheidung soll die Personalabteilung zu diesem Urlaubsantrag treffen?",
            "fr": "Quelle décision les ressources humaines doivent-elles prendre sur cette demande de congé ?",
            "zh": "人力资源与团队运营应对该休假申请作出哪项审批决定？",
        },
        "criteria": {
            "approve_leave": "Approve the full requested leave dates",
            "approve_split": "Approve partial dates with staggered coverage",
            "manager_checkin": "Hold for manager staffing coverage check",
            "defer_leave": "Defer the leave request to later dates",
        },
    },
    "warehouse_allocation": {
        "qid": "allocation_plan",
        "options": ("ship_standard", "ship_split_lot", "transfer_hub", "hold_backorder"),
        "train_prefix": "stock",
        "val_prefix": "depot_inv",
        "questions": {
            "en": "Which inventory allocation plan should warehouse ops execute for this order?",
            "ru": "Какой план складского распределения следует выбрать для этого заказа?",
            "es": "¿Qué plan de asignación de inventario debe ejecutar el almacén?",
            "de": "Welchen Lagerzuteilungsplan soll die Logistik für diesen Auftrag ausführen?",
            "fr": "Quel plan d'allocation de stock l'entrepôt doit-il exécuter ?",
            "zh": "仓储运营部门应对该订单执行哪项库存调拨方案？",
        },
        "criteria": {
            "ship_standard": "Fulfill full quantity from primary warehouse",
            "ship_split_lot": "Ship available units now and backorder remainder",
            "transfer_hub": "Rebalance stock via inter-hub transfer",
            "hold_backorder": "Hold entire order until replenishment arrives",
        },
    },
    "support_tier_routing": {
        "qid": "support_route",
        "options": ("self_service_kb", "tier1_queue", "tier2_specialist", "page_incident_lead"),
        "train_prefix": "support",
        "val_prefix": "helpdesk_case",
        "questions": {
            "en": "Which support queue should handle this incoming customer ticket?",
            "ru": "В какую линию поддержки следует направить это обращение клиента?",
            "es": "¿Qué cola de soporte debe atender este ticket de cliente?",
            "de": "Welche Support-Stufe soll dieses Kundenticket übernehmen?",
            "fr": "Quelle file de support doit prendre en charge ce ticket client ?",
            "zh": "客服路由系统应将该客户工单分配至哪一级支持队列？",
        },
        "criteria": {
            "self_service_kb": "Send automated knowledge-base resolution guide",
            "tier1_queue": "Assign to standard Tier-1 support queue",
            "tier2_specialist": "Route directly to Tier-2 engineering specialist",
            "page_incident_lead": "Page the on-call enterprise incident lead",
        },
    },
    "contract_renewal": {
        "qid": "renewal_strategy",
        "options": ("renew_standard", "renew_discounted", "legal_negotiation", "non_renewal"),
        "train_prefix": "contract",
        "val_prefix": "agreement_rec",
        "questions": {
            "en": "Which commercial action should account management take on this contract renewal?",
            "ru": "Какую стратегию продления договора должен выбрать коммерческий отдел?",
            "es": "¿Qué estrategia comercial debe aplicarse a la renovación de este contrato?",
            "de": "Welche Maßnahme soll das Account-Management bei dieser Vertragsverlängerung wählen?",
            "fr": "Quelle stratégie commerciale appliquer pour ce renouvellement de contrat ?",
            "zh": "客户经理应对这份合同续签执行哪项商务策略？",
        },
        "criteria": {
            "renew_standard": "Renew on standard list pricing and terms",
            "renew_discounted": "Offer retention discount within approved cap",
            "legal_negotiation": "Route contract redlines to legal desk",
            "non_renewal": "Issue notice of non-renewal",
        },
    },
    # ==================== 5 HELD-OUT E4-EVAL DOMAINS ====================
    "loan_underwriting": {
        "qid": "underwriting_decision",
        "options": ("issue_standard", "issue_collateral", "credit_committee", "decline_loan"),
        "train_prefix": "loan",
        "val_prefix": "loan",
        "questions": {
            "en": "Which underwriting decision should the credit desk apply to this business loan?",
            "ru": "Какое решение должен принять кредитный отдел по этой заявке на бизнес-кредит?",
            "es": "¿Qué decisión de suscripción debe aplicar crédito a este préstamo comercial?",
            "de": "Welche Kreditentscheidung soll die Prüfung für diesen Firmenkredit treffen?",
            "fr": "Quelle décision d'octroi le crédit doit-il appliquer à ce prêt professionnel ?",
            "zh": "信贷审核部门应对这份企业贷款申请作出哪项核保决定？",
        },
        "criteria": {
            "issue_standard": "Approve the business loan under standard terms",
            "issue_collateral": "Approve only with additional collateral or covenants",
            "credit_committee": "Escalate to senior credit committee review",
            "decline_loan": "Decline the business loan application",
        },
    },
    "content_moderation": {
        "qid": "moderation_verdict",
        "options": ("keep_published", "age_restrict", "trust_safety_queue", "remove_account"),
        "train_prefix": "post",
        "val_prefix": "post",
        "questions": {
            "en": "What moderation action should trust and safety take on this reported post?",
            "ru": "Какое действие должна предпринять команда модерации по этой жалобе?",
            "es": "¿Qué acción de moderación debe aplicar confianza y seguridad a esta publicación?",
            "de": "Welche Moderationsmaßnahme soll Trust and Safety für diesen Beitrag ergreifen?",
            "fr": "Quelle action de modération l'équipe confiance et sécurité doit-elle appliquer ?",
            "zh": "内容安全团队应对这条被举报帖子采取哪项处置措施？",
        },
        "criteria": {
            "keep_published": "Keep the post published with no restriction",
            "age_restrict": "Keep published with age or sensitivity warning label",
            "trust_safety_queue": "Hold in human trust and safety specialist queue",
            "remove_account": "Remove post immediately and restrict the account",
        },
    },
    "incident_response": {
        "qid": "incident_action",
        "options": ("log_observation", "assign_next_shift", "deploy_mitigation", "declare_sev1"),
        "train_prefix": "service",
        "val_prefix": "service",
        "questions": {
            "en": "Which operational incident action should on-call SRE take right now?",
            "ru": "Какое оперативное действие должен предпринять дежурный инженер SRE?",
            "es": "¿Qué acción operativa de incidentes debe tomar el ingeniero SRE de guardia?",
            "de": "Welche Incident-Maßnahme soll der Bereitschafts-SRE sofort einleiten?",
            "fr": "Quelle action opérationnelle l'ingénieur SRE d'astreinte doit-il lancer ?",
            "zh": "值班SRE工程师应立即对该告警执行哪项故障响应动作？",
        },
        "criteria": {
            "log_observation": "Log observation and keep passive monitoring",
            "assign_next_shift": "Assign follow-up to the next daytime shift",
            "deploy_mitigation": "Deploy active traffic or rollback mitigation now",
            "declare_sev1": "Declare a Severity-1 incident with executive bridge",
        },
    },
    # --- 2 BRAND-NEW HELD-OUT EVAL DOMAINS (ZERO glossary terms!) ---
    "patent_screening": {
        "qid": "patent_route",
        "options": ("fast_grant_track", "minor_amendment", "deep_prior_art_search", "refuse_patent_filing"),
        "train_prefix": "patent",
        "val_prefix": "patent",
        "questions": {
            "en": "Which administrative examination track should patent intake assign to this application?",
            "ru": "На какой маршрут административной экспертизы следует направить эту патентную заявку?",
            "es": "¿Qué vía administrativa de examen debe asignar la oficina a esta solicitud de patente?",
            "de": "Welchen Prüfungsweg soll die Patentannahmestelle dieser Anmeldung zuweisen?",
            "fr": "Quelle voie administrative d'examen faut-il attribuer à cette demande de brevet ?",
            "zh": "专利受理部门应将该专利申请分配至哪一行政审查通道？",
        },
        "criteria": {
            "fast_grant_track": "Assign directly to accelerated allowance track",
            "minor_amendment": "Request minor formal claim wording amendments",
            "deep_prior_art_search": "Route for extended prior-art examiner search",
            "refuse_patent_filing": "Issue formal refusal notice for lack of novelty",
        },
    },
    "fleet_maintenance": {
        "qid": "fleet_action",
        "options": ("clear_for_route", "schedule_service_bay", "hold_diagnostic_check", "ground_from_service"),
        "train_prefix": "vehicle",
        "val_prefix": "vehicle",
        "questions": {
            "en": "Which dispatch maintenance status should fleet operations assign to this commercial vehicle?",
            "ru": "Какой статус технического допуска следует назначить этому коммерческому автомобилю?",
            "es": "¿Qué estado de mantenimiento debe asignar operaciones de flota a este vehículo?",
            "de": "Welchen Wartungsstatus soll die Fuhrparkleitung diesem Nutzfahrzeug zuweisen?",
            "fr": "Quel statut de maintenance la gestion de flotte doit-elle attribuer à ce véhicule ?",
            "zh": "车队运维中心应对这辆商用车辆指派哪项维保放行状态？",
        },
        "criteria": {
            "clear_for_route": "Clear vehicle immediately for scheduled dispatch",
            "schedule_service_bay": "Allow route today and schedule routine bay service",
            "hold_diagnostic_check": "Hold vehicle in depot for mechanic diagnostics",
            "ground_from_service": "Ground vehicle immediately until safety repair clears",
        },
    },
}


# ---------------------------------------------------------------------------
# Factor template dataclass & rich 6-language banks (zero Train/Val overlap!)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FactorSpec:
    """One domain factor with BOTH structured JSON representation and 6-language prose."""

    key_suffix: str
    val_kind: str  # "bool" | "int" | "zero" | "float" | "pct"
    val_options: tuple[Any, ...]
    polarity: str  # "strict" (pushes toward options[2..3]) | "lenient" (pushes toward options[0..1])
    # Localized prose templates with `{v}` placeholder (and optional `{org}`, `{city}`, `{person}`)
    # Distinct `train_prose` and `val_prose` guarantee 0 exact span overlap between Train and Val!
    train_short: dict[str, str]
    train_long: dict[str, str]
    val_short: dict[str, str]
    val_long: dict[str, str]


def _lc_first(s: str) -> str:
    """Lowercase first character only when not starting an uppercase acronym (QA, HR, URL, CRM)."""
    if not s:
        return s
    if len(s) >= 2 and s[0].isupper() and s[1].isupper():
        return s
    return s[0].lower() + s[1:]


def _make_factor(
    key_suffix: str,
    val_kind: str,
    val_options: tuple[Any, ...],
    polarity: str,
    *,
    en_s: str,
    ru_s: str,
    es_s: str,
    de_s: str,
    fr_s: str,
    zh_s: str,
    en_vs: str | None = None,
    ru_vs: str | None = None,
    es_vs: str | None = None,
    de_vs: str | None = None,
    fr_vs: str | None = None,
    zh_vs: str | None = None,
) -> FactorSpec:
    """Create a FactorSpec with guaranteed distinct Train vs Val short & long prose across 6 langs."""
    t_short = {"en": en_s, "ru": ru_s, "es": es_s, "de": de_s, "fr": fr_s, "zh": zh_s}
    # Long Train prose adds natural contextual clause referencing {org} / {city}
    t_long = {
        "en": f"According to the intake dossier for {{org}}, {_lc_first(en_s)}",
        "ru": f"По данным досье организации «{{org}}» в городе {{city}}, {_lc_first(ru_s)}",
        "es": f"Según el expediente registrado para {{org}} en {{city}}, {_lc_first(es_s)}",
        "de": f"Laut der Prüfakte für {{org}} am Standort {{city}} gilt: {de_s}",
        "fr": f"D'après le dossier vérifié pour {{org}} à {{city}}, {_lc_first(fr_s)}",
        "zh": f"根据{{city}}机构{{org}}提交的核验档案记录，{zh_s}",
    }
    # Val short prose uses strictly distinct phrasing/lead-in from Train so 0 spans ever match!
    v_short = {
        "en": en_vs or f"Audit log note ({{city}}): {_lc_first(en_s)}",
        "ru": ru_vs or f"Запись проверки ({{city}}): {_lc_first(ru_s)}",
        "es": es_vs or f"Registro de revisión ({{city}}): {_lc_first(es_s)}",
        "de": de_vs or f"Prüfvermerk ({{city}}): {de_s}",
        "fr": fr_vs or f"Mention d'audit ({{city}}) : {_lc_first(fr_s)}",
        "zh": zh_vs or f"复核记录（{{city}}）显示{zh_s}",
    }
    v_long = {
        "en": f"During secondary review handled by {{person}} at {{org}}, reviewers noted that {_lc_first(en_s)}",
        "ru": f"В ходе повторной проверки (ответственный — {{person}}, «{{org}}») зафиксировано, что {_lc_first(ru_s)}",
        "es": f"En la revisión secundaria a cargo de {{person}} en {{org}}, se constató que {_lc_first(es_s)}",
        "de": f"Bei der Zweitprüfung durch {{person}} bei {{org}} wurde festgehalten: {de_s}",
        "fr": f"Lors du second contrôle mené par {{person}} chez {{org}}, il a été relevé que {_lc_first(fr_s)}",
        "zh": f"经{{org}}复核专员{{person}}二次核对确认，{zh_s}",
    }
    return FactorSpec(
        key_suffix=key_suffix,
        val_kind=val_kind,
        val_options=val_options,
        polarity=polarity,
        train_short=t_short,
        train_long=t_long,
        val_short=v_short,
        val_long=v_long,
    )


DOMAIN_FACTORS: dict[str, tuple[FactorSpec, ...]] = {
    # 1. vendor_onboarding (Train/Val)
    "vendor_onboarding": (
        _make_factor(
            "sanctions_hit", "bool", (True,), "strict",
            en_s="Screening flagged a sanctions watchlist match for a beneficial owner.",
            ru_s="Скрининг выявил совпадение бенефициара со списком санкций.",
            es_s="El cribado detectó una coincidencia de un beneficiario en la lista de sanciones.",
            de_s="Das Screening meldete einen Sanktionslistentreffer bei einem wirtschaftlich Berechtigten.",
            fr_s="Le filtrage a signalé une correspondance d'un bénéficiaire sur une liste de sanctions.",
            zh_s="合规筛查发现实控人命中制裁名单。",
        ),
        _make_factor(
            "kyc_verified", "bool", (False,), "strict",
            en_s="Corporate KYC identity verification has not been completed yet.",
            ru_s="Проверка благонадёжности контрагента по процедуре KYC ещё не завершена.",
            es_s="La verificación de identidad corporativa KYC aún no se ha completado.",
            de_s="Die geschäftliche KYC-Identitätsprüfung wurde noch nicht abgeschlossen.",
            fr_s="La vérification d'identité d'entreprise KYC n'est pas encore achevée.",
            zh_s="企业KYC身份合规核验尚未完成。",
        ),
        _make_factor(
            "webmail_address", "bool", (True,), "strict",
            en_s="Billing contact uses a free webmail address rather than a corporate domain.",
            ru_s="Контакт по расчётам использует адрес бесплатной почтовой службы вместо корпоративного домена.",
            es_s="El contacto de facturación emplea una dirección de correo web gratuito en lugar de dominio corporativo.",
            de_s="Der Rechnungskontakt nutzt eine kostenlose Webmail-Adresse statt einer Firmendomain.",
            fr_s="Le contact facturation utilise une adresse de messagerie web gratuite plutôt qu'un domaine professionnel.",
            zh_s="财务联系人使用的是免费网页邮箱地址而非企业域名邮箱。",
        ),
        _make_factor(
            "onboarding_tier", "int", (1, 2, 3), "lenient",
            en_s="Pre-qualification assigned supplier onboarding tier {v} with clean audit docs.",
            ru_s="Предварительная оценка присвоила поставщику уровень подключения {v} с чистым пакетом документов.",
            es_s="La precalificación asignó el nivel de alta {v} con documentación limpia.",
            de_s="Die Vorprüfung vergab die Lieferanten-Aufnahmestufe {v} mit vollständigen Unterlagen.",
            fr_s="La préqualification a attribué le niveau d'intégration fournisseur {v} avec dossier complet.",
            zh_s="预审已为该供应商评定第{v}级准入等级且材料完整。",
        ),
        _make_factor(
            "tax_invoice_verified", "bool", (True,), "lenient",
            en_s="Tax registration and sample invoice details passed automated registry checks.",
            ru_s="Налоговый номер и образец счёта на оплату успешно прошли сверку по реестру.",
            es_s="El registro fiscal y la factura de muestra superaron las comprobaciones automáticas.",
            de_s="Die Steuerregistrierung und Musterrechnung bestanden die automatische Registerprüfung.",
            fr_s="L'immatriculation fiscale et la facture type ont réussi les contrôles automatiques.",
            zh_s="税务登记信息与样票已通过自动注册核验。",
        ),
        _make_factor(
            "prior_sanctions_alerts", "zero", (0,), "lenient",
            en_s="Compliance history shows {v} sanctions alerts across the past five years.",
            ru_s="История проверок фиксирует {v} совпадений по санкционным спискам за пять лет.",
            es_s="El historial de cumplimiento registra {v} alertas de sanciones en cinco años.",
            de_s="Die Compliance-Historie verzeichnet {v} Sanktionswarnungen in fünf Jahren.",
            fr_s="L'historique conformité indique {v} alerte de sanctions sur cinq ans.",
            zh_s="过去五年合规记录显示制裁告警次数为{v}次。",
        ),
        _make_factor(
            "annual_spend_ratio", "float", (0.18, 0.42, 0.76), "strict",
            en_s="Projected vendor share reaches {v} of the category procurement budget.",
            ru_s="Планируемая доля поставщика достигает {v} от бюджета категории закупок.",
            es_s="La cuota prevista del proveedor alcanza {v} del presupuesto de la categoría.",
            de_s="Der geplante Lieferantenanteil erreicht {v} des Kategoriebudgets.",
            fr_s="La part prévue du fournisseur atteint {v} du budget de la catégorie.",
            zh_s="预计该供应商占比达到品类预算的{v}。",
        ),
    ),
    # 2. service_refund (Train/Val) — packed with P4b/P6 high-value terms!
    "service_refund": (
        _make_factor(
            "final_sale", "bool", (True,), "strict",
            en_s="The purchased SKU was explicitly sold as a final-sale non-returnable item.",
            ru_s="Приобретённая позиция продавалась как товар без права возврата.",
            es_s="El artículo adquirido se vendió expresamente como venta final sin devolución.",
            de_s="Der gekaufte Artikel war ausdrücklich vom Umtausch ausgeschlossen.",
            fr_s="L'article acheté a été vendu explicitement en vente ferme non remboursable.",
            zh_s="所购商品在下单时明确标注为不可退换商品。",
        ),
        _make_factor(
            "tampered_seal", "bool", (True,), "strict",
            en_s="Inspection photos show a tampered security seal on the returned package.",
            ru_s="Фотографии осмотра показывают повреждённую защитную пломбу на возвращённой упаковке.",
            es_s="Las fotos de inspección muestran un precinto de seguridad manipulado en el paquete devuelto.",
            de_s="Prüffotos zeigen ein manipuliertes Sicherheitssiegel an der Rücksendung.",
            fr_s="Les photos d'inspection montrent un scellé de sécurité altéré sur le colis retourné.",
            zh_s="查验照片显示退回包裹上的防拆封条已遭破坏。",
        ),
        _make_factor(
            "chargeback_count", "int", (2, 3, 4), "strict",
            en_s="Billing history records {v} prior chargeback disputes filed on this account.",
            ru_s="История биллинга фиксирует {v} прежних возвратных платежа по этой учётной записи.",
            es_s="El historial de cobros registra {v} contracargos previos en esta cuenta.",
            de_s="Die Abrechnungshistorie verzeichnet {v} frühere Rückbuchungen auf diesem Konto.",
            fr_s="L'historique de facturation relève {v} rétrofacturations antérieures sur ce compte.",
            zh_s="账单记录显示该账户此前存在{v}次拒付争议。",
        ),
        _make_factor(
            "refund_count", "zero", (0,), "lenient",
            en_s="The customer has {v} prior refunds over the entire subscription tenure.",
            ru_s="У клиента зафиксировано {v} прежних возвратов за весь период обслуживания.",
            es_s="El cliente acumula {v} reembolsos previos durante toda la suscripción.",
            de_s="Der Kunde weist {v} frühere Erstattungen über die gesamte Laufzeit auf.",
            fr_s="Le client compte {v} remboursement antérieur sur toute la durée d'abonnement.",
            zh_s="该客户在整个订阅期内历史退款次数为{v}次。",
        ),
        _make_factor(
            "serial_match", "bool", (True,), "lenient",
            en_s="Returned unit serial number matches the original fulfillment manifest.",
            ru_s="Серийный номер возвращённого устройства полностью совпадает с накладной отгрузки.",
            es_s="El número de serie devuelto coincide exactamente con el manifiesto de envío.",
            de_s="Die Seriennummer des zurückgesandten Geräts stimmt mit dem Versandbeleg überein.",
            fr_s="Le numéro de série retourné correspond exactement au bordereau d'expédition.",
            zh_s="退回设备的序列号与原始发货清单完全一致。",
        ),
        _make_factor(
            "within_return_window", "bool", (True,), "lenient",
            en_s="The refund ticket was opened inside the standard return window.",
            ru_s="Запрос на возврат подан в пределах установленного срока возврата.",
            es_s="La solicitud de reembolso se abrió dentro del plazo de devolución vigente.",
            de_s="Der Erstattungsantrag wurde innerhalb der regulären Rückgabefrist gestellt.",
            fr_s="La demande de remboursement a été déposée dans le délai de retour prévu.",
            zh_s="该退款申请是在标准退货期限内提交的。",
        ),
        _make_factor(
            "warranty_active", "bool", (False,), "strict",
            en_s="Manufacturer warranty coverage expired before the service claim date.",
            ru_s="Гарантийный срок производителя истёк до даты подачи обращения.",
            es_s="La garantía del fabricante venció antes de la fecha de reclamación.",
            de_s="Die Herstellergarantie lief vor dem Datum der Reklamation ab.",
            fr_s="La couverture de garantie du fabricant a expiré avant la réclamation.",
            zh_s="厂商保修期在提交申请前已经届满。",
        ),
        _make_factor(
            "quota_consumed_ratio", "float", (0.12, 0.45, 0.85), "strict",
            en_s="Usage telemetry reports a consumed quota fraction of {v} for this billing cycle.",
            ru_s="Телеметрия потребления показывает долю израсходованной квоты {v} в текущем периоде.",
            es_s="La telemetría de uso muestra una fracción consumida de {v} en este ciclo.",
            de_s="Die Nutzungstelemetrie meldet einen verbrauchten Kontingentanteil von {v} im Zyklus.",
            fr_s="La télémétrie d'usage indique une fraction consommée de {v} sur cette période.",
            zh_s="用量遥测显示本计费周期额度消耗比例为{v}。",
        ),
    ),
    # 3. it_access_request (Train/Val)
    "it_access_request": (
        _make_factor(
            "root_access", "bool", (True,), "strict",
            en_s="The ticket requests privileged root administrator access on a live production host.",
            ru_s="Заявка запрашивает привилегированный доступ администратора на промышленном сервере.",
            es_s="La solicitud pide acceso privilegiado de superusuario en un servidor de producción.",
            de_s="Der Antrag fordert privilegierten Root-Administratorzugriff auf einem Produktionsserver.",
            fr_s="La demande sollicite un accès privilégié superutilisateur sur un serveur de production.",
            zh_s="该工单申请线上生产主机的超级管理员根权限。",
        ),
        _make_factor(
            "mfa_enabled", "bool", (False,), "strict",
            en_s="Multi-factor authentication is currently disabled on the requester account.",
            ru_s="Многофакторная аутентификация сейчас отключена на учётной записи заявителя.",
            es_s="La autenticación multifactor está desactivada actualmente en la cuenta solicitante.",
            de_s="Die Multi-Faktor-Authentifizierung ist für das Antragstellerkonto derzeit deaktiviert.",
            fr_s="L'authentification multifacteur est actuellement désactivée sur le compte demandeur.",
            zh_s="申请人账户目前尚未启用多因素认证。",
        ),
        _make_factor(
            "account_age_days", "zero", (0,), "strict",
            en_s="Directory records show the requester account age is {v} days (created today).",
            ru_s="Каталог показывает возраст учётной записи {v} дней — учётная запись создана сегодня.",
            es_s="El directorio muestra una antigüedad de cuenta de {v} días por alta de hoy.",
            de_s="Das Verzeichnis weist ein Kontoalter von {v} Tagen aus, da es heute erstellt wurde.",
            fr_s="L'annuaire indique une ancienneté de compte de {v} jours pour une création du jour.",
            zh_s="目录系统显示该账户注册天数为{v}天，属于今日新建账号。",
        ),
        _make_factor(
            "prior_strikes", "zero", (0,), "lenient",
            en_s="Security audit records show {v} prior policy strikes on this staff identity.",
            ru_s="Журнал безопасности фиксирует {v} прежних нарушений политики у этого сотрудника.",
            es_s="Los registros de seguridad muestran {v} infracciones previas en esta identidad.",
            de_s="Die Sicherheitsprotokolle zeigen {v} frühere Regelverstöße für dieses Konto.",
            fr_s="Les journaux de sécurité indiquent {v} infraction antérieure sur cette identité.",
            zh_s="安全审计记录显示该员工历史违规警告次数为{v}次。",
        ),
        _make_factor(
            "manager_approved", "bool", (True,), "lenient",
            en_s="The direct engineering manager signed off on the scoped access ticket.",
            ru_s="Непосредственный руководитель подразделения согласовал заявку на ограниченный доступ.",
            es_s="El responsable directo aprobó la solicitud de acceso acotado.",
            de_s="Die direkte Führungskraft genehmigte den begrenzten Zugriffsantrag.",
            fr_s="Le responsable direct a validé la demande d'accès restreint.",
            zh_s="直属技术主管已批准这份受限权限申请。",
        ),
        _make_factor(
            "session_ttl_hours", "int", (2, 3, 4), "lenient",
            en_s="Requested elevated session automatically expires after {v} hours.",
            ru_s="Запрошенная сессия с повышенными правами автоматически истекает через {v} часа.",
            es_s="La sesión elevada solicitada caduca automáticamente tras {v} horas.",
            de_s="Die beantragte erweiterte Sitzung läuft nach {v} Stunden automatisch ab.",
            fr_s="La session élevée demandée expire automatiquement au bout de {v} heures.",
            zh_s="所申请的提权会话将在{v}小时后自动过期失效。",
        ),
        _make_factor(
            "probation", "bool", (True,), "strict",
            en_s="HR status indicates the requester is still inside the initial probation period.",
            ru_s="Кадровая система отмечает, что заявитель ещё проходит испытательный срок.",
            es_s="Recursos humanos indica que el solicitante sigue en período de prueba.",
            de_s="Die Personalakte zeigt, dass sich der Antragsteller noch in der Probezeit befindet.",
            fr_s="Le dossier RH indique que le demandeur est encore en période d'essai.",
            zh_s="人事系统显示申请人目前仍处于入职试用期内。",
        ),
    ),
    # 4. expense_reimbursement (Train/Val)
    "expense_reimbursement": (
        _make_factor(
            "receipt_attached", "bool", (False,), "strict",
            en_s="No itemized receipt was attached to support the claimed hotel charge.",
            ru_s="К заявке не приложен кассовый чек или детализированная квитанция по расходу.",
            es_s="No se adjuntó ningún recibo detallado que justifique el gasto reclamado.",
            de_s="Es wurde kein detaillierter Beleg für die geltend gemachte Ausgabe beigefügt.",
            fr_s="Aucun justificatif détaillé n'a été joint pour appuyer la dépense déclarée.",
            zh_s="报销申请中未附带对应消费明细收据。",
        ),
        _make_factor(
            "per_diem_exceeded", "bool", (True,), "strict",
            en_s="Submitted meal expenses exceed the regional daily per-diem limit.",
            ru_s="Заявленные расходы на питание превышают региональный лимит суточных расходов.",
            es_s="Los gastos de manutención superan el límite de dietas diarias de la región.",
            de_s="Die eingereichten Verpflegungskosten überschreiten die regionale Tagespauschale.",
            fr_s="Les frais de repas dépassent le plafond d'indemnités journalières régional.",
            zh_s="提交的餐饮费用已超出该地区每日差旅津贴上限。",
        ),
        _make_factor(
            "verified_by_payslip", "bool", (True,), "lenient",
            en_s="Payroll confirmed the commuter stipend eligibility on the latest payslip.",
            ru_s="Бухгалтерия подтвердила право на компенсацию по последнему расчётному листу.",
            es_s="Nóminas confirmó la elegibilidad del subsidio mediante el último comprobante salarial.",
            de_s="Die Lohnbuchhaltung bestätigte den Anspruch anhand der letzten Gehaltsabrechnung.",
            fr_s="La paie a confirmé l'éligibilité de l'indemnité sur le dernier bulletin de paie.",
            zh_s="薪酬部门已通过最新工资单核实该项补贴资格。",
        ),
        _make_factor(
            "payment_to_income", "float", (0.22, 0.48, 0.72), "strict",
            en_s="The cash-advance repayment schedule yields a payment-to-income ratio of {v}.",
            ru_s="График удержания аванса даёт отношение платежа к доходу на уровне {v}.",
            es_s="El calendario de devolución del anticipo arroja una relación pago-ingreso de {v}.",
            de_s="Der Rückzahlungsplan ergibt ein Verhältnis von Rate zu Einkommen von {v}.",
            fr_s="L'échéancier de remboursement donne un ratio paiement sur revenu de {v}.",
            zh_s="预支款项偿还计划对应的还款收入比为{v}。",
        ),
        _make_factor(
            "cost_center_valid", "bool", (True,), "lenient",
            en_s="The submitted claim maps to an active approved department cost center.",
            ru_s="Заявка привязана к действующему утверждённому центру затрат подразделения.",
            es_s="La reclamación está asignada a un centro de coste activo y aprobado.",
            de_s="Der Antrag ist einer aktiven und freigegebenen Kostenstelle zugeordnet.",
            fr_s="La demande est rattachée à un centre de coûts actif et approuvé.",
            zh_s="该报销单关联至已获批且有效的部门成本中心。",
        ),
        _make_factor(
            "due_date_matches_terms", "bool", (True,), "lenient",
            en_s="The vendor invoice due date matches corporate reimbursement payment terms.",
            ru_s="Срок оплаты в счёте на оплату полностью соответствует корпоративным условиям.",
            es_s="La fecha de vencimiento de la factura coincide con las condiciones de pago.",
            de_s="Das Fälligkeitsdatum der Rechnung entspricht den Zahlungsbedingungen.",
            fr_s="La date d'échéance de la facture correspond aux conditions de règlement.",
            zh_s="账单发票上的到期日与公司付款条款一致。",
        ),
        _make_factor(
            "prior_policy_exceptions", "zero", (0,), "lenient",
            en_s="Audit records show {v} prior expense policy exceptions for this employee.",
            ru_s="Аудит показывает {v} прежних исключений по авансовым правилам у сотрудника.",
            es_s="La auditoría registra {v} excepciones previas de gastos para este empleado.",
            de_s="Die Prüfung zeigt {v} frühere Spesen-Ausnahmen für diese Person.",
            fr_s="L'audit indique {v} dérogation antérieure de frais pour ce collaborateur.",
            zh_s="审计记录显示该员工历史费用合规例外次数为{v}次。",
        ),
    ),
    # 5. bug_triage (Train/Val)
    "bug_triage": (
        _make_factor(
            "repro_confirmed", "bool", (True,), "strict",
            en_s="QA engineers confirmed deterministic reproduction on the current production build.",
            ru_s="Инженеры тестирования подтвердили стабильное воспроизведение ошибки на текущем релизе.",
            es_s="El equipo de calidad confirmó la reproducción determinista en la versión actual.",
            de_s="Die Qualitätssicherung bestätigte eine zuverlässige Reproduzierbarkeit im aktuellen Build.",
            fr_s="L'équipe qualité a confirmé une reproduction fiable sur la version en production.",
            zh_s="测试团队已确认该缺陷在当前生产版本中稳定可复现。",
        ),
        _make_factor(
            "regression_flag", "bool", (True,), "strict",
            en_s="Git bisect traced the failure to a regression introduced in yesterday's release.",
            ru_s="Анализ коммитов выявил признак регрессии, внесённой во вчерашнем релизе.",
            es_s="El análisis de versiones identificó una regresión introducida en el despliegue de ayer.",
            de_s="Die Versionsprüfung identifizierte eine Regression aus dem gestrigen Release.",
            fr_s="L'analyse de versions a relié l'anomalie à une régression du déploiement d'hier.",
            zh_s="版本回溯确认该故障为昨日发布引入的版本回退缺陷。",
        ),
        _make_factor(
            "severity_level", "int", (1, 2, 3), "strict",
            en_s="Automated impact scoring classified this defect at severity level {v}.",
            ru_s="Автоматическая оценка влияния присвоила дефекту уровень критичности {v}.",
            es_s="La evaluación automática clasificó este fallo en el nivel de gravedad {v}.",
            de_s="Die automatische Bewertung stufte den Fehler in Schweregrad {v} ein.",
            fr_s="L'évaluation automatique a classé ce défaut au niveau de gravité {v}.",
            zh_s="自动影响评分将该缺陷定级为严重等级{v}。",
        ),
        _make_factor(
            "affected_tenants_count", "zero", (0,), "lenient",
            en_s="Telemetry reports {v} paying customer tenants impacted outside the staging lab.",
            ru_s="Телеметрия фиксирует {v} затронутых коммерческих клиентов за пределами тестового стенда.",
            es_s="La telemetría indica {v} clientes de pago afectados fuera del entorno de pruebas.",
            de_s="Die Telemetrie meldet {v} betroffene zahlende Kunden außerhalb der Testumgebung.",
            fr_s="La télémétrie signale {v} clients payants touchés hors environnement de test.",
            zh_s="遥测数据显示测试环境之外受影响的付费客户数为{v}家。",
        ),
        _make_factor(
            "workaround_documented", "bool", (True,), "lenient",
            en_s="Support verified a clean configuration workaround requiring no code patch.",
            ru_s="Поддержка подтвердила надёжный обходной способ настройки без выпуска патча.",
            es_s="Soporte verificó una solución temporal de configuración sin parche de código.",
            de_s="Der Support bestätigte eine funktionierende Umgehungslösung ohne Code-Patch.",
            fr_s="Le support a vérifié une solution de contournement sans correctif logiciel.",
            zh_s="支持团队已验证无需修改代码的临时配置绕行方案。",
        ),
        _make_factor(
            "crash_rate_pct", "float", (0.4, 3.8, 12.5), "strict",
            en_s="Client crash telemetry climbed to {v} percent across active mobile sessions.",
            ru_s="Доля аварийных завершений в телеметрии выросла до {v} процентов активных сессий.",
            es_s="La telemetría de fallos subió al {v} por ciento de las sesiones activas.",
            de_s="Die Absturzquote in der Telemetrie stieg auf {v} Prozent der aktiven Sitzungen.",
            fr_s="Le taux de plantage en télémétrie a atteint {v} pour cent des sessions actives.",
            zh_s="客户端遥测崩溃率已上升至活跃会话的{v}%。",
        ),
    ),
    # 6. shipping_delay (Train/Val)
    "shipping_delay": (
        _make_factor(
            "days_late", "int", (5, 9, 14), "strict",
            en_s="Carrier tracking confirms the shipment arrived {v} days late past promised delivery.",
            ru_s="Отслеживание перевозчика подтверждает опоздание доставки на {v} дней от обещанного срока.",
            es_s="El seguimiento del transportista confirma {v} días de retraso sobre la fecha pactada.",
            de_s="Die Sendungsverfolgung bestätigt {v} Tage Lieferverzug gegenüber dem Zieltermin.",
            fr_s="Le suivi du transporteur confirme {v} jours de retard par rapport à la date promise.",
            zh_s="承运商物流轨迹证实包裹较承诺日期延误了{v}天。",
        ),
        _make_factor(
            "cold_chain_breach", "bool", (True,), "strict",
            en_s="Thermal logger recorded a cold-chain temperature breach inside the cargo van.",
            ru_s="Датчик зафиксировал нарушение температурного режима доставки в грузовом отсеке.",
            es_s="El registrador térmico detectó una ruptura de la cadena de frío durante el transporte.",
            de_s="Der Temperatursensor registrierte eine Unterbrechung der Kühlkette im Transport.",
            fr_s="Le capteur thermique a relevé une rupture de la chaîne du froid durant le trajet.",
            zh_s="温控记录仪监测到运输途中发生冷链温控超标。",
        ),
        _make_factor(
            "customs_hold", "bool", (True,), "strict",
            en_s="Parcel status shows an active customs inspection hold at the border depot.",
            ru_s="Статус отправления отражает задержку на таможенном контроле на пограничном терминале.",
            es_s="El estado del envío refleja una retención en aduanas en el centro fronterizo.",
            de_s="Der Sendungsstatus meldet eine laufende Zollzurückhaltung am Grenzdepot.",
            fr_s="Le statut du colis indique un blocage en douane au dépôt frontalier.",
            zh_s="包裹状态显示目前正处于口岸仓库海关扣留查验阶段。",
        ),
        _make_factor(
            "damage_reports", "zero", (0,), "lenient",
            en_s="Hub inspection logs show {v} packaging damage reports along the route.",
            ru_s="Складской журнал сортировки фиксирует {v} отметок о повреждении упаковки в пути.",
            es_s="Los registros de centro reportan {v} incidencias de daño en el embalaje.",
            de_s="Die Depotprotokolle weisen {v} Beschädigungsmeldungen an der Verpackung aus.",
            fr_s="Les journaux d'entrepôt relèvent {v} signalement de dommage sur l'emballage.",
            zh_s="中转仓核验记录显示运输途中的外包装破损报告为{v}条。",
        ),
        _make_factor(
            "carrier_confirmed_eta", "bool", (True,), "lenient",
            en_s="The carrier confirmed an updated delivery appointment for tomorrow morning.",
            ru_s="Перевозчик подтвердил обновлённое окно доставки на завтрашнее утро.",
            es_s="El transportista confirmó una nueva cita de entrega para mañana por la mañana.",
            de_s="Der Versanddienstleister bestätigte ein neues Lieferfenster für morgen früh.",
            fr_s="Le transporteur a confirmé un nouveau créneau de livraison demain matin.",
            zh_s="承运商已确认更新后的配送预约为明日上午。",
        ),
        _make_factor(
            "delay_ratio_vs_sla", "float", (0.35, 1.4, 2.6), "strict",
            en_s="Measured transit overrun equals {v} times the contracted shipping SLA window.",
            ru_s="Фактическое превышение транзитного времени составило {v} от договорного норматива.",
            es_s="El desvío de tránsito medido equivale a {v} veces el plazo contractual.",
            de_s="Die gemessene Laufzeitüberschreitung beträgt das {v}-Fache der vereinbarten Frist.",
            fr_s="Le dépassement mesuré atteint {v} fois le délai contractuel d'acheminement.",
            zh_s="实测运输超时倍数达到合同约定配送时效的{v}倍。",
        ),
    ),
    # 7. hr_leave_approval (Train/Val)
    "hr_leave_approval": (
        _make_factor(
            "pto_balance_days", "zero", (0,), "strict",
            en_s="Payroll records show an available paid time off balance of {v} days.",
            ru_s="Кадровый учёт показывает остаток дней оплачиваемого отпуска {v} дней.",
            es_s="El registro laboral indica un saldo de vacaciones pagadas de {v} días.",
            de_s="Die Personalabrechnung weist einen Resturlaubsanspruch von {v} Tagen aus.",
            fr_s="Le dossier paie indique un solde de congés payés de {v} jours.",
            zh_s="薪酬系统显示该员工当前带薪休假剩余天数为{v}天。",
        ),
        _make_factor(
            "blackout_period", "bool", (True,), "strict",
            en_s="Requested dates overlap the annual fiscal-close leave blackout period.",
            ru_s="Запрошенные даты пересекаются с периодом ограничений на отпуска перед закрытием года.",
            es_s="Las fechas solicitadas coinciden con el período restringido para permisos de cierre.",
            de_s="Die beantragten Tage fallen in die jährliche Urlaubssperrzeit zum Jahresabschluss.",
            fr_s="Les dates demandées recoupent la période de restriction de congés de clôture.",
            zh_s="所申请日期与年度财务结账期的休假限制窗口期重叠。",
        ),
        _make_factor(
            "backfill_ready", "bool", (True,), "lenient",
            en_s="A cross-trained teammate confirmed full backfill coverage for the entire absence.",
            ru_s="Назначен замещающий сотрудник, подтвердивший полное перекрытие задач на время отсутствия.",
            es_s="Un compañero capacitado confirmó cobertura de reemplazo durante toda la ausencia.",
            de_s="Eine eingearbeitete Vertretung bestätigte die vollständige Abdeckung aller Aufgaben.",
            fr_s="Un collègue formé a confirmé le remplacement complet du poste durant l'absence.",
            zh_s="已完成交叉培训的同事确认将在休假期间承担全部岗位替补工作。",
        ),
        _make_factor(
            "probation", "bool", (True,), "strict",
            en_s="The employee is currently still within the ninety-day onboarding probation period.",
            ru_s="Сотрудник в данный момент ещё находится на девяностодневном испытательном сроке.",
            es_s="El empleado se encuentra todavía dentro del período de prueba de noventa días.",
            de_s="Das Teammitglied befindet sich noch in der neunzigtägigen Probezeit.",
            fr_s="Le salarié se trouve encore dans la période d'essai initiale de quatre-vingt-dix jours.",
            zh_s="该员工目前仍处于九十天新员工试用期内。",
        ),
        _make_factor(
            "notice_days", "int", (18, 25, 35), "lenient",
            en_s="The leave request was submitted {v} calendar days in advance.",
            ru_s="Заявка на отпуск подана заранее — за {v} календарных дней до начала.",
            es_s="La solicitud de permiso se presentó con {v} días naturales de antelación.",
            de_s="Der Urlaubsantrag wurde {v} Kalendertage im Voraus eingereicht.",
            fr_s="La demande de congé a été soumise {v} jours calendaires à l'avance.",
            zh_s="该休假申请提前{v}个自然日提交。",
        ),
        _make_factor(
            "team_overlap_ratio", "float", (0.15, 0.45, 0.75), "strict",
            en_s="Concurrent team absence overlap would reach a ratio of {v} during that week.",
            ru_s="Доля одновременно отсутствующих сотрудников команды в эту неделю достигнет {v}.",
            es_s="La proporción de ausencias simultáneas del equipo alcanzaría {v} esa semana.",
            de_s="Der Anteil gleichzeitig abwesender Teammitglieder erreicht in dieser Woche {v}.",
            fr_s="La proportion d'absences simultanées dans l'équipe atteindrait {v} cette semaine.",
            zh_s="该周团队同期请假重叠比例将达到{v}。",
        ),
    ),
    # 8. warehouse_allocation (Train/Val)
    "warehouse_allocation": (
        _make_factor(
            "stock_level", "int", (12, 48, 240), "lenient",
            en_s="Primary warehouse telemetry reports an on-hand stock level of {v} units.",
            ru_s="Учёт основного склада показывает текущий складской остаток {v} единиц.",
            es_s="El inventario del almacén principal muestra existencias disponibles de {v} unidades.",
            de_s="Das Hauptlager meldet einen aktuellen Lagerbestand von {v} Einheiten.",
            fr_s="L'entrepôt principal indique un niveau de stock disponible de {v} unités.",
            zh_s="主仓库实时库存数据显示当前仓库库存量为{v}件。",
        ),
        _make_factor(
            "safety_stock", "int", (30, 50, 80), "strict",
            en_s="Fulfilling this order drops inventory below the mandatory safety stock floor of {v} units.",
            ru_s="Отгрузка опустит остаток ниже обязательного страхового запаса в {v} единиц.",
            es_s="Servir el pedido reduciría el inventario bajo el inventario de seguridad de {v} unidades.",
            de_s="Die Auslieferung unterschreitet den verbindlichen Sicherheitsbestand von {v} Einheiten.",
            fr_s="L'expédition ferait passer le stock sous le stock de sécurité obligatoire de {v} unités.",
            zh_s="若全量发货将使库存跌破{v}件的强制安全库存警戒线。",
        ),
        _make_factor(
            "lead_time_days", "int", (14, 20, 28), "strict",
            en_s="Supplier replenishment lead time currently stands at {v} days.",
            ru_s="Срок пополнения поставки от поставщика сейчас составляет {v} дней.",
            es_s="El plazo de reposición del proveedor se sitúa actualmente en {v} días.",
            de_s="Die Wiederbeschaffungszeit beim Lieferanten beträgt derzeit {v} Tage.",
            fr_s="Le délai de réapprovisionnement fournisseur s'établit actuellement à {v} jours.",
            zh_s="当前供应商补货交付周期为{v}天。",
        ),
        _make_factor(
            "backorder_qty", "zero", (0,), "lenient",
            en_s="Regional depot queue shows {v} competing backorder units ahead of this shipment.",
            ru_s="В очереди регионального склада числится {v} отложенных единиц перед этим заказом.",
            es_s="La cola regional registra {v} unidades en espera antes de este pedido.",
            de_s="Die Warteschlange im Depot weist {v} vorrangige Rückstände vor diesem Auftrag aus.",
            fr_s="La file du dépôt régional indique {v} unité en reliquat devant cette commande.",
            zh_s="区域仓库排单队列显示排在本单之前的缺货待发数量为{v}件。",
        ),
        _make_factor(
            "fill_ratio", "float", (0.45, 0.78, 0.96), "lenient",
            en_s="Local bin pick availability covers a fill ratio of {v} of the requested order.",
            ru_s="Доступные ячейки локального склада обеспечивают коэффициент комплектации {v}.",
            es_s="La disponibilidad local cubre una proporción de surtido de {v} del pedido.",
            de_s="Der lokale Bestand deckt einen Erfüllungsgrad von {v} des Auftrags ab.",
            fr_s="La disponibilité locale couvre un taux de service de {v} de la commande.",
            zh_s="本地库位可拣选库存覆盖该订单的满足比例为{v}。",
        ),
        _make_factor(
            "pallet_utilization_pct", "int", (62, 84, 97), "strict",
            en_s="Outbound staging bay pallet capacity is already at {v} percent utilization.",
            ru_s="Загрузка паллетных мест зоны отгрузки уже достигла {v} процентов.",
            es_s="La capacidad de palets en la zona de salida ya está al {v} por ciento.",
            de_s="Die Palettenkapazität im Warenausgang liegt bereits bei {v} Prozent Auslastung.",
            fr_s="La capacité palettes en zone d'expédition atteint déjà {v} pour cent.",
            zh_s="出库集货区托盘容量利用率目前已达{v}%。",
        ),
    ),
    # 9. support_tier_routing (Train/Val)
    "support_tier_routing": (
        _make_factor(
            "sla_breach", "bool", (True,), "strict",
            en_s="Ticket timer triggered a confirmed service-level agreement breach alert.",
            ru_s="Таймер обращения зафиксировал подтверждённое нарушение срока обслуживания по SLA.",
            es_s="El temporizador activó una alerta confirmada de incumplimiento del SLA.",
            de_s="Der Ticket-Timer löste eine bestätigte Verletzung der Service-Level-Vereinbarung aus.",
            fr_s="Le compteur du ticket a déclenché un dépassement confirmé de l'engagement SLA.",
            zh_s="工单计时器已触发确认的服务等级协议违约告警。",
        ),
        _make_factor(
            "escalation_requested", "bool", (True,), "strict",
            en_s="The enterprise executive sponsor formally requested immediate escalation.",
            ru_s="Представитель корпоративного клиента официально запросил немедленную эскалацию обращения.",
            es_s="El patrocinador corporativo solicitó formalmente el escalado inmediato del caso.",
            de_s="Der Unternehmensansprechpartner forderte förmlich eine sofortige Eskalation an.",
            fr_s="Le responsable client entreprise a demandé formellement une escalade immédiate.",
            zh_s="企业客户高管联络人正式提出立即升级工单请求。",
        ),
        _make_factor(
            "priority_tier", "int", (1, 2, 3), "strict",
            en_s="Customer contract maps this account to support priority tier {v}.",
            ru_s="Договор обслуживания относит клиента к уровню приоритета поддержки {v}.",
            es_s="El contrato de servicio asigna esta cuenta al nivel de prioridad de soporte {v}.",
            de_s="Der Servicevertrag ordnet das Konto der Support-Prioritätsstufe {v} zu.",
            fr_s="Le contrat de service rattache ce compte au niveau de priorité du support {v}.",
            zh_s="服务协议将该客户账户划分为技术支持优先级第{v}级。",
        ),
        _make_factor(
            "prior_escalations", "zero", (0,), "lenient",
            en_s="Account history shows {v} prior escalations over the last twelve months.",
            ru_s="История учётной записи фиксирует {v} прежних эскалаций за последние двенадцать месяцев.",
            es_s="El historial de la cuenta muestra {v} escalados previos en los últimos doce meses.",
            de_s="Die Kontohistorie zeigt {v} frühere Eskalationen in den letzten zwölf Monaten.",
            fr_s="L'historique du compte indique {v} escalade antérieure au cours des douze derniers mois.",
            zh_s="过去十二个月内该账户历史工单升级次数为{v}次。",
        ),
        _make_factor(
            "kb_match_score", "float", (0.28, 0.64, 0.92), "lenient",
            en_s="Automated article matching returned a self-service confidence score of {v}.",
            ru_s="Автоматический подбор базы знаний дал коэффициент совпадения {v}.",
            es_s="La búsqueda en la base de conocimientos obtuvo una confianza de {v}.",
            de_s="Der automatische Wissensdatenbank-Abgleich erzielte einen Trefferwert von {v}.",
            fr_s="La correspondance avec la base de connaissances atteint un score de {v}.",
            zh_s="知识库自动检索匹配返回的自助解答置信度为{v}。",
        ),
        _make_factor(
            "entitlement_active", "bool", (True,), "lenient",
            en_s="CRM confirms an active enterprise support entitlement with zero overdue balance.",
            ru_s="Система CRM подтверждает действующую подписку поддержки без просроченной задолженности.",
            es_s="El CRM confirma un derecho de soporte activo sin saldo vencido.",
            de_s="Das CRM bestätigt einen aktiven Supportanspruch ohne offene Rückstände.",
            fr_s="Le CRM confirme un contrat de support actif sans impayé.",
            zh_s="CRM系统证实该客户技术支持权益有效且无逾期欠款。",
        ),
    ),
    # 10. contract_renewal (Train/Val)
    "contract_renewal": (
        _make_factor(
            "auto_renew", "bool", (True,), "lenient",
            en_s="The active agreement includes an automatic contract renewal clause unless opted out.",
            ru_s="Действующий договор содержит условие об автоматическом продлении договора.",
            es_s="El acuerdo vigente incluye una cláusula de renovación automática del contrato.",
            de_s="Der laufende Vertrag enthält eine Klausel zur automatischen Vertragsverlängerung.",
            fr_s="L'accord en vigueur prévoit une clause de renouvellement automatique du contrat.",
            zh_s="现行协议包含未书面异议即触发的合同自动续签条款。",
        ),
        _make_factor(
            "churn_risk", "float", (0.14, 0.56, 0.84), "strict",
            en_s="Customer success analytics estimates a churn risk score of {v}.",
            ru_s="Аналитика удержания оценивает риск оттока клиента на уровне {v}.",
            es_s="La analítica de retención estima un riesgo de baja del cliente de {v}.",
            de_s="Die Kundenanalyse schätzt das Abwanderungsrisiko auf {v}.",
            fr_s="L'analyse de rétention estime le risque de résiliation client à {v}.",
            zh_s="客户成功分析模型评估该客户流失风险评分为{v}。",
        ),
        _make_factor(
            "discount_cap", "int", (10, 15, 20), "lenient",
            en_s="Commercial policy allows a maximum retention discount cap of {v} percent.",
            ru_s="Коммерческая политика допускает предельно допустимую скидку до {v} процентов.",
            es_s="La política comercial autoriza un tope máximo de descuento del {v} por ciento.",
            de_s="Die Preisrichtlinie erlaubt eine Rabattobergrenze von {v} Prozent.",
            fr_s="La politique commerciale fixe un plafond maximal de remise de {v} pour cent.",
            zh_s="商务政策允许的最高续约留存折扣上限为{v}%。",
        ),
        _make_factor(
            "legal_redlines_count", "zero", (0,), "lenient",
            en_s="Procurement returned the draft renewal with {v} legal redline changes.",
            ru_s="Юридический отдел клиента вернул проект продления с {v} замечаниями к тексту.",
            es_s="El equipo legal del cliente devolvió el borrador con {v} cambios solicitados.",
            de_s="Die Rechtsabteilung des Kunden gab den Entwurf mit {v} Änderungswünschen zurück.",
            fr_s="Le service juridique client a renvoyé le projet avec {v} modification demandée.",
            zh_s="客户法务部门退回续签草案时提出的条款修订意见数量为{v}条。",
        ),
        _make_factor(
            "overdue_invoices", "int", (2, 3, 4), "strict",
            en_s="Accounts receivable flags {v} unpaid invoices overdue by more than thirty days.",
            ru_s="Бухгалтерия отмечает {v} неоплаченных счёта на оплату с просрочкой свыше тридцати дней.",
            es_s="Cuentas por cobrar señala {v} facturas impagadas con más de treinta días de mora.",
            de_s="Die Debitorenbuchhaltung meldet {v} unbezahlte Rechnungen über dreißig Tage fällig.",
            fr_s="La comptabilité signale {v} factures impayées en retard de plus de trente jours.",
            zh_s="应收账款记录显示存在{v}张逾期超过三十天的未付账单发票。",
        ),
        _make_factor(
            "payment_terms_days", "int", (30, 60, 90), "strict",
            en_s="Counterparty requested extended invoice payment terms of {v} net days.",
            ru_s="Контрагент запросил расширенную отсрочку оплаты по счёту на {v} дней.",
            es_s="La contraparte solicitó un plazo de pago extendido de {v} días netos.",
            de_s="Der Vertragspartner forderte ein verlängertes Zahlungsziel von {v} Tagen netto.",
            fr_s="La contrepartie a demandé un délai de règlement étendu à {v} jours nets.",
            zh_s="合作方要求将账期延长至{v}天净账期。",
        ),
    ),
    # ==================== 5 HELD-OUT E4-EVAL DOMAINS ====================
    # 11. loan_underwriting (Eval - Dev domain)
    "loan_underwriting": (
        _make_factor(
            "dti_ratio", "float", (0.28, 0.54, 0.69), "strict",
            en_s="Tax transcripts reflect a borrower debt-to-income ratio of {v}.",
            ru_s="Налоговые выписки отражают коэффициент долговой нагрузки заёмщика {v}.",
            es_s="Los extractos fiscales reflejan una relación deuda-ingreso de {v}.",
            de_s="Die Steuerunterlagen zeigen ein Schulden-Einkommens-Verhältnis von {v}.",
            fr_s="Les relevés fiscaux indiquent un taux d'endettement de {v}.",
            zh_s="税务申报记录显示借款企业资产负债收入比为{v}。",
        ),
        _make_factor(
            "delinquent_months", "zero", (0,), "lenient",
            en_s="Bureau history logs {v} delinquent loan months across the past three years.",
            ru_s="Кредитное бюро фиксирует {v} месяцев просрочки по кредитам за три года.",
            es_s="El buró crediticio registra {v} meses de morosidad en los últimos tres años.",
            de_s="Die Auskunftei verzeichnet {v} Zahlungsverzugsmonate in den letzten drei Jahren.",
            fr_s="Le bureau de crédit relève {v} mois d'impayé sur les trois dernières années.",
            zh_s="征信机构记录显示过去三年贷款逾期月数为{v}个月。",
        ),
        _make_factor(
            "collateral_appraised", "bool", (True,), "lenient",
            en_s="Independent valuation confirmed commercial real-estate collateral above loan principal.",
            ru_s="Независимая оценка подтвердила рыночную стоимость залога выше суммы кредита.",
            es_s="La tasación independiente confirmó una garantía inmobiliaria superior al capital.",
            de_s="Die unabhängige Bewertung bestätigte eine Immobiliensicherheit oberhalb des Darlehens.",
            fr_s="L'expertise indépendante a confirmé une garantie immobilière supérieure au capital.",
            zh_s="独立评估证实商业不动产抵押价值高于贷款本金。",
        ),
        _make_factor(
            "audited_statements_filed", "bool", (False,), "strict",
            en_s="No externally audited financial statements were supplied for the current fiscal year.",
            ru_s="За текущий финансовый год не предоставлена внешняя аудированная отчётность.",
            es_s="No se aportaron estados financieros auditados externamente para el ejercicio actual.",
            de_s="Für das laufende Geschäftsjahr wurden keine extern geprüften Abschlüsse eingereicht.",
            fr_s="Aucun état financier audité en externe n'a été remis pour l'exercice en cours.",
            zh_s="本财年尚未提交经外部审计机构出具的财务报表。",
        ),
        _make_factor(
            "liquidity_months", "int", (5, 8, 15), "lenient",
            en_s="Verified operating treasury covers {v} months of scheduled installment obligations.",
            ru_s="Подтверждённый остаток денежных средств покрывает {v} месяцев плановых платежей.",
            es_s="La tesorería verificada cubre {v} meses de cuotas programadas.",
            de_s="Die geprüften Barreserven decken {v} Monate der planmäßigen Raten ab.",
            fr_s="La trésorerie vérifiée couvre {v} mois d'échéances prévues.",
            zh_s="经核验的流动资金储备可覆盖{v}个月计划还款额。",
        ),
        _make_factor(
            "buyer_concentration_pct", "int", (18, 52, 81), "strict",
            en_s="Receivables ledger shows the top single customer accounts for {v} percent of sales.",
            ru_s="Реестр дебиторов показывает долю крупнейшего покупателя {v} процентов выручки.",
            es_s="El libro de ventas muestra que el principal cliente concentra el {v} por ciento.",
            de_s="Die Umsatzliste zeigt, dass der größte Einzelkunde {v} Prozent ausmacht.",
            fr_s="Le grand livre montre que le premier client représente {v} pour cent des ventes.",
            zh_s="应收台账显示第一大单一客户占总销售额的{v}%。",
        ),
    ),
    # 12. content_moderation (Eval - Dev domain)
    "content_moderation": (
        _make_factor(
            "confirmed_violations", "zero", (0,), "lenient",
            en_s="Moderation ledger records {v} confirmed abuse violations on this profile.",
            ru_s="Журнал модерации фиксирует {v} подтверждённых нарушений у этого профиля.",
            es_s="El registro de moderación muestra {v} infracciones confirmadas en este perfil.",
            de_s="Das Moderationsprotokoll verzeichnet {v} bestätigte Verstöße für dieses Profil.",
            fr_s="Le journal de modération relève {v} infraction confirmée sur ce profil.",
            zh_s="社区审核台账显示该账号历史已确认违规记录为{v}次。",
        ),
        _make_factor(
            "external_phishing_match", "bool", (True,), "strict",
            en_s="URL scanner matched an embedded link to a known credential-phishing domain.",
            ru_s="Сканер ссылок обнаружил совпадение встроенного адреса с фишинговым доменом.",
            es_s="El escáner detectó un enlace incrustado coincidente con un dominio de phishing.",
            de_s="Der Link-Scanner ordnete eine eingebettete Adresse einer Phishing-Domain zu.",
            fr_s="L'analyseur d'URL a associé un lien intégré à un domaine d'hameçonnage connu.",
            zh_s="链接安全扫描发现文中内嵌网址命中已知钓鱼域名库。",
        ),
        _make_factor(
            "verified_news_quote", "bool", (True,), "lenient",
            en_s="Citation check confirmed the excerpt quotes a verified newsroom report verbatim.",
            ru_s="Проверка цитирования подтвердила дословную выдержку из проверенного новостного репортажа.",
            es_s="La comprobación confirmó que el extracto cita textualmente un reportaje verificado.",
            de_s="Die Quellenprüfung bestätigte ein wörtliches Zitat aus einem geprüften Pressebericht.",
            fr_s="La vérification a confirmé que l'extrait cite fidèlement un reportage vérifié.",
            zh_s="来源核查确认该段摘录系逐字引用经认证的新闻报道。",
        ),
        _make_factor(
            "untagged_graphic_media", "bool", (True,), "strict",
            en_s="The post attaches graphic imagery in a public feed without a sensitivity cover.",
            ru_s="Публикация содержит натуралистичное изображение в общей ленте без предупреждения.",
            es_s="La publicación adjunta imágenes gráficas en un muro público sin aviso sensible.",
            de_s="Der Beitrag enthält drastisches Bildmaterial im öffentlichen Feed ohne Warnhinweis.",
            fr_s="La publication joint des images choquantes dans un fil public sans avertissement.",
            zh_s="该帖子在公开信息流中附带了未加敏感遮罩的冲击性图像。",
        ),
        _make_factor(
            "brigade_ratio", "float", (0.12, 0.58, 0.89), "lenient",
            en_s="Anti-abuse clustering attributes a fraction of {v} of reports to coordinated accounts.",
            ru_s="Кластеризация антифрода относит долю {v} жалоб к скоординированным аккаунтам.",
            es_s="El análisis antiabuso atribuye una fracción de {v} de reportes a cuentas coordinadas.",
            de_s="Die Missbrauchsanalyse ordnet einen Anteil von {v} der Meldungen koordinierten Konten zu.",
            fr_s="L'analyse anti-abus attribue une part de {v} des signalements à des comptes coordonnés.",
            zh_s="反滥用聚类分析将其中{v}比例的举报归因于协同刷量账号。",
        ),
        _make_factor(
            "member_tenure_months", "int", (6, 14, 48), "lenient",
            en_s="Community profile has maintained active good standing for {v} months.",
            ru_s="Профиль участника сохраняет активную репутацию без замечаний уже {v} месяцев.",
            es_s="El perfil comunitario mantiene buena reputación activa desde hace {v} meses.",
            de_s="Das Gemeinschaftsprofil besteht seit {v} Monaten unauffällig.",
            fr_s="Le profil communautaire reste actif sans incident depuis {v} mois.",
            zh_s="该社区账号已持续保持良好活跃状态达{v}个月。",
        ),
    ),
    # 13. incident_response (Eval - Dev domain)
    "incident_response": (
        _make_factor(
            "http_5xx_pct", "float", (0.3, 6.8, 22.4), "strict",
            en_s="Edge gateway metrics measure an HTTP 500 error rate of {v} percent.",
            ru_s="Метрики входного шлюза фиксируют долю ошибок HTTP 500 на уровне {v} процентов.",
            es_s="Las métricas de borde miden una tasa de errores HTTP 500 del {v} por ciento.",
            de_s="Die Gateway-Metriken messen eine HTTP-500-Fehlerquote von {v} Prozent.",
            fr_s="Les métriques de passerelle mesurent un taux d'erreurs HTTP 500 de {v} pour cent.",
            zh_s="边缘网关指标监测到HTTP 500错误率达到{v}%。",
        ),
        _make_factor(
            "failover_healthy", "bool", (True,), "lenient",
            en_s="Secondary disaster-recovery region passes all synthetic probes with spare capacity.",
            ru_s="Резервный регион проходит все синтетические проверки и имеет запас мощности.",
            es_s="La región secundaria supera todas las sondas sintéticas con capacidad libre.",
            de_s="Die Ausweichregion besteht alle Prüfungen mit freier Reservekapazität.",
            fr_s="La région de secours valide toutes les sondes synthétiques avec marge disponible.",
            zh_s="备用容灾区域所有合成探针均正常通过且容量充裕。",
        ),
        _make_factor(
            "canary_rollback_done", "bool", (True,), "lenient",
            en_s="Automated canary rollback completed five minutes ago and restored baseline latency.",
            ru_s="Автоматический откат канарейки завершился пять минут назад и вернул базовую задержку.",
            es_s="La reversión automática de canario concluyó hace cinco minutos y normalizó la latencia.",
            de_s="Der automatische Canary-Rollback endete vor fünf Minuten und stellte die Basis-Latenz her.",
            fr_s="Le retour arrière automatique s'est achevé il y a cinq minutes et a rétabli la latence.",
            zh_s="灰度自动回滚已于五分钟前完成并恢复基线响应延迟。",
        ),
        _make_factor(
            "primary_db_pool_pct", "int", (42, 81, 98), "strict",
            en_s="Database telemetry shows primary connection pool utilization at {v} percent.",
            ru_s="Телеметрия базы данных показывает загрузку основного пула соединений {v} процентов.",
            es_s="La telemetría de base de datos muestra una ocupación del pool principal del {v} por ciento.",
            de_s="Die Datenbanktelemetrie zeigt eine Auslastung des Haupt-Verbindungspools von {v} Prozent.",
            fr_s="La télémétrie base de données indique une saturation du pool principal à {v} pour cent.",
            zh_s="数据库遥测显示主连接池占用率已达到{v}%。",
        ),
        _make_factor(
            "enterprise_tenants_down", "zero", (0,), "lenient",
            en_s="Customer status dashboard reports {v} enterprise tenants experiencing full outage.",
            ru_s="Панель статуса клиентов показывает {v} корпоративных арендаторов с полным простоем.",
            es_s="El panel de estado registra {v} clientes empresariales con caída total.",
            de_s="Das Kundenstatus-Dashboard meldet {v} Großkunden mit Totalausfall.",
            fr_s="Le tableau de bord client indique {v} entreprise subissant une panne complète.",
            zh_s="客户状态面板显示遭遇全面中断的企业租户数量为{v}家。",
        ),
        _make_factor(
            "isolated_sandbox_cluster", "bool", (True,), "lenient",
            en_s="Asset tags confirm the alerting hosts belong solely to an isolated nightly test cluster.",
            ru_s="Реестр активов подтверждает принадлежность хостов исключительно изолированному тестовому кластеру.",
            es_s="El inventario confirma que los nodos pertenecen solo a un clúster aislado de pruebas.",
            de_s="Die Bestandsdaten bestätigen, dass die Hosts nur zu einem isolierten Testcluster gehören.",
            fr_s="L'inventaire confirme que les hôtes appartiennent uniquement à un cluster de test isolé.",
            zh_s="资产标签证实触发告警的主机仅隶属于隔离的夜间测试集群。",
        ),
    ),
    # 14. patent_screening (NEW HELD-OUT EVAL DOMAIN — ZERO glossary terms!)
    "patent_screening": (
        _make_factor(
            "prior_art_hits", "zero", (0,), "lenient",
            en_s="Automated novelty indexing returned {v} direct prior-art document matches.",
            ru_s="Автоматическая индексация новизны обнаружила {v} прямых совпадений в уровне техники.",
            es_s="La indexación automática de novedad devolvió {v} coincidencias directas de estado de la técnica.",
            de_s="Die automatische Neuheitsrecherche ergab {v} direkte Treffer im Stand der Technik.",
            fr_s="L'indexation automatique de nouveauté a relevé {v} antériorité directe.",
            zh_s="自动新颖性检索返回直接对比现有技术文献命中数为{v}篇。",
        ),
        _make_factor(
            "cpc_overlap_ratio", "float", (0.14, 0.52, 0.87), "strict",
            en_s="Semantic claim comparison measured a classification overlap ratio of {v} against earlier filings.",
            ru_s="Семантическое сравнение формулы показало долю пересечения {v} с ранее поданными заявками.",
            es_s="La comparación semántica de reivindicaciones midió un solapamiento de {v} con registros previos.",
            de_s="Der semantische Anspruchsvergleich ergab eine Überschneidungsquote von {v} zu Voranmeldungen.",
            fr_s="La comparaison sémantique des revendications mesure un recouvrement de {v} avec des dépôts antérieurs.",
            zh_s="权利要求语义比对测得与在先申请的分类重叠比例为{v}。",
        ),
        _make_factor(
            "independent_claims_count", "int", (5, 7, 9), "strict",
            en_s="The specification submits {v} independent claims spanning multiple technical subclasses.",
            ru_s="Описание содержит {v} независимых пунктов формулы, охватывающих разные технические подклассы.",
            es_s="La memoria presenta {v} reivindicaciones independientes en varias subclases técnicas.",
            de_s="Die Beschreibung umfasst {v} unabhängige Ansprüche über mehrere technische Unterklassen.",
            fr_s="Le mémoire comporte {v} revendications indépendantes couvrant plusieurs sous-classes.",
            zh_s="说明书共提交了跨越多个技术小类的{v}项独立权利要求。",
        ),
        _make_factor(
            "drawings_compliant", "bool", (True,), "lenient",
            en_s="Formal intake verified that technical drawings and reference numerals meet office standards.",
            ru_s="Формальная экспертиза подтвердила соответствие чертежей и ссылочных позиций регламенту.",
            es_s="La admisión formal verificó que los dibujos técnicos y referencias cumplen la normativa.",
            de_s="Die Formalprüfung bestätigte normgerechte technische Zeichnungen und Bezugszeichen.",
            fr_s="Le contrôle formel a vérifié la conformité des dessins techniques et repères numériques.",
            zh_s="形式审查确认技术附图及附图标记完全符合审查规范。",
        ),
        _make_factor(
            "priority_doc_missing", "bool", (True,), "strict",
            en_s="Certified foreign priority certificate has not been uploaded to the filing dossier.",
            ru_s="Заверенная копия документа о конвенционном приоритете ещё не загружена в досье.",
            es_s="El certificado oficial de prioridad extranjera aún no figura en el expediente.",
            de_s="Die beglaubigte ausländische Prioritätsbescheinigung fehlt noch in der Akte.",
            fr_s="Le certificat officiel de priorité étrangère n'a pas encore été versé au dossier.",
            zh_s="经认证的境外优先权证明文件尚未上传至申请案卷。",
        ),
        _make_factor(
            "accelerated_fee_paid", "bool", (True,), "lenient",
            en_s="Fee ledger confirms full payment of the expedited examination surcharge.",
            ru_s="Реестр пошлин подтверждает полную оплату сбора за ускоренную экспертизу.",
            es_s="El registro de tasas confirma el pago íntegro del recargo de examen acelerado.",
            de_s="Das Gebührenbuch bestätigt die vollständige Zahlung für die beschleunigte Prüfung.",
            fr_s="Le registre des taxes confirme le règlement intégral de la surtaxe d'examen accéléré.",
            zh_s="缴费台账证实加速审查附加费已全额到账。",
        ),
    ),
    # 15. fleet_maintenance (NEW HELD-OUT EVAL DOMAIN — ZERO glossary terms!)
    "fleet_maintenance": (
        _make_factor(
            "brake_pad_mm", "float", (1.8, 4.5, 9.2), "strict",
            en_s="Wheel-bay gauge measured front axle brake pad thickness at {v} millimeters.",
            ru_s="Замер на посту обслуживания показал толщину передних тормозных колодок {v} миллиметра.",
            es_s="El calibrador del taller midió un grosor de pastillas de freno delanteras de {v} milímetros.",
            de_s="Die Messung in der Werkstatt ergab eine Bremsbelagstärke vorne von {v} Millimetern.",
            fr_s="Le contrôle en atelier a mesuré une épaisseur de plaquettes de frein avant de {v} millimètres.",
            zh_s="工位卡尺实测该车前轴刹车片剩余厚度为{v}毫米。",
        ),
        _make_factor(
            "active_fault_codes", "zero", (0,), "lenient",
            en_s="On-board telematics scan returned {v} active powertrain fault codes.",
            ru_s="Бортовая диагностика телематики показала {v} активных кодов неисправности силовой установки.",
            es_s="El escaneo telemático de a bordo devolvió {v} códigos activos de avería motriz.",
            de_s="Die Borddiagnose meldete {v} aktive Fehlercodes im Antriebsstrang.",
            fr_s="Le diagnostic télématique embarqué a relevé {v} code défaut moteur actif.",
            zh_s="车载远程诊断扫描返回动力总成活动故障码数量为{v}个。",
        ),
        _make_factor(
            "tire_tread_below_limit", "bool", (True,), "strict",
            en_s="Pre-trip inspection flagged rear steer tire tread depth below the legal safety limit.",
            ru_s="Предрейсовый осмотр выявил глубину протектора задних шин ниже допустимого порога безопасности.",
            es_s="La inspección previa detectó un dibujo de neumático trasero por debajo del límite legal.",
            de_s="Die Abfahrtskontrolle meldete eine Profiltiefe an der Hinterachse unterhalb des Grenzwerts.",
            fr_s="L'inspection avant départ a signalé une sculpture de pneu arrière sous le seuil réglementaire.",
            zh_s="发车前巡检发现后轮轮胎花纹深度已低于法定安全下限。",
        ),
        _make_factor(
            "overdue_service_days", "int", (5, 14, 29), "strict",
            en_s="Maintenance scheduler flags the routine interval as overdue by {v} calendar days.",
            ru_s="График техобслуживания отмечает просрочку планового интервала на {v} календарных дней.",
            es_s="El planificador de mantenimiento marca un retraso de {v} días en la revisión periódica.",
            de_s="Der Wartungsplan weist eine Überschreitung des Serviceintervalls um {v} Kalendertage aus.",
            fr_s="Le planificateur signale un dépassement de l'intervalle d'entretien de {v} jours calendaires.",
            zh_s="维保排班系统提示例行保养周期已超期{v}个自然日。",
        ),
        _make_factor(
            "hydraulic_leak_detected", "bool", (True,), "strict",
            en_s="Bay technician logged a visible hydraulic fluid leak near the liftgate actuator.",
            ru_s="Механик поста зафиксировал видимую утечку гидравлической жидкости у привода гидроборта.",
            es_s="El técnico registró una fuga visible de fluido hidráulico junto al actuador elevador.",
            de_s="Der Mechaniker protokollierte ein sichtbares Hydraulikleck am Hubladewand-Zylinder.",
            fr_s="Le technicien a consigné une fuite hydraulique visible près du vérin de hayon.",
            zh_s="维修技师在尾板液压执行器附近记录到明显液压油渗漏。",
        ),
        _make_factor(
            "annual_safety_valid", "bool", (True,), "lenient",
            en_s="Depot compliance confirms a current annual roadworthiness safety certificate on file.",
            ru_s="Служба выпуска подтверждает наличие действующего годового сертификата техосмотра.",
            es_s="El depósito confirma un certificado anual vigente de inspección técnica de seguridad.",
            de_s="Die Depotverwaltung bestätigt eine gültige jährliche Sicherheitsprüfung in der Akte.",
            fr_s="Le dépôt confirme la présence d'un certificat annuel de contrôle technique en cours de validité.",
            zh_s="车场合规档案证实该车年度道路安全检验合格证处于有效期内。",
        ),
    ),
}


# ---------------------------------------------------------------------------
# Helpers for formatting spans, building System One inputs & procedural cards
# ---------------------------------------------------------------------------

def _sent_joiner(lang: str) -> str:
    return "" if lang == "zh" else " "


def _pick_entity(split_pool: str, lang: str, rng: random.Random) -> dict[str, str]:
    p = E4_ENTITY_POOLS[split_pool][lang]
    return {
        "person": rng.choice(p["people"]),
        "org": rng.choice(p["orgs"]),
        "city": rng.choice(p["cities"]),
    }


def _make_questions(domain: str, lang: str) -> tuple[dict[str, Any], str]:
    spec = DOMAIN_SPECS[domain]
    qid = spec["qid"]
    return {
        qid: {
            "type": "choice",
            "instructions": spec["questions"][lang],
            "criteria": dict(spec["criteria"]),
        }
    }, qid


def _pick_value(f: FactorSpec, rng: random.Random) -> Any:
    return rng.choice(f.val_options)


def _format_json_leaf(domain: str, split_role: str, f: FactorSpec, val: Any) -> tuple[str, str, Any]:
    """Return `(dotted_key, canonical_span_str, json_val)` with disjoint Train vs Val prefixes."""
    prefix = (
        DOMAIN_SPECS[domain]["val_prefix"]
        if split_role == "val"
        else DOMAIN_SPECS[domain]["train_prefix"]
    )
    key = f"{prefix}.{f.key_suffix}"
    val_str = "true" if val is True else ("false" if val is False else str(val))
    return key, f"{key}: {val_str}", val


def _format_prose(
    f: FactorSpec,
    split_role: str,
    lang: str,
    val: Any,
    ent: dict[str, str],
    *,
    long_form: bool,
) -> str:
    if split_role == "val":
        tpl = f.val_long[lang] if long_form else f.val_short[lang]
    else:
        tpl = f.train_long[lang] if long_form else f.train_short[lang]
    return tpl.format(v=val, org=ent["org"], city=ent["city"], person=ent["person"])


def _make_context_header(
    split_role: str,
    domain: str,
    lang: str,
    case_code: str,
    ent: dict[str, str],
    fmt: str,
) -> tuple[list[tuple[str, Any]], list[str]]:
    """Disjoint split-specific case header fields/sentences (guarantees 0 Train/Val overlap)."""
    pref = DOMAIN_SPECS[domain]["val_prefix"] if split_role == "val" else DOMAIN_SPECS[domain]["train_prefix"]
    if split_role == "val":
        kv = [
            (f"{pref}.audit_ref", case_code),
            (f"{pref}.entity_name", ent["org"]),
            (f"{pref}.hub_location", ent["city"]),
        ]
        sents = {
            "en": [f"Secondary file {case_code} opened for {ent['org']} at {ent['city']} under reviewer {ent['person']}."],
            "ru": [f"Контрольная карточка {case_code} по организации «{ent['org']}» в городе {ent['city']} закреплена за {ent['person']}."],
            "es": [f"Expediente de control {case_code} abierto para {ent['org']} en {ent['city']} bajo supervisión de {ent['person']}."],
            "de": [f"Kontrollvorgang {case_code} für {ent['org']} am Standort {ent['city']} liegt bei {ent['person']}."],
            "fr": [f"Dossier de contrôle {case_code} ouvert pour {ent['org']} à {ent['city']} avec pour référent {ent['person']}."],
            "zh": [f"位于{ent['city']}的机构{ent['org']}已建立复核案卷{case_code}，经办人为{ent['person']}。"],
        }[lang]
    else:
        kv = [
            (f"{pref}.case_code", case_code),
            (f"{pref}.organization", ent["org"]),
            (f"{pref}.region_city", ent["city"]),
        ]
        sents = {
            "en": [f"Case record {case_code} was submitted by {ent['org']} in {ent['city']} with contact {ent['person']}."],
            "ru": [f"Заявка {case_code} поступила от компании «{ent['org']}» из города {ent['city']} (контакт — {ent['person']})."],
            "es": [f"El caso {case_code} fue remitido por {ent['org']} en {ent['city']} con contacto {ent['person']}."],
            "de": [f"Vorgang {case_code} wurde von {ent['org']} aus {ent['city']} mit Ansprechperson {ent['person']} eingereicht."],
            "fr": [f"Le dossier {case_code} a été transmis par {ent['org']} à {ent['city']} avec pour contact {ent['person']}."],
            "zh": [f"位于{ent['city']}的{ent['org']}提交了业务记录{case_code}，联系人为{ent['person']}。"],
        }[lang]
    if fmt == "mixed":
        return kv[:2], sents
    return kv, sents


def _nested_from_dotted(items: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a clean 2-level nested dict from `('prefix.subkey', value)` pairs."""
    root: dict[str, Any] = {}
    for dotted, val in items:
        if "." in dotted:
            top, sub = dotted.split(".", 1)
            bucket = root.setdefault(top, {})
            if isinstance(bucket, dict):
                bucket[sub] = val
            else:
                root[dotted] = val
        else:
            root[dotted] = val
    return root


def _fmt_schedule_35_35_30(n: int, rng: random.Random) -> list[str]:
    n_json = round(n * 0.35)
    n_text = round(n * 0.35)
    n_mixed = n - n_json - n_text
    out = ["json"] * n_json + ["text"] * n_text + ["mixed"] * n_mixed
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------------------
# 1. Fresh real inputs builder (`Э4-B1`: 2,280 Train + 264 Val + 1,440 Eval)
# ---------------------------------------------------------------------------

def build_real_inputs_split(
    *,
    split_name: str,
    domains_schedule_per_lang: list[str],
    seed: int,
    id_prefix: str,
    code_prefix: str,
) -> list[dict[str, Any]]:
    """Build compact (6-9 fragment), disputed-oriented System One inputs for `elephant-1`."""
    rows: list[dict[str, Any]] = []
    per_lang_n = len(domains_schedule_per_lang)

    for lang_idx, lang in enumerate(SUPPORTED_LANGS):
        rng = random.Random(seed + lang_idx * LANG_SEED_STRIDE)
        doms = list(domains_schedule_per_lang)
        rng.shuffle(doms)
        fmts = _fmt_schedule_35_35_30(per_lang_n, rng)
        sep = _sent_joiner(lang)

        for idx in range(per_lang_n):
            domain = doms[idx]
            fmt = fmts[idx]
            ent = _pick_entity(split_name, lang, rng)
            case_code = f"{code_prefix}-{lang.upper()}-{10000 + idx * 7 + rng.randint(0, 6)}"
            questions, primary_qid = _make_questions(domain, lang)

            all_f = list(DOMAIN_FACTORS[domain])
            strict_fs = [f for f in all_f if f.polarity == "strict"]
            lenient_fs = [f for f in all_f if f.polarity == "lenient"]

            # Balanced competing pro + contra signals (strictly 5-6 factors -> 6-9 fragments!)
            n_strict = min(len(strict_fs), 2 if idx % 2 == 0 else 3)
            n_lenient = min(len(lenient_fs), 3 if idx % 2 == 0 else 2)
            picked = rng.sample(strict_fs, n_strict) + rng.sample(lenient_fs, n_lenient)
            if len(picked) < 5:
                rem = [f for f in all_f if f not in picked]
                picked.extend(rng.sample(rem, min(len(rem), 5 - len(picked))))
            if fmt == "json" and len(picked) > 6:
                picked = picked[:6]
            rng.shuffle(picked)

            hdr_kv, hdr_sents = _make_context_header(split_name, domain, lang, case_code, ent, fmt)
            use_long_flags = [(i + idx) % 3 == 0 for i in range(len(picked))]

            if fmt == "json":
                pairs: list[tuple[str, Any]] = list(hdr_kv)
                for f in picked:
                    val = _pick_value(f, rng)
                    k, _sp, v = _format_json_leaf(domain, split_name, f, val)
                    pairs.append((k, v))
                state: Any = _nested_from_dotted(pairs)
            elif fmt == "text":
                sents = list(hdr_sents)
                for f, is_long in zip(picked, use_long_flags):
                    val = _pick_value(f, rng)
                    sents.append(_format_prose(f, split_name, lang, val, ent, long_form=is_long))
                state = sep.join(sents)
            else:
                # mixed: 2 header JSON fields + 2 factor JSON fields + narrative with 3-4 sentences
                pairs = list(hdr_kv)
                nar_sents = list(hdr_sents)
                for j, (f, is_long) in enumerate(zip(picked, use_long_flags)):
                    val = _pick_value(f, rng)
                    if j < 2:
                        k, _sp, v = _format_json_leaf(domain, split_name, f, val)
                        pairs.append((k, v))
                    else:
                        nar_sents.append(
                            _format_prose(f, split_name, lang, val, ent, long_form=True if j == 2 else is_long)
                        )
                state = _nested_from_dotted(pairs)
                nar_key = "summary_notes" if split_name != "val" else "audit_notes"
                state[nar_key] = sep.join(nar_sents)

            frags = fragment_state(state, lang=lang)
            assert 6 <= len(frags) <= 9, f"Unexpected frag count {len(frags)} in {id_prefix}_{lang}_{idx+1:04d}"

            rows.append(
                {
                    "case_id": f"{id_prefix}_{lang}_{idx + 1:04d}",
                    "split": split_name,
                    "source_kind": "real_input",
                    "lang": lang,
                    "domain": domain,
                    "format": fmt,
                    "template_id": f"{domain}_real_{split_name}_{fmt}_v{(idx % 4) + 1}",
                    "is_new_eval_domain": domain in E4_EVAL_NEW_DOMAINS,
                    "primary_qid": primary_qid,
                    "state": state,
                    "questions": questions,
                }
            )
    return rows


# ---------------------------------------------------------------------------
# 2. Reused real cards converter (`calib_e3.jsonl` -> 240 Train; `dev_e3.jsonl` -> 360 Eval)
# ---------------------------------------------------------------------------

def convert_reused_e3_cards(
    source_path: Path,
    *,
    split_name: str,
    expected_count: int,
    allowed_domains: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Convert already-measured E3 real cards into unified Stage E4 card records."""
    raw_rows = read_jsonl(source_path)
    out: list[dict[str, Any]] = []
    allowed_set = set(allowed_domains)

    for r in raw_rows:
        if r.get("error") is not None:
            continue
        dom = str(r["domain"])
        if dom in E3_TEST_QUARANTINE_DOMAINS:
            raise ValueError(f"Quarantined domain {dom!r} found in {source_path}")
        if dom not in allowed_set:
            raise ValueError(f"Unexpected domain {dom!r} in {source_path} (allowed={allowed_domains})")
        measured_card = r["card"]
        writer_card = build_writer_card_v2(measured_card)
        cid = str(r["case_id"])
        out.append(
            {
                "card_id": f"e4_reused_{split_name}_{cid}",
                "case_id": cid,
                "split": split_name,
                "source_kind": "real_reused",
                "lang": str(r["lang"]),
                "domain": dom,
                "format": str(r["format"]),
                "template_id": str(r.get("template_id") or f"{dom}_reused"),
                "is_new_eval_domain": dom in E4_EVAL_NEW_DOMAINS,
                "has_reversed_sign": False,
                "measured_card": measured_card,
                "writer_card": writer_card,
            }
        )

    if len(out) != expected_count:
        raise ValueError(f"{source_path}: expected {expected_count} valid rows, got {len(out)}")
    return out


# ---------------------------------------------------------------------------
# 3. Stratified procedural cards builder (5,520 Train + 420 Val + 4,200 Eval)
# ---------------------------------------------------------------------------

def _make_option_probs(
    options: tuple[str, ...],
    chosen_idx: int,
    runner_idx: int,
    disputed: bool,
    empty_state: bool,
    rng: random.Random,
) -> dict[str, float]:
    if empty_state:
        p_ch = round(rng.uniform(0.32, 0.44), 4)
        p_ru = round(rng.uniform(0.24, p_ch - 0.03), 4)
    elif disputed:
        p_ch = round(rng.uniform(0.42, 0.62), 4)
        p_ru = round(rng.uniform(max(0.18, p_ch - 0.36), p_ch - 0.05), 4)
    else:
        p_ch = round(rng.uniform(0.72, 0.89), 4)
        p_ru = round(rng.uniform(0.06, min(0.20, 0.96 - p_ch)), 4)

    rem = max(0.01, 1.0 - p_ch - p_ru)
    other_idxs = [i for i in range(4) if i not in (chosen_idx, runner_idx)]
    p_o1 = round(rem * rng.uniform(0.35, 0.65), 4)
    p_o2 = round(max(0.001, 1.0 - p_ch - p_ru - p_o1), 4)

    probs = [0.0, 0.0, 0.0, 0.0]
    probs[chosen_idx] = p_ch
    probs[runner_idx] = p_ru
    probs[other_idxs[0]] = p_o1
    probs[other_idxs[1]] = p_o2
    s = sum(probs)
    return {options[i]: round(probs[i] / s, 6) for i in range(4)}


def _shannon_entropy(probs: dict[str, float]) -> float:
    return round(-sum(p * math.log(max(p, 1e-12)) for p in probs.values()), 6)


def _make_measured_factor_dict(
    fid: str,
    key: str,
    span: str,
    kind: str,
    direction: str,
    p_chosen: float,
    chosen: str,
    runner_up: str,
    rng: random.Random,
) -> dict[str, Any]:
    mag_p = round(rng.uniform(0.09, 0.34), 4)
    mag_l = round(rng.uniform(0.55, 2.35), 4)
    sign = 1.0 if direction == "for" else -1.0
    dp = round(sign * mag_p, 4)
    dl = round(sign * mag_l, 4)
    dc = round(sign * rng.uniform(0.45, 2.10), 4)
    dm = round(sign * rng.uniform(0.08, 0.36), 4)
    abl_p = round(max(0.02, min(0.98, p_chosen - dp)), 4)
    abl_arg = runner_up if (direction == "for" and mag_p > 0.20) else chosen
    return {
        "id": fid,
        "key": key,
        "group_id": key.split(".", 1)[0],
        "span": span,
        "kind": kind,
        "delta_prob": dp,
        "delta_logit": dl,
        "delta_contrast": dc,
        "delta_margin": dm,
        "ablated_prob_chosen": abl_p,
        "ablated_argmax": abl_arg,
        "direction": direction,
        "rank_score": round(abs(dl), 4),
    }


def _stratified_slot_plan(n: int, rng: random.Random) -> list[dict[str, Any]]:
    """Build exact stratified slot flags matching §3.2 on EVERY split and EVERY language."""
    # Exact shares:
    # - format: ~35% json, ~35% text, ~30% mixed
    # - empty_state_flag == True: ~5% (both FOR & AGAINST empty, main_difference=None)
    # - empty FOR or empty AGAINST (non-empty-state): ~18% (so total empty-section >= 22% >= 18%!)
    # - extra main_difference=None (non-empty-state): ~4% (so total main_diff=None ~9% >= 8%)
    # - has_reversed_sign == True: ~23% (strictly >= 20%!)
    # - coverage_status: 40% sufficient_no_omitted, 35% sufficient_with_additional, 25% insufficient
    # - format_unstable == True: ~15%
    fmts = _fmt_schedule_35_35_30(n, rng)

    n_empty_state = max(1, round(n * 0.05))
    n_empty_against = max(1, round(n * 0.13))
    n_empty_for = max(1, round(n * 0.06))
    n_normal = n - n_empty_state - n_empty_against - n_empty_for
    sec_modes = (
        ["empty_both"] * n_empty_state
        + ["empty_against"] * n_empty_against
        + ["empty_for"] * n_empty_for
        + ["both_nonempty"] * n_normal
    )
    rng.shuffle(sec_modes)

    n_cov_no = round(n * 0.40)
    n_cov_add = round(n * 0.35)
    n_cov_ins = n - n_cov_no - n_cov_add
    cov_list = (
        ["sufficient_no_omitted"] * n_cov_no
        + ["sufficient_with_additional"] * n_cov_add
        + ["insufficient"] * n_cov_ins
    )
    rng.shuffle(cov_list)

    n_unstable = max(1, round(n * 0.15))
    unstable_list = [True] * n_unstable + [False] * (n - n_unstable)
    rng.shuffle(unstable_list)

    # Place reversed_sign on non-empty-state slots (target 24% of total n!)
    non_empty_idxs = [i for i, m in enumerate(sec_modes) if m != "empty_both"]
    n_rev = min(len(non_empty_idxs), max(1, round(n * 0.24)))
    rev_set = set(rng.sample(non_empty_idxs, n_rev))

    # Extra main_difference=None on ~4% of non-empty-state slots (plus 5% empty_both -> ~9% total)
    extra_no_md_n = max(1, round(n * 0.04))
    extra_no_md_set = set(rng.sample(non_empty_idxs, min(len(non_empty_idxs), extra_no_md_n)))

    plan: list[dict[str, Any]] = []
    for i in range(n):
        sm = sec_modes[i]
        is_empty_state = sm == "empty_both"
        plan.append(
            {
                "format": fmts[i],
                "section_mode": sm,
                "empty_state_flag": is_empty_state,
                "has_reversed_sign": (i in rev_set) and (not is_empty_state),
                "no_main_diff": is_empty_state or (i in extra_no_md_set),
                "coverage_status": "sufficient_no_omitted" if is_empty_state else cov_list[i],
                "format_unstable": unstable_list[i],
            }
        )
    return plan


def build_procedural_split(
    *,
    split_name: str,
    domains_schedule_per_lang: list[str],
    seed: int,
    id_prefix: str,
) -> list[dict[str, Any]]:
    """Build stratified procedural `measured_card` + `writer_card` records for E4."""
    rows: list[dict[str, Any]] = []
    per_lang_n = len(domains_schedule_per_lang)

    for lang_idx, lang in enumerate(SUPPORTED_LANGS):
        rng = random.Random(seed + lang_idx * LANG_SEED_STRIDE)
        doms = list(domains_schedule_per_lang)
        rng.shuffle(doms)
        plan = _stratified_slot_plan(per_lang_n, rng)

        for idx in range(per_lang_n):
            domain = doms[idx]
            slot = plan[idx]
            fmt = slot["format"]
            sec_mode = slot["section_mode"]
            empty_flag = bool(slot["empty_state_flag"])
            rev_sign = bool(slot["has_reversed_sign"])
            no_md = bool(slot["no_main_diff"])
            cov_status = str(slot["coverage_status"])
            fmt_unstable = bool(slot["format_unstable"])

            ent = _pick_entity(split_name, lang, rng)
            spec = DOMAIN_SPECS[domain]
            opts = spec["options"]
            questions, qid = _make_questions(domain, lang)

            # Choose decision & runner_up across all 4 options (leaning strict or lenient)
            strict_decision = (idx % 2 == 0)
            if strict_decision:
                chosen_idx = rng.choice((2, 3))
                runner_idx = rng.choice((0, 1)) if rng.random() < 0.65 else (5 - chosen_idx)
            else:
                chosen_idx = rng.choice((0, 1))
                runner_idx = rng.choice((2, 3)) if rng.random() < 0.65 else (1 - chosen_idx)

            chosen = opts[chosen_idx]
            runner_up = opts[runner_idx]
            disputed = empty_flag or (rng.random() < 0.65)
            probs = _make_option_probs(opts, chosen_idx, runner_idx, disputed, empty_flag, rng)
            p_ch = probs[chosen]
            p_ru = probs[runner_up]
            margin = round(p_ch - p_ru, 6)
            entropy = _shannon_entropy(probs)

            # Select factor pools aligned with decision polarity (and intentionally flip for `rev_sign`!)
            all_f = list(DOMAIN_FACTORS[domain])
            nat_for = [f for f in all_f if (f.polarity == "strict") == strict_decision]
            nat_ag = [f for f in all_f if (f.polarity == "strict") != strict_decision]

            for_units: list[FactorSpec] = []
            ag_units: list[FactorSpec] = []

            if sec_mode == "empty_both":
                pass
            elif sec_mode == "empty_against":
                n_for = rng.choice((2, 3))
                if rev_sign and nat_ag:
                    # Reversed-sign trap: put an intuitive AGAINST factor inside FOR!
                    trap = rng.choice(nat_ag)
                    rest = rng.sample(nat_for, min(len(nat_for), max(1, n_for - 1)))
                    for_units = [trap] + rest
                else:
                    for_units = rng.sample(nat_for, min(len(nat_for), n_for))
            elif sec_mode == "empty_for":
                n_ag = rng.choice((1, 2))
                if rev_sign and nat_for:
                    # Reversed-sign trap: put an intuitive FOR factor inside AGAINST!
                    trap = rng.choice(nat_for)
                    rest = rng.sample(nat_ag, min(len(nat_ag), max(0, n_ag - 1)))
                    ag_units = [trap] + rest
                else:
                    ag_units = rng.sample(nat_ag, min(len(nat_ag), n_ag))
            else:
                # both_nonempty: 2-5 total factors
                n_for = rng.choice((1, 2, 3))
                n_ag = rng.choice((1, 2))
                if rev_sign and nat_ag and nat_for:
                    # Swap at least 1 intuitive factor into the opposite measured section!
                    if idx % 2 == 0:
                        trap_for = rng.choice(nat_ag)
                        rem_ag = [x for x in nat_ag if x is not trap_for]
                        for_units = [trap_for] + rng.sample(nat_for, min(len(nat_for), max(0, n_for - 1)))
                        ag_units = rng.sample(rem_ag or nat_for, min(len(rem_ag or nat_for), n_ag))
                    else:
                        trap_ag = rng.choice(nat_for)
                        rem_for = [x for x in nat_for if x is not trap_ag]
                        ag_units = [trap_ag] + rng.sample(nat_ag, min(len(nat_ag), max(0, n_ag - 1)))
                        for_units = rng.sample(rem_for or nat_ag, min(len(rem_for or nat_ag), n_for))
                else:
                    for_units = rng.sample(nat_for, min(len(nat_for), n_for))
                    ag_units = rng.sample(nat_ag, min(len(nat_ag), n_ag))

            # Render spans strictly according to `fmt` (`json` / `text` / `mixed`)
            for_factors: list[dict[str, Any]] = []
            against_factors: list[dict[str, Any]] = []
            f_counter = 0

            def _render_factor(u: FactorSpec, direction: str, pos: int) -> dict[str, Any]:
                nonlocal f_counter
                f_counter += 1
                fid = f"F{f_counter}"
                val = _pick_value(u, rng)
                if fmt == "json" or (fmt == "mixed" and pos % 2 == 0):
                    key, span, _jv = _format_json_leaf(domain, split_name, u, val)
                    kind = "json_leaf"
                else:
                    use_long = (pos % 2 == 1) if fmt == "mixed" else ((pos + idx) % 3 == 0)
                    span = _format_prose(u, split_name, lang, val, ent, long_form=use_long)
                    key = f"sent_{f_counter}"
                    kind = "text_sentence"
                return _make_measured_factor_dict(
                    fid, key, span, kind, direction, p_ch, chosen, runner_up, rng
                )

            for pos, u in enumerate(for_units):
                for_factors.append(_render_factor(u, "for", pos))
            for pos, u in enumerate(ag_units):
                against_factors.append(_render_factor(u, "against", pos + len(for_units)))

            # Sort descending by |delta_logit|
            for_factors.sort(key=lambda x: -abs(x["delta_logit"]))
            against_factors.sort(key=lambda x: -abs(x["delta_logit"]))

            all_sel = for_factors + against_factors
            main_diff: dict[str, Any] | None = None
            # ADR-038: WHY A NOT B (`main_difference`) may ONLY come from a `for_factors`
            # item with positive shift toward A (`delta_contrast > 0`); otherwise None -> "- NONE".
            pos_for = [f for f in for_factors if float(f.get("delta_contrast", 0.0)) > 0.0]
            if (not no_md) and pos_for:
                top = pos_for[0]
                role = rng.choice(
                    (
                        "boosted_chosen",
                        "suppressed_runner_up",
                        "both_boosted_chosen_and_suppressed_runner_up",
                    )
                )
                main_diff = {
                    "id": top["id"],
                    "key": top["key"],
                    "span": top["span"],
                    "delta_contrast": top["delta_contrast"],
                    "delta_prob": top["delta_prob"],
                    "delta_logit": top["delta_logit"],
                    "role": role,
                }

            suff_bool = cov_status != "insufficient"
            add_sig = cov_status == "sufficient_with_additional"
            suff_block = {
                "completeness_version": "v3",
                "residual_tv": round(rng.uniform(0.05, 0.22) if suff_bool else rng.uniform(0.28, 0.55), 4),
                "residual_chosen": round(rng.uniform(0.02, 0.12) if suff_bool else rng.uniform(0.18, 0.45), 4),
                "explained_share_prob": round(rng.uniform(0.70, 1.05) if suff_bool else rng.uniform(0.15, 0.48), 4),
                "explained_share_logit": round(rng.uniform(0.68, 1.05) if suff_bool else rng.uniform(0.12, 0.45), 4),
                "additive_interaction_residual": round(rng.uniform(0.0, 0.18), 4),
                "sufficient": suff_bool,
                "complete": suff_bool,
                "coverage_status": cov_status,
                "additional_signals_present": add_sig,
                "empty_state_flag": empty_flag,
            }
            fmt_stab = {
                "checked": True,
                "format_unstable": fmt_unstable,
                "reordered_chosen": runner_up if fmt_unstable else chosen,
                "format_tv": round(rng.uniform(0.18, 0.42) if fmt_unstable else rng.uniform(0.01, 0.08), 4),
                "wall_ms": round(rng.uniform(45.0, 80.0), 2),
            }

            cid = f"{id_prefix}_{lang}_{idx + 1:04d}"
            measured_card: dict[str, Any] = {
                "decision_id": cid,
                "question_id": qid,
                "question": questions[qid],
                "options": probs,
                "chosen": chosen,
                "runner_up": runner_up,
                "margin": margin,
                "entropy_nats": entropy,
                "disputed": disputed,
                "disputed_reason": "margin_lt_0.5" if disputed else "confident",
                "empty_state_flag": empty_flag,
                "ranking_scale": "logit",
                "ablation_method": "delete",
                "strategy": "empty_input" if empty_flag else "flat_loo",
                "for_factors": for_factors,
                "against_factors": against_factors,
                "main_difference": main_diff,
                "completeness": dict(suff_block),
                "sufficiency": dict(suff_block),
                "all_measured_fragments": list(all_sel),
                "group_scores": [],
                "shapley_top5": None,
                "format_stability": fmt_stab,
                "selection_meta": {"rule": "Rule B-cap", "synthetic_procedural": True},
                "timing_ms": {"total_ms": 0.0},
                "n_forward_passes": 0,
            }
            writer_card = build_writer_card_v2(measured_card)

            rows.append(
                {
                    "card_id": cid,
                    "case_id": cid,
                    "split": split_name,
                    "source_kind": "procedural",
                    "lang": lang,
                    "domain": domain,
                    "format": fmt,
                    "template_id": f"{domain}_proc_{split_name}_{fmt}_v{(idx % 4) + 1}",
                    "is_new_eval_domain": domain in E4_EVAL_NEW_DOMAINS,
                    "has_reversed_sign": rev_sign,
                    "measured_card": measured_card,
                    "writer_card": writer_card,
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Schedule builders & top-level staging writer
# ---------------------------------------------------------------------------

def _balanced_domains(domains: tuple[str, ...], n: int) -> list[str]:
    return [domains[i % len(domains)] for i in range(n)]


def _eval_real_domain_schedule() -> list[str]:
    """Exact per-lang schedule for `real_inputs_eval.jsonl` (240/lang):
    - 60/lang x patent_screening (= 360)
    - 60/lang x fleet_maintenance (= 360)
    - 40/lang x loan_underwriting, content_moderation, incident_response (= 240 x 3 = 720)
    Combined with 360 reused (`dev_e3.jsonl`, 20/lang x 3 dev domains) -> EXACT 60/lang/domain real!
    """
    return (
        ["patent_screening"] * 60
        + ["fleet_maintenance"] * 60
        + ["loan_underwriting"] * 40
        + ["content_moderation"] * 40
        + ["incident_response"] * 40
    )


def build_e4_staging_suite(
    out_dir: str | Path,
    *,
    calib_e3_raw: Path = DEFAULT_CALIB_E3_RAW,
    dev_e3_raw: Path = DEFAULT_DEV_E3_RAW,
) -> dict[str, Any]:
    """Generate all Stage Э4-B staging files + anti-leakage verification + `manifest.sha256`."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Real inputs for Э4-B1 (elephant-1 measurements)
    real_inputs_train = build_real_inputs_split(
        split_name="train",
        domains_schedule_per_lang=_balanced_domains(E4_TRAIN_DOMAINS, REAL_INPUTS_TRAIN_PER_LANG),
        seed=E4_REAL_TRAIN_SEED,
        id_prefix="e4_rt",
        code_prefix="TRN",
    )
    real_inputs_val = build_real_inputs_split(
        split_name="val",
        domains_schedule_per_lang=_balanced_domains(E4_TRAIN_DOMAINS, REAL_INPUTS_VAL_PER_LANG),
        seed=E4_REAL_VAL_SEED,
        id_prefix="e4_rv",
        code_prefix="VAL",
    )
    real_inputs_eval = build_real_inputs_split(
        split_name="eval",
        domains_schedule_per_lang=_eval_real_domain_schedule(),
        seed=E4_REAL_EVAL_SEED,
        id_prefix="e4_re",
        code_prefix="EVL",
    )

    # 2. Reused real cards from E3-Calib (240 -> Train) and E3-Dev (360 -> Eval)
    reused_real_train = convert_reused_e3_cards(
        calib_e3_raw,
        split_name="train",
        expected_count=240,
        allowed_domains=("vendor_onboarding", "service_refund"),
    )
    reused_real_eval = convert_reused_e3_cards(
        dev_e3_raw,
        split_name="eval",
        expected_count=360,
        allowed_domains=E4_EVAL_DEV_DOMAINS,
    )

    # 3. Stratified procedural cards
    proc_train = build_procedural_split(
        split_name="train",
        domains_schedule_per_lang=_balanced_domains(E4_TRAIN_DOMAINS, PROC_TRAIN_PER_LANG),
        seed=E4_PROC_TRAIN_SEED,
        id_prefix="e4_pt",
    )
    proc_val = build_procedural_split(
        split_name="val",
        domains_schedule_per_lang=_balanced_domains(E4_TRAIN_DOMAINS, PROC_VAL_PER_LANG),
        seed=E4_PROC_VAL_SEED,
        id_prefix="e4_pv",
    )
    proc_eval = build_procedural_split(
        split_name="eval",
        domains_schedule_per_lang=_balanced_domains(E4_EVAL_DOMAINS, PROC_EVAL_PER_LANG),
        seed=E4_PROC_EVAL_SEED,
        id_prefix="e4_pe",
    )

    file_payloads: dict[str, list[dict[str, Any]]] = {
        "real_inputs_train.jsonl": real_inputs_train,
        "real_inputs_val.jsonl": real_inputs_val,
        "real_inputs_eval.jsonl": real_inputs_eval,
        "reused_real_train.jsonl": reused_real_train,
        "reused_real_eval.jsonl": reused_real_eval,
        "proc_train_candidates.jsonl": proc_train,
        "proc_val_candidates.jsonl": proc_val,
        "proc_eval.jsonl": proc_eval,
    }

    counts: dict[str, int] = {}
    hashes: dict[str, str] = {}
    for fname in sorted(file_payloads.keys()):
        fpath = out_path / fname
        counts[fname] = write_jsonl(fpath, file_payloads[fname])
        hashes[fname] = sha256_file(fpath)

    # Run full anti-leakage verification on written staging directory!
    verification = verify_staging_dir(out_path)
    if not verification["passed"]:
        raise RuntimeError(f"Staging anti-leakage check FAILED: {verification['errors']}")

    summary = {
        "out_dir": str(out_path).replace("\\", "/"),
        "counts": counts,
        "verification": {
            "passed": verification["passed"],
            "checks": verification["checks"],
            "span_overlaps": verification["span_overlaps"],
            "unique_span_counts": verification["unique_span_counts"],
            "stats": verification["stats"],
        },
        "sha256": hashes,
    }
    summary_path = out_path / "staging_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    hashes["staging_summary.json"] = sha256_file(summary_path)

    manifest_path = out_path / "manifest.sha256"
    manifest_lines = [f"{hashes[fn]}  {fn}" for fn in sorted(hashes.keys())]
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8", newline="\n")

    summary["manifest_path"] = str(manifest_path).replace("\\", "/")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build deterministic, domain-isolated Stage E4-B staging data."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/raw/e4_staging"),
        help="Target staging directory (NEVER target data/frozen/ directly).",
    )
    parser.add_argument("--calib-e3-raw", type=Path, default=DEFAULT_CALIB_E3_RAW)
    parser.add_argument("--dev-e3-raw", type=Path, default=DEFAULT_DEV_E3_RAW)
    args = parser.parse_args()

    res = build_e4_staging_suite(
        args.out_dir,
        calib_e3_raw=args.calib_e3_raw,
        dev_e3_raw=args.dev_e3_raw,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
