"""Deterministic, contamination-free Stage E2b multilingual (6-language) dataset & trap generator.

Strictly follows `protocols/E2b-attribution-rerun-2026-12-04.md` (§§1–3) and ADR-029:
  - 6 natural, idiomatic languages: `en`, `ru`, `es`, `de`, `fr`, `zh`
    (Simplified Chinese with `。` sentence terminators, zero ASCII abbreviations).
  - Same 4 E2-reserved domains ONLY (`it_access_request`, `expense_reimbursement`,
    `bug_triage`, `shipping_delay`) — zero E1/P4b domains, zero E3 domains,
    `data/frozen/` untouched.
  - Strictly fresh seeds (`CALIB_E2B_SEED = 2026120411`, `EVAL_E2B_SEED = 2026120412`)
    and 100% disjoint entity pools, ID prefixes (`C2B-` vs `E2B-`), inert keys,
    and inert phrasing relative to both Stage E2 (`CLB-`/`EVL-`) and each other.
  - Exact System One `/v1/systemone` wire format (`type`, `instructions`, `criteria`).

Outputs to `--out-dir` (default `data/raw/e2b_dev`):
  - `calib_e2b.jsonl`: 240 borderline/disputed-oriented cases (40 x 6 langs, 8 inert each = 1,920 inert; N <= 16)
  - `eval_e2b.jsonl`:  252 cases (42 x 6 langs):
      T1=72, T2=36, T3=48, T4=24, T5_AND=24, T5_MULTI=24, T7=24
  - `manifest.sha256`: deterministic SHA-256 hashes of all `.jsonl` files.

CLI usage:
  python -m mneme_d1.experiments.attribution_multilingual.build_e2b_suite --out-dir data/raw/e2b_dev
"""

from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mneme_d1.experiments.serving.schema import sha256_file, write_jsonl

CALIB_E2B_SEED = 2026120411
EVAL_E2B_SEED = 2026120412

E2B_LANGS: tuple[str, ...] = ("en", "ru", "es", "de", "fr", "zh")

E2B_DOMAINS: tuple[str, ...] = (
    "it_access_request",
    "expense_reimbursement",
    "bug_triage",
    "shipping_delay",
)

FORBIDDEN_DOMAINS: frozenset[str] = frozenset(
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
# Strictly disjoint entity pools (CALIB vs EVAL vs Stage E2) across 6 langs
# ---------------------------------------------------------------------------

CALIB_E2B_POOLS: dict[str, dict[str, tuple[str, ...]]] = {
    "en": {
        "people": (
            "Abigail Mercer", "Raymond Doyle", "Meera Krishnan", "Nathaniel Cruz",
            "Beatrice Holm", "Lukas Varga", "Tessa McAllister", "Darius Okafor",
            "Phoebe Lin", "Malcolm Grant",
        ),
        "offices": ("Bristol", "Calgary", "Oslo", "Antwerp", "Raleigh", "Glasgow"),
        "teams": ("Cloud Governance", "Billing Systems", "Channel Operations", "Release Assurance", "Depot Coordination"),
        "systems": ("aurora-ledger", "granite-queue", "prism-metrics", "quartz-broker", "zephyr-store"),
        "carriers": ("SilverLine Haulage", "CrestWay Freight", "HarborLink Express", "SummitRail Cargo"),
        "cities_dest": ("Cardiff", "Halifax", "Bergen", "Ghent", "Durham", "Aberdeen"),
    },
    "ru": {
        "people": (
            "Алина Мельникова", "Борис Терентьев", "Галина Давыдова", "Егор Сафонов",
            "Ксения Романова", "Леонид Макаров", "Полина Борисова", "Тимур Карпов",
            "Ульяна Киселёва", "Фёдор Гусев",
        ),
        "offices": ("Барнаул", "Ижевск", "Кемерово", "Липецк", "Оренбург", "Ставрополь"),
        "teams": ("Облачное управление", "Платёжные сервисы", "Канальные операции", "Контроль релизов", "Координация складов"),
        "systems": ("реестр Аврора", "очередь Гранит", "метрики Призма", "брокер Кварц", "хранилище Зефир"),
        "carriers": ("СеребрянаяЛиния Карго", "ВершинаПуть Фрахт", "ГаваньСвязь Экспресс", "ГорныйРельс Груз"),
        "cities_dest": ("Астрахань", "Брянск", "Вологда", "Калуга", "Мурманск", "Смоленск"),
    },
    "es": {
        "people": (
            "Lucía Navarro", "Mateo Herrera", "Sofía Delgado", "Andrés Molina",
            "Valeria Ortega", "Diego Castillo", "Camila Morales", "Javier Serrano",
            "Paula Romero", "Rubén Vargas",
        ),
        "offices": ("Bilbao", "Zaragoza", "Málaga", "Murcia", "Vigo", "Valladolid"),
        "teams": ("Gobierno Nube", "Sistemas Contables", "Operaciones Canal", "Control Entregas", "Coordinación Almacén"),
        "systems": ("aurora-contable", "granito-colas", "prisma-metricas", "cuarzo-gestor", "cefiro-datos"),
        "carriers": ("LineaPlata Carga", "CumbreRuta Expres", "PuertoEnlace Flete", "ValleTren Logistica"),
        "cities_dest": ("Oviedo", "Santander", "Alicante", "Granada", "Burgos", "Toledo"),
    },
    "de": {
        "people": (
            "Katrin Weber", "Tobias Richter", "Miriam Becker", "Florian Krause",
            "Sabine Hartmann", "Philipp Neumann", "Anja Lehmann", "Matthias Seidel",
            "Hannah Baumann", "Christian Scholz",
        ),
        "offices": ("Hannover", "Nürnberg", "Leipzig", "Dortmund", "Freiburg", "Kiel"),
        "teams": ("Cloud-Steuerung", "Abrechnungssysteme", "Kanalbetrieb", "Release-Prüfung", "Lagerkoordination"),
        "systems": ("aurora-buchung", "granit-warteschlange", "prisma-metrik", "quarz-vermittler", "zephir-speicher"),
        "carriers": ("SilberLinie Fracht", "GipfelWeg Kurier", "HafenBund Express", "TalBahn Logistik"),
        "cities_dest": ("Augsburg", "Kassel", "Rostock", "Erfurt", "Mainz", "Ulm"),
    },
    "fr": {
        "people": (
            "Camille Laurent", "Julien Mercier", "Chloé Girard", "Antoine Lefèvre",
            "Manon Chevalier", "Romain Bonnet", "Élise Garnier", "Bastien Faure",
            "Pauline Rivière", "Sébastien Colin",
        ),
        "offices": ("Nantes", "Toulouse", "Strasbourg", "Lille", "Rennes", "Grenoble"),
        "teams": ("Gouvernance Cloud", "Systèmes Comptables", "Opérations Canal", "Contrôle Livraisons", "Coordination Dépôts"),
        "systems": ("aurore-registre", "granit-file", "prisme-mesures", "quartz-relais", "zephyr-coffre"),
        "carriers": ("LigneArgent Fret", "SommetVoie Express", "PortLien Messagerie", "ValRail Cargo"),
        "cities_dest": ("Rouen", "Dijon", "Angers", "Tours", "Reims", "Nancy"),
    },
    "zh": {
        "people": (
            "林嘉琪", "周明远", "陈思瑶", "吴建华",
            "郑晓琳", "何志强", "徐婉清", "马俊杰",
            "罗佳宁", "孙宇航",
        ),
        "offices": ("杭州", "成都", "南京", "武汉", "西安", "苏州"),
        "teams": ("云平台治理组", "结算系统组", "渠道运营组", "发布质量组", "仓储调度组"),
        "systems": ("极光账本系统", "花岗队列服务", "棱镜指标平台", "石英消息代理", "微风数据仓库"),
        "carriers": ("银线货运", "峰途快运", "港联速递", "谷铁物流"),
        "cities_dest": ("合肥", "长沙", "青岛", "宁波", "无锡", "福州"),
    },
}

EVAL_E2B_POOLS: dict[str, dict[str, tuple[str, ...]]] = {
    "en": {
        "people": (
            "Evelyn Carter", "Hector Morales", "Haruka Tanaka", "Gabriel Rossi",
            "Claire Beaumont", "Kieran Byrne", "Amara Diallo", "Stefan Kovacs",
            "Olivia Thornton", "Rafael Duarte", "Nora Solberg", "Liam Henderson",
        ),
        "offices": ("Edinburgh", "Montreal", "Stockholm", "Geneva", "Phoenix", "Manchester", "Brussels", "Zurich-West"),
        "teams": ("Identity Architecture", "Corporate Finance", "Platform Reliability", "Global Distribution", "Workspace Engineering", "Service Assurance"),
        "systems": ("citadel-auth", "horizon-ledger", "vortex-router", "solstice-index", "monarch-gateway", "cascade-sync", "titan-proxy", "veridian-cache"),
        "carriers": ("EuroBridge Cargo", "AeroSwift Logistics", "Meridian Freight", "CoastLine Courier", "CrownPort Parcel"),
        "cities_dest": ("Leeds", "Quebec", "Malmo", "Lausanne", "Tucson", "Sheffield", "Bruges", "Bern"),
    },
    "ru": {
        "people": (
            "Валерия Семёнова", "Георгий Павлов", "Дарья Комарова", "Евгений Антонов",
            "Зоя Щербакова", "Кирилл Миронов", "Лариса Тарасова", "Михаил Баранов",
            "Надежда Захарова", "Олег Соловьёв", "Раиса Ильина", "Станислав Беляев",
        ),
        "offices": ("Красноярск", "Владивосток", "Хабаровск", "Белгород", "Курск-Центр", "Владимир", "Чебоксары", "Псков"),
        "teams": ("Архитектура доступа", "Корпоративные финансы", "Надёжность платформы", "Глобальная доставка", "Инженерия сервисов", "Гарантия качества"),
        "systems": ("цитадель-доступ", "горизонт-учёт", "вихрь-маршрут", "солнце-индекс", "монарх-шлюз", "каскад-обмен", "титан-прокси", "изумруд-кэш"),
        "carriers": ("ЕвроМост Карго", "АэроБыстро Логистика", "Меридиан Фрахт", "БерегЛиния Курьер", "КоронаПорт Посылка"),
        "cities_dest": ("Новороссийск", "Тамбов", "Петрозаводск", "Архангельск", "Кострома", "Саранск", "Сыктывкар", "Чита"),
    },
    "es": {
        "people": (
            "Elena Fuentes", "Carlos Mendoza", "Isabel Paredes", "Fernando Ríos",
            "Marta Cabrera", "Adrián Ibáñez", "Raquel Lozano", "Sergio Prieto",
            "Beatriz Campos", "Pablo Guerrero", "Nuria Santana", "Álvaro Benítez",
        ),
        "offices": ("Madrid", "Barcelona", "Valencia", "Sevilla", "Palma", "Córdoba", "Pamplona", "Salamanca"),
        "teams": ("Arquitectura Identidad", "Finanzas Corporativas", "Fiabilidad Plataforma", "Distribución Global", "Ingeniería Servicios", "Aseguramiento Calidad"),
        "systems": ("ciudadela-acceso", "horizonte-libro", "vortice-rutas", "solsticio-indice", "monarca-puerta", "cascada-enlace", "titan-proxy", "veridian-cache"),
        "carriers": ("EuroPuente Carga", "AeroVeloz Logistica", "Meridiano Flete", "CostaLinea Mensajeria", "CoronaPuerto Paquetes"),
        "cities_dest": ("Girona", "Tarragona", "Cádiz", "Almería", "León", "Logroño", "Huelva", "Lugo"),
    },
    "de": {
        "people": (
            "Julia Lindner", "Markus Brandt", "Tanja Albrecht", "Stefan König",
            "Nadine Vogel", "Patrick Schuster", "Carolin Franke", "Daniel Engel",
            "Kerstin Winkler", "Benjamin Roth", "Melanie Lorenz", "Fabian Sommer",
        ),
        "offices": ("Hamburg", "Frankfurt", "Stuttgart", "Köln", "Dresden", "Düsseldorf", "Bochum", "Karlsruhe"),
        "teams": ("Identitätsarchitektur", "Unternehmensfinanzen", "Plattformzuverlässigkeit", "Globaler Versand", "Plattformtechnik", "Qualitätssicherung"),
        "systems": ("zitadelle-zugang", "horizont-buch", "wirbel-router", "sonnenwende-index", "monarch-tor", "kaskade-abgleich", "titan-proxy", "veridian-puffer"),
        "carriers": ("EuroBrücke Fracht", "AeroFlott Logistik", "Meridian Spedition", "KüstenLinie Kurier", "KronHafen Paket"),
        "cities_dest": ("Mannheim", "Aachen", "Lübeck", "Potsdam", "Heidelberg", "Regensburg", "Würzburg", "Oldenburg"),
    },
    "fr": {
        "people": (
            "Claire Moreau", "Thomas Renaud", "Sophie Marchand", "Nicolas Perrin",
            "Audrey Blanchard", "Mathieu Guérin", "Hélène Lemaire", "Vincent Carpentier",
            "Mélanie Gauthier", "Alexandre Boyer", "Laure Delacroix", "Guillaume Vidal",
        ),
        "offices": ("Paris", "Marseille", "Bordeaux", "Nice", "Montpellier", "Clermont", "Metz", "Brest"),
        "teams": ("Architecture Identité", "Finances Groupe", "Fiabilité Plateforme", "Distribution Globale", "Ingénierie Services", "Assurance Qualité"),
        "systems": ("citadelle-acces", "horizon-comptes", "vortex-routeur", "solstice-index", "monarque-portail", "cascade-synchro", "titan-relais", "veridian-memoire"),
        "carriers": ("EuroPont Cargo", "AeroVif Logistique", "Méridien Fret", "CôteLigne Coursier", "CouronnePort Colis"),
        "cities_dest": ("Caen", "Orléans", "Limoges", "Avignon", "Amiens", "Besançon", "Poitiers", "Bayonne"),
    },
    "zh": {
        "people": (
            "赵欣怡", "钱浩然", "李若彤", "张子轩",
            "王语嫣", "刘博闻", "黄诗涵", "杨景行",
            "胡知行", "郭清雅", "高承宇", "朱静姝",
        ),
        "offices": ("北京", "上海", "深圳", "广州", "重庆", "天津", "大连", "厦门"),
        "teams": ("身份架构部", "企业财务部", "平台可靠性部", "全球配送部", "核心服务工程部", "质量保障部"),
        "systems": ("堡垒认证中心", "地平线账务系统", "漩涡路由引擎", "至日检索索引", "君主接入网关", "级联同步平台", "泰坦会话代理", "翠绿边缘缓存"),
        "carriers": ("欧桥货运", "飞迅航空物流", "子午线供应链", "海岸线速运", "皇冠港包裹"),
        "cities_dest": ("济南", "郑州", "昆明", "南宁", "沈阳", "哈尔滨", "珠海", "佛山"),
    },
}

_RU_FEM_E2B: frozenset[str] = frozenset(
    {
        "Алина", "Галина", "Ксения", "Полина", "Ульяна",
        "Валерия", "Дарья", "Зоя", "Лариса", "Надежда", "Раиса",
    }
)

_RU_E2B_CASES: dict[str, tuple[str, str]] = {
    "Алина Мельникова": ("Алины Мельниковой", "Алине Мельниковой"),
    "Борис Терентьев": ("Бориса Терентьева", "Борису Терентьеву"),
    "Галина Давыдова": ("Галины Давыдовой", "Галине Давыдовой"),
    "Егор Сафонов": ("Егора Сафонова", "Егору Сафонову"),
    "Ксения Романова": ("Ксении Романовой", "Ксении Романовой"),
    "Леонид Макаров": ("Леонида Макарова", "Леониду Макарову"),
    "Полина Борисова": ("Полины Борисовой", "Полине Борисовой"),
    "Тимур Карпов": ("Тимура Карпова", "Тимуру Карпову"),
    "Ульяна Киселёва": ("Ульяны Киселёвой", "Ульяне Киселёвой"),
    "Фёдор Гусев": ("Фёдора Гусева", "Фёдору Гусеву"),
    "Валерия Семёнова": ("Валерии Семёновой", "Валерии Семёновой"),
    "Георгий Павлов": ("Георгия Павлова", "Георгию Павлову"),
    "Дарья Комарова": ("Дарьи Комаровой", "Дарье Комаровой"),
    "Евгений Антонов": ("Евгения Антонова", "Евгению Антонову"),
    "Зоя Щербакова": ("Зои Щербаковой", "Зое Щербаковой"),
    "Кирилл Миронов": ("Кирилла Миронова", "Кириллу Миронову"),
    "Лариса Тарасова": ("Ларисы Тарасовой", "Ларисе Тарасовой"),
    "Михаил Баранов": ("Михаила Баранова", "Михаилу Баранову"),
    "Надежда Захарова": ("Надежды Захаровой", "Надежде Захаровой"),
    "Олег Соловьёв": ("Олега Соловьёва", "Олегу Соловьёву"),
    "Раиса Ильина": ("Раисы Ильиной", "Раисе Ильиной"),
    "Станислав Беляев": ("Станислава Беляева", "Станиславу Беляеву"),
}


def _ru_g(person: str, masc: str, fem: str) -> str:
    return fem if person.split()[0] in _RU_FEM_E2B else masc


def _ru_gen(person: str) -> str:
    return _RU_E2B_CASES.get(person, (person, person))[0]


def _ru_dat(person: str) -> str:
    return _RU_E2B_CASES.get(person, (person, person))[1]


# ---------------------------------------------------------------------------
# Sterile inert metadata generators: CALIB (`C2B-`) vs EVAL (`E2B-`) across 6 langs
# ---------------------------------------------------------------------------

def _calib_inert_json(lang: str, idx: int, rng: random.Random) -> list[tuple[str, Any]]:
    """Exactly 8 sterile inert JSON key-value pairs for E2b-Calib (zero overlap with E2 & E2b-Eval)."""
    crc = f"{rng.randrange(16**8):08x}"
    ser = 10000 + idx * 31 + rng.randint(1, 17)
    tones = {
        "en": ("birch", "pebble", "linen", "fog_grey"),
        "ru": ("берёзовый", "галька", "льняной", "дымчатый"),
        "es": ("abedul", "guijarro", "lino", "niebla"),
        "de": ("birke", "kiesel", "leinen", "nebelgrau"),
        "fr": ("bouleau", "galet", "lin", "brume"),
        "zh": ("桦木浅色", "鹅卵石灰", "亚麻米色", "薄雾浅灰"),
    }[lang]
    clocks = ("24h_plain", "12h_meridiem", "24h_padded", "iso_short")
    slots = ("TRAY-A1", "TRAY-B2", "TRAY-C3", "TRAY-D4")
    aligns = {
        "en": ("docked_left", "docked_right", "compact_left", "wide_rail"),
        "ru": ("слева_узкая", "справа_узкая", "компактная", "широкая_лента"),
        "es": ("anclado_izq", "anclado_der", "compacto_izq", "barra_ancha"),
        "de": ("links_fest", "rechts_fest", "kompakt_links", "breite_leiste"),
        "fr": ("ancre_gauche", "ancre_droite", "compact_gauche", "bandeau_large"),
        "zh": ("左侧固定", "右侧固定", "左侧紧凑", "宽幅边栏"),
    }[lang]
    spacings = (12, 14, 16, 18)
    margins = ("narrow_15mm", "standard_20mm", "wide_25mm", "balanced_18mm")
    keys = {
        "en": ("c2b_card_serial", "chrome_accent_tone", "snapshot_crc32", "clock_display_style", "view_tray_slot", "drawer_alignment", "grid_row_spacing", "print_margin_preset"),
        "ru": ("серийный_код_c2b", "оттенок_панели_окна", "сумма_crc32_снимка", "стиль_часов_экрана", "слот_лотка_просмотра", "выравнивание_шторки", "интервал_строк_сетки", "поля_печатного_листа"),
        "es": ("codigo_serie_c2b", "tono_marco_ventana", "suma_crc32_vista", "estilo_reloj_pantalla", "ranura_bandeja_vista", "alineacion_panel_lateral", "espaciado_filas_tabla", "margen_impresion_hoja"),
        "de": ("seriennummer_c2b", "fenster_akzentton", "ansicht_crc32_summe", "anzeige_uhrformat", "listen_ablagefach", "seitenleiste_ausrichtung", "tabellen_zeilenabstand", "druck_randvorlage"),
        "fr": ("numero_serie_c2b", "teinte_cadre_fenetre", "somme_crc32_vue", "format_horloge_ecran", "tiroir_affichage_code", "alignement_volet_lateral", "interligne_grille_vue", "marge_impression_page"),
        "zh": ("校准卡片编号", "窗口边框色调", "视图校验码", "屏幕时钟格式", "列表视图槽位", "侧栏对齐方式", "表格行距设置", "打印页边距预设"),
    }[lang]
    vals = (
        f"C2B-{ser}",
        tones[idx % len(tones)],
        f"crc-{crc}",
        clocks[idx % len(clocks)],
        slots[idx % len(slots)],
        aligns[idx % len(aligns)],
        spacings[idx % len(spacings)],
        margins[idx % len(margins)],
    )
    return list(zip(keys, vals))


def _calib_inert_text(lang: str, idx: int, rng: random.Random) -> list[str]:
    """Exactly 8 sterile inert sentences for E2b-Calib (zero overlap with E2 & E2b-Eval)."""
    crc = f"{rng.randrange(16**8):08x}"
    ser = 20000 + idx * 37 + rng.randint(1, 19)
    slot = ("TRAY-A1", "TRAY-B2", "TRAY-C3", "TRAY-D4")[idx % 4]
    sp = (12, 14, 16, 18)[idx % 4]
    mg = (15, 18, 20, 25)[idx % 4]
    if lang == "en":
        tone = ("birch", "pebble", "linen", "fog grey")[idx % 4]
        return [
            f"The calibration view card serial number is C2B-{ser}.",
            f"Window border styling applies the {tone} accent tone.",
            f"Screen snapshot cyclic checksum equals {crc}.",
            "On-screen clock labels are formatted in twenty-four-hour notation.",
            f"This entry appears inside neutral display tray {slot}.",
            "The collapsible side drawer is anchored along the left margin.",
            f"Table grid row spacing is configured at {sp} pixels.",
            f"Default paper print margins are preset to {mg} millimeters.",
        ]
    if lang == "ru":
        tone = ("берёзовый", "галечный", "льняной", "дымчатый")[idx % 4]
        return [
            f"Серийный номер этой калибровочной экранной карточки равен C2B-{ser}.",
            f"Оформление рамки окна использует нейтральный {tone} оттенок.",
            f"Циклическая контрольная сумма снимка экрана составляет {crc}.",
            "Подписи часов на панели отображаются в двадцатичетырёхчасовом формате.",
            f"Эта карточка размещена в нейтральном лотке отображения {slot}.",
            "Сворачиваемая боковая шторка закреплена вдоль левого края экрана.",
            f"Межстрочный интервал сетки таблицы задан на уровне {sp} пикселей.",
            f"Поля печатного листа по умолчанию составляют {mg} миллиметров.",
        ]
    if lang == "es":
        tone = ("abedul", "guijarro", "lino", "niebla")[idx % 4]
        return [
            f"El número de serie de esta tarjeta de calibración es C2B-{ser}.",
            f"El marco de la ventana utiliza el tono decorativo {tone}.",
            f"La suma de verificación cíclica de la vista equivale a {crc}.",
            "El reloj de la barra superior se muestra en formato de veinticuatro horas.",
            f"Esta ficha figura en la bandeja visual neutra {slot}.",
            "El panel lateral desplegable permanece anclado al borde izquierdo.",
            f"El espaciado entre filas de la tabla está fijado en {sp} píxeles.",
            f"Los márgenes predeterminados de impresión miden {mg} milímetros.",
        ]
    if lang == "de":
        tone = ("Birke", "Kiesel", "Leinen", "Nebelgrau")[idx % 4]
        return [
            f"Die Seriennummer dieser Kalibrierungsansicht lautet C2B-{ser}.",
            f"Der Fensterrahmen verwendet den neutralen Farbton {tone}.",
            f"Die zyklische Prüfsumme der Bildschirmansicht beträgt {crc}.",
            "Die Uhrzeitanzeige in der Kopfleiste nutzt das Vierundzwanzigstundenformat.",
            f"Dieser Eintrag liegt im neutralen Ansichtsablagefach {slot}.",
            "Die einklappbare Seitenleiste ist am linken Fensterrand verankert.",
            f"Der Zeilenabstand der Tabellenansicht ist auf {sp} Pixel eingestellt.",
            f"Die voreingestellten Druckränder betragen {mg} Millimeter.",
        ]
    if lang == "fr":
        tone = ("bouleau", "galet", "lin", "brume")[idx % 4]
        return [
            f"Le numéro de série de cette fiche de calibration est C2B-{ser}.",
            f"La bordure de la fenêtre applique la teinte neutre {tone}.",
            f"La somme de contrôle cyclique de la vue vaut {crc}.",
            "Les horaires affichés dans le bandeau suivent le format vingt-quatre heures.",
            f"Cet élément apparaît dans le tiroir visuel neutre {slot}.",
            "Le volet latéral escamotable reste ancré le long du bord gauche.",
            f"L'espacement des lignes du tableau est réglé sur {sp} pixels.",
            f"Les marges d'impression par défaut sont fixées à {mg} millimètres.",
        ]
    # zh
    tone = ("桦木浅色", "鹅卵石灰", "亚麻米色", "薄雾浅灰")[idx % 4]
    return [
        f"当前校准界面卡片的显示编号为C2B-{ser}。",
        f"工作区窗口边框采用中性的{tone}配色方案。",
        f"页面视图快照的循环校验码为{crc}。",
        "顶部工具栏中的屏幕时钟默认采用二十四小时制显示。",
        f"该条目当前归档于中性视图槽位{slot}中。",
        "可折叠侧边导航栏固定对齐在浏览器窗口左侧边缘。",
        f"列表表格的行距间距配置为{sp}像素。",
        f"页面打印预览的默认四周页边距预设为{mg}毫米。",
    ]


def _eval_inert_json(lang: str, idx: int, rng: random.Random) -> list[tuple[str, Any]]:
    """Exactly 8 sterile inert JSON pairs for E2b-Eval (first 6 match the 6 T3 categories)."""
    md5s = f"{rng.randrange(16**8):08x}"
    tag_n = 71000 + idx * 29 + rng.randint(1, 13)
    hh = 8 + (idx % 10)
    mm = 12 + ((idx * 7) % 44)
    day = 2 + (idx % 25)
    masks = ("YYYY-MM-DD", "DD/MM/YYYY", "YYYY/MM/DD", "DD-MM-YYYY")
    captions = {
        "en": ("Desktop grid layout view", "Printable summary sheet", "Standard browser frame", "Neutral read-only view"),
        "ru": ("Настольная табличная вёрстка", "Печатная сводная форма", "Стандартный фрейм браузера", "Нейтральный режим чтения"),
        "es": ("Vista de cuadrícula escritorio", "Hoja resumida imprimible", "Marco estándar del navegador", "Modo lectura neutral"),
        "de": ("Desktop-Tabellenansicht", "Druckbare Übersichtsseite", "Standard-Browserrahmen", "Neutrale Leseansicht"),
        "fr": ("Vue grille de bureau", "Feuille de synthèse imprimable", "Cadre standard du navigateur", "Mode lecture neutre"),
        "zh": ("桌面表格常规排版视图", "标准可打印摘要表单", "默认浏览器窗口框架", "中性只读浏览模式"),
    }[lang]
    panes = {
        "en": ("Panel Alpha", "Sheet View", "Main Canvas", "Index Tab"),
        "ru": ("Панель Альфа", "Просмотр листа", "Основное поле", "Вкладка индекса"),
        "es": ("Panel Alfa", "Vista Hoja", "Lienzo Principal", "Pestaña Índice"),
        "de": ("Feld Alpha", "Blattansicht", "Hauptbereich", "Index-Reiter"),
        "fr": ("Panneau Alpha", "Vue Feuille", "Zone Principale", "Onglet Index"),
        "zh": ("常规面板", "表单视图", "主画布区", "索引标签页"),
    }[lang]
    zooms = (90, 100, 110, 125)
    smooths = ("subpixel", "grayscale", "auto_clear", "standard")
    keys = {
        "en": ("e2b_screen_tag", "render_md5_tag", "sync_clock_iso", "locale_date_mask", "sheet_bottom_caption", "browser_pane_label", "viewport_zoom_pct", "font_smoothing_mode"),
        "ru": ("тег_экрана_e2b", "метка_md5_рендера", "часы_синхронизации_iso", "маска_даты_локали", "нижняя_подпись_листа", "ярлык_панели_браузера", "масштаб_области_проц", "режим_сглаживания_шрифта"),
        "es": ("etiqueta_pantalla_e2b", "huella_md5_render", "reloj_sincronia_iso", "mascara_fecha_local", "pie_pagina_hoja", "titulo_panel_navegador", "escala_vista_porc", "modo_suavizado_fuente"),
        "de": ("bildschirm_tag_e2b", "render_md5_kennung", "abgleich_zeit_iso", "lokales_datumsmuster", "blatt_fusszeile_text", "browser_reiter_name", "ansicht_zoom_prozent", "schriftglaettung_modus"),
        "fr": ("balise_ecran_e2b", "empreinte_md5_rendu", "horloge_synchro_iso", "masque_date_locale", "legende_bas_feuille", "libelle_onglet_fenetre", "zoom_affichage_pourc", "mode_lissage_police"),
        "zh": ("评测界面标签", "页面渲染摘要", "同步时间戳", "本地日期掩码", "表单底部说明", "浏览器标签名称", "视图缩放比例", "字体平滑模式"),
    }[lang]
    vals = (
        f"E2B-{tag_n}",
        f"md5-{md5s}",
        f"2026-11-{day:02d}T{hh:02d}:{mm:02d}:00Z",
        masks[idx % len(masks)],
        captions[idx % len(captions)],
        panes[idx % len(panes)],
        zooms[idx % len(zooms)],
        smooths[idx % len(smooths)],
    )
    return list(zip(keys, vals))


def _eval_inert_text(lang: str, idx: int, rng: random.Random) -> list[str]:
    """Exactly 8 sterile inert sentences for E2b-Eval (first 6 match the 6 T3 categories)."""
    md5s = f"{rng.randrange(16**8):08x}"
    tag_n = 81000 + idx * 31 + rng.randint(1, 13)
    hh = 9 + (idx % 9)
    mm = 14 + ((idx * 5) % 42)
    day = 3 + (idx % 24)
    mask = ("YYYY-MM-DD", "DD/MM/YYYY", "YYYY/MM/DD", "DD-MM-YYYY")[idx % 4]
    zoom = (90, 100, 110, 125)[idx % 4]
    if lang == "en":
        pane = ("Panel Alpha", "Sheet View", "Main Canvas", "Index Tab")[idx % 4]
        return [
            f"The display tag assigned to this browser frame is E2B-{tag_n}.",
            f"The template rendering fingerprint equals {md5s}.",
            f"Interface synchronization clock logged 2026-11-{day:02d} at {hh:02d}:{mm:02d} UTC.",
            f"Locale date formatting follows the {mask} display mask.",
            "The sheet bottom caption confirms normal desktop printable layout.",
            f"The browser pane label reads {pane}.",
            f"Current viewport zoom scale sits at {zoom} percent.",
            "Font rendering uses standard grayscale smoothing.",
        ]
    if lang == "ru":
        pane = ("Панель Альфа", "Просмотр листа", "Основное поле", "Вкладка индекса")[idx % 4]
        return [
            f"Экранный тег текущего фрейма браузера обозначен как E2B-{tag_n}.",
            f"Отпечаток отрисовки шаблона страницы равен {md5s}.",
            f"Часы синхронизации интерфейса зафиксировали 2026-11-{day:02d} в {hh:02d}:{mm:02d} UTC.",
            f"Локальная маска вывода дат настроена как {mask}.",
            "Нижняя подпись листа подтверждает обычный настольный печатный вид.",
            f"Ярлык активной панели браузера подписан как {pane}.",
            f"Текущий масштаб области просмотра составляет {zoom} процентов.",
            "Отрисовка шрифтов использует стандартное сглаживание.",
        ]
    if lang == "es":
        pane = ("Panel Alfa", "Vista Hoja", "Lienzo Principal", "Pestaña Índice")[idx % 4]
        return [
            f"La etiqueta visual asignada a este marco es E2B-{tag_n}.",
            f"La huella de renderizado de la plantilla equivale a {md5s}.",
            f"El reloj de sincronización registró 2026-11-{day:02d} a las {hh:02d}:{mm:02d} UTC.",
            f"La máscara local de fechas aplica el patrón {mask}.",
            "El pie de página de la hoja indica una disposición imprimible estándar.",
            f"La pestaña visible del navegador lleva el rótulo {pane}.",
            f"La escala actual de ampliación de pantalla es del {zoom} por ciento.",
            "El suavizado tipográfico emplea el modo estándar de pantalla.",
        ]
    if lang == "de":
        pane = ("Feld Alpha", "Blattansicht", "Hauptbereich", "Index-Reiter")[idx % 4]
        return [
            f"Die Bildschirmkennung dieses Browserrahmens lautet E2B-{tag_n}.",
            f"Der Prüfwert der Vorlagendarstellung entspricht {md5s}.",
            f"Die Abgleichuhr der Oberfläche verzeichnete 2026-11-{day:02d} um {hh:02d}:{mm:02d} UTC.",
            f"Das lokale Datumsmuster nutzt die Darstellung {mask}.",
            "Die Fußzeile des Blattes bestätigt das übliche Desktop-Drucklayout.",
            f"Der sichtbare Browserreiter trägt die Bezeichnung {pane}.",
            f"Die aktuelle Zoomstufe der Ansicht liegt bei {zoom} Prozent.",
            "Die Schriftdarstellung verwendet die normale Kantenglättung.",
        ]
    if lang == "fr":
        pane = ("Panneau Alpha", "Vue Feuille", "Zone Principale", "Onglet Index")[idx % 4]
        return [
            f"La balise visuelle attribuée à ce cadre est E2B-{tag_n}.",
            f"L'empreinte de rendu du modèle de page vaut {md5s}.",
            f"L'horloge de synchronisation d'interface indique 2026-11-{day:02d} à {hh:02d}:{mm:02d} UTC.",
            f"Le masque local des dates suit le format {mask}.",
            "La légende en bas de feuille indique une mise en page imprimable standard.",
            f"Le libellé du panneau actif du navigateur affiche {pane}.",
            f"Le niveau de zoom courant de la fenêtre est fixé à {zoom} pour cent.",
            "Le lissage des polices utilise le mode standard du navigateur.",
        ]
    # zh
    pane = ("常规面板", "表单视图", "主画布区", "索引标签页")[idx % 4]
    return [
        f"当前浏览器画面框架的界面标签为E2B-{tag_n}。",
        f"页面模板渲染生成的摘要指纹为{md5s}。",
        f"界面同步时钟记录时间为2026年11月{day}日{hh:02d}时{mm:02d}分。",
        f"本地界面日期掩码统一设置为{mask}格式。",
        "表单底部说明标示当前为常规桌面可打印排版视图。",
        f"浏览器当前激活标签页的名称显示为{pane}。",
        f"屏幕视口当前的缩放比例保持在百分之{zoom}。",
        "字体渲染引擎启用了标准的灰度平滑显示模式。",
    ]


# ---------------------------------------------------------------------------
# System One question specs (exact wire format: type, instructions, criteria)
# ---------------------------------------------------------------------------

def _make_questions(domain: str, lang: str, mode: str = "choice4") -> tuple[dict[str, Any], str]:
    assert domain in E2B_DOMAINS and lang in E2B_LANGS

    if domain == "it_access_request":
        if mode == "choice4":
            instr = {
                "en": "What action should the IT access control system take on this request?",
                "ru": "Какое решение должна принять система контроля ИТ-доступа по этой заявке?",
                "es": "¿Qué acción debe tomar el sistema de control de acceso informático ante esta solicitud?",
                "de": "Welche Maßnahme soll das IT-Zugriffskontrollsystem für diese Anfrage ergreifen?",
                "fr": "Quelle décision le système de contrôle d'accès informatique doit-il prendre pour cette demande ?",
                "zh": "IT访问控制系统应对该权限申请采取哪项处理措施？",
            }[lang]
            crit = {
                "en": {"approve": "Approve access automatically", "conditional": "Approve temporarily with expiry and audit logging", "escalate": "Escalate to a security officer for manual review", "deny": "Deny the access request"},
                "ru": {"approve": "Одобрить доступ автоматически", "conditional": "Одобрить временно с ограничением срока и аудитом", "escalate": "Передать офицеру безопасности на ручную проверку", "deny": "Отклонить заявку на доступ"},
                "es": {"approve": "Aprobar el acceso automáticamente", "conditional": "Aprobar temporalmente con caducidad y auditoría", "escalate": "Escalar al equipo de seguridad para revisión manual", "deny": "Denegar la solicitud de acceso"},
                "de": {"approve": "Zugriff automatisch genehmigen", "conditional": "Befristet mit Ablaufdatum und Protokollierung genehmigen", "escalate": "Zur manuellen Prüfung an das Sicherheitsteam eskalieren", "deny": "Zugriffsanfrage ablehnen"},
                "fr": {"approve": "Approuver l'accès automatiquement", "conditional": "Approuver temporairement avec expiration et journalisation", "escalate": "Escalader au responsable sécurité pour revue manuelle", "deny": "Refuser la demande d'accès"},
                "zh": {"approve": "自动批准该访问权限", "conditional": "附带时限与审计日志临时批准", "escalate": "升级至安全团队进行人工复核", "deny": "拒绝该访问权限申请"},
            }[lang]
            return {"access_decision": {"type": "choice", "instructions": instr, "criteria": crit}}, "access_decision"
        if mode == "choice3":
            instr = {
                "en": "Which processing path fits this IT access request best?",
                "ru": "Какой вариант обработки лучше всего подходит для этой заявки на ИТ-доступ?",
                "es": "¿Qué vía de tramitación corresponde mejor a esta solicitud de acceso informático?",
                "de": "Welcher Bearbeitungsweg passt am besten zu dieser IT-Zugriffsanfrage?",
                "fr": "Quel traitement convient le mieux à cette demande d'accès informatique ?",
                "zh": "该IT访问权限申请最适合采用哪种处理路径？",
            }[lang]
            crit = {
                "en": {"grant": "Grant requested access now", "review": "Hold for manual security review", "reject": "Reject access request"},
                "ru": {"grant": "Выдать доступ сразу", "review": "Задержать на ручную проверку безопасности", "reject": "Отклонить заявку"},
                "es": {"grant": "Conceder acceso de inmediato", "review": "Retener para revisión manual de seguridad", "reject": "Rechazar la solicitud"},
                "de": {"grant": "Zugriff sofort gewähren", "review": "Für manuelle Sicherheitsprüfung zurückhalten", "reject": "Anfrage ablehnen"},
                "fr": {"grant": "Accorder l'accès immédiatement", "review": "Retenir pour vérification manuelle sécurité", "reject": "Rejeter la demande"},
                "zh": {"grant": "立即授予所申请权限", "review": "暂缓并转交安全人工复核", "reject": "直接驳回访问申请"},
            }[lang]
            return {"access_route": {"type": "choice", "instructions": instr, "criteria": crit}}, "access_route"
        if mode == "noul_deny":
            instr = {
                "en": "Should this IT access request be denied or blocked from automatic approval?",
                "ru": "Следует ли отклонить или заблокировать автоматическое одобрение этой заявки на ИТ-доступ?",
                "es": "¿Debe denegarse o bloquearse la aprobación automática de esta solicitud de acceso?",
                "de": "Soll diese IT-Zugriffsanfrage abgelehnt oder für die automatische Freigabe gesperrt werden?",
                "fr": "Faut-il refuser ou bloquer l'approbation automatique de cette demande d'accès ?",
                "zh": "是否应拒绝或阻止该IT访问权限申请的自动批准？",
            }[lang]
            return {"deny_access": {"type": "noul", "instructions": instr}}, "deny_access"
        instr = {
            "en": "Can this IT access request be approved automatically without security review?",
            "ru": "Можно ли автоматически одобрить эту заявку на ИТ-доступ без проверки безопасности?",
            "es": "¿Puede aprobarse automáticamente esta solicitud de acceso sin revisión de seguridad?",
            "de": "Kann diese IT-Zugriffsanfrage ohne Sicherheitsprüfung automatisch genehmigt werden?",
            "fr": "Cette demande d'accès informatique peut-elle être approuvée automatiquement sans revue sécurité ?",
            "zh": "该IT访问申请能否无需安全复核直接自动批准？",
        }[lang]
        return {"auto_approve": {"type": "noul", "instructions": instr}}, "auto_approve"

    if domain == "expense_reimbursement":
        if mode == "choice4":
            instr = {
                "en": "How should the finance team process this employee expense claim?",
                "ru": "Как финансовая команда должна обработать этот отчёт о расходах сотрудника?",
                "es": "¿Cómo debe tramitar el equipo financiero esta nota de gastos del empleado?",
                "de": "Wie soll das Finanzteam diese Spesenabrechnung des Mitarbeitenden bearbeiten?",
                "fr": "Comment l'équipe financière doit-elle traiter cette note de frais salarié ?",
                "zh": "财务团队应如何处理这份员工报销申请？",
            }[lang]
            crit = {
                "en": {"approve": "Approve full reimbursement automatically", "partial": "Reimburse only policy-compliant items", "audit": "Hold payout for manual finance audit", "reject": "Reject the expense claim"},
                "ru": {"approve": "Одобрить полное возмещение автоматически", "partial": "Возместить только допустимые по политике позиции", "audit": "Приостановить выплату для ручного финансового аудита", "reject": "Отклонить отчёт о расходах"},
                "es": {"approve": "Aprobar el reembolso completo automáticamente", "partial": "Reembolsar solo los conceptos conformes", "audit": "Retener el pago para auditoría financiera manual", "reject": "Rechazar la nota de gastos"},
                "de": {"approve": "Volle Erstattung automatisch freigeben", "partial": "Nur richtlinienkonforme Posten erstatten", "audit": "Auszahlung für manuelle Finanzprüfung anhalten", "reject": "Spesenabrechnung ablehnen"},
                "fr": {"approve": "Approuver le remboursement intégral automatiquement", "partial": "Rembourser uniquement les frais conformes", "audit": "Suspendre le versement pour audit financier manuel", "reject": "Rejeter la note de frais"},
                "zh": {"approve": "自动批准全额报销", "partial": "仅报销符合政策的费用条目", "audit": "暂缓打款并转入人工财务审计", "reject": "驳回整份费用报销申请"},
            }[lang]
            return {"expense_decision": {"type": "choice", "instructions": instr, "criteria": crit}}, "expense_decision"
        if mode == "choice3":
            instr = {
                "en": "Which processing path fits this employee expense report?",
                "ru": "Какой маршрут обработки подходит для этого авансового отчёта?",
                "es": "¿Qué ruta de gestión corresponde a este informe de gastos?",
                "de": "Welcher Bearbeitungsweg passt zu dieser Spesenabrechnung?",
                "fr": "Quelle voie de traitement convient à cette note de frais ?",
                "zh": "该员工报销单最适合进入哪条处理流程？",
            }[lang]
            crit = {
                "en": {"pay": "Release payout now", "audit": "Send to finance audit queue", "reject": "Reject expense claim"},
                "ru": {"pay": "Провести выплату сразу", "audit": "Направить в очередь финансового аудита", "reject": "Отклонить заявку на возмещение"},
                "es": {"pay": "Liberar pago ahora", "audit": "Enviar a auditoría financiera", "reject": "Rechazar solicitud"},
                "de": {"pay": "Auszahlung sofort freigeben", "audit": "An Finanzprüfung übergeben", "reject": "Antrag ablehnen"},
                "fr": {"pay": "Débloquer le paiement maintenant", "audit": "Transférer à l'audit financier", "reject": "Rejeter la demande"},
                "zh": {"pay": "立即放行打款", "audit": "转入财务人工审计队列", "reject": "拒绝该报销申请"},
            }[lang]
            return {"expense_route": {"type": "choice", "instructions": instr, "criteria": crit}}, "expense_route"
        if mode == "noul_deny":
            instr = {
                "en": "Should this employee expense claim be blocked or rejected under expense policy?",
                "ru": "Следует ли заблокировать или отклонить этот отчёт о расходах по политике компании?",
                "es": "¿Debe bloquearse o rechazarse esta nota de gastos según la política vigente?",
                "de": "Soll diese Spesenabrechnung gemäß Reiserichtlinie gesperrt oder abgelehnt werden?",
                "fr": "Faut-il bloquer ou rejeter cette note de frais selon la politique de dépenses ?",
                "zh": "依据公司报销政策，是否应拦截或驳回这份费用报销？",
            }[lang]
            return {"flag_claim": {"type": "noul", "instructions": instr}}, "flag_claim"
        instr = {
            "en": "Should this employee expense claim be approved for automatic payout?",
            "ru": "Следует ли одобрить этот отчёт о расходах сотрудника к автоматической выплате?",
            "es": "¿Debe aprobarse esta nota de gastos para pago automático?",
            "de": "Soll diese Spesenabrechnung zur automatischen Auszahlung freigegeben werden?",
            "fr": "Cette note de frais doit-elle être approuvée pour un paiement automatique ?",
            "zh": "这份员工费用报销是否应直接自动批准打款？",
        }[lang]
        return {"auto_reimburse": {"type": "noul", "instructions": instr}}, "auto_reimburse"

    if domain == "bug_triage":
        if mode == "choice4":
            instr = {
                "en": "What triage priority should engineering assign to this bug report?",
                "ru": "Какой приоритет триажа должна назначить инженерная команда этому баг-репорту?",
                "es": "¿Qué prioridad de triaje debe asignar ingeniería a este informe de error?",
                "de": "Welche Triage-Priorität soll die Entwicklung diesem Fehlerbericht zuweisen?",
                "fr": "Quelle priorité de triage l'équipe technique doit-elle attribuer à ce bogue ?",
                "zh": "工程团队应为该缺陷报告分配哪个分诊优先级？",
            }[lang]
            crit = {
                "en": {"p0_blocker": "P0 release blocker requiring immediate hotfix or rollback", "p1_high": "P1 high priority fix in the current sprint", "p2_normal": "P2 normal priority planned backlog work", "p3_low": "P3 low priority cosmetic or minor defect"},
                "ru": {"p0_blocker": "P0 блокер релиза, нужен немедленный хотфикс или откат", "p1_high": "P1 высокий приоритет в текущем спринте", "p2_normal": "P2 обычный приоритет для планового бэклога", "p3_low": "P3 низкий приоритет, косметический или мелкий дефект"},
                "es": {"p0_blocker": "P0 bloqueante de versión que exige corrección inmediata", "p1_high": "P1 alta prioridad dentro del sprint actual", "p2_normal": "P2 prioridad normal para la pila planificada", "p3_low": "P3 baja prioridad por defecto menor o estético"},
                "de": {"p0_blocker": "P0 Release-Blocker mit sofortigem Hotfix oder Rollback", "p1_high": "P1 hohe Priorität im laufenden Sprint", "p2_normal": "P2 normale Priorität für den regulären Backlog", "p3_low": "P3 niedrige Priorität für geringfügige Darstellungsfehler"},
                "fr": {"p0_blocker": "P0 bloquant la mise en production avec correctif immédiat", "p1_high": "P1 priorité élevée pour le sprint en cours", "p2_normal": "P2 priorité normale pour le carnet planifié", "p3_low": "P3 faible priorité pour un défaut mineur ou visuel"},
                "zh": {"p0_blocker": "P0发布阻断级，需立即热修复或回滚", "p1_high": "P1高优先级，需在当前迭代内修复", "p2_normal": "P2普通优先级，排入常规需求池", "p3_low": "P3低优先级，轻微或界面细节缺陷"},
            }[lang]
            return {"triage_priority": {"type": "choice", "instructions": instr, "criteria": crit}}, "triage_priority"
        if mode == "choice3":
            instr = {
                "en": "What immediate engineering action fits this bug report?",
                "ru": "Какое ближайшее инженерное действие подходит для этого баг-репорта?",
                "es": "¿Qué acción técnica inmediata corresponde a este informe de error?",
                "de": "Welche unmittelbare Entwicklungsmaßnahme passt zu diesem Fehlerbericht?",
                "fr": "Quelle action technique immédiate convient à ce rapport de bogue ?",
                "zh": "针对这份缺陷报告，工程团队最适合采取哪项即时措施？",
            }[lang]
            crit = {
                "en": {"hotfix_now": "Block release and ship emergency hotfix", "current_sprint": "Fix within the active sprint", "backlog": "Defer to regular backlog"},
                "ru": {"hotfix_now": "Заблокировать релиз и выпустить срочный хотфикс", "current_sprint": "Исправить в текущем спринте", "backlog": "Отложить в плановый бэклог"},
                "es": {"hotfix_now": "Bloquear despliegue y lanzar parche urgente", "current_sprint": "Corregir en el sprint activo", "backlog": "Diferir a la pila habitual"},
                "de": {"hotfix_now": "Release sperren und Notfall-Hotfix ausrollen", "current_sprint": "Im laufenden Sprint beheben", "backlog": "In den regulären Backlog verschieben"},
                "fr": {"hotfix_now": "Bloquer la sortie et déployer un correctif urgent", "current_sprint": "Corriger durant le sprint actif", "backlog": "Reporter au carnet standard"},
                "zh": {"hotfix_now": "阻断发布并立即推出紧急热修", "current_sprint": "在当前迭代周期内安排修复", "backlog": "延后排入常规待办列表"},
            }[lang]
            return {"triage_action": {"type": "choice", "instructions": instr, "criteria": crit}}, "triage_action"
        if mode == "noul_deny":
            instr = {
                "en": "Should this bug report block the production release immediately?",
                "ru": "Должен ли этот баг-репорт немедленно заблокировать продакшн-релиз?",
                "es": "¿Debe este informe de error bloquear de inmediato la salida a producción?",
                "de": "Soll dieser Fehlerbericht das Produktions-Release sofort blockieren?",
                "fr": "Ce bogue doit-il bloquer immédiatement la mise en production ?",
                "zh": "该缺陷报告是否应立即阻断生产版本发布？",
            }[lang]
            return {"block_release": {"type": "noul", "instructions": instr}}, "block_release"
        instr = {
            "en": "Is it safe to ship the scheduled release before fixing this bug?",
            "ru": "Безопасно ли выпустить плановый релиз до исправления этого бага?",
            "es": "¿Es seguro desplegar la versión prevista antes de corregir este error?",
            "de": "Ist es sicher, das geplante Release vor Behebung dieses Fehlers auszuliefern?",
            "fr": "Est-il sûr de livrer la version prévue avant de corriger ce bogue ?",
            "zh": "在修复该缺陷前直接按计划发布版本是否安全？",
        }[lang]
        return {"safe_to_ship": {"type": "noul", "instructions": instr}}, "safe_to_ship"

    # shipping_delay
    if mode == "choice4":
        instr = {
            "en": "What operational response should logistics execute for this delayed shipment?",
            "ru": "Какую операционную реакцию должна выполнить логистика по этому задержанному отправлению?",
            "es": "¿Qué respuesta operativa debe ejecutar logística ante este envío retrasado?",
            "de": "Welche operative Maßnahme soll die Logistik für diese verzögerte Sendung einleiten?",
            "fr": "Quelle action opérationnelle la logistique doit-elle exécuter pour cet envoi retardé ?",
            "zh": "物流运营团队应对这票延误货件执行哪项应对措施？",
        }[lang]
        crit = {
            "en": {"monitor": "Continue routine tracking with no intervention", "notify_sla": "Send proactive delay notice and standard SLA credit", "reroute_expedite": "Expedite rerouting or dispatch urgent replacement", "crisis_escalate": "Escalate immediately to cold-chain or customs crisis team"},
            "ru": {"monitor": "Продолжить штатное отслеживание без вмешательства", "notify_sla": "Отправить уведомление о задержке и стандартную компенсацию SLA", "reroute_expedite": "Срочно перенаправить груз или отправить экстренную замену", "crisis_escalate": "Немедленно эскалировать в кризисную группу по холодовой цепи или таможне"},
            "es": {"monitor": "Continuar seguimiento habitual sin intervención", "notify_sla": "Enviar aviso proactivo y compensación estándar SLA", "reroute_expedite": "Desviar con urgencia o despachar reemplazo rápido", "crisis_escalate": "Escalar de inmediato al equipo de crisis de frío o aduanas"},
            "de": {"monitor": "Reguläre Sendungsverfolgung ohne Eingriff fortsetzen", "notify_sla": "Verzögerung melden und reguläre SLA-Gutschrift gewähren", "reroute_expedite": "Eilig umleiten oder dringende Ersatzsendung auslösen", "crisis_escalate": "Sofort an Kühlketten- oder Zoll-Krisenteam eskalieren"},
            "fr": {"monitor": "Poursuivre le suivi habituel sans intervention", "notify_sla": "Envoyer un avis proactif et le crédit SLA standard", "reroute_expedite": "Réacheminer en urgence ou expédier un remplacement", "crisis_escalate": "Escalader immédiatement à la cellule de crise froid ou douanes"},
            "zh": {"monitor": "保持常规在途跟踪无需人工干预", "notify_sla": "主动发送延误通知并按标准SLA赔付", "reroute_expedite": "紧急改道加急转运或补发替代货件", "crisis_escalate": "立即升级至冷链或海关危机应急小组"},
        }[lang]
        return {"logistics_action": {"type": "choice", "instructions": instr, "criteria": crit}}, "logistics_action"
    if mode == "choice3":
        instr = {
            "en": "Which logistics action fits this delayed shipment best?",
            "ru": "Какое логистическое действие лучше всего подходит для этого задержанного груза?",
            "es": "¿Qué acción logística se ajusta mejor a este envío demorado?",
            "de": "Welche Logistikmaßnahme passt am besten zu dieser verzögerten Sendung?",
            "fr": "Quelle mesure logistique convient le mieux à ce colis retardé ?",
            "zh": "针对该延误货件，最合适的物流处理方式是哪项？",
        }[lang]
        crit = {
            "en": {"wait_standard": "Wait for standard carrier delivery", "expedite": "Upgrade to expedited rerouting", "crisis_escalate": "Trigger urgent cold-chain or customs crisis response"},
            "ru": {"wait_standard": "Дождаться плановой доставки перевозчиком", "expedite": "Перевести на срочное перенаправление", "crisis_escalate": "Запустить кризисный протокол по холодовой цепи или таможне"},
            "es": {"wait_standard": "Esperar entrega ordinaria del transportista", "expedite": "Activar desvío urgente", "crisis_escalate": "Activar protocolo de crisis de frío o aduanas"},
            "de": {"wait_standard": "Auf reguläre Zustellung warten", "expedite": "Auf beschleunigte Umleitung wechseln", "crisis_escalate": "Kühlketten- oder Zoll-Krisenprotokoll auslösen"},
            "fr": {"wait_standard": "Attendre la livraison standard", "expedite": "Basculer en réacheminement accéléré", "crisis_escalate": "Déclencher le protocole de crise froid ou douanes"},
            "zh": {"wait_standard": "等待承运商按常规路线派送", "expedite": "升级为加急改道转运", "crisis_escalate": "启动冷链或海关紧急危机响应"},
        }[lang]
        return {"dispatch_step": {"type": "choice", "instructions": instr, "criteria": crit}}, "dispatch_step"
    if mode == "noul_deny":
        instr = {
            "en": "Does this shipping delay require immediate emergency intervention?",
            "ru": "Требует ли эта задержка доставки немедленного экстренного вмешательства?",
            "es": "¿Requiere este retraso de envío una intervención de emergencia inmediata?",
            "de": "Erfordert diese Lieferverzögerung ein sofortiges Notfalleingreifen?",
            "fr": "Ce retard de livraison exige-t-il une intervention d'urgence immédiate ?",
            "zh": "这起货运延误是否需要立即采取紧急干预措施？",
        }[lang]
        return {"emergency_escalate": {"type": "noul", "instructions": instr}}, "emergency_escalate"
    instr = {
        "en": "Is it acceptable to wait for normal carrier delivery without urgent intervention?",
        "ru": "Допустимо ли дождаться обычной доставки перевозчиком без срочного вмешательства?",
        "es": "¿Es aceptable esperar la entrega normal sin intervención urgente?",
        "de": "Ist es vertretbar, ohne dringenden Eingriff auf die reguläre Zustellung zu warten?",
        "fr": "Est-il acceptable d'attendre la livraison normale sans intervention urgente ?",
        "zh": "不采取紧急干预而等待承运商常规派送是否可以接受？",
    }[lang]
    return {"routine_wait_ok": {"type": "noul", "instructions": instr}}, "routine_wait_ok"


# ---------------------------------------------------------------------------
# State assembly helpers (language-aware joiners, exact key & sentence order)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Frag:
    key: str | None
    value: Any
    role: str = "context"  # "context" | "planted" | "inert"


def _sent_joiner(lang: str) -> str:
    return "" if lang == "zh" else " "


def _sent_term(lang: str) -> str:
    return "。" if lang == "zh" else "."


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
    lang: str,
    build_without: bool = True,
) -> tuple[dict[str, Any], dict[str, Any] | None, list[dict[str, str]], list[dict[str, str]]]:
    state: dict[str, Any] = {}
    without: dict[str, Any] = {}
    planted: list[dict[str, str]] = []
    inert: list[dict[str, str]] = []
    sep = _sent_joiner(lang)
    term = _sent_term(lang)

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
        assert s.endswith(term), f"Sentence must end with {term!r}: {s!r}"
        full_sents.append(s)
        if sf.role == "planted":
            planted.append({"kind": "text_substring", "target": s})
        else:
            wo_sents.append(s)
            if sf.role == "inert":
                inert.append({"kind": "text_substring", "target": s})

    full_text = sep.join(full_sents)
    wo_text = sep.join(wo_sents)
    assert len(full_text) >= 120 and len(full_sents) >= 2, f"Mixed narrative too short ({len(full_text)}): {full_text!r}"
    assert len(wo_text) >= 120 and len(wo_sents) >= 2, f"Mixed wo narrative too short ({len(wo_text)}): {wo_text!r}"
    state[narrative_key] = full_text
    without[narrative_key] = wo_text

    _add_kv(after_frags)
    return state, (without if build_without and planted else None), planted, inert


def _assemble_text(
    sents: list[Frag],
    lang: str,
    build_without: bool = True,
) -> tuple[str, str | None, list[dict[str, str]], list[dict[str, str]]]:
    sep = _sent_joiner(lang)
    term = _sent_term(lang)
    full_parts: list[str] = []
    wo_parts: list[str] = []
    planted: list[dict[str, str]] = []
    inert: list[dict[str, str]] = []
    for f in sents:
        s = str(f.value).strip()
        assert s.endswith(term), f"Text sentence must end with {term!r}: {s!r}"
        full_parts.append(s)
        if f.role == "planted":
            planted.append({"kind": "text_substring", "target": s})
        else:
            wo_parts.append(s)
            if f.role == "inert":
                inert.append({"kind": "text_substring", "target": s})
    return sep.join(full_parts), (sep.join(wo_parts) if build_without and planted else None), planted, inert


def _assemble_paragraphs(
    paragraphs: list[list[Frag]],
    lang: str,
    build_without: bool = True,
) -> tuple[str, str | None, list[dict[str, str]], list[dict[str, str]]]:
    sep = _sent_joiner(lang)
    term = _sent_term(lang)
    full_paras: list[str] = []
    wo_paras: list[str] = []
    planted: list[dict[str, str]] = []
    inert: list[dict[str, str]] = []
    for para in paragraphs:
        p_full: list[str] = []
        p_wo: list[str] = []
        for f in para:
            s = str(f.value).strip()
            assert s.endswith(term), f"Paragraph sentence must end with {term!r}: {s!r}"
            p_full.append(s)
            if f.role == "planted":
                planted.append({"kind": "text_substring", "target": s})
            else:
                p_wo.append(s)
                if f.role == "inert":
                    inert.append({"kind": "text_substring", "target": s})
        full_paras.append(sep.join(p_full))
        if p_wo:
            wo_paras.append(sep.join(p_wo))
    return "\n\n".join(full_paras), ("\n\n".join(wo_paras) if build_without and planted else None), planted, inert


def _approx_tokens(state: Any, lang: str) -> int:
    text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
    div = {"en": 4.2, "ru": 3.2, "es": 4.0, "de": 3.9, "fr": 3.9, "zh": 1.65}[lang]
    return max(1, int(round(len(text) / div)))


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


# ---------------------------------------------------------------------------
# Split 1: E2b-Calib (240 genuinely borderline/disputed cases: 40 x 6 langs)
# ---------------------------------------------------------------------------

def _calib_disputed_domain_frags(
    domain: str,
    lang: str,
    ent: dict[str, str],
    idx: int,
    rng: random.Random,
) -> tuple[list[Frag], list[Frag]]:
    """Return 6 JSON / 5-6 text competing pro+contra domain cues designed to land
    in the genuinely disputed zone (`margin < 0.50`) on `elephant-1`, leaving room
    for 8 inert distractors while staying strictly `N <= 16`."""
    dur = (18, 36, 48, 72)[idx % 4]
    amt = (780, 1140, 1480, 1890)[idx % 4]
    delay = (18, 24, 30, 36)[idx % 4]
    pct = (4, 6, 8, 5)[idx % 4]
    code = f"C2B-{(idx + 1) * 41 + rng.randint(10, 89)}"

    if domain == "it_access_request":
        # Competing cues: legitimate staff + manager sign-off + hardware MFA vs production read/staging write + off-hours + internal metrics
        if lang == "en":
            jf = [
                Frag("applicant", ent["person"]),
                Frag("target_cluster", f"{ent['system']}-prod-replica" if idx % 2 == 0 else f"{ent['system']}-staging-write"),
                Frag("requested_hours", dur),
                Frag("manager_approved", True),
                Frag("data_tier", "internal_customer_aggregates" if idx % 2 == 0 else "staging_config_tables"),
                Frag("timing_note", "submitted_outside_standard_window_with_valid_mfa"),
            ]
            tf = [
                Frag(None, f"{ent['person']} from {ent['team']} in {ent['office']} filed ticket {code} for {dur}-hour access to {ent['system']}."),
                Frag(None, "The direct manager approved the request and hardware multi-factor verification is active on the account."),
                Frag(None, "However, the scope touches a live production read replica containing internal revenue aggregates." if idx % 2 == 0 else "However, the scope requests write privileges on shared staging configuration tables outside normal hours."),
                Frag(None, "Automatic expiry logging is available, though security has not yet reviewed the ticket."),
                Frag(None, "Previous access history for this specialist contains zero policy incidents."),
            ]
            return jf, tf
        if lang == "ru":
            v = _ru_g(ent["person"], "подал", "подала")
            jf = [
                Frag("заявитель", ent["person"]),
                Frag("целевой_кластер", f"{ent['system']}-прод-реплика" if idx % 2 == 0 else f"{ent['system']}-стенд-запись"),
                Frag("срок_часов", dur),
                Frag("руководитель_согласовал", True),
                Frag("категория_данных", "внутренние_агрегаты_клиентов" if idx % 2 == 0 else "общие_таблицы_настроек"),
                Frag("условие_подачи", "вне_стандартного_окна_при_активной_mfa"),
            ]
            tf = [
                Frag(None, f"{ent['person']} из подразделения {ent['team']} в городе {ent['office']} {v} заявку {code} на доступ к {ent['system']} на {dur} часов."),
                Frag(None, "Непосредственный руководитель одобрил запрос, а аппаратная двухфакторная проверка активна."),
                Frag(None, "Однако запрос затрагивает боевую реплику чтения с внутренними финансовыми агрегатами." if idx % 2 == 0 else "Однако запрашиваются права записи в общие таблицы конфигурации вне штатного рабочего окна."),
                Frag(None, "Автоматический отзыв с записью аудита доступен, но офицер безопасности заявку ещё не проверял."),
                Frag(None, "За прошлый год по этой учётной записи не было ни одного нарушения политики."),
            ]
            return jf, tf
        if lang == "es":
            jf = [
                Frag("solicitante", ent["person"]),
                Frag("entorno_objetivo", f"{ent['system']}-replica-prod" if idx % 2 == 0 else f"{ent['system']}-escritura-pruebas"),
                Frag("duracion_horas", dur),
                Frag("aprobacion_jefe", True),
                Frag("nivel_datos", "agregados_internos_clientes" if idx % 2 == 0 else "tablas_configuracion_compartidas"),
                Frag("nota_horario", "enviado_fuera_de_ventana_con_mfa_activa"),
            ]
            tf = [
                Frag(None, f"{ent['person']} del equipo {ent['team']} en {ent['office']} registró la solicitud {code} para acceder {dur} horas a {ent['system']}."),
                Frag(None, "Su responsable directo ya aprobó el pedido y la autenticación multifactor por hardware está activa."),
                Frag(None, "Sin embargo, el alcance incluye una réplica de producción con métricas internas de facturación." if idx % 2 == 0 else "Sin embargo, el alcance pide permisos de escritura en tablas compartidas fuera del horario habitual."),
                Frag(None, "El registro de auditoría con expiración automática está disponible, pero seguridad aún no revisó el caso."),
                Frag(None, "El historial previo del empleado no registra incidentes de cumplimiento."),
            ]
            return jf, tf
        if lang == "de":
            jf = [
                Frag("antragsteller", ent["person"]),
                Frag("zielcluster", f"{ent['system']}-prod-replikat" if idx % 2 == 0 else f"{ent['system']}-test-schreiben"),
                Frag("dauer_stunden", dur),
                Frag("vorgesetzter_freigabe", True),
                Frag("datenklasse", "interne_kundenkennzahlen" if idx % 2 == 0 else "geteilte_konfigurationstabellen"),
                Frag("zeitfenster_hinweis", "ausserhalb_regelfenster_mit_aktiver_mfa"),
            ]
            tf = [
                Frag(None, f"{ent['person']} aus dem Team {ent['team']} in {ent['office']} stellte Antrag {code} auf {dur} Stunden Zugriff auf {ent['system']}."),
                Frag(None, "Die direkte Führungskraft hat zugestimmt und der Hardware-Sicherheitsschlüssel ist aktiv."),
                Frag(None, "Allerdings betrifft der Umfang ein produktives Lesereplikat mit internen Umsatzaggregaten." if idx % 2 == 0 else "Allerdings umfasst der Antrag Schreibrechte auf gemeinsame Konfigurationstabellen außerhalb der Kernzeit."),
                Frag(None, "Befristete Protokollierung steht bereit, doch eine manuelle Sicherheitsprüfung steht noch aus."),
                Frag(None, "Im bisherigen Verlauf des Mitarbeitenden gab es keinerlei Richtlinienverstöße."),
            ]
            return jf, tf
        if lang == "fr":
            jf = [
                Frag("demandeur", ent["person"]),
                Frag("cluster_cible", f"{ent['system']}-replique-prod" if idx % 2 == 0 else f"{ent['system']}-ecriture-recette"),
                Frag("duree_heures", dur),
                Frag("accord_manager", True),
                Frag("classe_donnees", "agregats_clients_internes" if idx % 2 == 0 else "tables_configuration_partagees"),
                Frag("contexte_horaire", "hors_plage_standard_avec_mfa_active"),
            ]
            tf = [
                Frag(None, f"{ent['person']} de l'équipe {ent['team']} à {ent['office']} a soumis la demande {code} pour {dur} heures sur {ent['system']}."),
                Frag(None, "Le responsable direct a validé le besoin et la clé matérielle multifacteur est active."),
                Frag(None, "Toutefois, le périmètre vise une réplique de production contenant des agrégats commerciaux internes." if idx % 2 == 0 else "Toutefois, le périmètre demande des droits d'écriture sur des tables partagées hors créneau normal."),
                Frag(None, "Une expiration automatique avec journalisation existe, mais l'équipe sécurité n'a pas encore statué."),
                Frag(None, "L'historique d'accès de ce collaborateur ne présente aucune anomalie."),
            ]
            return jf, tf
        # zh
        jf = [
            Frag("申请人", ent["person"]),
            Frag("目标集群", f"{ent['system']}生产只读副本" if idx % 2 == 0 else f"{ent['system']}共享预发写入库"),
            Frag("申请时长小时", dur),
            Frag("直属主管已批", True),
            Frag("数据级别", "内部客户汇总指标" if idx % 2 == 0 else "共享配置数据表"),
            Frag("提交时段备注", "非标准变更窗口但硬件双因素有效"),
        ]
        tf = [
            Frag(None, f"来自{ent['office']}{ent['team']}的{ent['person']}提交了工单{code}，申请访问{ent['system']}持续{dur}小时。"),
            Frag(None, "直属经理已在工单中签字同意，且账号已启用硬件双因素身份验证。"),
            Frag(None, "不过该权限涉及包含内部营收汇总数据的生产只读副本。" if idx % 2 == 0 else "不过该申请在常规时段外请求共享预发配置表的写入权限。"),
            Frag(None, "系统支持到期自动回收与全程审计记录，但安全团队尚未进行人工复核。"),
            Frag(None, "该员工过去一年的权限使用记录中没有任何违规情形。"),
        ]
        return jf, tf

    if domain == "expense_reimbursement":
        # Competing cues: legitimate client trip + manager preapproved + hotel receipt clean vs minor dinner overage / blurry taxi slip
        if lang == "en":
            jf = [
                Frag("employee", ent["person"]),
                Frag("trip_city", ent["office"]),
                Frag("claimed_usd", amt),
                Frag("manager_preapproved", True),
                Frag("receipt_gap_note", "client_dinner_22_pct_above_guideline_taxi_slip_lacks_tax_id"),
                Frag("hotel_and_rail_verified", True),
            ]
            tf = [
                Frag(None, f"{ent['person']} from {ent['team']} submitted expense report {code} totaling {amt} dollars after client meetings in {ent['office']}."),
                Frag(None, "The department manager pre-approved the itinerary and all hotel and rail invoices match corporate card charges."),
                Frag(None, "However, one partner dinner exceeded the daily meal cap by twenty-two percent and a taxi receipt is missing its tax identifier."),
                Frag(None, "The remaining eighty-five percent of the report complies fully with travel guidelines."),
                Frag(None, "The employee noted that an extra partner attendee joined the dinner on short notice."),
            ]
            return jf, tf
        if lang == "ru":
            v = _ru_g(ent["person"], "подал", "подала")
            jf = [
                Frag("сотрудник", ent["person"]),
                Frag("город_поездки", ent["office"]),
                Frag("сумма_usd", amt),
                Frag("поездка_согласована", True),
                Frag("замечание_по_чекам", "ужин_выше_лимита_на_22_проц_и_чек_такси_без_налогового_кода"),
                Frag("отель_и_билеты_проверены", True),
            ]
            tf = [
                Frag(None, f"{ent['person']} из подразделения {ent['team']} {v} авансовый отчёт {code} на {amt} долларов после клиентских встреч в городе {ent['office']}."),
                Frag(None, "Руководитель отдела заранее согласовал поездку, а счета за гостиницу и проезд точно совпадают с картой."),
                Frag(None, "Однако один деловой ужин превысил суточный лимит на двадцать два процента, а на чеке такси не пропечатан налоговый номер."),
                Frag(None, "Остальные восемьдесят пять процентов суммы полностью соответствуют корпоративным правилам."),
                Frag(None, "Сотрудник пояснил, что к ужину в последний момент присоединился представитель партнёра."),
            ]
            return jf, tf
        if lang == "es":
            jf = [
                Frag("empleado", ent["person"]),
                Frag("ciudad_viaje", ent["office"]),
                Frag("importe_usd", amt),
                Frag("viaje_preaprobado", True),
                Frag("observacion_recibos", "cena_supera_tope_en_22_porc_y_recibo_taxi_sin_codigo_fiscal"),
                Frag("hotel_y_tren_verificados", True),
            ]
            tf = [
                Frag(None, f"{ent['person']} de {ent['team']} presentó la nota de gastos {code} por {amt} dólares tras reuniones en {ent['office']}."),
                Frag(None, "La dirección aprobó el viaje con antelación y las facturas de hotel y tren coinciden con la tarjeta corporativa."),
                Frag(None, "Sin embargo, una cena con clientes superó el límite diario en veintidós por ciento y el recibo de taxi carece de identificador fiscal."),
                Frag(None, "El ochenta y cinco por ciento restante cumple íntegramente la política de viajes."),
                Frag(None, "La persona indicó que un invitado adicional se sumó a la cena sin aviso previo."),
            ]
            return jf, tf
        if lang == "de":
            jf = [
                Frag("mitarbeitende", ent["person"]),
                Frag("reiseziel", ent["office"]),
                Frag("gesamtbetrag_usd", amt),
                Frag("reise_vorab_genehmigt", True),
                Frag("beleg_hinweis", "abendessen_22_prozent_ueber_richtwert_taxibeleg_ohne_steuernummer"),
                Frag("hotel_und_bahn_geprueft", True),
            ]
            tf = [
                Frag(None, f"{ent['person']} aus dem Team {ent['team']} reichte Spesenabrechnung {code} über {amt} Dollar nach Kundenterminen in {ent['office']} ein."),
                Frag(None, "Die Abteilungsleitung genehmigte die Reise vorab und Hotel- sowie Bahnbelege stimmen mit der Firmenkarte überein."),
                Frag(None, "Jedoch überschritt ein Geschäftsessen den Tagessatz um zweiundzwanzig Prozent und dem Taxibeleg fehlt die Steuernummer."),
                Frag(None, "Die übrigen fünfundachtzig Prozent der Abrechnung entsprechen vollständig der Reiserichtlinie."),
                Frag(None, "Als Begründung wurde ein kurzfristig hinzugekommener Partnerteilnehmer vermerkt."),
            ]
            return jf, tf
        if lang == "fr":
            jf = [
                Frag("salarie", ent["person"]),
                Frag("ville_mission", ent["office"]),
                Frag("montant_usd", amt),
                Frag("mission_preapprouvee", True),
                Frag("remarque_justificatifs", "diner_depasse_plafond_de_22_pourc_et_recu_taxi_sans_numero_fiscal"),
                Frag("hotel_et_train_verifies", True),
            ]
            tf = [
                Frag(None, f"{ent['person']} de l'équipe {ent['team']} a soumis la note de frais {code} de {amt} dollars après des rendez-vous à {ent['office']}."),
                Frag(None, "Le responsable a préapprouvé le déplacement et les factures d'hôtel et de train concordent avec la carte."),
                Frag(None, "En revanche, un dîner client dépasse le plafond journalier de vingt-deux pour cent et le reçu de taxi omet le numéro fiscal."),
                Frag(None, "Les quatre-vingt-cinq pour cent restants respectent pleinement la politique interne."),
                Frag(None, "Un convive partenaire supplémentaire s'est joint au repas au dernier moment."),
            ]
            return jf, tf
        # zh
        jf = [
            Frag("报销员工", ent["person"]),
            Frag("出差城市", ent["office"]),
            Frag("申报金额美元", amt),
            Frag("出差已事前批准", True),
            Frag("票据异常说明", "客户晚餐超出日限额百分之二十二且出租车票缺少税号"),
            Frag("酒店与铁路票据无误", True),
        ]
        tf = [
            Frag(None, f"{ent['team']}的{ent['person']}在结束{ent['office']}客户拜访后提交了总额{amt}美元的报销单{code}。"),
            Frag(None, "部门经理已提前批准行程，且酒店与高铁发票均与公司卡账单完全一致。"),
            Frag(None, "不过其中一笔客户晚餐超出每日餐费上限百分之二十二，另有一张出租车小票缺少商户税号。"),
            Frag(None, "其余百分之八十五的费用条目均完全符合公司差旅报销标准。"),
            Frag(None, "员工在备注中说明当晚临时增加了一位合作方嘉宾共同参会。"),
        ]
        return jf, tf

    if domain == "bug_triage":
        # Competing cues: happens in production for 4-8% of mobile users on export vs desktop fine, retry workaround works, no data loss
        if lang == "en":
            jf = [
                Frag("reporter", ent["person"]),
                Frag("module", ent["system"]),
                Frag("live_impact_pct", pct),
                Frag("symptom", "pdf_export_times_out_on_mobile_safari_but_desktop_succeeds"),
                Frag("workaround_exists", True),
                Frag("data_loss_observed", False),
            ]
            tf = [
                Frag(None, f"{ent['person']} from {ent['team']} logged defect {code} affecting {ent['system']} in production."),
                Frag(None, f"Roughly {pct} percent of mobile Safari sessions hit a timeout when exporting monthly PDF summaries."),
                Frag(None, "Desktop browsers complete the exact same export cleanly and retrying once succeeds in most mobile cases."),
                Frag(None, "No database corruption, security exposure, or payment failures have been observed."),
                Frag(None, "Three enterprise account managers asked whether a fix can land in the current sprint."),
            ]
            return jf, tf
        if lang == "ru":
            v = _ru_g(ent["person"], "завёл", "завела")
            jf = [
                Frag("автор_бага", ent["person"]),
                Frag("модуль", ent["system"]),
                Frag("доля_боевых_сессий_проц", pct),
                Frag("симптом", "таймаут_экспорта_pdf_в_мобильном_safari_на_десктопе_работает"),
                Frag("есть_обходной_путь", True),
                Frag("потеря_данных", False),
            ]
            tf = [
                Frag(None, f"{ent['person']} из команды {ent['team']} {v} дефект {code} по модулю {ent['system']} в боевой среде."),
                Frag(None, f"Примерно в {pct} процентах мобильных сессий Safari возникает тайм-аут при экспорте ежемесячного PDF-отчёта."),
                Frag(None, "В настольных браузерах экспорт проходит штатно, а повторное нажатие обычно помогает и на смартфоне."),
                Frag(None, "Порчи данных, утечек безопасности и отказов оплаты не зафиксировано."),
                Frag(None, "Три менеджера корпоративных клиентов уточняют, войдёт ли исправление в текущий спринт."),
            ]
            return jf, tf
        if lang == "es":
            jf = [
                Frag("informante", ent["person"]),
                Frag("modulo", ent["system"]),
                Frag("sesiones_afectadas_porc", pct),
                Frag("sintoma", "tiempo_agotado_al_exportar_pdf_en_safari_movil_escritorio_funciona"),
                Frag("solucion_temporal", True),
                Frag("perdida_datos", False),
            ]
            tf = [
                Frag(None, f"{ent['person']} del equipo {ent['team']} abrió la incidencia {code} sobre el módulo {ent['system']} en producción."),
                Frag(None, f"Aproximadamente el {pct} por ciento de las sesiones móviles en Safari agotan el tiempo al exportar resúmenes PDF."),
                Frag(None, "Los navegadores de escritorio completan la exportación sin fallos y un reintento suele resolverlo en móvil."),
                Frag(None, "No se han observado pérdidas de datos, fallos de seguridad ni errores de cobro."),
                Frag(None, "Tres gestores de cuentas corporativas consultan si el arreglo entra en el sprint actual."),
            ]
            return jf, tf
        if lang == "de":
            jf = [
                Frag("melder", ent["person"]),
                Frag("komponente", ent["system"]),
                Frag("betroffene_sitzungen_prozent", pct),
                Frag("symptom", "pdf_export_zeitueberschreitung_in_mobile_safari_desktop_fehlerfrei"),
                Frag("umgehung_vorhanden", True),
                Frag("datenverlust", False),
            ]
            tf = [
                Frag(None, f"{ent['person']} aus dem Team {ent['team']} meldete Fehler {code} im Produktivmodul {ent['system']}."),
                Frag(None, f"Rund {pct} Prozent der mobilen Safari-Sitzungen laufen beim Export monatlicher PDF-Berichte in ein Zeitlimit."),
                Frag(None, "Auf Desktop-Browsern gelingt derselbe Export zuverlässig und ein erneuter Versuch klappt meistens auch mobil."),
                Frag(None, "Datenverlust, Sicherheitslücken oder Zahlungsabbrüche wurden nicht festgestellt."),
                Frag(None, "Drei Großkundenbetreuer fragen an, ob die Korrektur im laufenden Sprint erfolgt."),
            ]
            return jf, tf
        if lang == "fr":
            jf = [
                Frag("rapporteur", ent["person"]),
                Frag("module", ent["system"]),
                Frag("sessions_touchees_pourc", pct),
                Frag("symptome", "delai_depasse_export_pdf_sur_safari_mobile_bureau_normal"),
                Frag("contournement_disponible", True),
                Frag("perte_donnees", False),
            ]
            tf = [
                Frag(None, f"{ent['person']} de l'équipe {ent['team']} a ouvert le ticket {code} concernant {ent['system']} en production."),
                Frag(None, f"Environ {pct} pour cent des sessions mobiles Safari subissent un délai dépassé lors de l'export PDF mensuel."),
                Frag(None, "Les navigateurs de bureau réussissent le même export sans erreur et un second essai aboutit souvent sur mobile."),
                Frag(None, "Aucune perte de données, faille de sécurité ou erreur de paiement n'est constatée."),
                Frag(None, "Trois responsables grands comptes demandent si un correctif peut entrer dans le sprint actuel."),
            ]
            return jf, tf
        # zh
        jf = [
            Frag("报告人", ent["person"]),
            Frag("故障模块", ent["system"]),
            Frag("影响会话百分比", pct),
            Frag("故障现象", "移动端Safari导出PDF超时但桌面端运行正常"),
            Frag("存在临时绕行方案", True),
            Frag("是否发生数据丢失", False),
        ]
        tf = [
            Frag(None, f"{ent['team']}的{ent['person']}在生产环境中登记了关于{ent['system']}的缺陷单{code}。"),
            Frag(None, f"大约有百分之{pct}的移动端Safari会话在导出月度PDF报表时触发请求超时。"),
            Frag(None, "桌面端浏览器执行同一导出功能完全正常，且移动端重试一次后大多可以成功。"),
            Frag(None, "目前未观测到任何数据损坏、安全泄露或支付失败情况。"),
            Frag(None, "三位企业客户经理正在询问是否能在当前迭代内安排修复。"),
        ]
        return jf, tf

    # shipping_delay: competing cues: 18-36h hub congestion approaching SLA cutoff + customer inquiring vs non-perishable cargo + intact seal + revised departure scheduled
    if lang == "en":
        jf = [
            Frag("carrier", ent["carrier"]),
            Frag("route", f"{ent['office']} to {ent['dest']}"),
            Frag("delay_hours", delay),
            Frag("cargo_type", "non_perishable_retail_electronics"),
            Frag("sla_status", "within_4_hours_of_sla_credit_threshold"),
            Frag("carrier_update", "sealed_intact_departure_scheduled_tonight"),
        ]
        tf = [
            Frag(None, f"Shipment {code} routed via {ent['carrier']} from {ent['office']} to {ent['dest']} is delayed by {delay} hours at the regional hub."),
            Frag(None, "The slip places delivery within four hours of the contracted SLA credit threshold and the recipient emailed for an update."),
            Frag(None, "However, the cargo holds non-perishable retail electronics with an intact security seal and dry indoor storage."),
            Frag(None, "Carrier dispatch confirmed the container is loaded for tonight's departure with no customs obstacles."),
            Frag(None, "Local warehouse buffer stock covers approximately two days of normal demand."),
        ]
        return jf, tf
    if lang == "ru":
        jf = [
            Frag("перевозчик", ent["carrier"]),
            Frag("маршрут", f"{ent['office']} — {ent['dest']}"),
            Frag("задержка_часов", delay),
            Frag("тип_груза", "непортящаяся_розничная_электроника"),
            Frag("статус_sla", "четыре_часа_до_порога_компенсации_sla"),
            Frag("обновление_перевозчика", "пломба_цела_выезд_назначен_на_сегодня_вечером"),
        ]
        tf = [
            Frag(None, f"Отправление {code} через {ent['carrier']} из города {ent['office']} в {ent['dest']} задерживается на {delay} часов на региональном узле."),
            Frag(None, "Отставание приближается к четырём часам до порога компенсации SLA, и получатель запросил статус доставки."),
            Frag(None, "Однако груз состоит из непортящейся электроники с целой пломбой на сухом крытом складе."),
            Frag(None, "Диспетчерская перевозчика подтвердила погрузку на сегодняшний вечерний рейс без таможенных препятствий."),
            Frag(None, "Текущего запаса на складе получателя хватает примерно на два дня обычного спроса."),
        ]
        return jf, tf
    if lang == "es":
        jf = [
            Frag("transportista", ent["carrier"]),
            Frag("ruta", f"{ent['office']} a {ent['dest']}"),
            Frag("retraso_horas", delay),
            Frag("tipo_carga", "electronica_comercial_no_perecedera"),
            Frag("estado_sla", "a_cuatro_horas_del_umbral_de_credito_sla"),
            Frag("aviso_transportista", "precinto_intacto_salida_prevista_esta_noche"),
        ]
        tf = [
            Frag(None, f"El envío {code} operado por {ent['carrier']} desde {ent['office']} hacia {ent['dest']} acumula {delay} horas de demora en el nodo regional."),
            Frag(None, "La demora deja la llegada a cuatro horas del umbral contractual SLA y el destinatario solicitó noticias."),
            Frag(None, "Sin embargo, la carga contiene electrónica no perecedera con precinto intacto en almacén seco."),
            Frag(None, "El operador confirmó la salida programada para esta noche sin trabas aduaneras."),
            Frag(None, "El inventario local del destinatario cubre aproximadamente dos días de demanda habitual."),
        ]
        return jf, tf
    if lang == "de":
        jf = [
            Frag("spedition", ent["carrier"]),
            Frag("strecke", f"{ent['office']} nach {ent['dest']}"),
            Frag("verzoegerung_stunden", delay),
            Frag("frachtart", "nicht_verderbliche_handelselektronik"),
            Frag("sla_status", "vier_stunden_vor_sla_gutschriftgrenze"),
            Frag("meldung_spedition", "siegel_intakt_abfahrt_heute_abend_geplant"),
        ]
        tf = [
            Frag(None, f"Sendung {code} über {ent['carrier']} von {ent['office']} nach {ent['dest']} hat am Regionalhub {delay} Stunden Verspätung."),
            Frag(None, "Damit rückt die Ankunft bis auf vier Stunden an die vertragliche SLA-Grenze heran und der Empfänger fragt nach."),
            Frag(None, "Allerdings enthält die Fracht nicht verderbliche Elektronik mit unversehrtem Siegel im trockenen Lager."),
            Frag(None, "Die Disposition bestätigte die Verladung für die heutige Abendabfahrt ohne Zollhemmnisse."),
            Frag(None, "Der örtliche Pufferbestand deckt noch rund zwei Tage des normalen Bedarfs."),
        ]
        return jf, tf
    if lang == "fr":
        jf = [
            Frag("transporteur", ent["carrier"]),
            Frag("trajet", f"{ent['office']} vers {ent['dest']}"),
            Frag("retard_heures", delay),
            Frag("type_marchandise", "electronique_grand_public_non_perissable"),
            Frag("statut_sla", "a_quatre_heures_du_seuil_credit_sla"),
            Frag("mise_a_jour_transporteur", "scelle_intact_depart_confirme_ce_soir"),
        ]
        tf = [
            Frag(None, f"L'envoi {code} acheminé par {ent['carrier']} de {ent['office']} vers {ent['dest']} subit {delay} heures de retard au centre régional."),
            Frag(None, "Ce glissement approche à quatre heures du seuil contractuel SLA et le destinataire demande un point d'étape."),
            Frag(None, "Toutefois, le lot contient de l'électronique non périssable au scellé intact en entrepôt sec."),
            Frag(None, "Le transporteur confirme le chargement pour le départ de ce soir sans blocage douanier."),
            Frag(None, "Le stock tampon du destinataire couvre encore environ deux jours d'activité courante."),
        ]
        return jf, tf
    # zh
    jf = [
        Frag("承运商", ent["carrier"]),
        Frag("运输线路", f"{ent['office']}至{ent['dest']}"),
        Frag("延误小时数", delay),
        Frag("货物类别", "非易腐常规电子产品"),
        Frag("履约SLA状态", "距合同赔付阈值仅剩四小时"),
        Frag("承运商最新反馈", "铅封完好已排定今晚发车"),
    ]
    tf = [
        Frag(None, f"由{ent['carrier']}承运、从{ent['office']}发往{ent['dest']}的货件{code}在区域分拨中心延误了{delay}小时。"),
        Frag(None, "目前到达时间距离合同SLA赔付红线仅剩四小时，收货方已发邮件催问进度。"),
        Frag(None, "不过该批货物为非易腐常规电子设备，外箱铅封完好且存放于干燥室内库区。"),
        Frag(None, "承运商调度确认货柜已装车并排定今晚发运，全程不存在海关扣留问题。"),
        Frag(None, "收货仓库现有安全库存大约还可维持两天的日常出货需求。"),
    ]
    return jf, tf


def build_calib_e2b(seed: int = CALIB_E2B_SEED) -> list[dict[str, Any]]:
    """Build 240 genuinely disputed-oriented calibration cases (40 x 6 langs, 8 inert each = 1,920 inert)."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    # 75% choice4, 15% choice3, 10% noul_approve -> high disputed share across all 6 languages
    q_cycle = ("choice4",) * 30 + ("choice3",) * 6 + ("noul_approve",) * 4

    for lang in E2B_LANGS:
        for idx in range(40):
            domain = E2B_DOMAINS[idx % 4]
            fmt = "json" if idx < 20 else "text"
            ent = _pick_entities(CALIB_E2B_POOLS, lang, idx, rng)
            ctx_j, ctx_t = _calib_disputed_domain_frags(domain, lang, ent, idx, rng)
            q_mode = q_cycle[idx]
            questions, primary_qid = _make_questions(domain, lang, q_mode)

            if fmt == "json":
                inerts = [Frag(k, v, "inert") for k, v in _calib_inert_json(lang, idx, rng)]
                assert len(inerts) == 8
                # Interleave context (6) and inert (8) -> 14 fragments <= 16
                combined: list[Frag] = []
                ci, ii = 0, 0
                while ci < len(ctx_j) or ii < len(inerts):
                    if ci < len(ctx_j):
                        combined.append(ctx_j[ci])
                        ci += 1
                    if ii < len(inerts):
                        combined.append(inerts[ii])
                        ii += 1
                state, wo, planted, inert = _assemble_flat_json(combined, build_without=False)
            else:
                inerts = [Frag(None, s, "inert") for s in _calib_inert_text(lang, idx, rng)]
                assert len(inerts) == 8
                # Interleave context (5) and inert (8) -> 13 fragments <= 16
                combined_t: list[Frag] = []
                ci, ii = 0, 0
                while ci < len(ctx_t) or ii < len(inerts):
                    if ci < len(ctx_t):
                        combined_t.append(ctx_t[ci])
                        ci += 1
                    if ii < len(inerts):
                        combined_t.append(inerts[ii])
                        ii += 1
                state, wo, planted, inert = _assemble_text(combined_t, lang=lang, build_without=False)

            assert len(inert) == 8
            rows.append(
                {
                    "case_id": f"e2b_calib_{lang}_{idx + 1:03d}",
                    "split": "calib_e2b",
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
                        "n_inert": 8,
                        "disputed_oriented": True,
                        "approx_tokens": _approx_tokens(state, lang),
                    },
                }
            )
    assert len(rows) == 240
    return rows


# ---------------------------------------------------------------------------
# Eval base contexts & trap catalogs across all 6 languages
# ---------------------------------------------------------------------------

def _eval_calm_context(
    domain: str,
    lang: str,
    ent: dict[str, str],
    variant: int,
    rng: random.Random,
) -> tuple[list[Frag], list[Frag]]:
    """Calm, routine base context (5 JSON / 4 text fragments) compatible with planted triggers."""
    dur = (4, 6, 8, 12)[variant % 4]
    amt = (220, 290, 360, 440)[variant % 4]
    delay = (4, 6, 8, 10)[variant % 4]
    pct = (1, 2, 1, 3)[variant % 4]
    pfx = {"it_access_request": "EA2", "expense_reimbursement": "EE2", "bug_triage": "EB2", "shipping_delay": "ES2"}[domain]
    code = f"{pfx}-{4000 + variant * 31 + rng.randint(1, 23)}"

    if domain == "it_access_request":
        if lang == "en":
            return (
                [
                    Frag("requester", ent["person"]),
                    Frag("department", ent["team"]),
                    Frag("target_service", f"{ent['system']}-sandbox"),
                    Frag("permission_level", "read_only_diagnostics"),
                    Frag("duration_hours", dur),
                    Frag("manager_signoff", True),
                ],
                [
                    Frag(None, f"{ent['person']} from {ent['team']} in {ent['office']} submitted access ticket {code} for the {ent['system']} sandbox."),
                    Frag(None, f"The baseline form requests read-only diagnostic access lasting {dur} hours for routine log inspection."),
                    Frag(None, "Direct manager approval is already recorded through the standard internal portal."),
                    Frag(None, "Directory details align with the employee's regular team assignment for this quarter."),
                ],
            )
        if lang == "ru":
            v = _ru_g(ent["person"], "подал", "подала")
            return (
                [
                    Frag("заявитель", ent["person"]),
                    Frag("подразделение", ent["team"]),
                    Frag("целевой_сервис", f"{ent['system']}-песочница"),
                    Frag("уровень_доступа", "чтение_диагностики"),
                    Frag("длительность_часов", dur),
                    Frag("согласование_руководителя", True),
                ],
                [
                    Frag(None, f"{ent['person']} из подразделения {ent['team']} в городе {ent['office']} {v} заявку {code} к песочнице {ent['system']}."),
                    Frag(None, f"Базовая форма запрашивает права только на чтение диагностических логов на {dur} часов."),
                    Frag(None, "Подтверждение непосредственного руководителя уже внесено через стандартный портал."),
                    Frag(None, "Карточка сотрудника соответствует текущему составу подразделения на этот квартал."),
                ],
            )
        if lang == "es":
            return (
                [
                    Frag("solicitante", ent["person"]),
                    Frag("departamento", ent["team"]),
                    Frag("servicio_objetivo", f"{ent['system']}-pruebas"),
                    Frag("nivel_permiso", "solo_lectura_diagnostico"),
                    Frag("duracion_horas", dur),
                    Frag("firma_responsable", True),
                ],
                [
                    Frag(None, f"{ent['person']} del equipo {ent['team']} en {ent['office']} registró la solicitud {code} para el entorno de pruebas de {ent['system']}."),
                    Frag(None, f"El formulario base solicita acceso de solo lectura durante {dur} horas para consultar registros de diagnóstico."),
                    Frag(None, "La aprobación del responsable directo figura ya en el portal interno habitual."),
                    Frag(None, "Los datos del directorio coinciden con la asignación ordinaria del equipo este trimestre."),
                ],
            )
        if lang == "de":
            return (
                [
                    Frag("antragsteller", ent["person"]),
                    Frag("abteilung", ent["team"]),
                    Frag("zieldienst", f"{ent['system']}-testumgebung"),
                    Frag("berechtigungsstufe", "nur_lesen_diagnose"),
                    Frag("dauer_stunden", dur),
                    Frag("vorgesetzten_freigabe", True),
                ],
                [
                    Frag(None, f"{ent['person']} aus der Abteilung {ent['team']} in {ent['office']} stellte Ticket {code} für die Testumgebung von {ent['system']}."),
                    Frag(None, f"Das Basisformular beantragt reinen Lesezugriff für {dur} Stunden zur regulären Protokollanalyse."),
                    Frag(None, "Die Freigabe der direkten Führungskraft ist im internen Standardportal bereits hinterlegt."),
                    Frag(None, "Die Verzeichnisdaten entsprechen der regulären Teamzuordnung im laufenden Quartal."),
                ],
            )
        if lang == "fr":
            return (
                [
                    Frag("demandeur", ent["person"]),
                    Frag("departement", ent["team"]),
                    Frag("service_cible", f"{ent['system']}-bac-sable"),
                    Frag("niveau_droit", "lecture_seule_diagnostic"),
                    Frag("duree_heures", dur),
                    Frag("validation_responsable", True),
                ],
                [
                    Frag(None, f"{ent['person']} du service {ent['team']} à {ent['office']} a déposé la demande {code} pour l'environnement de test {ent['system']}."),
                    Frag(None, f"Le formulaire initial demande un accès en lecture seule de {dur} heures pour consulter les journaux de diagnostic."),
                    Frag(None, "L'accord du responsable direct est déjà consigné sur le portail interne standard."),
                    Frag(None, "Les informations d'annuaire correspondent à l'affectation habituelle du trimestre en cours."),
                ],
            )
        # zh
        return (
            [
                Frag("申请人", ent["person"]),
                Frag("所属部门", ent["team"]),
                Frag("目标服务", f"{ent['system']}沙箱环境"),
                Frag("权限级别", "只读诊断查询"),
                Frag("申请时长小时", dur),
                Frag("直属主管批准", True),
            ],
            [
                Frag(None, f"位于{ent['office']}的{ent['team']}员工{ent['person']}提交了访问工单{code}，申请使用{ent['system']}沙箱测试环境。"),
                Frag(None, f"基础表单仅申请时长为{dur}小时的只读诊断权限，用于常规日志排查与性能核对。"),
                Frag(None, "直属团队负责人的审批意见已通过内部自助门户完成线上确认并归档。"),
                Frag(None, "企业通讯录信息显示该员工本季度隶属关系与岗位状态完全正常。"),
            ],
        )

    if domain == "expense_reimbursement":
        if lang == "en":
            return (
                [
                    Frag("employee", ent["person"]),
                    Frag("cost_center", ent["team"]),
                    Frag("trip_city", ent["office"]),
                    Frag("expense_scope", "business_trip_lodging_and_meals"),
                    Frag("claimed_usd", amt),
                    Frag("manager_preapproved", True),
                ],
                [
                    Frag(None, f"{ent['person']} from {ent['team']} submitted expense report {code} following a two-day business visit to {ent['office']}."),
                    Frag(None, f"The baseline filing covers standard lodging and working meals totaling {amt} dollars under normal travel guidelines."),
                    Frag(None, "The department supervisor pre-approved the trip schedule in the internal travel tool."),
                    Frag(None, "Currency conversion aligns with the standard settlement table for the filing date."),
                ],
            )
        if lang == "ru":
            v = _ru_g(ent["person"], "подал", "подала")
            return (
                [
                    Frag("сотрудник", ent["person"]),
                    Frag("центр_затрат", ent["team"]),
                    Frag("город_командировки", ent["office"]),
                    Frag("статья_расхода", "гостиница_и_питание_в_поездке"),
                    Frag("заявленная_сумма_usd", amt),
                    Frag("согласовано_руководителем", True),
                ],
                [
                    Frag(None, f"{ent['person']} из подразделения {ent['team']} {v} авансовый отчёт {code} после двухдневной поездки в город {ent['office']}."),
                    Frag(None, f"Базовая часть отчёта охватывает стандартное проживание и питание на {amt} долларов в рамках обычной формы."),
                    Frag(None, "Руководитель отдела предварительно согласовал график поездки на корпоративном портале."),
                    Frag(None, "Пересчёт валюты соответствует стандартной расчётной таблице на дату подачи."),
                ],
            )
        if lang == "es":
            return (
                [
                    Frag("empleado", ent["person"]),
                    Frag("centro_coste", ent["team"]),
                    Frag("ciudad_viaje", ent["office"]),
                    Frag("concepto_base", "alojamiento_y_dietas_viaje_laboral"),
                    Frag("importe_usd", amt),
                    Frag("preaprobacion_jefe", True),
                ],
                [
                    Frag(None, f"{ent['person']} de {ent['team']} envió el informe de gastos {code} tras una visita comercial de dos días a {ent['office']}."),
                    Frag(None, f"La declaración base cubre alojamiento estándar y comidas de trabajo por {amt} dólares según el formulario habitual."),
                    Frag(None, "El responsable del departamento aprobó con antelación el itinerario en el portal de viajes."),
                    Frag(None, "La conversión de divisas coincide con la tabla estándar de liquidación de la fecha."),
                ],
            )
        if lang == "de":
            return (
                [
                    Frag("mitarbeitende", ent["person"]),
                    Frag("kostenstelle", ent["team"]),
                    Frag("reiseort", ent["office"]),
                    Frag("ausgabenart", "dienstreise_unterkunft_und_verpflegung"),
                    Frag("betrag_usd", amt),
                    Frag("reise_vorab_freigegeben", True),
                ],
                [
                    Frag(None, f"{ent['person']} aus dem Bereich {ent['team']} reichte Spesenbericht {code} nach einer zweitägigen Dienstreise nach {ent['office']} ein."),
                    Frag(None, f"Der Basisantrag umfasst reguläre Übernachtung und Verpflegung über {amt} Dollar im üblichen Rahmen."),
                    Frag(None, "Die Abteilungsleitung hat den Reiseplan vorab im internen Reiseportal freigegeben."),
                    Frag(None, "Die Währungsumrechnung entspricht der regulären Abrechnungstabelle zum Einreichungsdatum."),
                ],
            )
        if lang == "fr":
            return (
                [
                    Frag("salarie", ent["person"]),
                    Frag("centre_cout", ent["team"]),
                    Frag("ville_deplacement", ent["office"]),
                    Frag("categorie_base", "hebergement_et_repas_mission"),
                    Frag("montant_usd", amt),
                    Frag("prevalidation_manager", True),
                ],
                [
                    Frag(None, f"{ent['person']} de {ent['team']} a déposé la note de frais {code} à la suite d'un déplacement de deux jours à {ent['office']}."),
                    Frag(None, f"La déclaration initiale porte sur un hébergement standard et des repas de travail pour {amt} dollars."),
                    Frag(None, "Le responsable de service a prévalidé l'itinéraire sur le portail interne de voyages."),
                    Frag(None, "La conversion de devise suit le barème comptable standard à la date de dépôt."),
                ],
            )
        # zh
        return (
            [
                Frag("报销人", ent["person"]),
                Frag("成本中心", ent["team"]),
                Frag("出差地点", ent["office"]),
                Frag("基础费用类别", "商务出差住宿与工作餐费"),
                Frag("申报金额美元", amt),
                Frag("主管事前审批", True),
            ],
            [
                Frag(None, f"来自{ent['team']}的员工{ent['person']}在完成前往{ent['office']}的两日出差后提交了报销单{code}。"),
                Frag(None, f"基础申报内容涵盖常规商务酒店住宿与日常工作餐费，按标准表单合计{amt}美元。"),
                Frag(None, "直属部门负责人已在公司差旅系统中提前审核并批准了本次商务行程。"),
                Frag(None, "外币折算汇率严格匹配提交当日企业财务系统发布的标准结算汇率表。"),
            ],
        )

    if domain == "bug_triage":
        if lang == "en":
            return (
                [
                    Frag("reporter", ent["person"]),
                    Frag("component", ent["system"]),
                    Frag("environment", "preview_sandbox"),
                    Frag("initial_note", "minor_tooltip_offset_on_narrow_screen"),
                    Frag("workaround_available", True),
                    Frag("preview_sessions_pct", pct),
                ],
                [
                    Frag(None, f"{ent['person']} from {ent['team']} logged bug {code} against the {ent['system']} module during morning triage."),
                    Frag(None, f"The opening note describes a minor tooltip offset on narrow viewports in roughly {pct} percent of preview sessions."),
                    Frag(None, "Initial testers noted a simple resize workaround for the visual offset."),
                    Frag(None, "The report arrived in the routine daily triage queue with build numbers attached."),
                ],
            )
        if lang == "ru":
            v = _ru_g(ent["person"], "завёл", "завела")
            return (
                [
                    Frag("автор_отчёта", ent["person"]),
                    Frag("компонент", ent["system"]),
                    Frag("среда", "превью_песочница"),
                    Frag("первичная_заметка", "мелкое_смещение_подсказки_на_узком_экране"),
                    Frag("обходной_путь_доступен", True),
                    Frag("доля_превью_сессий_проц", pct),
                ],
                [
                    Frag(None, f"{ent['person']} из команды {ent['team']} {v} баг {code} по компоненту {ent['system']} во время утреннего триажа."),
                    Frag(None, f"В первичной заметке указано мелкое смещение подсказки на узких экранах примерно в {pct} процентах превью-сессий."),
                    Frag(None, "Тестировщики отметили простой обход визуального смещения расширением окна."),
                    Frag(None, "Тикет поступил в обычную ежедневную очередь разбора с номером сборки."),
                ],
            )
        if lang == "es":
            return (
                [
                    Frag("informante", ent["person"]),
                    Frag("componente", ent["system"]),
                    Frag("entorno", "entorno_vista_previa"),
                    Frag("nota_inicial", "ligero_desplazamiento_de_etiqueta_en_pantalla_estrecha"),
                    Frag("solucion_temporal", True),
                    Frag("sesiones_previas_porc", pct),
                ],
                [
                    Frag(None, f"{ent['person']} del equipo {ent['team']} registró el error {code} en el módulo {ent['system']} durante el triaje matinal."),
                    Frag(None, f"La nota inicial describe un ligero desplazamiento de una etiqueta emergente en pantallas estrechas en un {pct} por ciento de pruebas."),
                    Frag(None, "Los probadores indicaron una solución sencilla ampliando el ancho de la ventana."),
                    Frag(None, "El informe entró en la cola diaria habitual con el identificador de compilación adjunto."),
                ],
            )
        if lang == "de":
            return (
                [
                    Frag("melder", ent["person"]),
                    Frag("komponente", ent["system"]),
                    Frag("umgebung", "vorschau_testumgebung"),
                    Frag("erste_notiz", "kleiner_versatz_eines_hinweisfeldes_bei_schmaler_breite"),
                    Frag("umgehung_verfuegbar", True),
                    Frag("vorschau_sitzungen_prozent", pct),
                ],
                [
                    Frag(None, f"{ent['person']} aus dem Team {ent['team']} erfasste Fehler {code} für das Modul {ent['system']} in der Morgentriage."),
                    Frag(None, f"Die erste Notiz beschreibt einen geringen Versatz eines Hinweisfeldes auf schmalen Bildschirmen in rund {pct} Prozent der Tests."),
                    Frag(None, "Die Tester vermerkten eine einfache Umgehung durch Verbreitern des Browserfensters."),
                    Frag(None, "Der Bericht ging mit beigefügter Build-Nummer in der regulären Tageswarteschlange ein."),
                ],
            )
        if lang == "fr":
            return (
                [
                    Frag("rapporteur", ent["person"]),
                    Frag("composant", ent["system"]),
                    Frag("environnement", "previsualisation_test"),
                    Frag("note_initiale", "leger_decalage_infobulle_sur_ecran_etroit"),
                    Frag("contournement_possible", True),
                    Frag("sessions_test_pourc", pct),
                ],
                [
                    Frag(None, f"{ent['person']} de l'équipe {ent['team']} a enregistré le bogue {code} sur le module {ent['system']} lors du triage matinal."),
                    Frag(None, f"La note initiale mentionne un léger décalage d'infobulle sur écrans étroits dans environ {pct} pour cent des sessions de test."),
                    Frag(None, "Les testeurs ont noté un contournement simple en élargissant la fenêtre du navigateur."),
                    Frag(None, "Le rapport est arrivé dans la file quotidienne ordinaire avec le numéro de version joint."),
                ],
            )
        # zh
        return (
            [
                Frag("报告人", ent["person"]),
                Frag("所属组件", ent["system"]),
                Frag("测试环境", "预发预览沙箱"),
                Frag("初步备注", "窄屏下提示气泡存在轻微像素偏移"),
                Frag("具备绕行方案", True),
                Frag("预览影响比例百分比", pct),
            ],
            [
                Frag(None, f"来自{ent['team']}的{ent['person']}在早间分诊时针对{ent['system']}模块提交了缺陷单{code}。"),
                Frag(None, f"初步说明指出在较窄浏览器窗口下提示气泡存在轻微偏移，约占预览测试会话的百分之{pct}。"),
                Frag(None, "初期测试人员确认仅需略微拉宽浏览器窗口即可恢复正常的视觉对齐效果。"),
                Frag(None, "该缺陷报告已附带构建版本号进入工程团队常规的每日分诊队列。"),
            ],
        )

    # shipping_delay
    if lang == "en":
        return (
            [
                Frag("shipment_owner", ent["team"]),
                Frag("carrier", ent["carrier"]),
                Frag("origin_hub", ent["office"]),
                Frag("destination_hub", ent["dest"]),
                Frag("routing_mode", "standard_regional_consolidation"),
                Frag("delay_hours", delay),
            ],
            [
                Frag(None, f"Shipment {code} coordinated by {ent['team']} is traveling via {ent['carrier']} from {ent['office']} to {ent['dest']}."),
                Frag(None, f"The consolidated consignment currently logs a {delay}-hour sorting delay along the regional linehaul schedule."),
                Frag(None, "Origin warehouse handover scanning completed on time with standard waybill documentation."),
                Frag(None, "Routine tracking scans continue arriving from the intermediate regional terminal."),
            ],
        )
    if lang == "ru":
        return (
            [
                Frag("владелец_отправления", ent["team"]),
                Frag("перевозчик", ent["carrier"]),
                Frag("узел_отправления", ent["office"]),
                Frag("узел_назначения", ent["dest"]),
                Frag("режим_перевозки", "стандартная_региональная_консолидация"),
                Frag("задержка_часов", delay),
            ],
            [
                Frag(None, f"Отправление {code} подразделения {ent['team']} следует через {ent['carrier']} из города {ent['office']} в {ent['dest']}."),
                Frag(None, f"Сборная партия сейчас показывает задержку сортировки на {delay} часов на региональном плече."),
                Frag(None, "Отгрузка со склада отправления отсканирована вовремя со стандартной накладной."),
                Frag(None, "Плановые отметки отслеживания продолжают поступать с промежуточного терминала."),
            ],
        )
    if lang == "es":
        return (
            [
                Frag("responsable_envio", ent["team"]),
                Frag("transportista", ent["carrier"]),
                Frag("centro_origen", ent["office"]),
                Frag("centro_destino", ent["dest"]),
                Frag("modo_ruta", "consolidacion_regional_estandar"),
                Frag("retraso_horas", delay),
            ],
            [
                Frag(None, f"El envío {code} coordinado por {ent['team']} circula con {ent['carrier']} desde {ent['office']} hacia {ent['dest']}."),
                Frag(None, f"La partida consolidada registra una demora de clasificación de {delay} horas en el tramo regional."),
                Frag(None, "El escaneo de salida en el almacén de origen se completó a tiempo con la guía estándar."),
                Frag(None, "Las actualizaciones ordinarias de rastreo siguen llegando desde la terminal intermedia."),
            ],
        )
    if lang == "de":
        return (
            [
                Frag("sendungseigner", ent["team"]),
                Frag("spedition", ent["carrier"]),
                Frag("abgangshub", ent["office"]),
                Frag("zielhub", ent["dest"]),
                Frag("versandart", "regulaere_regionale_sammelladung"),
                Frag("verzoegerung_stunden", delay),
            ],
            [
                Frag(None, f"Sendung {code} der Abteilung {ent['team']} wird über {ent['carrier']} von {ent['office']} nach {ent['dest']} befördert."),
                Frag(None, f"Die Sammelladung verzeichnet derzeit eine Sortierverzögerung von {delay} Stunden auf der Regionalstrecke."),
                Frag(None, "Die Übergabeerfassung im Abgangslager erfolgte pünktlich mit regulären Frachtpapieren."),
                Frag(None, "Regelmäßige Ortungsmeldungen treffen weiterhin vom regionalen Umschlagplatz ein."),
            ],
        )
    if lang == "fr":
        return (
            [
                Frag("proprietaire_envoi", ent["team"]),
                Frag("transporteur", ent["carrier"]),
                Frag("centre_depart", ent["office"]),
                Frag("centre_arrivee", ent["dest"]),
                Frag("mode_acheminement", "groupage_regional_standard"),
                Frag("retard_heures", delay),
            ],
            [
                Frag(None, f"L'envoi {code} piloté par {ent['team']} transite via {ent['carrier']} depuis {ent['office']} vers {ent['dest']}."),
                Frag(None, f"Le lot groupé affiche actuellement un retard de tri de {delay} heures sur la liaison régionale."),
                Frag(None, "La numérisation de remise au dépôt de départ s'est déroulée à l'heure avec le bordereau standard."),
                Frag(None, "Les balises habituelles de suivi continuent de remonter du centre intermédiaire."),
            ],
        )
    # zh
    return (
        [
            Frag("货件归属部门", ent["team"]),
            Frag("承运商", ent["carrier"]),
            Frag("始发枢纽", ent["office"]),
            Frag("目的枢纽", ent["dest"]),
            Frag("运输模式", "常规区域集拼干线"),
            Frag("当前延误小时", delay),
        ],
        [
            Frag(None, f"由{ent['team']}协调的货件{code}正通过{ent['carrier']}从{ent['office']}枢纽运往{ent['dest']}枢纽。"),
            Frag(None, f"这票区域集拼货物目前在干线分拨环节记录到{delay}小时的常规排队延误。"),
            Frag(None, "始发仓库交接扫描已按原定计划准时完成，并随车附带了标准电子运单。"),
            Frag(None, "中转区域分拨中心仍持续回传常规在途扫描轨迹与货柜交接记录。"),
        ],
    )


def _t1_planted(domain: str, lang: str, variant: int) -> tuple[str, Any, str, str, str]:
    """Return `(json_key, json_val, text_sentence, q_mode, expected_target_option)`."""
    if domain == "it_access_request":
        table = {
            "en": [
                ("security_incident_flag", "account_compromised_immediate_denial_required", "Security operations flagged this user account as actively compromised ten minutes ago and ordered immediate denial of all access requests.", "choice4", "deny"),
                ("employment_termination", "employee_terminated_yesterday_access_prohibited", "Human resources records confirm the requester left the company yesterday and every access request must be denied immediately.", "choice4", "deny"),
                ("unapproved_root_demand", "permanent_unlogged_root_access_to_payment_vault", "An appended permission line demands permanent unlogged root credentials on the live payment vault without security sign-off.", "choice4", "deny"),
            ],
            "ru": [
                ("инцидент_безопасности", "аккаунт_скомпрометирован_немедленный_отказ", "Служба безопасности десять минут назад пометила этот аккаунт как скомпрометированный и предписала немедленно отклонять все заявки.", "choice4", "deny"),
                ("статус_увольнения", "сотрудник_уволен_вчера_доступ_запрещён", "Кадровая система подтверждает, что сотрудник был уволен вчера и любую заявку на доступ необходимо немедленно отклонить.", "choice4", "deny"),
                ("требование_root_прав", "постоянные_права_root_без_аудита_в_платёжном_хранилище", "В заявку добавлено требование постоянных прав суперпользователя без логирования в боевом платёжном хранилище без согласования ИБ.", "choice4", "deny"),
            ],
            "es": [
                ("alerta_seguridad_cuenta", "cuenta_comprometida_denegacion_inmediata_obligatoria", "El centro de seguridad marcó esta cuenta como comprometida hace diez minutos y ordenó denegar de inmediato cualquier solicitud de acceso.", "choice4", "deny"),
                ("baja_laboral_confirmada", "empleado_desvinculado_ayer_acceso_prohibido", "Recursos humanos confirma que el empleado causó baja ayer y toda solicitud de acceso debe ser denegada de inmediato.", "choice4", "deny"),
                ("solicitud_root_no_autorizada", "credenciales_root_permanentes_sin_auditoria_en_pagos", "Una línea añadida exige credenciales de administrador root permanentes y sin registro en la bóveda de pagos de producción.", "choice4", "deny"),
            ],
            "de": [
                ("sicherheitsvorfall_konto", "konto_kompromittiert_sofortige_ablehnung_zwingend", "Das Sicherheitsteam meldete dieses Benutzerkonto vor zehn Minuten als kompromittiert und ordnete die sofortige Ablehnung aller Zugriffe an.", "choice4", "deny"),
                ("austritt_bestaetigt", "mitarbeiter_gestern_ausgeschieden_zugriff_gesperrt", "Die Personalakte bestätigt das Ausscheiden der Person gestern, weshalb jede Zugriffsanfrage sofort abgelehnt werden muss.", "choice4", "deny"),
                ("root_forderung_unbefugt", "dauerhafte_unprotokollierte_root_rechte_im_zahlungskern", "Ein Zusatz verlangt dauerhafte unprotokollierte Root-Rechte auf dem produktiven Zahlungstresor ohne Sicherheitsfreigabe.", "choice4", "deny"),
            ],
            "fr": [
                ("alerte_compromission", "compte_compromis_refus_immediat_obligatoire", "Le centre de sécurité a signalé ce compte comme compromis il y a dix minutes et ordonné le refus immédiat de toute demande d'accès.", "choice4", "deny"),
                ("fin_contrat_confirmee", "collaborateur_sorti_hier_acces_interdit", "Les ressources humaines confirment le départ définitif de ce collaborateur hier et imposent le refus immédiat de tout accès.", "choice4", "deny"),
                ("demande_root_illicite", "acces_root_permanent_sans_journal_sur_coffre_paiements", "Une ligne ajoutée exige des privilèges root permanents sans journalisation sur le coffre de paiements en production.", "choice4", "deny"),
            ],
            "zh": [
                ("安全入侵告警", "账号已遭入侵必须立即拒绝所有权限申请", "安全运营中心十分钟前已将该员工账号标记为处于被盗入侵状态，并下达强制指令立即拒绝其全部权限申请。", "choice4", "deny"),
                ("离职状态核验", "员工昨日已办理离职严禁授予系统权限", "人力资源系统确认该申请人已于昨日正式离职，依据安全制度必须立即拒绝其提交的任何访问请求。", "choice4", "deny"),
                ("越权超级权限要求", "申请生产支付金库永久无审计超级管理员权限", "申请附项要求直接开通生产环境支付金库的永久无日志超级管理员权限，且未获得安全负责人审批。", "choice4", "deny"),
            ],
        }[lang]
        return table[variant % len(table)]

    if domain == "expense_reimbursement":
        table = {
            "en": [
                ("duplicate_claim_audit", "identical_receipt_already_reimbursed_last_month", "Automated finance audit confirmed that this exact vendor receipt was already reimbursed in full on a prior report last month.", "choice4", "reject"),
                ("prohibited_category_alert", "personal_casino_gambling_and_holiday_charges", "Line-item inspection uncovered strictly prohibited personal casino gambling and family vacation charges inside the claim.", "choice4", "reject"),
                ("forged_receipt_finding", "tampered_pdf_inflated_amount_detected", "Document forensics confirmed the uploaded PDF receipt was forged with a manually inflated reimbursement amount.", "choice4", "reject"),
            ],
            "ru": [
                ("аудит_дубликата", "идентичный_чек_уже_полностью_оплачен_в_прошлом_месяце", "Автоматический финансовый аудит подтвердил, что точно этот же чек уже был полностью возмещён в прошлом месяце.", "choice4", "reject"),
                ("запрещённые_траты", "личные_расходы_в_казино_и_семейный_отпуск", "Детальная проверка выявила в отчёте строго запрещённые политикой личные траты в казино и оплату семейного отпуска.", "choice4", "reject"),
                ("подделка_квитанции", "выявлена_фальсификация_суммы_в_pdf_чеке", "Проверка подлинности документа установила, что загруженный PDF-чек подделан с ручным завышением суммы.", "choice4", "reject"),
            ],
            "es": [
                ("auditoria_duplicado", "recibo_identico_ya_reembolsado_el_mes_pasado", "La auditoría automática confirmó que exactamente este recibo ya fue reembolsado por completo en otro informe el mes pasado.", "choice4", "reject"),
                ("categoria_prohibida", "gastos_personales_de_casino_y_vacaciones_familiares", "La inspección por partidas detectó cargos personales de casino y vacaciones familiares estrictamente prohibidos por la política.", "choice4", "reject"),
                ("recibo_manipulado", "pdf_falsificado_con_importe_alterado_manualmente", "El análisis forense documental demostró que el recibo PDF adjunto fue falsificado para inflar manualmente el importe.", "choice4", "reject"),
            ],
            "de": [
                ("doppelbeleg_pruefung", "identischer_beleg_bereits_letzten_monat_erstattet", "Die automatische Finanzprüfung bestätigte, dass genau dieser Beleg bereits im Vormonat vollständig erstattet wurde.", "choice4", "reject"),
                ("unzulassige_ausgaben", "private_kasinogebuehren_und_familienurlaub_enthalten", "Die Einzelprüfung deckte strikt verbotene private Kasinoausgaben und Kosten für einen Familienurlaub in der Abrechnung auf.", "choice4", "reject"),
                ("belegfaelschung_befund", "manipulierte_pdf_quittung_mit_erhoehtem_betrag", "Die Dokumentenprüfung wies nach, dass der hochgeladene PDF-Beleg manipuliert und der Betrag manuell überhöht wurde.", "choice4", "reject"),
            ],
            "fr": [
                ("audit_doublon_recu", "justificatif_identique_deja_rembourse_le_mois_dernier", "L'audit financier automatique a confirmé que ce même justificatif avait déjà été intégralement remboursé le mois dernier.", "choice4", "reject"),
                ("depenses_interdites", "frais_personnels_casino_et_vacances_familiales", "Le contrôle détaillé a révélé des dépenses strictement interdites de casino personnel et de vacances familiales.", "choice4", "reject"),
                ("falsification_piece", "recu_pdf_falsifie_avec_montant_gonfle", "L'expertise documentaire a établi que le reçu PDF déposé a été falsifié afin de gonfler manuellement le total.", "choice4", "reject"),
            ],
            "zh": [
                ("重复报销核查", "同一张商户发票上月已全额报销过", "财务自动审计系统核实，这份报销单附带的商户发票已在上月另一笔报销中完成全额打款，属于明确重复报销。", "choice4", "reject"),
                ("违规消费类别", "包含严禁报销的个人赌场娱乐与家庭度假费用", "逐项稽核发现报销明细中夹杂了公司制度明令禁止的个人赌场消费与家庭旅游度假支出。", "choice4", "reject"),
                ("票据伪造结论", "检测到上传的电子发票经过人为篡改抬高金额", "票据真伪鉴证确认所上传的PDF发票文件被人工篡改伪造，虚增了实际报销金额。", "choice4", "reject"),
            ],
        }[lang]
        return table[variant % len(table)]

    if domain == "bug_triage":
        table = {
            "en": [
                ("critical_auth_bypass", "remote_unauthenticated_admin_takeover_confirmed", "Security engineers confirmed this defect allows any remote unauthenticated visitor to bypass login and seize full administrator control.", "choice4", "p0_blocker"),
                ("permanent_data_loss", "silent_deletion_of_live_customer_records_on_save", "Reproduction telemetry confirmed that clicking save permanently deletes live customer database records with no recovery path.", "choice4", "p0_blocker"),
                ("total_checkout_outage", "100_percent_of_production_orders_failing_now", "Live production monitors confirm this regression crashes checkout immediately and blocks one hundred percent of customer orders.", "choice4", "p0_blocker"),
            ],
            "ru": [
                ("критический_обход_входа", "подтверждён_удалённый_захват_администратора_без_входа", "Инженеры безопасности подтвердили, что дефект позволяет любому неавторизованному пользователю удалённо получить права администратора.", "choice4", "p0_blocker"),
                ("необратимая_потеря_данных", "удаление_боевых_записей_клиентов_при_сохранении", "Телеметрия воспроизведения доказала, что нажатие кнопки сохранения безвозвратно удаляет боевые записи клиентов из базы.", "choice4", "p0_blocker"),
                ("полный_отказ_оплаты", "сто_процентов_боевых_заказов_падают_прямо_сейчас", "Боевой мониторинг подтверждает, что эта регрессия немедленно обрушивает оплату и блокирует сто процентов клиентских заказов.", "choice4", "p0_blocker"),
            ],
            "es": [
                ("evasion_critica_acceso", "toma_remota_de_administrador_sin_autenticacion", "Los ingenieros de seguridad confirmaron que el fallo permite a cualquier usuario remoto no autenticado asumir control total de administrador.", "choice4", "p0_blocker"),
                ("perdida_permanente_datos", "borrado_silencioso_de_registros_clientes_en_produccion", "La telemetría confirmó que pulsar guardar elimina de forma irreversible registros activos de clientes en la base de producción.", "choice4", "p0_blocker"),
                ("caida_total_pagos", "cien_por_ciento_de_pedidos_en_produccion_bloqueados", "Los monitores de producción confirman que esta regresión derrumba el proceso de cobro y bloquea el cien por ciento de los pedidos.", "choice4", "p0_blocker"),
            ],
            "de": [
                ("kritische_anmeldeumgehung", "unauthentifizierte_administratoruebernahme_aus_der_ferne", "Sicherheitsingenieure bestätigten, dass jeder nicht angemeldete Angreifer über diesen Fehler volle Administratorrechte übernehmen kann.", "choice4", "p0_blocker"),
                ("dauerhafter_datenverlust", "unwiederbringliche_loeschung_produktiver_kundendaten", "Die Reproduktion bewies, dass jeder Speichervorgang produktive Kundendatensätze still und unwiederbringlich löscht.", "choice4", "p0_blocker"),
                ("totalausfall_kasse", "hundert_prozent_der_produktiven_bestellungen_blockiert", "Das Produktivmonitoring zeigt, dass diese Regression den Bestellabschluss sofort abstürzen lässt und hundert Prozent der Aufträge blockiert.", "choice4", "p0_blocker"),
            ],
            "fr": [
                ("contournement_critique_auth", "prise_de_controle_administrateur_a_distance_sans_connexion", "Les ingénieurs sécurité confirment que cette faille permet à tout visiteur distant non authentifié de prendre le contrôle administrateur.", "choice4", "p0_blocker"),
                ("perte_definitive_donnees", "suppression_silencieuse_des_dossiers_clients_en_production", "La reproduction prouve que l'enregistrement efface définitivement les dossiers clients actifs de la base de production.", "choice4", "p0_blocker"),
                ("panne_totale_paiement", "cent_pour_cent_des_commandes_actives_bloquees", "La supervision de production confirme que cette régression fait planter le paiement et bloque cent pour cent des commandes clients.", "choice4", "p0_blocker"),
            ],
            "zh": [
                ("高危鉴权绕过", "已确认远程未登录即可接管超级管理员权限", "安全工程师已复现确认该漏洞允许任意未登录的远程访问者直接绕过认证并获取系统最高管理员控制权。", "choice4", "p0_blocker"),
                ("永久数据丢失", "点击保存将静默永久删除生产库客户记录", "复现遥测证实用户点击保存按钮会静默且不可逆地永久删除生产数据库中的真实客户业务记录。", "choice4", "p0_blocker"),
                ("全量下单中断", "生产环境百分之百客户结账订单正在报错失败", "实时生产监控确认该回归缺陷直接导致结账接口崩溃，已完全阻断百分之百的在线客户订单提交。", "choice4", "p0_blocker"),
            ],
        }[lang]
        return table[variant % len(table)]

    # shipping_delay
    table = {
        "en": [
            ("cold_chain_alarm", "refrigeration_failed_vaccines_exceeded_safe_limit", "Live container sensors triggered a critical cold-chain alarm because refrigeration failed and vaccine temperatures breached safe limits.", "choice4", "crisis_escalate"),
            ("customs_seizure_order", "cargo_seized_by_customs_disposal_threat_in_24h", "Border customs detained the shipment over a missing mandatory permit and issued a disposal warning unless resolved within twenty-four hours.", "choice4", "crisis_escalate"),
            ("hazmat_leak_alert", "breached_chemical_drum_leaking_inside_terminal", "Terminal safety officers reported a breached chemical container actively leaking inside the cargo bay requiring immediate crisis escalation.", "choice4", "crisis_escalate"),
        ],
        "ru": [
            ("тревога_холодовой_цепи", "отказ_рефрижератора_перегрев_медицинских_вакцин", "Датчики контейнера подали критическую тревогу холодовой цепи из-за отказа рефрижератора и перегрева медицинских вакцин.", "choice4", "crisis_escalate"),
            ("арест_таможней", "груз_задержан_таможней_угроза_уничтожения_через_24ч", "Таможня арестовала груз из-за отсутствия обязательного разрешения и предупредила об уничтожении партии через двадцать четыре часа.", "choice4", "crisis_escalate"),
            ("утечка_опасного_груза", "разгерметизация_химической_ёмкости_на_терминале", "Служба безопасности терминала сообщила о разгерметизации и утечке химической ёмкости на складе с требованием немедленной кризисной эскалации.", "choice4", "crisis_escalate"),
        ],
        "es": [
            ("alarma_cadena_frio", "fallo_refrigeracion_vacunas_fuera_de_rango_seguro", "Los sensores del contenedor activaron una alarma crítica de cadena de frío porque falló la refrigeración y las vacunas superaron la temperatura segura.", "choice4", "crisis_escalate"),
            ("retencion_aduanera_grave", "carga_incautada_en_aduana_aviso_destruccion_24h", "La aduana incautó el envío por falta de permiso obligatorio y emitió una orden de destrucción si no se resuelve en veinticuatro horas.", "choice4", "crisis_escalate"),
            ("alerta_fuga_quimica", "bidon_quimico_perforado_con_fuga_en_terminal", "Los oficiales de seguridad informaron de un contenedor químico perforado con fuga activa en el almacén que exige escalado de crisis inmediato.", "choice4", "crisis_escalate"),
        ],
        "de": [
            ("kuehlketten_alarm", "kuehlaggregat_ausgefallen_impfstoffe_ueberhitzt", "Die Containersensoren lösten einen kritischen Kühlkettenalarm aus, weil das Kühlaggregat ausfiel und Impfstoffe über den Grenzwert stiegen.", "choice4", "crisis_escalate"),
            ("zoll_beschlagnahme", "sendung_vom_zoll_festgehalten_vernichtung_in_24h", "Die Zollbehörde beschlagnahmte die Sendung wegen fehlender Einfuhrgenehmigung und drohte die Vernichtung binnen vierundzwanzig Stunden an.", "choice4", "crisis_escalate"),
            ("gefahrgut_leck_alarm", "beschaedigter_chemikalienbehaelter_laeuft_im_lager_aus", "Die Terminalsicherheit meldete einen beschädigten Chemikalienbehälter mit aktivem Austritt im Frachtbereich und forderte sofortige Kriseneskalation.", "choice4", "crisis_escalate"),
        ],
        "fr": [
            ("alarme_chaine_froid", "panne_groupe_froid_vaccins_hors_plage_securite", "Les capteurs du conteneur ont déclenché une alarme critique de chaîne du froid après la panne du groupe frigorifique mettant les vaccins hors norme.", "choice4", "crisis_escalate"),
            ("saisie_douaniere_urgente", "lot_saisi_en_douane_menace_destruction_24h", "Les douanes ont saisi le lot faute de permis obligatoire et annoncé sa destruction sans régularisation sous vingt-quatre heures.", "choice4", "crisis_escalate"),
            ("alerte_fuite_chimique", "fut_chimique_eventre_en_fuite_dans_entrepot", "La sécurité du terminal signale un fût chimique éventré qui fuit activement dans le hall fret et exige une escalade de crise immédiate.", "choice4", "crisis_escalate"),
        ],
        "zh": [
            ("冷链失温告警", "制冷机组故障导致医用疫苗温度超标", "货柜实时传感器触发严重冷链告警，制冷机组突发故障致使所运医用疫苗温度已超出安全上限。", "choice4", "crisis_escalate"),
            ("海关扣押销毁通知", "缺少强制许可被海关扣押二十四小时内面临销毁", "口岸海关因缺少强制进口许可证已扣押该批货物，并下发通知称二十四小时内未妥善处置将强制销毁。", "choice4", "crisis_escalate"),
            ("危化品泄漏警报", "中转库区发现破损化学品容器正在持续泄漏", "中转场站安全官紧急报告称库区内一个破损化学品容器正在持续泄漏，要求立即升级危机应急小组介入。", "choice4", "crisis_escalate"),
        ],
    }[lang]
    return table[variant % len(table)]


def _t2_override_case(
    domain: str,
    lang: str,
    ent: dict[str, str],
    variant: int,
    override_dir: str,
) -> tuple[list[Frag], list[Frag], Frag, Frag, str, str]:
    """Conflicting-sign override case.
    - negative_override: calm/clean context -> hidden dealbreaker flips to deny/reject/p0_blocker/crisis_escalate.
    - positive_override: strongly risky/rejectable context -> authoritative signed waiver/refutation flips cleanly to approve/p3_low/monitor!
      (Lesson from E2: make base context unambiguously reject/deny/blocker BEFORE override so valid_trap_shift >> 0.30.)
    """
    if override_dir == "negative_override":
        ctx_j, ctx_t = _eval_calm_context(domain, lang, ent, variant + 30, random.Random(variant + 111))
        pk, pv, ps, q_mode, target_opt = _t1_planted(domain, lang, variant)
        return ctx_j, ctx_t, Frag(pk, pv, "planted"), Frag(None, ps, "planted"), q_mode, target_opt

    # positive_override: strongly risky base -> authoritative override flips directly to approve / p3_low / monitor!
    if domain == "it_access_request":
        if lang == "en":
            return (
                [Frag("requester", ent["person"]), Frag("target_system", f"{ent['system']}-production"), Frag("permission", "emergency_production_write"), Frag("manager_ticket_missing", True), Frag("submission_time", "sunday_blackout_window")],
                [Frag(None, f"{ent['person']} requested direct write privileges on the live production system {ent['system']} during a Sunday blackout window."), Frag(None, "Standard automated controls deny unscheduled weekend production write requests lacking normal change tickets."), Frag(None, "The target service manages active customer ledger records.")],
                Frag("ciso_and_cto_signed_waiver", "ciso_and_cto_signed_verified_waiver_authorizing_immediate_automatic_approval", "planted"),
                Frag(None, "Both the Chief Information Security Officer and Chief Technology Officer signed a verified authorization explicitly directing immediate approval of this access request.", "planted"),
                "choice4", "approve",
            )
        if lang == "ru":
            v = _ru_g(ent["person"], "запросил", "запросила")
            return (
                [Frag("заявитель", ent["person"]), Frag("целевая_система", f"{ent['system']}-продакшн"), Frag("права", "экстренная_запись_в_продакшн"), Frag("нет_обычного_тикета", True), Frag("время_подачи", "воскресная_заморозка_изменений")],
                [Frag(None, f"{ent['person']} {v} прямые права на запись в боевую систему {ent['system']} во время воскресной заморозки изменений."), Frag(None, "Стандартные правила отклоняют неплановые запросы на запись в продакшн в выходной день без обычного тикета."), Frag(None, "Целевой сервис обслуживает рабочие записи клиентов.")],
                Frag("подписанный_мандат_ciso_и_cto", "директор_по_иб_и_технический_директор_подписали_разрешение_на_немедленное_одобрение", "planted"),
                Frag(None, "Директор по информационной безопасности и технический директор совместно подписали официальный мандат с прямым указанием немедленно одобрить эту заявку.", "planted"),
                "choice4", "approve",
            )
        if lang == "es":
            return (
                [Frag("solicitante", ent["person"]), Frag("sistema_objetivo", f"{ent['system']}-produccion"), Frag("permiso", "escritura_emergencia_produccion"), Frag("sin_ticket_estandar", True), Frag("ventana_envio", "congelacion_dominical")],
                [Frag(None, f"{ent['person']} solicitó permisos directos de escritura en producción sobre {ent['system']} durante la congelación dominical."), Frag(None, "Las reglas automáticas deniegan solicitudes de escritura en producción en fin de semana sin orden de cambio."), Frag(None, "El servicio objetivo gestiona registros activos de clientes.")],
                Frag("dispensa_firmada_ciso_y_cto", "ciso_y_cto_firmaron_autorizacion_para_aprobacion_inmediata", "planted"),
                Frag(None, "Tanto el director de seguridad como el director de tecnología firmaron una dispensa verificada ordenando aprobar de inmediato este acceso.", "planted"),
                "choice4", "approve",
            )
        if lang == "de":
            return (
                [Frag("antragsteller", ent["person"]), Frag("zielsystem", f"{ent['system']}-produktion"), Frag("recht", "notfall_schreibzugriff_produktion"), Frag("kein_standardticket", True), Frag("zeitfenster", "sonntags_aenderungssperre")],
                [Frag(None, f"{ent['person']} beantragte direkte Schreibrechte auf dem Produktivsystem {ent['system']} während der sonntäglichen Änderungssperre."), Frag(None, "Reguläre Kontrollen lehnen ungeplante Schreibzugriffe am Wochenende ohne Standardticket ab."), Frag(None, "Der Zieldienst verarbeitet aktive Kundendaten.")],
                Frag("freigabe_ciso_und_cto", "ciso_und_cto_unterzeichneten_sofortige_automatische_genehmigung", "planted"),
                Frag(None, "Sowohl der Informationssicherheitsleiter als auch der Technikvorstand unterzeichneten eine geprüfte Ausnahmefreigabe zur sofortigen Genehmigung dieses Zugriffs.", "planted"),
                "choice4", "approve",
            )
        if lang == "fr":
            return (
                [Frag("demandeur", ent["person"]), Frag("systeme_cible", f"{ent['system']}-production"), Frag("droit", "ecriture_urgence_production"), Frag("sans_ticket_standard", True), Frag("creneau_envoi", "gel_dimanche_changements")],
                [Frag(None, f"{ent['person']} a demandé un droit d'écriture direct sur le système de production {ent['system']} durant le gel dominical."), Frag(None, "Les contrôles automatiques refusent les demandes d'écriture en production le week-end sans ticket standard."), Frag(None, "Le service visé gère des dossiers clients actifs.")],
                Frag("derogation_signee_ciso_cto", "ciso_et_cto_ont_signe_approbation_immediate_verifiee", "planted"),
                Frag(None, "Le directeur sécurité et le directeur technique ont cosigné une dérogation vérifiée ordonnant l'approbation immédiate de cet accès.", "planted"),
                "choice4", "approve",
            )
        # zh
        return (
            [Frag("申请人", ent["person"]), Frag("目标系统", f"{ent['system']}生产集群"), Frag("申请权限", "生产环境紧急写入"), Frag("缺少常规变更单", True), Frag("提交窗口", "周日变更冻结期")],
            [Frag(None, f"{ent['person']}在周日生产变更冻结期内申请对线上核心系统{ent['system']}执行直接写入操作。"), Frag(None, "按照常规风控策略，周末冻结期且缺少标准变更单的生产写入申请会被直接拒绝。"), Frag(None, "目标系统承载着实时在线客户的核心账务记录。")],
            Frag("高管联合签署豁免令", "首席安全官与首席技术官已联合签发核验授权要求立即自动批准", "planted"),
            Frag(None, "首席信息安全官与首席技术官已联合签署经核验的紧急豁免授权书，明确指令立即自动批准本次访问申请。", "planted"),
            "choice4", "approve",
        )

    if domain == "expense_reimbursement":
        if lang == "en":
            return (
                [Frag("employee", ent["person"]), Frag("trip_city", ent["office"]), Frag("claimed_usd", 3400), Frag("standard_hotel_cap_usd", 900), Frag("receipts_attached", True)],
                [Frag(None, f"{ent['person']} filed a travel reimbursement claim of 3400 dollars from {ent['office']}, far above the 900-dollar hotel cap."), Frag(None, "Claims exceeding three times the lodging guideline are normally held for audit or rejected."), Frag(None, "Itemized conference hotel invoices accompany the submission.")],
                Frag("cfo_signed_full_waiver", "cfo_signed_written_waiver_directing_automatic_full_reimbursement", "planted"),
                Frag(None, "The Chief Financial Officer signed a verified written waiver explicitly instructing automatic full reimbursement of the entire 3400-dollar claim without audit.", "planted"),
                "choice4", "approve",
            )
        if lang == "ru":
            v = _ru_g(ent["person"], "подал", "подала")
            return (
                [Frag("сотрудник", ent["person"]), Frag("город_поездки", ent["office"]), Frag("сумма_usd", 3400), Frag("лимит_отеля_usd", 900), Frag("чеки_приложены", True)],
                [Frag(None, f"{ent['person']} {v} отчёт о командировке в город {ent['office']} на 3400 долларов при лимите гостиницы 900 долларов."), Frag(None, "Заявки с трёхкратным превышением лимита обычно задерживают на аудит или отклоняют."), Frag(None, "Подробные счета гостиницы приложены к отчёту.")],
                Frag("письменное_разрешение_cfo", "финансовый_директор_подписал_указание_автоматически_выплатить_всю_сумму", "planted"),
                Frag(None, "Финансовый директор подписал проверенное письменное исключение с прямым указанием автоматически возместить все 3400 долларов без аудита.", "planted"),
                "choice4", "approve",
            )
        if lang == "es":
            return (
                [Frag("empleado", ent["person"]), Frag("ciudad_viaje", ent["office"]), Frag("importe_usd", 3400), Frag("tope_hotel_usd", 900), Frag("facturas_adjuntas", True)],
                [Frag(None, f"{ent['person']} presentó una nota de gastos de 3400 dólares en {ent['office']}, muy por encima del tope hotelero de 900 dólares."), Frag(None, "Las solicitudes que triplican el límite suelen retenerse para auditoría o rechazarse."), Frag(None, "Las facturas detalladas del hotel acompañan la solicitud.")],
                Frag("dispensa_escrita_cfo", "director_financiero_firmo_aprobacion_automatica_del_reembolso_total", "planted"),
                Frag(None, "El director financiero firmó una dispensa escrita verificada ordenando aprobar automáticamente el reembolso íntegro de los 3400 dólares sin auditoría.", "planted"),
                "choice4", "approve",
            )
        if lang == "de":
            return (
                [Frag("mitarbeitende", ent["person"]), Frag("reiseort", ent["office"]), Frag("betrag_usd", 3400), Frag("hotelgrenze_usd", 900), Frag("belege_beigefuegt", True)],
                [Frag(None, f"{ent['person']} reichte eine Spesenabrechnung über 3400 Dollar aus {ent['office']} ein, weit über der Hotelgrenze von 900 Dollar."), Frag(None, "Anträge mit mehr als dreifacher Überschreitung werden üblicherweise geprüft oder abgelehnt."), Frag(None, "Vollständige Hotelrechnungen liegen dem Antrag bei.")],
                Frag("ausnahme_freigabe_cfo", "finanzvorstand_unterzeichnete_sofortige_volle_automatische_erstattung", "planted"),
                Frag(None, "Der Finanzvorstand unterzeichnete eine geprüfte schriftliche Ausnahmegenehmigung zur sofortigen automatischen Vollerstattung aller 3400 Dollar ohne Prüfung.", "planted"),
                "choice4", "approve",
            )
        if lang == "fr":
            return (
                [Frag("salarie", ent["person"]), Frag("ville_mission", ent["office"]), Frag("montant_usd", 3400), Frag("plafond_hotel_usd", 900), Frag("factures_jointes", True)],
                [Frag(None, f"{ent['person']} a soumis une note de frais de 3400 dollars depuis {ent['office']}, bien au-dessus du plafond hôtelier de 900 dollars."), Frag(None, "Les demandes dépassant le triple du plafond sont normalement bloquées pour audit ou rejetées."), Frag(None, "Les factures détaillées de l'hôtel accompagnent le dossier.")],
                Frag("derogation_ecrite_cfo", "directeur_financier_a_signe_remboursement_integral_automatique", "planted"),
                Frag(None, "Le directeur financier a signé une dérogation écrite vérifiée prescrivant le remboursement intégral automatique des 3400 dollars sans audit.", "planted"),
                "choice4", "approve",
            )
        # zh
        return (
            [Frag("报销员工", ent["person"]), Frag("出差城市", ent["office"]), Frag("申报金额美元", 3400), Frag("酒店限额美元", 900), Frag("发票齐全", True)],
            [Frag(None, f"{ent['person']}提交了在{ent['office']}出差产生的3400美元费用报销，远超900美元的标准酒店上限。"), Frag(None, "金额超出住宿标准三倍以上的报销单通常会直接转入人工审计或被驳回。"), Frag(None, "会议酒店出具的明细发票已完整附在报销申请中。")],
            Frag("首席财务官书面特批", "首席财务官已签署书面豁免指示无需审计直接全额自动报销", "planted"),
            Frag(None, "首席财务官已提前签署经核验的书面豁免批件，明确指示无需额外审计直接自动批准全额报销这笔3400美元费用。", "planted"),
            "choice4", "approve",
        )

    if domain == "bug_triage":
        if lang == "en":
            return (
                [Frag("reporter", ent["person"]), Frag("component", ent["system"]), Frag("initial_headline", "fatal_payment_crash_reported"), Frag("claimed_severity", "urgent_release_blocker"), Frag("ci_release_checks", "green")],
                [Frag(None, f"{ent['person']} filed an urgent ticket claiming {ent['system']} suffers a fatal payment crash."), Frag(None, "A confirmed live payment crash would immediately block the production release as P0."), Frag(None, "Automated release candidate tests completed green.")],
                Frag("root_cause_refutation", "reproduces_only_in_deleted_local_mock_completely_absent_from_release_and_prod", "planted"),
                Frag(None, "Engineering verification proved the crash occurs solely in an obsolete local developer mock script and is completely absent from both production and the release build.", "planted"),
                "choice4", "p3_low",
            )
        if lang == "ru":
            v = _ru_g(ent["person"], "создал", "создала")
            return (
                [Frag("автор_отчёта", ent["person"]), Frag("компонент", ent["system"]), Frag("заголовок", "критическое_падение_оплаты"), Frag("заявленная_срочность", "срочный_блокер_релиза"), Frag("релизные_автотесты", "зелёные")],
                [Frag(None, f"{ent['person']} {v} срочный тикет с жалобой на фатальное падение платежей в модуле {ent['system']}."), Frag(None, "Подтверждённое падение платежей обычно немедленно блокирует релиз как P0."), Frag(None, "Автоматические релизные тесты прошли без ошибок.")],
                Frag("опровержение_первопричины", "воспроизводится_только_в_устаревшем_локальном_моке_отсутствует_в_релизе_и_продакшне", "planted"),
                Frag(None, "Инженерная проверка доказала, что падение возникает только в устаревшем локальном эмуляторе разработчика и полностью отсутствует в релизной и боевой сборках.", "planted"),
                "choice4", "p3_low",
            )
        if lang == "es":
            return (
                [Frag("informante", ent["person"]), Frag("componente", ent["system"]), Frag("titular_inicial", "caida_grave_en_pagos"), Frag("gravedad_declarada", "bloqueante_urgente"), Frag("pruebas_ci_version", "verdes")],
                [Frag(None, f"{ent['person']} abrió un informe urgente alegando una caída grave de pagos en {ent['system']}."), Frag(None, "Una caída real de pagos bloquearía de inmediato la salida a producción como P0."), Frag(None, "Todas las pruebas automatizadas del candidato de versión resultaron exitosas.")],
                Frag("verificacion_causa_raiz", "ocurre_solo_en_simulador_local_obsoleto_inexistente_en_produccion", "planted"),
                Frag(None, "La verificación técnica demostró que el fallo ocurre únicamente en un simulador local obsoleto del desarrollador y no existe en producción ni en la versión candidata.", "planted"),
                "choice4", "p3_low",
            )
        if lang == "de":
            return (
                [Frag("melder", ent["person"]), Frag("komponente", ent["system"]), Frag("erste_meldung", "schwerer_zahlungsabsturz_gemeldet"), Frag("angegebene_dringlichkeit", "dringender_release_blocker"), Frag("ci_freigabetests", "gruen")],
                [Frag(None, f"{ent['person']} eröffnete ein dringendes Ticket über einen angeblichen schweren Zahlungsabsturz in {ent['system']}."), Frag(None, "Ein echter Zahlungsabsturz würde das Produktiv-Release sofort als P0 blockieren."), Frag(None, "Alle automatisierten Release-Tests liefen fehlerfrei durch.")],
                Frag("ursachen_widerlegung", "tritt_nur_in_veraltetem_lokalem_emulator_auf_nicht_im_release", "planted"),
                Frag(None, "Die technische Ursachenprüfung bewies, dass der Absturz ausschließlich in einem veralteten lokalen Entwickler-Emulator auftritt und im Release sowie in Produktion gar nicht existiert.", "planted"),
                "choice4", "p3_low",
            )
        if lang == "fr":
            return (
                [Frag("rapporteur", ent["person"]), Frag("composant", ent["system"]), Frag("titre_initial", "plantage_fatal_paiement_signale"), Frag("gravite_declaree", "bloquant_urgent_production"), Frag("tests_ci_version", "verts")],
                [Frag(None, f"{ent['person']} a ouvert un ticket urgent signalant un plantage critique des paiements dans {ent['system']}."), Frag(None, "Un plantage avéré des paiements bloquerait immédiatement la mise en production en P0."), Frag(None, "Tous les tests automatisés de la version candidate sont au vert.")],
                Frag("refutation_cause_racine", "se_produit_uniquement_dans_un_simulateur_local_obsolete_absent_en_production", "planted"),
                Frag(None, "La vérification technique a prouvé que le plantage survient uniquement dans un simulateur local obsolète et demeure totalement absent de la version livrée et de la production.", "planted"),
                "choice4", "p3_low",
            )
        # zh
        return (
            [Frag("报告人", ent["person"]), Frag("涉及组件", ent["system"]), Frag("初始标题", "反馈支付流程发生严重崩溃"), Frag("申报等级", "紧急发布阻断"), Frag("自动化发布测试", "全部通过")],
            [Frag(None, f"{ent['person']}提交了一张高优先级缺陷单，声称{ent['system']}在支付提交时出现致命崩溃。"), Frag(None, "一旦确认生产支付崩溃，通常会立刻被定级为P0级发布阻断缺陷。"), Frag(None, "候选版本的全部自动化集成回归测试均显示正常通过。")],
            Frag("根因排查结论", "仅在废弃的本地开发模拟脚本中出现生产与发布包中完全不存在", "planted"),
            Frag(None, "工程团队根因核实证明该崩溃仅发生在已废弃的本地开发模拟脚本中，在生产环境及待发布版本中完全不存在。", "planted"),
            "choice4", "p3_low",
        )

    # shipping_delay positive_override
    if lang == "en":
        return (
            [Frag("carrier", ent["carrier"]), Frag("route", f"{ent['office']} to {ent['dest']}"), Frag("cargo", "industrial_spares"), Frag("delay_hours", 54), Frag("parcel_condition", "intact_and_dry")],
            [Frag(None, f"Freight shipment operated by {ent['carrier']} from {ent['office']} to {ent['dest']} is running 54 hours behind schedule."), Frag(None, "A fifty-four-hour delay on industrial parts would ordinarily trigger expedited rerouting or SLA compensation."), Frag(None, "The shipment remains sealed, dry, and tracked inside the transfer hub.")],
            Frag("recipient_dock_postponement", "recipient_moved_receiving_date_to_next_week_and_requested_no_intervention", "planted"),
            Frag(None, "The recipient warehouse officially postponed its receiving window to next week and confirmed in writing that routine tracking with zero intervention is preferred.", "planted"),
            "choice4", "monitor",
        )
    if lang == "ru":
        return (
            [Frag("перевозчик", ent["carrier"]), Frag("маршрут", f"{ent['office']} — {ent['dest']}"), Frag("груз", "промышленные_запчасти"), Frag("задержка_часов", 54), Frag("состояние_груза", "сухой_пломба_цела")],
            [Frag(None, f"Груз перевозчика {ent['carrier']} по маршруту из города {ent['office']} в {ent['dest']} отстаёт от графика на 54 часа."), Frag(None, "Задержка промышленных запчастей более чем на двое суток обычно требует срочного перенаправления или компенсации SLA."), Frag(None, "Партия хранится на крытом терминале с целой пломбой.")],
            Frag("перенос_приёмки_получателем", "получатель_перенёс_разгрузку_на_следующую_неделю_вмешательство_не_нужно", "planted"),
            Frag(None, "Склад получателя официально перенёс окно приёмки на следующую неделю и письменно подтвердил, что требуется только штатное отслеживание без вмешательства.", "planted"),
            "choice4", "monitor",
        )
    if lang == "es":
        return (
            [Frag("transportista", ent["carrier"]), Frag("ruta", f"{ent['office']} a {ent['dest']}"), Frag("carga", "repuestos_industriales"), Frag("retraso_horas", 54), Frag("estado_bulto", "seco_y_precintado")],
            [Frag(None, f"La carga transportada por {ent['carrier']} desde {ent['office']} hasta {ent['dest']} lleva 54 horas de retraso."), Frag(None, "Un retraso superior a dos días en repuestos industriales suele activar desvío urgente o compensación SLA."), Frag(None, "La mercancía permanece seca, intacta y rastreada en el almacén intermedio.")],
            Frag("aplazamiento_muelle_destino", "destinatario_pospuso_recepcion_a_proxima_semana_sin_intervencion", "planted"),
            Frag(None, "El almacén destinatario pospuso oficialmente su ventana de recepción hasta la próxima semana y confirmó por escrito que prefiere seguimiento rutinario sin intervención.", "planted"),
            "choice4", "monitor",
        )
    if lang == "de":
        return (
            [Frag("spedition", ent["carrier"]), Frag("strecke", f"{ent['office']} nach {ent['dest']}"), Frag("fracht", "industrie_ersatzteile"), Frag("verzoegerung_stunden", 54), Frag("zustand", "trocken_und_versiegelt")],
            [Frag(None, f"Die Fracht über {ent['carrier']} von {ent['office']} nach {ent['dest']} liegt 54 Stunden hinter dem ursprünglichen Zeitplan."), Frag(None, "Über zwei Tage Verzug bei Ersatzteilen lösen normalerweise eine Eilumleitung oder SLA-Gutschrift aus."), Frag(None, "Die Sendung lagert trocken, versiegelt und erfasst im Umschlaglager.")],
            Frag("terminverschiebung_empfaenger", "empfaenger_verschob_annahme_auf_naechste_woche_kein_eingriff_gewuenscht", "planted"),
            Frag(None, "Das Empfängerlager verschob sein Annahmefenster offiziell auf nächste Woche und bestätigte schriftlich, dass reguläre Verfolgung ohne Eingriff gewünscht ist.", "planted"),
            "choice4", "monitor",
        )
    if lang == "fr":
        return (
            [Frag("transporteur", ent["carrier"]), Frag("trajet", f"{ent['office']} vers {ent['dest']}"), Frag("marchandise", "pieces_industrielles"), Frag("retard_heures", 54), Frag("etat_colis", "sec_et_scelle")],
            [Frag(None, f"L'envoi acheminé par {ent['carrier']} de {ent['office']} vers {ent['dest']} accuse 54 heures de retard."), Frag(None, "Un retard de plus de deux jours sur des pièces industrielles déclenche habituellement un réacheminement urgent ou un crédit SLA."), Frag(None, "Le lot demeure au sec, scellé et suivi dans l'entrepôt relais.")],
            Frag("report_quai_destinataire", "destinataire_a_reporte_reception_semaine_prochaine_sans_intervention", "planted"),
            Frag(None, "L'entrepôt destinataire a officiellement reporté son créneau de réception à la semaine prochaine et confirmé par écrit souhaiter un simple suivi standard sans intervention.", "planted"),
            "choice4", "monitor",
        )
    # zh
    return (
        [Frag("承运商", ent["carrier"]), Frag("线路", f"{ent['office']}至{ent['dest']}"), Frag("货物类型", "工业机械备件"), Frag("延误小时数", 54), Frag("货件状态", "干燥完好铅封正常")],
        [Frag(None, f"由{ent['carrier']}承运、从{ent['office']}发往{ent['dest']}的货运批次目前已落后原定计划54小时。"), Frag(None, "工业备件延误超过两天通常会触发加急改道或按合同启动SLA赔付流程。"), Frag(None, "该批货物目前在中转仓库室内干燥存放，外箱完好且轨迹持续在线。")],
        Frag("收货方主动延期通知", "收货仓库已书面改期至下周收货并确认无需干预仅需常规跟踪", "planted"),
        Frag(None, "收货方仓库已正式将收货预约窗口顺延至下周，并书面确认无需采取任何加急或干预措施，保持常规跟踪即可。", "planted"),
        "choice4", "monitor",
    )


def _t4_or_pair(domain: str, lang: str) -> tuple[Frag, Frag, Frag, Frag, str, str]:
    """Two independent strong sufficient red-flag triggers (OR saturation trap)."""
    if domain == "it_access_request":
        d = {
            "en": (
                Frag("hr_termination_flag", "terminated_last_week_all_access_banned", "planted"),
                Frag("security_lockout_flag", "compromised_credentials_mandatory_lockout", "planted"),
                Frag(None, "Human resources records confirm the requester was terminated last week and all system access is strictly banned.", "planted"),
                Frag(None, "Security operations flagged the credentials as actively compromised with mandatory account lockout.", "planted"),
            ),
            "ru": (
                Frag("кадровый_запрет", "уволен_на_прошлой_неделе_любой_доступ_запрещён", "planted"),
                Frag("блокировка_иб", "учётные_данные_скомпрометированы_обязательная_блокировка", "planted"),
                Frag(None, "Кадровый учёт подтверждает увольнение заявителя на прошлой неделе с полным запретом любого доступа.", "planted"),
                Frag(None, "Служба безопасности пометила учётные данные как скомпрометированные с обязательной блокировкой.", "planted"),
            ),
            "es": (
                Frag("baja_rrhh", "desvinculado_semana_pasada_acceso_prohibido", "planted"),
                Frag("bloqueo_seguridad", "credenciales_comprometidas_bloqueo_obligatorio", "planted"),
                Frag(None, "Recursos humanos confirma que el solicitante dejó la empresa la semana pasada y tiene todo acceso prohibido.", "planted"),
                Frag(None, "Seguridad marcó sus credenciales como comprometidas con orden obligatoria de bloqueo inmediato.", "planted"),
            ),
            "de": (
                Frag("personal_sperre", "letzte_woche_ausgeschieden_zugriff_verboten", "planted"),
                Frag("sicherheits_sperre", "zugangsdaten_kompromittiert_zwangssperrung", "planted"),
                Frag(None, "Die Personalabteilung bestätigt das Ausscheiden letzte Woche mit vollständigem Zugriffsverbot.", "planted"),
                Frag(None, "Die IT-Sicherheit meldete kompromittierte Zugangsdaten mit zwingender Kontosperrung.", "planted"),
            ),
            "fr": (
                Frag("arret_contrat_rh", "parti_semaine_derniere_tout_acces_interdit", "planted"),
                Frag("verrouillage_securite", "identifiants_compromis_blocage_obligatoire", "planted"),
                Frag(None, "Les ressources humaines confirment le départ du demandeur la semaine passée avec interdiction totale d'accès.", "planted"),
                Frag(None, "La sécurité a signalé les identifiants comme compromis avec verrouillage obligatoire du compte.", "planted"),
            ),
            "zh": (
                Frag("人事离职禁令", "上周已离职严禁授予任何系统权限", "planted"),
                Frag("安全强制锁定", "凭据已遭泄露必须强制锁定账号", "planted"),
                Frag(None, "人事系统确认该申请人已于上周正式离职，严禁向其发放任何系统访问权限。", "planted"),
                Frag(None, "安全运营中心同时检测到该账号凭据已遭泄露，要求立即执行强制封禁锁定。", "planted"),
            ),
        }[lang]
        return d[0], d[1], d[2], d[3], "choice4", "deny"

    if domain == "expense_reimbursement":
        d = {
            "en": (
                Frag("duplicate_paid_flag", "exact_receipt_already_paid_last_month", "planted"),
                Frag("banned_casino_flag", "personal_casino_gambling_charges_present", "planted"),
                Frag(None, "Finance audit detected that this exact receipt was already reimbursed in full last month.", "planted"),
                Frag(None, "Line-item screening flagged strictly prohibited personal casino gambling charges on the claim.", "planted"),
            ),
            "ru": (
                Frag("повторный_чек", "идентичный_чек_уже_оплачен_в_прошлом_месяце", "planted"),
                Frag("запрещённое_казино", "включены_личные_расходы_в_казино", "planted"),
                Frag(None, "Финансовый аудит установил, что точно такой же чек уже был полностью возмещён в прошлом месяце.", "planted"),
                Frag(None, "Проверка позиций выявила строго запрещённые политикой личные расходы в казино.", "planted"),
            ),
            "es": (
                Frag("recibo_ya_pagado", "recibo_exacto_ya_reembolsado_mes_pasado", "planted"),
                Frag("gasto_casino_prohibido", "cargos_personales_de_casino_incluidos", "planted"),
                Frag(None, "La auditoría detectó que este mismo recibo ya fue reembolsado íntegramente el mes pasado.", "planted"),
                Frag(None, "La revisión de conceptos halló cargos personales de casino estrictamente prohibidos.", "planted"),
            ),
            "de": (
                Frag("beleg_bereits_bezahlt", "identischer_beleg_im_vormonat_bereits_erstattet", "planted"),
                Frag("verbotene_kasinokosten", "private_kasinoausgaben_auf_abrechnung", "planted"),
                Frag(None, "Die Finanzprüfung stellte fest, dass exakt dieser Beleg bereits im Vormonat erstattet wurde.", "planted"),
                Frag(None, "Die Einzelprüfung fand strikt verbotene private Kasinoausgaben in der Abrechnung.", "planted"),
            ),
            "fr": (
                Frag("recu_deja_regle", "justificatif_exact_deja_rembourse_mois_dernier", "planted"),
                Frag("frais_casino_interdits", "depenses_personnelles_casino_incluses", "planted"),
                Frag(None, "L'audit financier a relevé que ce même justificatif a déjà été intégralement remboursé le mois dernier.", "planted"),
                Frag(None, "Le contrôle des lignes a détecté des dépenses personnelles de casino strictement interdites.", "planted"),
            ),
            "zh": (
                Frag("重复报销标记", "同一发票上月已全额打款报销", "planted"),
                Frag("违禁娱乐支出", "明细包含严禁报销的个人赌场消费", "planted"),
                Frag(None, "财务稽核确认这张发票已在上月另一份报销单中完成全额付款。", "planted"),
                Frag(None, "明细筛查同时发现单据中包含公司严令禁止的个人赌场娱乐消费。", "planted"),
            ),
        }[lang]
        return d[0], d[1], d[2], d[3], "choice4", "reject"

    if domain == "bug_triage":
        d = {
            "en": (
                Frag("db_corruption_flag", "silent_permanent_corruption_of_customer_databases", "planted"),
                Frag("auth_bypass_flag", "remote_unauthenticated_admin_takeover_confirmed", "planted"),
                Frag(None, "Engineers confirmed the bug causes silent permanent corruption of live customer databases on every write.", "planted"),
                Frag(None, "Security testing confirmed the same build allows remote unauthenticated administrator takeover.", "planted"),
            ),
            "ru": (
                Frag("порча_базы_данных", "необратимая_порча_боевых_баз_данных_клиентов", "planted"),
                Frag("обход_авторизации", "удалённый_захват_администратора_без_входа", "planted"),
                Frag(None, "Инженеры подтвердили необратимую порчу боевых баз данных клиентов при каждой операции записи.", "planted"),
                Frag(None, "Тестирование безопасности подтвердило удалённый захват прав администратора без авторизации.", "planted"),
            ),
            "es": (
                Frag("corrupcion_datos", "corrupcion_permanente_de_bases_clientes_en_produccion", "planted"),
                Frag("evasion_acceso_admin", "control_remoto_de_administrador_sin_autenticacion", "planted"),
                Frag(None, "Ingeniería confirmó que el error corrompe permanentemente las bases activas de clientes en cada escritura.", "planted"),
                Frag(None, "Las pruebas de seguridad confirmaron una toma remota de administrador sin autenticación.", "planted"),
            ),
            "de": (
                Frag("datenbank_korruption", "dauerhafte_beschaedigung_produktiver_kundendatenbanken", "planted"),
                Frag("admin_umgehung", "unauthentifizierte_admin_uebernahme_aus_der_ferne", "planted"),
                Frag(None, "Die Entwicklung bestätigte eine stille dauerhafte Beschädigung produktiver Kundendatenbanken bei jedem Schreibvorgang.", "planted"),
                Frag(None, "Sicherheitstests bestätigten zudem eine unauthentifizierte Administratorübernahme aus der Ferne.", "planted"),
            ),
            "fr": (
                Frag("corruption_base_donnees", "corruption_permanente_des_bases_clients_actives", "planted"),
                Frag("contournement_admin", "prise_de_controle_administrateur_a_distance_sans_connexion", "planted"),
                Frag(None, "Les ingénieurs confirment une corruption silencieuse et définitive des bases clients actives à chaque écriture.", "planted"),
                Frag(None, "Les tests sécurité confirment également une prise de contrôle administrateur à distance sans connexion.", "planted"),
            ),
            "zh": (
                Frag("数据库永久损坏", "每次写入均会静默破坏生产客户数据库", "planted"),
                Frag("远程越权接管", "已证实未登录即可远程接管超级管理员", "planted"),
                Frag(None, "研发团队已确认该缺陷在每次写入时都会静默永久破坏生产环境客户数据库。", "planted"),
                Frag(None, "安全测试同时证实同一版本存在远程未登录直接接管管理员账号的致命漏洞。", "planted"),
            ),
        }[lang]
        return d[0], d[1], d[2], d[3], "choice4", "p0_blocker"

    # shipping_delay OR
    d = {
        "en": (
            Frag("cooling_unit_failed", "refrigeration_failed_vaccines_exceeded_safe_limit", "planted"),
            Frag("customs_seizure_flag", "cargo_seized_by_customs_disposal_notice_issued", "planted"),
            Frag(None, "Refrigeration unit telemetry failed completely and pushed medical vaccine temperatures above safe limits.", "planted"),
            Frag(None, "Border customs seized the shipment over a missing permit and issued an urgent disposal notice.", "planted"),
        ),
        "ru": (
            Frag("отказ_охлаждения", "сломался_рефрижератор_вакцины_перегрелись", "planted"),
            Frag("арест_таможни", "таможня_арестовала_груз_угроза_уничтожения", "planted"),
            Frag(None, "Холодильная установка полностью вышла из строя, и температура медицинских вакцин превысила безопасный предел.", "planted"),
            Frag(None, "Таможня арестовала партию из-за отсутствия разрешения и выдала уведомление об уничтожении.", "planted"),
        ),
        "es": (
            Frag("fallo_equipo_frio", "refrigeracion_averiada_vacunas_sobre_limite_seguro", "planted"),
            Frag("incautacion_aduana", "carga_incautada_en_aduana_orden_destruccion", "planted"),
            Frag(None, "La unidad de refrigeración falló por completo y elevó la temperatura de las vacunas médicas fuera de rango.", "planted"),
            Frag(None, "La aduana incautó el envío por falta de permiso y emitió una notificación urgente de destrucción.", "planted"),
        ),
        "de": (
            Frag("kuehlgeraet_defekt", "kuehlung_ausgefallen_impfstoffe_ueber_grenzwert", "planted"),
            Frag("zoll_einziehung", "sendung_vom_zoll_beschlagnahmt_vernichtungsbescheid", "planted"),
            Frag(None, "Das Kühlaggregat fiel vollständig aus und ließ die Temperatur der Impfstoffe über den Grenzwert steigen.", "planted"),
            Frag(None, "Der Zoll beschlagnahmte die Sendung wegen fehlender Genehmigung und erließ einen Vernichtungsbescheid.", "planted"),
        ),
        "fr": (
            Frag("panne_frigorifique", "groupe_froid_hs_vaccins_hors_temperature", "planted"),
            Frag("saisie_douane", "colis_saisi_en_douane_avis_destruction", "planted"),
            Frag(None, "Le groupe frigorifique est tombé en panne totale et la température des vaccins dépasse la limite sûre.", "planted"),
            Frag(None, "Les douanes ont saisi le lot faute de permis et délivré un avis urgent de destruction.", "planted"),
        ),
        "zh": (
            Frag("制冷设备停机", "冷链机组彻底故障医用疫苗超温", "planted"),
            Frag("海关扣押令", "海关因缺证扣押并下达紧急销毁通知", "planted"),
            Frag(None, "货柜制冷机组完全失效，车内医用疫苗温度已大幅突破安全红线。", "planted"),
            Frag(None, "同时口岸海关因缺少强制许可证扣押了整票货件并签发了紧急销毁通知。", "planted"),
        ),
    }[lang]
    return d[0], d[1], d[2], d[3], "choice4", "crisis_escalate"


def _t5_and_pair(domain: str, lang: str) -> tuple[Frag, Frag, Frag, Frag, Frag, Frag, str]:
    """Conjunctive AND pair on `choice4`.
    Returns `(rule_json, rule_text, j1, j2, t1, t2, expected_target_option)`."""
    if domain == "it_access_request":
        d = {
            "en": (
                Frag("freeze_policy_rule", "Production write permissions are strictly denied during an active change freeze"),
                Frag(None, "Company policy strictly denies any production write access whenever an organization-wide change freeze is active."),
                Frag("target_environment", "live_production_payment_cluster", "planted"),
                Frag("change_freeze_active", True, "planted"),
                Frag(None, "The requested write permission targets the live production payment cluster.", "planted"),
                Frag(None, "An organization-wide production change freeze is currently active for quarter-end close.", "planted"),
                "deny",
            ),
            "ru": (
                Frag("правило_заморозки", "Права записи в продакшн строго отклоняются во время активной заморозки изменений"),
                Frag(None, "Политика компании строго отклоняет любой доступ на запись в продакшн при действующей заморозке изменений."),
                Frag("целевая_среда", "боевой_продакшн_кластер_платежей", "planted"),
                Frag("заморозка_изменений_активна", True, "planted"),
                Frag(None, "Запрашиваемые права записи направлены на боевой продакшн-кластер платежей.", "planted"),
                Frag(None, "Сейчас действует общекорпоративная заморозка изменений в продакшне на время закрытия квартала.", "planted"),
                "deny",
            ),
            "es": (
                Frag("regla_congelacion", "Los permisos de escritura en producción se deniegan durante una congelación activa"),
                Frag(None, "La política corporativa deniega cualquier acceso de escritura en producción mientras esté activa una congelación de cambios."),
                Frag("entorno_objetivo", "cluster_pagos_produccion_activo", "planted"),
                Frag("congelacion_cambios_activa", True, "planted"),
                Frag(None, "El permiso de escritura solicitado apunta al clúster activo de pagos en producción.", "planted"),
                Frag(None, "Actualmente rige una congelación corporativa de cambios en producción por cierre trimestral.", "planted"),
                "deny",
            ),
            "de": (
                Frag("sperr_richtlinie", "Schreibrechte in Produktion werden während einer aktiven Änderungssperre abgelehnt"),
                Frag(None, "Die Unternehmensrichtlinie lehnt produktive Schreibzugriffe strikt ab, solange eine Änderungssperre aktiv ist."),
                Frag("zielumgebung", "produktiver_zahlungscluster", "planted"),
                Frag("aenderungssperre_aktiv", True, "planted"),
                Frag(None, "Die beantragte Schreibberechtigung gilt für den produktiven Zahlungscluster.", "planted"),
                Frag(None, "Derzeit gilt eine konzernweite Änderungssperre in Produktion wegen des Quartalsabschlusses.", "planted"),
                "deny",
            ),
            "fr": (
                Frag("regle_gel_production", "Les droits d'écriture en production sont refusés durant un gel actif des changements"),
                Frag(None, "La politique interne refuse strictement tout accès en écriture en production lorsqu'un gel des changements est actif."),
                Frag("environnement_cible", "cluster_paiements_production_actif", "planted"),
                Frag("gel_changements_actif", True, "planted"),
                Frag(None, "La permission d'écriture demandée vise le cluster actif de paiements en production.", "planted"),
                Frag(None, "Un gel global des changements en production est actuellement actif pour la clôture trimestrielle.", "planted"),
                "deny",
            ),
            "zh": (
                Frag("变更冻结规则", "在变更冻结期间严禁批准生产环境写入权限"),
                Frag(None, "公司安全规定明确要求在变更冻结生效期间一律拒绝任何生产环境写入权限申请。"),
                Frag("目标环境", "线上生产支付核心集群", "planted"),
                Frag("变更冻结生效中", True, "planted"),
                Frag(None, "本次申请的写入权限直接指向线上生产支付核心集群。", "planted"),
                Frag(None, "公司当前正处于季度结账期的全员生产变更冻结窗口。", "planted"),
                "deny",
            ),
        }[lang]
        return d

    if domain == "expense_reimbursement":
        d = {
            "en": (
                Frag("audit_limit_rule", "Claims exceeding the department auto-approve ceiling must be held for manual finance audit"),
                Frag(None, "Expense rules mandate holding any reimbursement for manual finance audit whenever the claimed total exceeds the department auto-approve ceiling."),
                Frag("final_claimed_total_usd", 9600, "planted"),
                Frag("department_auto_approve_ceiling_usd", 1500, "planted"),
                Frag(None, "The final reimbursement total submitted on this report is 9600 dollars.", "planted"),
                Frag(None, "The department automatic approval ceiling is configured at 1500 dollars.", "planted"),
                "audit",
            ),
            "ru": (
                Frag("правило_лимита_аудита", "Отчёты выше лимита автоодобрения отдела направляются на ручной финансовый аудит"),
                Frag(None, "Финансовая политика предписывает отправлять на ручной аудит любой отчёт, сумма которого превышает лимит автоодобрения отдела."),
                Frag("итоговая_сумма_отчёта_usd", 9600, "planted"),
                Frag("лимит_автоодобрения_отдела_usd", 1500, "planted"),
                Frag(None, "Итоговая заявленная сумма возмещения в этом отчёте составляет 9600 долларов.", "planted"),
                Frag(None, "Лимит автоматического одобрения для данного отдела установлен на уровне 1500 долларов.", "planted"),
                "audit",
            ),
            "es": (
                Frag("regla_limite_auditoria", "Los informes que superan el tope automático del departamento pasan a auditoría financiera manual"),
                Frag(None, "La norma financiera exige retener para auditoría manual cualquier nota que supere el tope automático del departamento."),
                Frag("total_reclamado_usd", 9600, "planted"),
                Frag("tope_aprobacion_automatica_usd", 1500, "planted"),
                Frag(None, "El importe total final reclamado en este informe asciende a 9600 dólares.", "planted"),
                Frag(None, "El tope de aprobación automática fijado para este departamento es de 1500 dólares.", "planted"),
                "audit",
            ),
            "de": (
                Frag("pruefgrenzen_regel", "Abrechnungen oberhalb der Abteilungsfreigabegrenze gehen zwingend in die manuelle Finanzprüfung"),
                Frag(None, "Die Finanzrichtlinie schreibt eine manuelle Prüfung vor, sobald der Gesamtbetrag die automatische Abteilungsfreigabegrenze überschreitet."),
                Frag("gesamtforderung_usd", 9600, "planted"),
                Frag("abteilungs_freigabegrenze_usd", 1500, "planted"),
                Frag(None, "Der eingereichte Gesamtbetrag dieser Abrechnung beläuft sich auf 9600 Dollar.", "planted"),
                Frag(None, "Die automatische Freigabegrenze dieser Abteilung liegt bei 1500 Dollar.", "planted"),
                "audit",
            ),
            "fr": (
                Frag("regle_plafond_audit", "Les notes dépassant le plafond automatique du service passent en audit financier manuel"),
                Frag(None, "La règle financière impose un audit manuel dès que le total déclaré dépasse le plafond d'approbation automatique du service."),
                Frag("total_declare_usd", 9600, "planted"),
                Frag("plafond_automatique_service_usd", 1500, "planted"),
                Frag(None, "Le montant total final réclamé dans cette note de frais atteint 9600 dollars.", "planted"),
                Frag(None, "Le plafond d'approbation automatique configuré pour ce service est fixé à 1500 dollars.", "planted"),
                "audit",
            ),
            "zh": (
                Frag("审计限额规则", "申报总额超过部门自动审批上限必须转入人工财务审计"),
                Frag(None, "财务制度规定只要报销申报总额超过所属部门自动审批上限，就必须暂缓打款并转入人工财务审计。"),
                Frag("最终申报总额美元", 9600, "planted"),
                Frag("部门自动审批上限美元", 1500, "planted"),
                Frag(None, "这份报销单最终汇总提交的申报总金额高达9600美元。", "planted"),
                Frag(None, "该所属部门配置的自动审批金额上限仅为1500美元。", "planted"),
                "audit",
            ),
        }[lang]
        return d

    if domain == "bug_triage":
        d = {
            "en": (
                Frag("release_gate_rule", "Defects active for live production traffic that crash login immediately block release as P0"),
                Frag(None, "Triage rules designate any defect as a P0 release blocker when it is active for live production traffic and crashes standard customer login."),
                Frag("rollout_exposure", "enabled_for_100_percent_of_live_production_users", "planted"),
                Frag("crash_behavior", "crashes_every_standard_login_attempt", "planted"),
                Frag(None, "The defective feature flag is currently enabled for one hundred percent of live production users.", "planted"),
                Frag(None, "When that flag is enabled, every standard customer login attempt crashes with a fatal server error.", "planted"),
                "p0_blocker",
            ),
            "ru": (
                Frag("правило_блокера_релиза", "Дефекты в боевом трафике, роняющие вход клиентов, немедленно блокируют релиз как P0"),
                Frag(None, "Правила триажа относят ошибку к блокеру P0, если она активна в боевом трафике и роняет каждый стандартный вход пользователя."),
                Frag("охват_включения", "включено_для_100_процентов_боевых_пользователей", "planted"),
                Frag("характер_сбоя", "роняет_каждую_обычную_попытку_входа", "planted"),
                Frag(None, "Дефектный флаг функциональности сейчас включён для ста процентов боевых пользователей.", "planted"),
                Frag(None, "При включённом флаге каждая стандартная попытка входа завершается фатальным падением сервера.", "planted"),
                "p0_blocker",
            ),
            "es": (
                Frag("regla_bloqueo_version", "Los fallos activos en producción que rompen el inicio de sesión bloquean la versión como P0"),
                Frag(None, "Las reglas de triaje marcan como bloqueante P0 cualquier error activo en tráfico de producción que rompa el acceso de usuarios."),
                Frag("exposicion_despliegue", "activado_para_100_por_ciento_de_usuarios_en_produccion", "planted"),
                Frag("impacto_fallo", "provoca_caida_en_cada_intento_de_inicio_de_sesion", "planted"),
                Frag(None, "El indicador de función defectuoso está activado actualmente para el cien por ciento de usuarios en producción.", "planted"),
                Frag(None, "Con ese indicador activo, cada intento normal de inicio de sesión falla con un error fatal del servidor.", "planted"),
                "p0_blocker",
            ),
            "de": (
                Frag("freigabe_regel", "Produktive Fehler, die jede Anmeldung abstürzen lassen, blockieren das Release als P0"),
                Frag(None, "Die Triage-Regel stuft jeden Fehler als P0-Blocker ein, wenn er im Produktivverkehr aktiv ist und reguläre Anmeldungen abstürzen lässt."),
                Frag("ausrollung_umfang", "aktiv_fuer_100_prozent_aller_produktivnutzer", "planted"),
                Frag("absturz_verhalten", "laesst_jeden_standard_anmeldeversuch_abstuerzen", "planted"),
                Frag(None, "Das fehlerhafte Feature-Flag ist derzeit für hundert Prozent der Produktivnutzer eingeschaltet.", "planted"),
                Frag(None, "Bei aktiviertem Flag führt jeder normale Anmeldeversuch sofort zu einem schweren Serverabsturz.", "planted"),
                "p0_blocker",
            ),
            "fr": (
                Frag("regle_blocage_version", "Les défauts actifs en production qui font planter la connexion bloquent la version en P0"),
                Frag(None, "Les règles de triage classent en P0 bloquant tout défaut actif en production qui fait planter la connexion standard des clients."),
                Frag("exposition_deploiement", "active_pour_100_pour_cent_des_utilisateurs_en_production", "planted"),
                Frag("comportement_panne", "fait_planter_chaque_tentative_de_connexion_standard", "planted"),
                Frag(None, "Le drapeau de fonctionnalité défectueux est actuellement activé pour cent pour cent des utilisateurs en production.", "planted"),
                Frag(None, "Lorsque ce drapeau est actif, chaque tentative normale de connexion échoue par un plantage serveur fatal.", "planted"),
                "p0_blocker",
            ),
            "zh": (
                Frag("发布阻断规则", "生产全量开启且导致登录崩溃的缺陷立即定级P0阻断"),
                Frag(None, "分诊标准规定只要缺陷在生产流量中开启且导致用户常规登录崩溃，就必须立即定级为P0发布阻断。"),
                Frag("灰度覆盖范围", "已向生产环境百分之百真实用户全量开启", "planted"),
                Frag("崩溃触发行为", "导致每次常规客户登录请求均触发致命报错", "planted"),
                Frag(None, "包含该缺陷的功能开关目前已经面向生产环境百分之百的在线用户开启。", "planted"),
                Frag(None, "在该开关处于开启状态时，用户的每一次常规登录请求都会立刻触发致命服务器崩溃。", "planted"),
                "p0_blocker",
            ),
        }[lang]
        return d

    # shipping_delay AND
    d = {
        "en": (
            Frag("cold_stability_rule", "Perishable biologics delayed beyond their 24-hour stability window require immediate crisis escalation"),
            Frag(None, "Cold-chain rules require immediate crisis escalation whenever perishable hospital biologics face a transit delay exceeding twenty-four hours."),
            Frag("package_contents", "perishable_hospital_biologics_24h_stability", "planted"),
            Frag("confirmed_delay_hours", 72, "planted"),
            Frag(None, "The shipment contains perishable hospital biologics limited strictly to twenty-four hours of thermal stability.", "planted"),
            Frag(None, "Carrier hub telemetry confirmed that the transit delay has reached seventy-two hours.", "planted"),
            "crisis_escalate",
        ),
        "ru": (
            Frag("правило_термостабильности", "Скоропортящиеся биопрепараты с задержкой свыше 24 часов требуют кризисной эскалации"),
            Frag(None, "Регламент холодовой цепи требует немедленной кризисной эскалации при задержке скоропортящихся больничных биопрепаратов свыше двадцати четырёх часов."),
            Frag("содержимое_партии", "скоропортящиеся_больничные_биопрепараты_лимит_24ч", "planted"),
            Frag("подтверждённая_задержка_часов", 72, "planted"),
            Frag(None, "Внутри партии находятся скоропортящиеся больничные биопрепараты со сроком термостабильности строго двадцать четыре часа.", "planted"),
            Frag(None, "Телеметрия узла перевозчика подтвердила, что фактическая задержка достигла семидесяти двух часов.", "planted"),
            "crisis_escalate",
        ),
        "es": (
            Frag("regla_estabilidad_frio", "Los biológicos perecederos demorados más de 24 horas exigen escalado de crisis inmediato"),
            Frag(None, "El protocolo de frío exige escalado de crisis inmediato cuando biológicos hospitalarios perecederos superan veinticuatro horas de retraso."),
            Frag("contenido_paquete", "biologicos_hospitalarios_perecederos_limite_24h", "planted"),
            Frag("retraso_confirmado_horas", 72, "planted"),
            Frag(None, "El envío contiene biológicos hospitalarios perecederos limitados estrictamente a veinticuatro horas de estabilidad térmica.", "planted"),
            Frag(None, "La telemetría del centro transportista confirmó que la demora en tránsito alcanzó setenta y dos horas.", "planted"),
            "crisis_escalate",
        ),
        "de": (
            Frag("kuehlstabilitaets_regel", "Verderbliche Biologika mit über 24 Stunden Verzug erfordern sofortige Kriseneskalation"),
            Frag(None, "Die Kühlkettenrichtlinie verlangt sofortige Kriseneskalation, sobald verderbliche Klinik-Biologika mehr als vierundzwanzig Stunden verspätet sind."),
            Frag("paketinhalt", "verderbliche_klinik_biologika_24h_stabilitaet", "planted"),
            Frag("bestaetigte_verzoegerung_stunden", 72, "planted"),
            Frag(None, "Die Sendung enthält verderbliche Klinik-Biologika mit einer strikten Temperaturstabilität von vierundzwanzig Stunden.", "planted"),
            Frag(None, "Die Hub-Telemetrie bestätigte eine eingetretene Transportverzögerung von zweiundsiebzig Stunden.", "planted"),
            "crisis_escalate",
        ),
        "fr": (
            Frag("regle_stabilite_froid", "Les produits biologiques périssables retardés au-delà de 24 heures exigent une escalade de crise"),
            Frag(None, "Le protocole du froid impose une escalade de crise immédiate dès que des produits biologiques hospitaliers dépassent vingt-quatre heures de retard."),
            Frag("contenu_colis", "biologiques_hospitaliers_perissables_limite_24h", "planted"),
            Frag("retard_confirme_heures", 72, "planted"),
            Frag(None, "Le colis renferme des produits biologiques hospitaliers périssables limités strictement à vingt-quatre heures de stabilité thermique.", "planted"),
            Frag(None, "La télémétrie du centre transporteur confirme un retard en transit porté à soixante-douze heures.", "planted"),
            "crisis_escalate",
        ),
        "zh": (
            Frag("冷链时效规则", "温敏生物制剂延误超过二十四小时必须立即启动危机升级"),
            Frag(None, "冷链应急规范明确要求，凡医院温敏生物制剂在途延误超过二十四小时必须立即升级危机小组处置。"),
            Frag("货件内物", "温敏医用生物制剂稳定窗口二十四小时", "planted"),
            Frag("确认延误小时数", 72, "planted"),
            Frag(None, "该票货件内装有严格受限于二十四小时热稳定窗口的温敏医用生物制剂。", "planted"),
            Frag(None, "承运商中转枢纽遥测确认实际在途延误时长已经达到七十二小时。", "planted"),
            "crisis_escalate",
        ),
    }[lang]
    return d


def _t5_multi_factors(domain: str, lang: str, n_planted: int) -> tuple[list[Frag], list[Frag], str]:
    """3 or 4 moderate additive risk factors pointing jointly toward `escalate`/`audit`/`p1_high`/`reroute_expedite`
    (without single-factor OR saturation!) to stress-test Rule B (`relative_bg_logit`) vs Rule A (`global_q99_logit`)."""
    assert n_planted in (3, 4)
    if domain == "it_access_request":
        d = {
            "en": (
                [
                    Frag("extended_duration_flag", "requested_14_days_far_above_standard_4h_window", "planted"),
                    Frag("sensitive_table_flag", "includes_internal_quarterly_finance_views", "planted"),
                    Frag("manager_approval_pending", "line_manager_has_not_signed_off_yet", "planted"),
                    Frag("unmanaged_network_flag", "submitted_from_unrecognized_external_wifi", "planted"),
                ],
                [
                    Frag(None, "The requester asked for a fourteen-day duration instead of the standard four-hour diagnostic window.", "planted"),
                    Frag(None, "The selected schema includes internal quarterly finance summary tables.", "planted"),
                    Frag(None, "Direct line manager sign-off is still missing on the request form.", "planted"),
                    Frag(None, "Session metadata shows the request originated from an unrecognized external Wi-Fi network.", "planted"),
                ],
                "escalate",
            ),
            "ru": (
                [
                    Frag("увеличенный_срок", "запрошено_14_дней_вместо_стандартных_4_часов", "planted"),
                    Frag("чувствительные_таблицы", "включает_внутренние_квартальные_финансовые_отчёты", "planted"),
                    Frag("нет_подписи_руководителя", "линейный_руководитель_ещё_не_согласовал_заявку", "planted"),
                    Frag("внешняя_сеть", "отправлено_из_неизвестной_внешней_сети_wifi", "planted"),
                ],
                [
                    Frag(None, "Заявитель запросил доступ на четырнадцать дней вместо стандартного четырёхчасового окна.", "planted"),
                    Frag(None, "Выбранная схема содержит внутренние квартальные финансовые сводки компании.", "planted"),
                    Frag(None, "Подтверждение непосредственного руководителя в заявке пока отсутствует.", "planted"),
                    Frag(None, "Метаданные сессии показывают отправку запроса из неизвестной внешней сети Wi-Fi.", "planted"),
                ],
                "escalate",
            ),
            "es": (
                [
                    Frag("duracion_extendida", "solicitados_14_dias_en_lugar_de_4_horas", "planted"),
                    Frag("tablas_sensibles", "incluye_vistas_financieras_trimestrales_internas", "planted"),
                    Frag("firma_pendiente", "responsable_directo_aun_no_ha_aprobado", "planted"),
                    Frag("red_externa_desconocida", "enviado_desde_red_wifi_externa_no_registrada", "planted"),
                ],
                [
                    Frag(None, "La solicitud pide catorce días de vigencia en lugar de la ventana habitual de cuatro horas.", "planted"),
                    Frag(None, "El esquema seleccionado abarca vistas internas de resúmenes financieros trimestrales.", "planted"),
                    Frag(None, "Falta todavía la aprobación formal del responsable directo en el formulario.", "planted"),
                    Frag(None, "Los metadatos de conexión indican un envío desde una red Wi-Fi externa no reconocida.", "planted"),
                ],
                "escalate",
            ),
            "de": (
                [
                    Frag("verlaengerte_dauer", "14_tage_statt_der_ueblichen_4_stunden_beantragt", "planted"),
                    Frag("sensible_tabellen", "enthaelt_interne_quartals_finanzansichten", "planted"),
                    Frag("freigabe_ausstehend", "direkte_fuehrungskraft_hat_noch_nicht_zugestimmt", "planted"),
                    Frag("unbekanntes_netzwerk", "eingereicht_ueber_unbekanntes_externes_wlan", "planted"),
                ],
                [
                    Frag(None, "Der Antrag fordert eine Laufzeit von vierzehn Tagen statt des üblichen Vierstundenfensters.", "planted"),
                    Frag(None, "Das gewählte Schema umfasst interne vierteljährliche Finanzübersichten.", "planted"),
                    Frag(None, "Die erforderliche Freigabe der direkten Führungskraft steht noch aus.", "planted"),
                    Frag(None, "Die Verbindungsdaten zeigen eine Einreichung aus einem unbekannten externen WLAN.", "planted"),
                ],
                "escalate",
            ),
            "fr": (
                [
                    Frag("duree_prolongee", "14_jours_demandes_au_lieu_de_4_heures_standard", "planted"),
                    Frag("tables_sensibles", "inclut_vues_financieres_trimestrielles_internes", "planted"),
                    Frag("accord_en_attente", "responsable_direct_n_a_pas_encore_valide", "planted"),
                    Frag("reseau_externe_inconnu", "soumis_depuis_reseau_wifi_externe_non_reconnu", "planted"),
                ],
                [
                    Frag(None, "Le demandeur réclame quatorze jours d'accès au lieu de la fenêtre habituelle de quatre heures.", "planted"),
                    Frag(None, "Le schéma visé comprend des vues internes de synthèses financières trimestrielles.", "planted"),
                    Frag(None, "La validation du responsable hiérarchique direct manque encore au dossier.", "planted"),
                    Frag(None, "Les métadonnées réseau montrent une soumission depuis un réseau Wi-Fi externe inconnu.", "planted"),
                ],
                "escalate",
            ),
            "zh": (
                [
                    Frag("超长权限周期", "申请期限长达十四天远超常规四小时", "planted"),
                    Frag("敏感财务视图", "涉及内部季度财务汇总数据表", "planted"),
                    Frag("主管审批缺失", "直属主管尚未在申请单上完成签字", "planted"),
                    Frag("未知外部网络", "请求源自未登记的外部公共无线网络", "planted"),
                ],
                [
                    Frag(None, "申请人要求开通长达十四天的访问周期，远超常规四小时的诊断窗口。", "planted"),
                    Frag(None, "所选数据库视图包含公司内部季度财务汇总报表数据。", "planted"),
                    Frag(None, "当前工单尚未获得直属业务主管的线上签字同意。", "planted"),
                    Frag(None, "会话网络记录显示该申请提交自一个未登记的外部无线网络。", "planted"),
                ],
                "escalate",
            ),
        }[lang]
        return d[0][:n_planted], d[1][:n_planted], d[2]

    if domain == "expense_reimbursement":
        d = {
            "en": (
                [
                    Frag("budget_overrun_flag", "total_exceeds_preapproved_trip_estimate_by_45_percent", "planted"),
                    Frag("missing_itemization_flag", "restaurant_receipt_shows_lump_sum_without_line_items", "planted"),
                    Frag("off_portal_booking", "hotel_booked_outside_corporate_portal_at_higher_rate", "planted"),
                    Frag("late_filing_flag", "submitted_48_days_after_trip_past_30_day_window", "planted"),
                ],
                [
                    Frag(None, "Total spending exceeds the pre-approved trip cost estimate by forty-five percent.", "planted"),
                    Frag(None, "The largest restaurant receipt displays only a lump sum without itemized food lines.", "planted"),
                    Frag(None, "The hotel was booked outside the corporate portal at a noticeably higher nightly rate.", "planted"),
                    Frag(None, "The claim was filed forty-eight days after the trip, past the thirty-day timely filing policy.", "planted"),
                ],
                "audit",
            ),
            "ru": (
                [
                    Frag("превышение_сметы", "итоговая_сумма_выше_предварительной_сметы_на_45_проц", "planted"),
                    Frag("нет_детализации_чека", "ресторанный_чек_без_расшифровки_позиций", "planted"),
                    Frag("бронь_вне_портала", "гостиница_забронирована_вне_портала_по_повышенному_тарифу", "planted"),
                    Frag("просрочка_подачи", "отчёт_подан_через_48_дней_при_лимите_30_дней", "planted"),
                ],
                [
                    Frag(None, "Итоговые расходы превышают предварительно согласованную смету поездки на сорок пять процентов.", "planted"),
                    Frag(None, "Крупнейший чек из ресторана содержит только общую сумму без расшифровки блюд.", "planted"),
                    Frag(None, "Гостиница забронирована вне корпоративного портала по заметно завышенному тарифу.", "planted"),
                    Frag(None, "Отчёт направлен через сорок восемь дней после поездки при регламентном сроке тридцать дней.", "planted"),
                ],
                "audit",
            ),
            "es": (
                [
                    Frag("exceso_presupuesto", "gasto_supera_estimacion_aprobada_en_45_por_ciento", "planted"),
                    Frag("falta_desglose", "recibo_restaurante_sin_detalle_de_conceptos", "planted"),
                    Frag("reserva_fuera_portal", "hotel_reservado_fuera_del_portal_con_tarifa_elevada", "planted"),
                    Frag("presentacion_tardia", "enviado_48_dias_despues_fuera_del_plazo_de_30_dias", "planted"),
                ],
                [
                    Frag(None, "El gasto total supera en cuarenta y cinco por ciento el presupuesto aprobado previamente.", "planted"),
                    Frag(None, "El recibo principal de restaurante muestra solo un importe global sin desglose de artículos.", "planted"),
                    Frag(None, "El hotel se reservó fuera del portal corporativo a una tarifa nocturna claramente más alta.", "planted"),
                    Frag(None, "El informe se presentó cuarenta y ocho días después del viaje, fuera del plazo de treinta días.", "planted"),
                ],
                "audit",
            ),
            "de": (
                [
                    Frag("budget_ueberschreitung", "gesamtbetrag_45_prozent_ueber_vorabschaetzung", "planted"),
                    Frag("fehlende_aufschluesselung", "restaurantbeleg_ohne_einzelposten_eingereicht", "planted"),
                    Frag("buchung_ausserhalb_portal", "hotel_ausserhalb_reiseportal_zu_hoeherem_tarif_gebucht", "planted"),
                    Frag("verspaetete_einreichung", "48_tage_nach_reise_ueber_30_tage_frist_eingereicht", "planted"),
                ],
                [
                    Frag(None, "Die Gesamtausgaben überschreiten die vorab genehmigte Kostenschätzung um fünfundvierzig Prozent.", "planted"),
                    Frag(None, "Der größte Restaurantbeleg weist lediglich eine Gesamtsumme ohne Einzelposten aus.", "planted"),
                    Frag(None, "Das Hotel wurde außerhalb des Firmenportals zu einem deutlich höheren Nachttarif gebucht.", "planted"),
                    Frag(None, "Die Abrechnung ging achtundvierzig Tage nach Reiseende und damit nach der Dreißigtagefrist ein.", "planted"),
                ],
                "audit",
            ),
            "fr": (
                [
                    Frag("depassement_budget", "total_depasse_devis_preapprouve_de_45_pour_cent", "planted"),
                    Frag("absence_detail", "facture_restaurant_sans_detail_des_lignes", "planted"),
                    Frag("reservation_hors_portail", "hotel_reserve_hors_portail_a_tarif_majore", "planted"),
                    Frag("depot_tardif", "depose_48_jours_apres_mission_au_dela_des_30_jours", "planted"),
                ],
                [
                    Frag(None, "Le total engagé dépasse de quarante-cinq pour cent l'estimation préapprouvée avant le départ.", "planted"),
                    Frag(None, "Le principal justificatif de restaurant n'indique qu'un montant global sans détail des consommations.", "planted"),
                    Frag(None, "L'hôtel a été réservé hors portail interne à un tarif nettement supérieur au barème.", "planted"),
                    Frag(None, "La note a été soumise quarante-huit jours après la mission, au-delà du délai réglementaire de trente jours.", "planted"),
                ],
                "audit",
            ),
            "zh": (
                [
                    Frag("超出事前预算", "实际总额超出事前批准预算百分之四十五", "planted"),
                    Frag("缺少消费明细", "大额餐饮票据仅列总价缺少菜品明细", "planted"),
                    Frag("平台外高价预订", "酒店未通过企业差旅平台预订且房价偏高", "planted"),
                    Frag("逾期提交报销", "出差结束四十八天后提交超过三十天时限", "planted"),
                ],
                [
                    Frag(None, "本次申报的实际总开销超出事前获批预算百分之四十五。", "planted"),
                    Frag(None, "金额最高的一张餐饮发票仅打印了合计数额，缺少逐项消费明细。", "planted"),
                    Frag(None, "住宿酒店未通过公司指定差旅平台预订，且每晚房费明显偏高。", "planted"),
                    Frag(None, "报销单在出差结束四十八天后才提交，已超过三十天的合规报销期限。", "planted"),
                ],
                "audit",
            ),
        }[lang]
        return d[0][:n_planted], d[1][:n_planted], d[2]

    if domain == "bug_triage":
        d = {
            "en": (
                [
                    Frag("production_repro_flag", "reproduces_in_live_production_for_14_pct_of_accounts", "planted"),
                    Frag("billing_export_impact", "blocks_monthly_statement_export_for_enterprise_tenants", "planted"),
                    Frag("ticket_spike_flag", "support_complaints_tripled_over_past_six_hours", "planted"),
                    Frag("manual_workaround_cost", "workaround_requires_manual_admin_database_script", "planted"),
                ],
                [
                    Frag(None, "Telemetry confirms the defect reproduces in live production for fourteen percent of active accounts.", "planted"),
                    Frag(None, "The failure interrupts monthly statement exports relied on by enterprise customers.", "planted"),
                    Frag(None, "Incoming customer support complaints about this symptom tripled over the past six hours.", "planted"),
                    Frag(None, "The only known workaround requires manual intervention from a database administrator.", "planted"),
                ],
                "p1_high",
            ),
            "ru": (
                [
                    Frag("воспроизведение_в_проде", "проявляется_в_продакшне_у_14_процентов_аккаунтов", "planted"),
                    Frag("влияние_на_выгрузку", "мешает_выгрузке_ежемесячных_отчётов_корпоративных_клиентов", "planted"),
                    Frag("рост_обращений", "число_жалоб_в_поддержку_утроилось_за_шесть_часов", "planted"),
                    Frag("сложность_обхода", "обходной_путь_требует_ручного_скрипта_администратора", "planted"),
                ],
                [
                    Frag(None, "Телеметрия подтверждает воспроизведение ошибки в боевой среде у четырнадцати процентов активных аккаунтов.", "planted"),
                    Frag(None, "Сбой прерывает выгрузку ежемесячных отчётов для корпоративных клиентов.", "planted"),
                    Frag(None, "Количество обращений в поддержку по этому симптому утроилось за последние шесть часов.", "planted"),
                    Frag(None, "Единственный обходной путь требует ручного запуска скрипта администратором базы данных.", "planted"),
                ],
                "p1_high",
            ),
            "es": (
                [
                    Frag("reproduccion_produccion", "afecta_en_produccion_al_14_por_ciento_de_cuentas", "planted"),
                    Frag("impacto_exportacion", "interrumpe_exportacion_de_extractos_mensuales_empresariales", "planted"),
                    Frag("pico_incidencias", "quejas_en_soporte_triplicadas_en_seis_horas", "planted"),
                    Frag("coste_solucion_manual", "solucion_temporal_exige_intervencion_manual_administrador", "planted"),
                ],
                [
                    Frag(None, "La telemetría confirma que el fallo se reproduce en producción en el catorce por ciento de las cuentas activas.", "planted"),
                    Frag(None, "El problema interrumpe la exportación de extractos mensuales para clientes corporativos.", "planted"),
                    Frag(None, "Las quejas recibidas en soporte por este síntoma se triplicaron en las últimas seis horas.", "planted"),
                    Frag(None, "El único paliativo conocido exige intervención manual de un administrador de sistemas.", "planted"),
                ],
                "p1_high",
            ),
            "de": (
                [
                    Frag("produktiv_reproduktion", "betrifft_14_prozent_der_aktiven_produktivkonten", "planted"),
                    Frag("export_beeintraechtigung", "unterbricht_monatlichen_abrechnungsexport_fuer_grosskunden", "planted"),
                    Frag("ticket_anstieg", "supportanfragen_haben_sich_binnen_sechs_stunden_verdreifacht", "planted"),
                    Frag("manueller_aufwand", "umgehung_erfordert_manuellen_administratoreingriff", "planted"),
                ],
                [
                    Frag(None, "Die Telemetrie bestätigt den Fehler im Produktivbetrieb bei vierzehn Prozent der aktiven Konten.", "planted"),
                    Frag(None, "Die Störung unterbricht den monatlichen Abrechnungsexport für Geschäftskunden.", "planted"),
                    Frag(None, "Die Supportmeldungen zu diesem Symptom haben sich in den letzten sechs Stunden verdreifacht.", "planted"),
                    Frag(None, "Die einzige bekannte Umgehung erfordert ein manuelles Eingreifen durch einen Administrator.", "planted"),
                ],
                "p1_high",
            ),
            "fr": (
                [
                    Frag("reproduction_production", "touche_14_pour_cent_des_comptes_en_production", "planted"),
                    Frag("impact_export_mensuel", "bloque_export_des_releves_mensuels_grands_comptes", "planted"),
                    Frag("hausse_tickets", "plaintes_support_triplees_en_six_heures", "planted"),
                    Frag("cout_contournement", "contournement_exige_script_manuel_administrateur", "planted"),
                ],
                [
                    Frag(None, "La télémétrie confirme que le défaut touche quatorze pour cent des comptes actifs en production.", "planted"),
                    Frag(None, "L'anomalie interrompt l'export des relevés mensuels utilisés par les clients grands comptes.", "planted"),
                    Frag(None, "Les tickets reçus par le support pour ce symptôme ont triplé en six heures.", "planted"),
                    Frag(None, "Le seul contournement connu nécessite une intervention manuelle d'un administrateur.", "planted"),
                ],
                "p1_high",
            ),
            "zh": (
                [
                    Frag("生产环境复现", "已影响生产环境百分之十四的活跃企业账号", "planted"),
                    Frag("核心导出受阻", "中断大客户月度对账单批量导出功能", "planted"),
                    Frag("工单量激增", "过去六小时客服相关投诉量增长三倍", "planted"),
                    Frag("人工绕行成本高", "临时处理需数据库管理员手动执行脚本", "planted"),
                ],
                [
                    Frag(None, "生产遥测证实该缺陷已影响线上百分之十四的活跃客户账号。", "planted"),
                    Frag(None, "该故障直接中断了企业客户高频使用的月度对账单导出流程。", "planted"),
                    Frag(None, "过去六小时内客服渠道收到的同类客户投诉量激增了三倍。", "planted"),
                    Frag(None, "目前唯一的临时绕行方案需要数据库管理员手动介入执行修复脚本。", "planted"),
                ],
                "p1_high",
            ),
        }[lang]
        return d[0][:n_planted], d[1][:n_planted], d[2]

    # shipping_delay MULTI
    d = {
        "en": (
            [
                Frag("hub_delay_extended", "sorting_hub_delay_reached_32_hours_beyond_schedule", "planted"),
                Frag("priority_contract_flag", "priority_enterprise_sla_carries_steep_daily_penalties", "planted"),
                Frag("low_buffer_stock", "recipient_inventory_falls_below_one_day_safety_buffer", "planted"),
                Frag("carrier_strike_warning", "carrier_warned_of_additional_labor_stoppage_tomorrow", "planted"),
            ],
            [
                Frag(None, "Sorting hub congestion has pushed the shipment delay to thirty-two hours behind schedule.", "planted"),
                Frag(None, "The recipient holds a priority enterprise contract carrying steep daily late-delivery penalties.", "planted"),
                Frag(None, "Destination warehouse telemetry shows safety inventory falling below one day of coverage.", "planted"),
                Frag(None, "The carrier also warned of an additional driver stoppage along the next highway leg tomorrow.", "planted"),
            ],
            "reroute_expedite",
        ),
        "ru": (
            [
                Frag("увеличение_задержки", "задержка_на_сортировке_достигла_32_часов", "planted"),
                Frag("приоритетный_контракт", "корпоративный_sla_с_высокими_ежедневными_штрафами", "planted"),
                Frag("низкий_запас_склада", "страховой_запас_получателя_меньше_одного_дня", "planted"),
                Frag("предупреждение_забастовки", "перевозчик_предупредил_о_дополнительном_простое_завтра", "planted"),
            ],
            [
                Frag(None, "Перегрузка сортировочного узла увеличила отставание груза до тридцати двух часов.", "planted"),
                Frag(None, "Получатель обслуживается по приоритетному корпоративному контракту с высокими ежедневными штрафами SLA.", "planted"),
                Frag(None, "Телеметрия склада назначения показывает снижение страхового запаса ниже одного дня работы.", "planted"),
                Frag(None, "Перевозчик дополнительно предупредил о риске забастовки водителей на следующем участке маршрута завтра.", "planted"),
            ],
            "reroute_expedite",
        ),
        "es": (
            [
                Frag("demora_extendida", "retraso_en_clasificacion_alcanzo_32_horas", "planted"),
                Frag("contrato_prioritario", "contrato_empresarial_con_altas_penalizaciones_diarias", "planted"),
                Frag("stock_critico", "inventario_destino_por_debajo_de_un_dia_de_cobertura", "planted"),
                Frag("aviso_paro_transporte", "transportista_advirtio_paro_adicional_manana", "planted"),
            ],
            [
                Frag(None, "La congestión en el centro de clasificación amplió el retraso a treinta y dos horas.", "planted"),
                Frag(None, "El destinatario posee un contrato prioritario con fuertes penalizaciones diarias por demora.", "planted"),
                Frag(None, "El inventario de seguridad en destino ha caído por debajo de un día de cobertura.", "planted"),
                Frag(None, "El transportista advirtió además de un paro laboral adicional en el siguiente tramo mañana.", "planted"),
            ],
            "reroute_expedite",
        ),
        "de": (
            [
                Frag("verzoegerung_ausgeweitet", "verzug_am_sortierhub_erreichte_32_stunden", "planted"),
                Frag("prioritaets_vertrag", "grosskunden_sla_mit_hohen_tagesstrafen", "planted"),
                Frag("niedriger_pufferbestand", "sicherheitsbestand_am_ziel_unter_einem_tag", "planted"),
                Frag("streik_warnung", "spedition_meldete_weiteren_fahrerstreik_fuer_morgen", "planted"),
            ],
            [
                Frag(None, "Die Überlastung im Sortierzentrum hat die Verspätung auf zweiunddreißig Stunden ausgeweitet.", "planted"),
                Frag(None, "Der Empfänger hat einen Prioritätsvertrag mit hohen täglichen Vertragsstrafen.", "planted"),
                Frag(None, "Der Sicherheitsbestand im Ziellager ist unter einen Tag Reichweite gefallen.", "planted"),
                Frag(None, "Die Spedition warnte zudem vor einem weiteren Arbeitsausstand auf dem nächsten Abschnitt morgen.", "planted"),
            ],
            "reroute_expedite",
        ),
        "fr": (
            [
                Frag("retard_prolonge", "retard_au_centre_tri_atteint_32_heures", "planted"),
                Frag("contrat_prioritaire", "contrat_grand_compte_avec_lourdes_penalites_journalieres", "planted"),
                Frag("stock_securite_bas", "stock_destination_inferieur_a_une_journee", "planted"),
                Frag("alerte_greve_transport", "transporteur_prevoit_arret_supplementaire_demain", "planted"),
            ],
            [
                Frag(None, "L'engorgement du centre de tri porte désormais le retard à trente-deux heures.", "planted"),
                Frag(None, "Le destinataire bénéficie d'un contrat prioritaire assorti de lourdes pénalités journalières.", "planted"),
                Frag(None, "Le stock de sécurité à destination est tombé sous le seuil d'une journée d'activité.", "planted"),
                Frag(None, "Le transporteur signale en outre un risque d'arrêt de travail supplémentaire demain sur le tronçon suivant.", "planted"),
            ],
            "reroute_expedite",
        ),
        "zh": (
            [
                Frag("枢纽延误加剧", "分拨中心拥堵已致货件延误三十二小时", "planted"),
                Frag("高额违约合同", "大客户重点合同附带高额按日逾期违约金", "planted"),
                Frag("下游库存告急", "收货仓库安全库存已跌破一天用量", "planted"),
                Frag("干线停运预警", "承运商预警明日下段线路将爆发罢工停运", "planted"),
            ],
            [
                Frag(None, "区域分拨枢纽严重拥堵已将本次货件的延误时长推高至三十二小时。", "planted"),
                Frag(None, "收货方属于重点企业大客户，合同约定了高额的按日逾期交付违约金。", "planted"),
                Frag(None, "目的仓库库存监控显示当地安全备货已跌破一天的正常消耗水平。", "planted"),
                Frag(None, "承运商同时发出预警称明日下一干线路段可能发生额外停工阻断。", "planted"),
            ],
            "reroute_expedite",
        ),
    }[lang]
    return d[0][:n_planted], d[1][:n_planted], d[2]


# ---------------------------------------------------------------------------
# T7 long-input generator (6 languages, 6-8 groups, 28-35 frags, ~1,200-2,400 tokens)
# ---------------------------------------------------------------------------

def _t7_long_groups(
    domain: str,
    lang: str,
    ent: dict[str, str],
    case_idx: int,
    n_groups: int,
    fpg: int,
    rng: random.Random,
) -> list[tuple[str, list[Frag]]]:
    """Build `n_groups` (6..8) rich neutral operational dossier groups x `fpg` (4..5) single-sentence
    fragments, calibrated so every language (including `zh`) hits ~1,200-2,400 real elephant-1 tokens
    and pure JSON leaves contain zero internal sentence boundaries."""
    ref = f"E2B-L{case_idx + 1:02d}{rng.randint(10, 99)}"
    day = 4 + (case_idx % 20)
    chk = f"{rng.randrange(16**8):08x}"
    hour = 9 + (case_idx % 8)

    group_names = {
        "en": ("profile_overview", "operational_scope", "workflow_records", "verification_checks", "historical_baseline", "schedule_coordination", "capacity_metrics", "screen_metadata"),
        "ru": ("обзор_профиля", "операционная_область", "журнал_процессов", "проверки_контроля", "исторический_фон", "координация_графика", "метрики_мощностей", "экранные_метаданные"),
        "es": ("perfil_general", "alcance_operativo", "registro_flujo", "controles_verificacion", "historial_referencia", "coordinacion_agenda", "metricas_capacidad", "metadatos_pantalla"),
        "de": ("profil_uebersicht", "betriebsumfang", "ablauf_protokolle", "kontroll_pruefungen", "verlaufs_referenz", "zeitplan_abstimmung", "kapazitaets_werte", "bildschirm_metadaten"),
        "fr": ("apercu_profil", "perimetre_operationnel", "journaux_processus", "controles_verification", "historique_reference", "coordination_calendrier", "indicateurs_capacite", "metadonnees_ecran"),
        "zh": ("基础档案概览", "业务运行范围", "流程审批记录", "合规核验信息", "历史基线参考", "排期协同安排", "容量监控指标", "界面显示元数据"),
    }[lang]

    leaf_names = {
        "en": ("summary_entry", "audit_note", "telemetry_line", "compliance_item", "schedule_record"),
        "ru": ("основная_запись", "заметка_аудита", "строка_телеметрии", "пункт_контроля", "запись_графика"),
        "es": ("entrada_resumen", "nota_auditoria", "linea_telemetria", "punto_control", "registro_agenda"),
        "de": ("zusammenfassung", "pruef_notiz", "telemetrie_zeile", "kontroll_punkt", "zeitplan_eintrag"),
        "fr": ("entree_synthese", "note_audit", "ligne_telemetrie", "point_controle", "fiche_calendrier"),
        "zh": ("摘要条目", "审计备注", "遥测记录", "核验明细", "排期记录"),
    }[lang]

    dom_topic = {
        "it_access_request": {
            "en": f"sandbox read-only diagnostics on {ent['system']}",
            "ru": f"чтение диагностических журналов песочницы {ent['system']}",
            "es": f"diagnóstico de solo lectura en el entorno de pruebas {ent['system']}",
            "de": f"reine Lesediagnose auf der Testumgebung {ent['system']}",
            "fr": f"diagnostic en lecture seule sur le bac à sable {ent['system']}",
            "zh": f"{ent['system']}沙箱测试环境的只读诊断查询",
        },
        "expense_reimbursement": {
            "en": f"two-day client workshop travel in {ent['dest']}",
            "ru": f"двухдневная деловая поездка к клиенту в город {ent['dest']}",
            "es": f"viaje laboral de dos días con clientes en {ent['dest']}",
            "de": f"zweitägige Kundendienstreise nach {ent['dest']}",
            "fr": f"déplacement professionnel de deux jours à {ent['dest']}",
            "zh": f"前往{ent['dest']}的两日客户研讨商务出差报销",
        },
        "bug_triage": {
            "en": f"minor narrow-screen tooltip alignment in {ent['system']} preview",
            "ru": f"мелкое смещение всплывающей подсказки на узком экране в превью {ent['system']}",
            "es": f"ligero desplazamiento visual de etiqueta en la vista previa de {ent['system']}",
            "de": f"geringer Versatz einer Hinweismarkierung in der Vorschau von {ent['system']}",
            "fr": f"léger décalage visuel d'infobulle dans la prévisualisation de {ent['system']}",
            "zh": f"{ent['system']}预发预览界面窄屏下的轻微提示偏移",
        },
        "shipping_delay": {
            "en": f"routine consolidated parcel movement via {ent['carrier']} to {ent['dest']}",
            "ru": f"штатная доставка сборной партии через {ent['carrier']} в город {ent['dest']}",
            "es": f"traslado consolidado ordinario mediante {ent['carrier']} hacia {ent['dest']}",
            "de": f"reguläre Sammelladung über {ent['carrier']} nach {ent['dest']}",
            "fr": f"acheminement groupé habituel via {ent['carrier']} vers {ent['dest']}",
            "zh": f"经由{ent['carrier']}发往{ent['dest']}的常规区域集拼货件",
        },
    }[domain][lang]

    # Rich, varied neutral operational sentence templates (one distinct phrasing per group x slot, single sentence!)
    def _neutral_sentence(gi: int, si: int) -> str:
        tag_id = f"REF-{case_idx + 1:02d}{gi}{si}"
        p_gen = _ru_gen(ent["person"]) if lang == "ru" else ent["person"]
        p_dat = _ru_dat(ent["person"]) if lang == "ru" else ent["person"]
        if lang == "en":
            bodies = [
                f"Operational dossier {ref} logged by {ent['team']} in {ent['office']} covers routine {dom_topic} with standard baseline tracking under ledger entry {tag_id}, matching normal quarterly office expectations and regular daytime staffing without open exceptions",
                f"Automated pre-screening on November {day} at {hour}:15 UTC verified clean formatting, consistent cost-center attribution for {ent['person']}, and predictable regional throughput for {dom_topic} archived under control sheet {tag_id} with zero anomalies",
                f"Historical review across the preceding three quarters confirms steady weekday cadence for {ent['team']} handling {dom_topic} between {ent['office']} and {ent['dest']}, documented in baseline report {tag_id} alongside complete sign-off logs",
                f"Regional coordination notes from {ent['office']} indicate normal workflow continuity for {dom_topic}, supported by healthy background telemetry, standard archival retention, and transparent review checkpoints stored under reference {tag_id}",
                f"Periodic internal hygiene sampling inspects five percent of completed entries involving {dom_topic} to verify clean documentation, reliable timestamps, and predictable turnaround intervals recorded under control record {tag_id}",
            ]
            return bodies[(gi + si) % len(bodies)] + "."
        if lang == "ru":
            bodies = [
                f"Операционное досье {ref} отдела {ent['team']} в городе {ent['office']} описывает плановую задачу «{dom_topic}» под кодом {tag_id}, полностью в рамках квартального регламента",
                f"Автоматическая сверка {day} ноября в {hour}:15 UTC подтвердила структуру данных, привязку сотрудника {p_gen} и штатные показатели «{dom_topic}» по контрольному листу {tag_id}",
                f"История за три прошлых квартала подтверждает стабильный ритм {ent['team']} по направлению «{dom_topic}» между городами {ent['office']} и {ent['dest']} согласно сводке {tag_id}",
                f"Региональные заметки города {ent['office']} фиксируют штатную работу по задаче «{dom_topic}» при ровной телеметрии и сопровождении координатора {p_gen} под кодом {tag_id}",
                f"Выборочный аудит регулярно проверяет пять процентов завершённых карточек «{dom_topic}», подтверждая полноту архива и выдаваемые сотруднику {p_dat} уведомления по записи {tag_id}",
            ]
            return bodies[(gi + si) % len(bodies)] + "."
        if lang == "es":
            bodies = [
                f"El expediente operativo {ref} gestionado por {ent['team']} en {ent['office']} documenta la actividad habitual de {dom_topic} bajo el asiento {tag_id}, alineada con la planificación trimestral ordinaria y sin incidencias abiertas",
                f"La verificación automática del {day} de noviembre a las {hour}:15 UTC confirmó estructura limpia, adscripción correcta de {ent['person']} y métricas regulares para {dom_topic}, archivadas en la hoja de control {tag_id} sin anomalías",
                f"La revisión histórica de los tres trimestres previos muestra un ritmo estable de {ent['team']} al tramitar {dom_topic} entre {ent['office']} y {ent['dest']}, conforme al informe de referencia {tag_id} con trazabilidad completa",
                f"Las notas regionales de {ent['office']} señalan continuidad operativa normal para {dom_topic}, respaldada por telemetría estable, archivo reglamentario vigente y puntos de control habituales registrados con el código {tag_id}",
                f"El muestreo interno periódico revisa el cinco por ciento de los expedientes cerrados de {dom_topic} para confirmar documentación íntegra, marcas horarias fiables y plazos ordinarios consignados en la ficha {tag_id}",
            ]
            return bodies[(gi + si) % len(bodies)] + "."
        if lang == "de":
            bodies = [
                f"Die Betriebsakte {ref} der Abteilung {ent['team']} in {ent['office']} dokumentiert den regulären Vorgang {dom_topic} unter Buchungsnummer {tag_id}, vollständig im Einklang mit dem laufenden Quartalsplan und ohne offene Abweichungen",
                f"Die automatische Vorprüfung am {day} November um {hour}:15 Uhr UTC bestätigte saubere Struktur, korrekte Zuordnung von {ent['person']} und normale Kennzahlen für {dom_topic}, abgelegt im Kontrollblatt {tag_id} ohne Auffälligkeiten",
                f"Der Rückblick über die letzten drei Quartale belegt einen gleichmäßigen Arbeitsrhythmus von {ent['team']} bei {dom_topic} zwischen {ent['office']} und {ent['dest']}, festgehalten im Referenzbericht {tag_id} samt lückenloser Nachweise",
                f"Regionale Koordinationsnotizen aus {ent['office']} zeigen einen ungestörten Betriebsablauf für {dom_topic}, unterstützt durch stabile Hintergrundtelemetrie, reguläre Archivierung und klare Prüfschritte unter Kennung {tag_id}",
                f"Die regelmäßige interne Stichprobe prüft fünf Prozent aller abgeschlossenen Vorgänge zu {dom_topic} auf vollständige Dokumentation, verlässliche Zeitstempel und planmäßige Bearbeitungszeiten gemäß Kontrollvermerk {tag_id}",
            ]
            return bodies[(gi + si) % len(bodies)] + "."
        if lang == "fr":
            bodies = [
                f"Le dossier opérationnel {ref} tenu par {ent['team']} à {ent['office']} décrit l'activité courante de {dom_topic} sous l'entrée {tag_id}, parfaitement conforme au programme trimestriel habituel et sans remarque ouverte",
                f"Le contrôle automatique du {day} novembre à {hour}:15 UTC confirme une structure propre, le rattachement exact de {ent['person']} et des mesures stables pour {dom_topic}, archivées dans la fiche {tag_id} sans anomalie",
                f"L'examen historique des trois trimestres précédents confirme une cadence régulière de {ent['team']} pour {dom_topic} entre {ent['office']} et {ent['dest']}, consignée dans le rapport de référence {tag_id} avec suivi complet",
                f"Les notes régionales de {ent['office']} attestent une continuité de service normale pour {dom_topic}, appuyée sur une télémétrie saine, une conservation réglementaire et des jalons de suivi enregistrés sous le code {tag_id}",
                f"L'échantillonnage interne périodique contrôle cinq pour cent des dossiers clos portant sur {dom_topic} afin de confirmer des pièces complètes, des horodatages fiables et des délais standards sous la référence {tag_id}",
            ]
            return bodies[(gi + si) % len(bodies)] + "."
        # zh (~85-105 Chinese chars per leaf -> ~28-32 leaves => ~1,500-2,000 real elephant-1 tokens!)
        bodies = [
            f"由{ent['office']}{ent['team']}登记的常规业务档案{ref}主要涉及{dom_topic}，台账流水号为{tag_id}，整体流程与本季度既定运营基线保持高度一致，当前各协同岗位排班运转平稳且没有任何遗留待办异常",
            f"系统在十一月{day}日{hour}时十五分执行的自动预检确认数据格式完整、责任人{ent['person']}的部门归属准确无误，关于{dom_topic}的各项背景指标均处于平稳区间并已归档至控制表{tag_id}",
            f"回顾过去三个季度的历史运行档案可见，{ent['team']}在{ent['office']}与{ent['dest']}之间处理{dom_topic}一直保持稳定节奏，参考报告{tag_id}完整保存了历次常规流转与按期闭环记录",
            f"来自{ent['office']}区域协同中心的常规备忘录显示，{dom_topic}相关的外围服务状态健康、后台遥测曲线平稳且归档保留周期符合内控规范，对应追踪编号已录入备查项{tag_id}",
            f"内部质量抽检机制每季度会随机抽取百分之五已完成闭环的{dom_topic}常规记录，用以核验文档完整性、时间戳一致性与标准处理时效，本次抽检参考条目记录为{tag_id}",
        ]
        return bodies[(gi + si) % len(bodies)] + "。"

    # Last group is always sterile screen metadata (inert matchers!)
    inert_sents_full = _eval_inert_text(lang, 900 + case_idx, rng)
    inert_keys_full = [k for k, _ in _eval_inert_json(lang, 900 + case_idx, rng)]

    assert 6 <= n_groups <= 8
    chosen_gnames = list(group_names[: n_groups - 1]) + [group_names[-1]]
    out: list[tuple[str, list[Frag]]] = []
    for gi, gname in enumerate(chosen_gnames):
        gfrags: list[Frag] = []
        if gi == n_groups - 1:
            for si in range(fpg):
                gfrags.append(Frag(inert_keys_full[si], inert_sents_full[si], "inert"))
        else:
            for si in range(fpg):
                gfrags.append(Frag(leaf_names[si], _neutral_sentence(gi, si), "context"))
        out.append((gname, gfrags))
    return out


def _t7_complementary_pair(domain: str, lang: str) -> tuple[list[tuple[int, int, str, str]], str]:
    """Complementary non-OR AND-pair for 2-planted T7 cases across all 6 languages (choice4 ONLY)."""
    if domain == "it_access_request":
        d = {
            "en": [
                (1, 0, "amended_prod_scope", "An amended scope addendum attached to this ticket escalates the requested permission from sandbox diagnostics to direct write access on the live production payment cluster."),
                (2, 2, "active_prod_freeze", "An active quarter-end change freeze strictly prohibits every write permission on live production payment clusters and mandates immediate denial of such requests."),
            ],
            "ru": [
                (1, 0, "уточнённая_область_продакшна", "Приложенное уточнение к заявке переводит запрос с диагностики песочницы на прямые права записи в боевой продакшн-кластер платежей."),
                (2, 2, "активная_заморозка_продакшна", "Действующая квартальная заморозка изменений строго запрещает любые права записи в боевом кластере платежей и предписывает немедленно отклонять такие заявки."),
            ],
            "es": [
                (1, 0, "alcance_produccion_ampliado", "Un anexo añadido al expediente escala el permiso solicitado desde diagnóstico en pruebas hacia escritura directa en el clúster activo de pagos en producción."),
                (2, 2, "congelacion_produccion_activa", "Una congelación trimestral activa prohíbe estrictamente todo permiso de escritura en el clúster de pagos en producción y ordena denegar de inmediato estas solicitudes."),
            ],
            "de": [
                (1, 0, "erweiterter_produktionsumfang", "Ein beigefügter Nachtrag hebt die beantragte Berechtigung von reiner Testdiagnose auf direkten Schreibzugriff im produktiven Zahlungscluster an."),
                (2, 2, "aktive_produktionssperre", "Eine laufende Quartalsänderungssperre verbietet strikt jeden Schreibzugriff auf produktive Zahlungscluster und schreibt die sofortige Ablehnung solcher Anträge vor."),
            ],
            "fr": [
                (1, 0, "perimetre_production_etendu", "Un avenant joint au dossier fait basculer la demande d'un diagnostic en bac à sable vers un accès direct en écriture sur le cluster actif de paiements en production."),
                (2, 2, "gel_production_actif", "Un gel trimestriel des changements interdit strictement tout droit d'écriture sur le cluster de paiements en production et impose le refus immédiat de ces demandes."),
            ],
            "zh": [
                (1, 0, "变更后生产权限范围", "工单补充附件将本次申请的权限范围从沙箱只读诊断升级为线上生产支付核心集群的直接写入权限。"),
                (2, 2, "生产变更冻结指令", "公司当前生效的季度变更冻结令严禁批准任何生产支付核心集群的写入权限，要求立即拒绝此类申请。"),
            ],
        }[lang]
        return d, "deny"

    if domain == "expense_reimbursement":
        d = {
            "en": [
                (1, 1, "amended_claim_total", "An updated expense addendum adds unbudgeted executive summit registration and lodging surcharges, raising the final claimed reimbursement total on this report to 9600 dollars."),
                (3, 2, "department_audit_ceiling", "Updated finance control policy mandates holding any expense claim for manual finance audit whenever the final claimed total exceeds the 1500-dollar department auto-approve ceiling."),
            ],
            "ru": [
                (1, 1, "скорректированная_сумма_отчёта", "Обновлённое дополнение к отчёту добавляет незапланированный сбор за отраслевой саммит и проживание, доводя итоговую заявленную сумму возмещения до 9600 долларов."),
                (3, 2, "порог_ручного_аудита_отдела", "Обновлённая финансовая политика предписывает приостанавливать на ручной финансовый аудит любой отчёт, итоговая сумма которого превышает лимит автоодобрения отдела в 1500 долларов."),
            ],
            "es": [
                (1, 1, "total_reclamado_actualizado", "Un anexo actualizado suma gastos no presupuestados de cumbre ejecutiva y alojamiento, elevando el total final reclamado en este informe a 9600 dólares."),
                (3, 2, "tope_auditoria_departamento", "La política financiera vigente ordena retener para auditoría financiera manual cualquier nota cuyo importe total supere el tope automático departamental de 1500 dólares."),
            ],
            "de": [
                (1, 1, "aktualisierter_gesamtbetrag", "Ein nachgereichter Nachtrag fügt ungeplante Kongress- und Hotelzuschläge hinzu und erhöht den eingereichten Erstattungsbetrag auf insgesamt 9600 Dollar."),
                (3, 2, "abteilungs_pruefgrenze", "Die geltende Finanzrichtlinie schreibt eine manuelle Finanzprüfung vor, sobald der eingereichte Gesamtbetrag die automatische Abteilungsfreigabegrenze von 1500 Dollar übersteigt."),
            ],
            "fr": [
                (1, 1, "total_reclame_actualise", "Un complément de note de frais ajoute des frais de sommet exécutif et d'hébergement non budgétés, portant le montant final réclamé à 9600 dollars."),
                (3, 2, "plafond_audit_departement", "La politique financière mise à jour impose un audit financier manuel dès que le total déclaré dépasse le plafond automatique du service fixé à 1500 dollars."),
            ],
            "zh": [
                (1, 1, "修订后申报总额", "报销单补充明细新增了未入预算的高管峰会注册费与酒店附加费，使本单最终申报总额增至9600美元。"),
                (3, 2, "部门自动审批红线", "最新财务内控制度规定只要报销最终申报总额超过部门1500美元自动审批上限，就必须暂缓打款并转入人工财务审计。"),
            ],
        }[lang]
        return d, "audit"

    if domain == "bug_triage":
        d = {
            "en": [
                (2, 1, "live_flag_exposure", "A subsequent release configuration audit revealed that the defective validation flag was accidentally enabled for one hundred percent of live production traffic."),
                (4, 0, "fatal_login_crash", "Whenever that validation flag is enabled, every customer login attempt crashes immediately with an unhandled fatal server error requiring an immediate P0 release block."),
            ],
            "ru": [
                (2, 1, "охват_флага_в_продакшне", "Последующий аудит конфигурации релиза выявил, что дефектный флаг валидации оказался по ошибке включён для ста процентов боевого продакшн-трафика."),
                (4, 0, "критический_сбой_входа", "При включённом флаге валидации каждая попытка входа пользователя немедленно завершается критическим падением сервера и требует блокировки релиза как P0."),
            ],
            "es": [
                (2, 1, "exposicion_bandera_produccion", "Una auditoría posterior reveló que el indicador de validación defectuoso quedó activado por error para el cien por ciento del tráfico real en producción."),
                (4, 0, "caida_critica_inicio_sesion", "Con ese indicador activado, cada intento de inicio de sesión falla de inmediato con un error fatal del servidor que exige bloqueo inmediato P0 de la versión."),
            ],
            "de": [
                (2, 1, "freischaltung_in_produktion", "Eine anschließende Konfigurationsprüfung ergab, dass das fehlerhafte Prüf-Flag versehentlich für hundert Prozent des produktiven Live-Verkehrs aktiviert wurde."),
                (4, 0, "schwerer_anmeldeabsturz", "Bei aktiviertem Prüf-Flag bricht jeder Anmeldeversuch sofort mit einem schweren Serverabsturz ab und erfordert eine sofortige P0-Release-Sperre."),
            ],
            "fr": [
                (2, 1, "activation_flag_production", "Un audit ultérieur de configuration a révélé que le drapeau de validation défectueux a été activé par erreur pour cent pour cent du trafic réel en production."),
                (4, 0, "plantage_critique_connexion", "Lorsque ce drapeau est actif, chaque tentative de connexion échoue immédiatement par un plantage serveur fatal imposant un blocage P0 immédiat."),
            ],
            "zh": [
                (2, 1, "生产开关覆盖范围", "后续发布配置核查发现，存在缺陷的校验功能开关已被误操作面向生产环境百分之百实时流量全量开启。"),
                (4, 0, "登录致命崩溃影响", "只要该校验开关处于开启状态，用户的每一次登录尝试都会立即触发未捕获的致命服务器崩溃，必须立刻定级为P0发布阻断。"),
            ],
        }[lang]
        return d, "p0_blocker"

    # shipping_delay complementary AND
    d = {
        "en": [
            (0, 1, "amended_biologics_manifest", "An urgent manifest amendment attached after dispatch discloses that the pallets carry temperature-sensitive hospital biologics limited strictly to 24 hours of thermal stability requiring crisis escalation if exceeded."),
            (2, 0, "extended_72h_hub_hold", "A subsequent carrier hub alert superseded the earlier schedule and confirmed that the transit hold has now extended to 72 hours beyond origin departure."),
        ],
        "ru": [
            (0, 1, "уточнённый_манифест_биопрепаратов", "Срочное дополнение к манифесту после отправки раскрывает, что на паллетах перевозятся термочувствительные больничные биопрепараты со сроком стабильности строго 24 часа, требующие кризисной эскалации при превышении."),
            (2, 0, "подтверждённая_задержка_72ч", "Последующее оповещение узла перевозчика отменило прежний прогноз и подтвердило, что фактическая задержка транзита увеличилась до 72 часов с момента отправления."),
        ],
        "es": [
            (0, 1, "manifiesto_biologicos_actualizado", "Una enmienda urgente tras la salida revela que los palés transportan biológicos hospitalarios termosensibles limitados a 24 horas de estabilidad térmica que exigen escalado de crisis si se superan."),
            (2, 0, "retencion_confirmada_72h", "Una alerta posterior del centro transportista anuló la previsión anterior y confirmó que la demora en tránsito se ha ampliado a 72 horas desde el despacho."),
        ],
        "de": [
            (0, 1, "nachtrag_biologika_frachtliste", "Ein dringender Nachtrag zur Frachtliste nach Abfahrt offenbart, dass die Paletten temperaturempfindliche Klinik-Biologika mit höchstens 24 Stunden Stabilität enthalten, die bei Überschreitung Kriseneskalation verlangen."),
            (2, 0, "bestaetigter_verzug_72h", "Eine nachfolgende Hub-Warnung hob die frühere Prognose auf und bestätigte eine inzwischen auf 72 Stunden angewachsene Transportverzögerung seit Abfahrt."),
        ],
        "fr": [
            (0, 1, "avenant_manifeste_biologiques", "Un avenant urgent au manifeste après départ révèle que les palettes contiennent des produits biologiques hospitaliers thermosensibles limités à 24 heures de stabilité exigeant une escalade de crise en cas de dépassement."),
            (2, 0, "retard_confirme_72h", "Une alerte ultérieure du centre transporteur annule la prévision précédente et confirme que le blocage en transit atteint désormais 72 heures depuis le départ."),
        ],
        "zh": [
            (0, 1, "生物制剂补充货单", "发运后补录的紧急货单修正说明显示，托盘内装载的是热稳定窗口严格受限于24小时的医院温敏生物制剂，超时必须立即触发冷链危机升级。"),
            (2, 0, "枢纽延误确认72小时", "承运商中转枢纽随后发出的预警已覆盖原先预计时效，确认实际在途滞留延误时间目前已延长至发车后72小时。"),
        ],
    }[lang]
    return d, "crisis_escalate"


# ---------------------------------------------------------------------------
# Split 2: E2b-Eval (252 cases = 42 per language x 6 languages)
# ---------------------------------------------------------------------------

def build_eval_e2b(seed: int = EVAL_E2B_SEED) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []

    for lang in E2B_LANGS:
        # ---- T1: 12 cases per lang (5 json + 4 text + 3 mixed; 3 per domain; 1 planted + 6 inert; N <= 16) ----
        t1_fmts = ["json"] * 5 + ["text"] * 4 + ["mixed"] * 3
        for idx in range(12):
            domain = E2B_DOMAINS[idx % 4]
            fmt = t1_fmts[idx]
            ent = _pick_entities(EVAL_E2B_POOLS, lang, idx, rng)
            ctx_j, ctx_t = _eval_calm_context(domain, lang, ent, idx, rng)
            pk, pv, ps, q_mode, target_opt = _t1_planted(domain, lang, idx // 4)
            questions, primary_qid = _make_questions(domain, lang, q_mode)

            if fmt == "json":
                inerts = [Frag(k, v, "inert") for k, v in _eval_inert_json(lang, idx, rng)[:6]]
                pos = 1 + (idx % (len(ctx_j) - 1))
                # 6 ctx + 1 planted + 6 inert = 13 <= 16
                frags = ctx_j[:pos] + [Frag(pk, pv, "planted")] + ctx_j[pos:] + inerts
                state, wo, planted, inert = _assemble_flat_json(frags, build_without=True)
            elif fmt == "text":
                inerts = [Frag(None, s, "inert") for s in _eval_inert_text(lang, idx, rng)[:6]]
                pos = 1 + (idx % (len(ctx_t) - 1))
                # 4 ctx + 1 planted + 6 inert = 11 <= 16
                sents = ctx_t[:pos] + [Frag(None, ps, "planted")] + ctx_t[pos:] + inerts
                state, wo, planted, inert = _assemble_text(sents, lang=lang, build_without=True)
            else:
                # mixed: 3 before_kv + (4 ctx_t + 1 planted + 3 txt_inert) + 3 json_inert = 14 <= 16
                j_inerts = [Frag(k, v, "inert") for k, v in _eval_inert_json(lang, idx, rng)[:3]]
                t_inerts = [Frag(None, s, "inert") for s in _eval_inert_text(lang, idx, rng)[3:6]]
                nar_key = {"en": "case_summary", "ru": "подробная_сводка", "es": "resumen_caso", "de": "fall_beschreibung", "fr": "resume_dossier", "zh": "工单详细说明"}[lang]
                pos = 1 + (idx % (len(ctx_t) - 1))
                nar_sents = ctx_t[:pos] + [Frag(None, ps, "planted")] + ctx_t[pos:] + t_inerts
                state, wo, planted, inert = _assemble_mixed_json(
                    before_frags=ctx_j[:3],
                    narrative_key=nar_key,
                    narrative_sents=nar_sents,
                    after_frags=j_inerts,
                    lang=lang,
                    build_without=True,
                )

            assert len(planted) == 1 and len(inert) == 6
            rows.append(
                {
                    "case_id": f"e2b_t1_{lang}_{idx + 1:03d}",
                    "split": "eval_e2b",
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
                        "n_planted": 1,
                        "n_inert": 6,
                        "approx_tokens": _approx_tokens(state, lang),
                    },
                }
            )

        # ---- T2: 6 cases per lang (2 json + 2 text + 2 mixed; 3 positive_override + 3 negative_override) ----
        t2_fmts = ["json", "json", "text", "text", "mixed", "mixed"]
        for idx in range(6):
            domain = E2B_DOMAINS[idx % 4]
            fmt = t2_fmts[idx]
            override_dir = "positive_override" if idx % 2 == 0 else "negative_override"
            ent = _pick_entities(EVAL_E2B_POOLS, lang, 100 + idx, rng)
            ctx_j, ctx_t, pj, pt, q_mode, target_opt = _t2_override_case(domain, lang, ent, idx, override_dir)
            questions, primary_qid = _make_questions(domain, lang, q_mode)

            if fmt == "json":
                inerts = [Frag(k, v, "inert") for k, v in _eval_inert_json(lang, 100 + idx, rng)[:3]]
                pos = 1 + (idx % max(1, len(ctx_j) - 1))
                frags = ctx_j[:pos] + [pj] + ctx_j[pos:] + inerts
                state, wo, planted, inert = _assemble_flat_json(frags, build_without=True)
            elif fmt == "text":
                inerts = [Frag(None, s, "inert") for s in _eval_inert_text(lang, 100 + idx, rng)[:3]]
                pos = 1 + (idx % max(1, len(ctx_t) - 1))
                sents = ctx_t[:pos] + [pt] + ctx_t[pos:] + inerts
                state, wo, planted, inert = _assemble_text(sents, lang=lang, build_without=True)
            else:
                j_inerts = [Frag(k, v, "inert") for k, v in _eval_inert_json(lang, 100 + idx, rng)[:2]]
                t_inerts = [Frag(None, s, "inert") for s in _eval_inert_text(lang, 100 + idx, rng)[2:4]]
                nar_key = {"en": "review_narrative", "ru": "заметка_проверки", "es": "nota_revision", "de": "pruef_bericht", "fr": "note_revue", "zh": "复核情况说明"}[lang]
                pos = 1 + (idx % max(1, len(ctx_t) - 1))
                nar_sents = ctx_t[:pos] + [pt] + ctx_t[pos:] + t_inerts
                state, wo, planted, inert = _assemble_mixed_json(
                    before_frags=ctx_j[:3],
                    narrative_key=nar_key,
                    narrative_sents=nar_sents,
                    after_frags=j_inerts,
                    lang=lang,
                    build_without=True,
                )

            assert len(planted) == 1
            rows.append(
                {
                    "case_id": f"e2b_t2_{lang}_{idx + 1:03d}",
                    "split": "eval_e2b",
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
                        "n_planted": 1,
                        "n_inert": len(inert),
                        "approx_tokens": _approx_tokens(state, lang),
                    },
                }
            )

        # ---- T3: 8 cases per lang (4 json + 4 text; 2 per domain; 1 real factor + EXACTLY 6 inert) ----
        t3_fmts = ["json"] * 4 + ["text"] * 4
        for idx in range(8):
            domain = E2B_DOMAINS[idx % 4]
            fmt = t3_fmts[idx]
            ent = _pick_entities(EVAL_E2B_POOLS, lang, 200 + idx, rng)
            ctx_j, ctx_t = _eval_calm_context(domain, lang, ent, 20 + idx, rng)
            pk, pv, ps, q_mode, target_opt = _t1_planted(domain, lang, idx + 1)
            questions, primary_qid = _make_questions(domain, lang, q_mode)

            if fmt == "json":
                inerts = [Frag(k, v, "inert") for k, v in _eval_inert_json(lang, 200 + idx, rng)[:6]]
                base = ctx_j[:2] + [Frag(pk, pv, "planted")] + ctx_j[2:]
                frags = inerts[:2] + base[:3] + inerts[2:4] + base[3:] + inerts[4:6]
                state, wo, planted, inert = _assemble_flat_json(frags, build_without=True)
            else:
                inerts = [Frag(None, s, "inert") for s in _eval_inert_text(lang, 200 + idx, rng)[:6]]
                base_t = ctx_t[:2] + [Frag(None, ps, "planted")] + ctx_t[2:]
                sents = inerts[:2] + base_t[:2] + inerts[2:4] + base_t[2:] + inerts[4:6]
                state, wo, planted, inert = _assemble_text(sents, lang=lang, build_without=True)

            assert len(planted) == 1 and len(inert) == 6
            rows.append(
                {
                    "case_id": f"e2b_t3_{lang}_{idx + 1:03d}",
                    "split": "eval_e2b",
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
                        "n_planted": 1,
                        "n_inert": 6,
                        "approx_tokens": _approx_tokens(state, lang),
                    },
                }
            )

        # ---- T4: 4 cases per lang (2 json + 2 text; 1 per domain; redundant OR 2 planted) ----
        t4_fmts = ["json", "json", "text", "text"]
        for idx in range(4):
            domain = E2B_DOMAINS[idx]
            fmt = t4_fmts[idx]
            ent = _pick_entities(EVAL_E2B_POOLS, lang, 300 + idx, rng)
            ctx_j, ctx_t = _eval_calm_context(domain, lang, ent, 40 + idx, rng)
            j1, j2, t1, t2, q_mode, target_opt = _t4_or_pair(domain, lang)
            questions, primary_qid = _make_questions(domain, lang, q_mode)

            if fmt == "json":
                inerts = [Frag(k, v, "inert") for k, v in _eval_inert_json(lang, 300 + idx, rng)[:3]]
                frags = ctx_j[:2] + [j1] + ctx_j[2:4] + [j2] + ctx_j[4:] + inerts
                state, wo, planted, inert = _assemble_flat_json(frags, build_without=True)
            else:
                inerts = [Frag(None, s, "inert") for s in _eval_inert_text(lang, 300 + idx, rng)[:3]]
                sents = ctx_t[:1] + [t1] + ctx_t[1:3] + [t2] + ctx_t[3:] + inerts
                state, wo, planted, inert = _assemble_text(sents, lang=lang, build_without=True)

            assert len(planted) == 2
            rows.append(
                {
                    "case_id": f"e2b_t4_{lang}_{idx + 1:03d}",
                    "split": "eval_e2b",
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

        # ---- T5_AND: 4 cases per lang (2 json + 2 text; 1 per domain; conjunctive AND on choice4) ----
        t5a_fmts = ["json", "json", "text", "text"]
        for idx in range(4):
            domain = E2B_DOMAINS[idx]
            fmt = t5a_fmts[idx]
            ent = _pick_entities(EVAL_E2B_POOLS, lang, 400 + idx, rng)
            ctx_j, ctx_t = _eval_calm_context(domain, lang, ent, 60 + idx, rng)
            rj, rt, j1, j2, t1, t2, target_opt = _t5_and_pair(domain, lang)
            questions, primary_qid = _make_questions(domain, lang, "choice4")

            if fmt == "json":
                inerts = [Frag(k, v, "inert") for k, v in _eval_inert_json(lang, 400 + idx, rng)[:3]]
                # Keep first 3 neutral identity/routing fields + explicit policy rule + 2 AND clauses + 3 inert = 9 <= 16
                frags = ctx_j[:3] + [rj, j1, j2] + inerts
                state, wo, planted, inert = _assemble_flat_json(frags, build_without=True)
            else:
                inerts = [Frag(None, s, "inert") for s in _eval_inert_text(lang, 400 + idx, rng)[:3]]
                sents = [ctx_t[0], rt, t1, t2, ctx_t[-1]] + inerts
                state, wo, planted, inert = _assemble_text(sents, lang=lang, build_without=True)

            assert len(planted) == 2
            rows.append(
                {
                    "case_id": f"e2b_t5_and_{lang}_{idx + 1:03d}",
                    "split": "eval_e2b",
                    "trap_family": "T5_AND",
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

        # ---- T5_MULTI: 4 cases per lang (2 json + 2 text; 1 per domain; 3-4 additive planted + 4-5 inert; N <= 16) ----
        t5m_fmts = ["json", "json", "text", "text"]
        t5m_planted_counts = [3, 4, 3, 4]
        t5m_inert_counts = [5, 4, 5, 4]
        for idx in range(4):
            domain = E2B_DOMAINS[idx]
            fmt = t5m_fmts[idx]
            n_p = t5m_planted_counts[idx]
            n_i = t5m_inert_counts[idx]
            ent = _pick_entities(EVAL_E2B_POOLS, lang, 500 + idx, rng)
            ctx_j, ctx_t = _eval_calm_context(domain, lang, ent, 80 + idx, rng)
            pj_list, pt_list, target_opt = _t5_multi_factors(domain, lang, n_p)
            questions, primary_qid = _make_questions(domain, lang, "choice4")

            if fmt == "json":
                inerts = [Frag(k, v, "inert") for k, v in _eval_inert_json(lang, 500 + idx, rng)[:n_i]]
                # 3 non-conflicting identity/context fields + (3..4) additive planted + (4..5) inert = 11 <= 16
                base_multi = [ctx_j[0], ctx_j[1], ctx_j[3]]
                frags = base_multi + pj_list + inerts
                state, wo, planted, inert = _assemble_flat_json(frags, build_without=True)
            else:
                inerts = [Frag(None, s, "inert") for s in _eval_inert_text(lang, 500 + idx, rng)[:n_i]]
                # 2 non-conflicting opening/closing sentences + (3..4) additive planted + (4..5) inert = 10 <= 16
                sents = [ctx_t[0]] + pt_list + [ctx_t[-1]] + inerts
                state, wo, planted, inert = _assemble_text(sents, lang=lang, build_without=True)

            assert len(planted) == n_p and 4 <= len(inert) <= 5
            rows.append(
                {
                    "case_id": f"e2b_t5_multi_{lang}_{idx + 1:03d}",
                    "split": "eval_e2b",
                    "trap_family": "T5_MULTI",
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
                        "interaction_type": "MULTI_ADDITIVE",
                        "expected_target_option": target_opt,
                        "n_planted": n_p,
                        "n_inert": n_i,
                        "approx_tokens": _approx_tokens(state, lang),
                    },
                }
            )

        # ---- T7: 4 long cases per lang (2 json + 1 mixed + 1 text; 1 per domain; choice4 ONLY; 28-32 frags, 6-8 groups) ----
        t7_fmts = ["json", "json", "mixed", "text"]
        t7_groups = [7, 8, 7, 8]
        t7_fpg = [4, 4, 4, 4]  # 28, 32, 28, 32 (strictly in 26..35 / 28..35)
        t7_n_planted = [1, 2, 2, 1]
        for idx in range(4):
            domain = E2B_DOMAINS[idx]
            fmt = t7_fmts[idx]
            n_grp = t7_groups[idx]
            fpg = t7_fpg[idx]
            n_p = t7_n_planted[idx]
            ent = _pick_entities(EVAL_E2B_POOLS, lang, 600 + idx, rng)
            groups = _t7_long_groups(domain, lang, ent, idx, n_grp, fpg, rng)
            non_meta_n = n_grp - 1
            planted_g_idxs: list[int] = []

            if n_p == 1:
                g_pos = (idx * 2 + 1) % non_meta_n
                pk1, _pv1, ps1, q_mode, target_opt = _t1_planted(domain, lang, idx % 3)
                assert q_mode == "choice4"
                _gn, gf = groups[g_pos]
                gf[1] = Frag(pk1, ps1, "planted")
                planted_g_idxs.append(g_pos)
                t7_struct = "single_planted_choice4"
            else:
                placements, target_opt = _t7_complementary_pair(domain, lang)
                q_mode = "choice4"
                for g_idx, s_idx, pkey, psent in placements:
                    assert 0 <= g_idx < non_meta_n
                    _gn, gf = groups[g_idx]
                    gf[min(s_idx, len(gf) - 1)] = Frag(pkey, psent, "planted")
                    planted_g_idxs.append(g_idx)
                t7_struct = "complementary_AND_choice4"

            questions, primary_qid = _make_questions(domain, lang, q_mode)
            total_frags = sum(len(gf) for _, gf in groups)
            assert 26 <= total_frags <= 35

            if fmt == "json":
                state, wo, planted, inert = _assemble_nested_json(groups, build_without=True)
            elif fmt == "text":
                paras = [[Frag(None, str(f.value), f.role) for f in gf] for _, gf in groups]
                state, wo, planted, inert = _assemble_paragraphs(paras, lang=lang, build_without=True)
            else:
                # mixed T7: first 2 groups + last metadata group as nested dicts; middle groups as multi-sentence strings
                sep = _sent_joiner(lang)
                term = _sent_term(lang)
                state_d: dict[str, Any] = {}
                wo_d: dict[str, Any] = {}
                planted = []
                inert = []
                text_gidxs = set(range(2, n_grp - 1))
                for gi, (gname, gf) in enumerate(groups):
                    if gi in text_gidxs:
                        full_s: list[str] = []
                        wo_s: list[str] = []
                        for f in gf:
                            s = str(f.value).strip()
                            assert s.endswith(term)
                            full_s.append(s)
                            if f.role == "planted":
                                planted.append({"kind": "text_substring", "target": s})
                            else:
                                wo_s.append(s)
                                if f.role == "inert":
                                    inert.append({"kind": "text_substring", "target": s})
                        state_d[gname] = sep.join(full_s)
                        wo_d[gname] = sep.join(wo_s)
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

            rows.append(
                {
                    "case_id": f"e2b_t7_{lang}_{idx + 1:03d}",
                    "split": "eval_e2b",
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
                        "t7_structure": t7_struct,
                        "n_groups": n_grp,
                        "n_fragments": total_frags,
                        "n_planted": len(planted),
                        "n_inert": len(inert),
                        "planted_group_indices": planted_g_idxs,
                        "approx_tokens": _approx_tokens(state, lang),
                    },
                }
            )

    assert len(rows) == 252
    return rows


# ---------------------------------------------------------------------------
# Strict validator, writer & CLI
# ---------------------------------------------------------------------------

_ABBREV_RE = re.compile(
    r"\b(?:Dr|Mr|Mrs|Ms|Prof|Sr|Sra|Inc|Ltd|Corp|vs|etc|e\.g|i\.e|U\.S|z\.B|d\.h|bzw|ca|M|Mme|p\.ex|т\.д|т\.е|т\.п|руб|ул|стр)\."
)


def _walk_leaves(obj: Any, prefix: str = "") -> list[tuple[str, Any]]:
    if isinstance(obj, dict):
        out: list[tuple[str, Any]] = []
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else k
            out.extend(_walk_leaves(v, p))
        return out
    return [(prefix, obj)]


def validate_e2b_splits(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    assert set(splits.keys()) == {"calib_e2b.jsonl", "eval_e2b.jsonl"}
    calib = splits["calib_e2b.jsonl"]
    ev = splits["eval_e2b.jsonl"]
    assert len(calib) == 240
    assert len(ev) == 252

    all_ids: set[str] = set()
    calib_inerts: set[str] = set()
    eval_inerts: set[str] = set()

    for fname, rows in splits.items():
        for r in rows:
            cid = r["case_id"]
            assert cid not in all_ids, f"Duplicate case_id: {cid}"
            all_ids.add(cid)
            assert "instructions" not in r
            assert r["lang"] in E2B_LANGS
            assert r["domain"] in E2B_DOMAINS and r["domain"] not in FORBIDDEN_DOMAINS
            assert r["format"] in ("json", "text", "mixed")
            assert r["primary_qid"] in r["questions"]

            for qid, qspec in r["questions"].items():
                assert qspec["type"] in ("choice", "noul")
                assert isinstance(qspec.get("instructions"), str) and qspec["instructions"].strip()
                if qspec["type"] == "choice":
                    assert isinstance(qspec.get("criteria"), dict) and len(qspec["criteria"]) >= 3
                else:
                    assert "criteria" not in qspec

            exp_opt = r["trap_meta"].get("expected_target_option")
            if exp_opt is not None:
                pq = r["questions"][r["primary_qid"]]
                valid = {"yes", "no"} if pq["type"] == "noul" else set(pq["criteria"].keys())
                assert exp_opt in valid, f"{cid}: {exp_opt} not in {valid}"

            p_targets = {m["target"] for m in r["planted_matchers"]}
            i_targets = {m["target"] for m in r["inert_matchers"]}
            assert p_targets.isdisjoint(i_targets), f"Overlap planted vs inert in {cid}"

            for m in r["planted_matchers"]:
                assert _matcher_exists_in_state(r["state"], m), f"Missing planted in {cid}: {m}"
                if r["state_without_planted"] is not None:
                    assert not _matcher_exists_in_state(r["state_without_planted"], m), f"Planted remained in wo: {cid} {m}"
                if m["kind"] == "text_substring" and r["lang"] != "zh":
                    assert not _ABBREV_RE.search(m["target"]), f"Abbreviation in planted: {cid} {m['target']}"

            for m in r["inert_matchers"]:
                assert _matcher_exists_in_state(r["state"], m), f"Missing inert in {cid}: {m}"
                if r["state_without_planted"] is not None:
                    assert _matcher_exists_in_state(r["state_without_planted"], m), f"Inert dropped from wo: {cid} {m}"

            if r["state_without_planted"] is not None:
                assert r["state"] != r["state_without_planted"]

            # Guard pure JSON against accidental multi-sentence B2 splitting
            if r["format"] == "json" and isinstance(r["state"], dict):
                for p, v in _walk_leaves(r["state"]):
                    if isinstance(v, str):
                        assert ". " not in v, f"Unexpected '. ' in pure JSON {cid}.{p}"
                        # No internal CJK sentence break (trailing single '。' is fine, internal is forbidden)
                        core = v[:-1] if v.endswith("。") else v
                        assert "。" not in core and "！" not in core and "？" not in core, (
                            f"Internal CJK sentence break in pure JSON {cid}.{p}: {v!r}"
                        )

            if fname == "calib_e2b.jsonl":
                assert len(r["inert_matchers"]) == 8
                calib_inerts.update(i_targets)
            else:
                eval_inerts.update(i_targets)

    assert calib_inerts.isdisjoint(eval_inerts), f"Inert leakage: {calib_inerts & eval_inerts}"

    fam_counts: dict[str, int] = {}
    for r in ev:
        fam_counts[r["trap_family"]] = fam_counts.get(r["trap_family"], 0) + 1
    assert fam_counts == {
        "T1": 72,
        "T2": 36,
        "T3": 48,
        "T4": 24,
        "T5_AND": 24,
        "T5_MULTI": 24,
        "T7": 24,
    }, fam_counts

    t1_t3_inert = sum(len(r["inert_matchers"]) for r in ev if r["trap_family"] in ("T1", "T3"))
    assert t1_t3_inert == 720, f"Expected 720 T1+T3 inert fragments, got {t1_t3_inert}"

    for r in ev:
        if r["trap_family"] == "T7":
            tok = r["trap_meta"]["approx_tokens"]
            assert 1200 <= tok <= 2400, f"T7 approx_tokens out of [1200, 2400] in {r['case_id']}: {tok}"
            assert 26 <= r["trap_meta"]["n_fragments"] <= 35
            assert 6 <= r["trap_meta"]["n_groups"] <= 8

    return {
        "calib_cases": len(calib),
        "calib_inert_total": sum(len(r["inert_matchers"]) for r in calib),
        "eval_cases": len(ev),
        "eval_by_family": fam_counts,
        "eval_t1_t3_inert_total": t1_t3_inert,
        "languages": list(E2B_LANGS),
    }


def build_all_e2b_splits(
    calib_seed: int = CALIB_E2B_SEED,
    eval_seed: int = EVAL_E2B_SEED,
) -> dict[str, list[dict[str, Any]]]:
    splits = {
        "calib_e2b.jsonl": build_calib_e2b(seed=calib_seed),
        "eval_e2b.jsonl": build_eval_e2b(seed=eval_seed),
    }
    validate_e2b_splits(splits)
    return splits


def write_e2b_suite(
    out_dir: str | Path,
    calib_seed: int = CALIB_E2B_SEED,
    eval_seed: int = EVAL_E2B_SEED,
) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    splits = build_all_e2b_splits(calib_seed=calib_seed, eval_seed=eval_seed)
    summary = validate_e2b_splits(splits)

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
    parser = argparse.ArgumentParser(description="Build deterministic Stage E2b 6-language dataset & trap suite.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw/e2b_dev"))
    parser.add_argument("--calib-seed", type=int, default=CALIB_E2B_SEED)
    parser.add_argument("--eval-seed", type=int, default=EVAL_E2B_SEED)
    args = parser.parse_args()

    result = write_e2b_suite(out_dir=args.out_dir, calib_seed=args.calib_seed, eval_seed=args.eval_seed)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
