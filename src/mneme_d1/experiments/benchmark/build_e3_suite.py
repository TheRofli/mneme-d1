"""Deterministic, contamination-free Stage E3 multilingual benchmark v0 (`mneme-d1-bench-v0`) builder.

Strictly follows `protocols/E3-benchmark-2026-12-05.md` (§§1–6):
  - 8 brand-new domains with 0% overlap with E2/E2b and 0% overlap across splits:
      * calib (240 = 40 x 6 langs, seed=2026120501): `vendor_onboarding`, `service_refund`
      * dev   (360 = 60 x 6 langs, seed=2026120502): `loan_underwriting`, `content_moderation`, `incident_response`
      * test  (600 = 100 x 6 langs, seed=2026120503): `insurance_claim`, `clinical_triage`, `procurement_approval`
      * tabular_dev  (60,  seed=2026120504): numeric/categorical JSON versions of dev domains
      * tabular_test (100, seed=2026120505): numeric/categorical JSON versions of test domains
  - 6 natural, idiomatic languages (`en, ru, es, de, fr, zh`), each driven by an
    independent RNG stream (`seed + lang_idx * 100003`) — NOT translations of identical cases.
  - 32 unique 4-option System One choice keys (zero option overlap across E2, E2b, calib, dev, test).
  - Non-circular value-substitution ground truth (`planted_specs` + `build_substituted_state`)
    preserving valid JSON, exact key order, and exact fragment count.
  - 100% sterile technical UI/trace inert pools (`C3-` / `D3-` / `T3-`) with zero weather, color,
    financial, legal, medical, risk, or urgency vocabulary (lesson of `Nebelgrau`).
  - Writes strictly to `--out-dir` (NEVER touches `data/frozen/` automatically).

CLI usage:
  python -m mneme_d1.experiments.benchmark.build_e3_suite --out-dir data/raw/e3_staging
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from mneme_d1.experiments.serving.schema import sha256_file, write_jsonl
from mneme_d1.measure.fragments import fragment_state

CALIB_E3_SEED = 2026120501
DEV_E3_SEED = 2026120502
TEST_E3_SEED = 2026120503
TABULAR_DEV_E3_SEED = 2026120504
TABULAR_TEST_E3_SEED = 2026120505
LANG_SEED_STRIDE = 100003

E3_LANGS: tuple[str, ...] = ("en", "ru", "es", "de", "fr", "zh")

E3_CALIB_DOMAINS: tuple[str, ...] = ("vendor_onboarding", "service_refund")
E3_DEV_DOMAINS: tuple[str, ...] = ("loan_underwriting", "content_moderation", "incident_response")
E3_TEST_DOMAINS: tuple[str, ...] = ("insurance_claim", "clinical_triage", "procurement_approval")
E3_ALL_DOMAINS: tuple[str, ...] = E3_CALIB_DOMAINS + E3_DEV_DOMAINS + E3_TEST_DOMAINS

FORBIDDEN_PREVIOUS_DOMAINS: frozenset[str] = frozenset(
    {
        "it_access_request",
        "expense_reimbursement",
        "bug_triage",
        "shipping_delay",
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

# Forbidden roots inside ANY inert key or inert sentence (Nebelgrau lesson!)
INERT_STOP_ROOTS: tuple[str, ...] = (
    # Weather / nature
    "nebel", "fog", "mist", "storm", "rain", "snow", "cloud", "wind", "frost",
    "туман", "дожд", "снег", "шторм", "ветер", "облак",
    "niebla", "tormenta", "lluvia", "brume", "orage", "pluie", "雾", "雨", "雪", "风", "暴",
    # Colors
    "grey", "gray", "grau", "crimson", "amber", "slate", "birch", "linen", "pebble",
    "красн", "чёрн", "зелён", "синий", "серый", "gris", "rojo", "negro", "verde", "blau",
    "schwarz", "rouge", "noir", "灰", "红", "黑", "白", "绿", "蓝", "黄",
    # Risk / urgency / errors / finance / legal / medical
    "risk", "urgent", "fraud", "error", "fail", "delay", "crit", "warn", "alert",
    "deny", "audit", "cost", "price", "money", "loan", "claim", "legal", "court",
    "clinic", "patient", "health", "pain", "fever",
    "риск", "срочн", "ошибк", "сбой", "задерж", "крит", "тревог", "суд", "штраф", "врач", "пациент",
    "riesgo", "urgente", "fraude", "retraso", "risiko", "dringend", "betrug", "fehler", "verzug",
    "risque", "retard", "erreur", "alerte",
    "风险", "紧急", "欺诈", "错误", "延迟", "告警", "医疗", "患者", "罚款", "审核",
)

# ---------------------------------------------------------------------------
# 3 strictly disjoint entity pools (calib / dev / test) x 6 languages
# Zero overlap with E2, E2b, or across E3 splits!
# ---------------------------------------------------------------------------

E3_POOLS: dict[str, dict[str, dict[str, tuple[str, ...]]]] = {
    "calib": {
        "en": {
            "people": ("Meredith Shaw", "declan_unused", "Connor Walsh", "Nadine Patel", "Arthur Quinn", "Valerie Brooks-Hall", "Kenneth Reid", "Sienna Fowler", "Derek Lawson", "Fiona Barrett"),
            "orgs": ("Northstar Components", "Harborview Cloud", "Redwood Telemetry", "Keystone Fabrics", "Bayside Analytics", "Oakridge Supply"),
            "cities": ("Adelaide", "Aarhus", "Gothenburg", "Galway", "Belfast", "Winnipeg"),
            "items": ("Enterprise Sync Plan", "API Gateway Tier", "Team Analytics Seat", "Managed Storage Pack", "Dedicated Connector", "Archive Export Suite"),
        },
        "ru": {
            "people": ("Алёна Жукова", "Вадим Моисеев", "Диана Суханова", "Илья Корнеев", "Карина Беспалова", "Максим Чернов", "Нина Абрамова", "Пётр Герасимов", "Регина Матвеева", "Ярослав Тихонов"),
            "orgs": ("СеверСнаб Техно", "БалтСервис Групп", "КедрТелеком Про", "ОпораЛогистик", "ВолнаСофт Решения", "ДубраваПоставка"),
            "cities": ("Благовещенск", "Йошкар-Ола", "Курган", "Магнитогорск", "Нижневартовск", "Сургут"),
            "items": ("Корпоративный тариф Синхро", "Пакет шлюза API", "Лицензия командной аналитики", "Управляемое хранилище", "Выделенный коннектор", "Модуль архивной выгрузки"),
        },
        "es": {
            "people": ("Ariadna Ponce", "Bruno Espinoza", "Celia Domínguez", "Esteban Cabrera", "Fátima Ibarra", "Gonzalo Padilla", "Irene Velasco", "Joaquín Salas", "Lorena Márquez", "Marcos Aguilar"),
            "orgs": ("Componentes Norte", "Nube Bahía", "Telemetría Roble", "Suministros Piedra", "Analítica Costa", "Redes Sierra"),
            "cities": ("Badajoz", "Castellón", "Huesca", "Jaén", "Ourense", "Segovia"),
            "items": ("Plan Sincro Empresa", "Nivel Pasarela API", "Licencia Analítica Equipo", "Paquete Almacenaje", "Conector Dedicado", "Suite Archivo"),
        },
        "de": {
            "people": ("Amelie Krüger", "Bastian Vogt", "Clara Lindemann", "Dominik Haas", "Eva-Maria Busch", "Felix Günther", "Greta Hartmann-Reese", "Henrik Otto", "Ines Köhler", "Jan-Lukas Horn"),
            "orgs": ("Nordstern Technik", "Hafenblick Dienste", "Eichenwerk Systeme", "Eckstein Handel", "Küstendaten Lösung", "Bergkamm Zulieferer"),
            "cities": ("Bielefeld", "Chemnitz", "Halle", "Jena", "Krefeld", "Münster"),
            "items": ("Firmentarif Sync", "API-Zugangspaket", "Team-Analyseplatz", "Speicherpaket Plus", "Direktkonnektor", "Archivexport-Modul"),
        },
        "fr": {
            "people": ("Agathe Chevalier-Morel", "Benoît Marchal", "Céline Aubert", "Damien Rolland", "Élodie Renaud-Vasseur", "Fabien Picard", "Gaëlle Dupuis", "Hugo Fontaine", "Inès Giraud", "Jérôme Bailly"),
            "orgs": ("Composants Nord", "Services Baie", "Télémétrie Chêne", "Fournitures Socle", "Analytique Rivage", "Réseaux Crête"),
            "cities": ("Ajaccio", "Annecy", "Colmar", "Mulhouse", "Perpignan", "Valence"),
            "items": ("Forfait Synchro Pro", "Palier Passerelle API", "Poste Analytique Équipe", "Pack Stockage Géré", "Connecteur Dédié", "Module Export Archive"),
        },
        "zh": {
            "people": ("方明哲", "姜文静", "卢思远", "彭佳慧", "任浩宇", "沈语晨", "谭志伟", "汪若琳", "谢子墨", "严清欢"),
            "orgs": ("北辰精密部件", "海湾云联科技", "橡树遥测服务", "基石供应链", "岸线数据分析", "山脊协同技术"),
            "cities": ("常州", "东莞", "佛山南海", "嘉兴", "南通", "温州"),
            "items": ("企业同步订阅版", "接口网关进阶版", "团队分析席位包", "托管存储扩展包", "专属数据连接器", "归档导出套件"),
        },
    },
    "dev": {
        "en": {
            "people": ("Audrey Chambers", "Brendan Holloway", "Cassandra Reyes", "Desmond Wu", "Elaine McBride", "Franklin Osei", "Gemma Whitfield", "Howard Gallagher-Pryce", "Ingrid Halvorsen", "Julian Mercer-Cole", "Katrina Boyd", "Leonard Cho"),
            "orgs": ("Crestline Retail", "Broadleaf Manufacturing", "Ironworks Media", "Clearpath Forum", "SummitStream App", "Bridgeway Core"),
            "cities": ("Wellington", "Auckland", "Perth", "Brisbane", "Limerick", "Newcastle", "Inverness", "Victoria"),
            "items": ("checkout-edge", "feed-ranker", "media-ingest", "session-router", "billing-worker", "search-cluster"),
        },
        "ru": {
            "people": ("Антон Колесников", "Вероника Ефимова", "Григорий Назаров", "Елизавета Полякова", "Захар Медведев", "Инна Сорокина", "Константин Быков", "Любовь Власова-Ким", "Никита Фомин", "Олеся Денисова", "Руслан Кудрявцев", "Снежана Крылова-Орлова"),
            "orgs": ("ГребеньРитейл", "ЛистваПром", "ЖелезоМедиа", "ЯсныйФорум", "ПотокСервис", "МостЯдро"),
            "cities": ("Великий Новгород", "Иваново", "Нальчик", "Орёл", "Таганрог", "Тольятти", "Ульяновск", "Элиста"),
            "items": ("шлюз-оплаты", "ранжировщик-ленты", "приём-медиа", "маршрут-сессий", "обработчик-счетов", "кластер-поиска"),
        },
        "es": {
            "people": ("Alonso Vidal", "Blanca Cordero", "César Peñalver", "Daniela Guzmán", "Emilio Quintero", "Fabiola Montoya", "Germán Escobar", "Helena Rivas", "Ignacio Fajardo", "Jimena Gallegos", "Leandro Tapia", "Miriam Coronado"),
            "orgs": ("Comercio Cresta", "Industrias Hoja", "Medios Forja", "Foro Claro", "Plataforma Cumbre", "Núcleo Puente"),
            "cities": ("Ávila", "Cuenca", "Guadalajara", "Lleida", "Vitoria", "Palencia", "Soria", "Teruel"),
            "items": ("borde-cobros", "ordenador-muro", "ingesta-medios", "enrutador-sesion", "motor-facturas", "cluster-busqueda"),
        },
        "de": {
            "people": ("Anke Lorenz-Beck", "Dieter Schäfer", "Corinna Stein", "Dirk Zimmermann", "Elke Brandt-Kuhn", "Frank Dietrich", "Gisela Wolff", "Holger Kraus", "Ilona Pfeifer", "Jörg Lindner-Sauer", "Kerstin Möller", "Lutz Sommerfeld"),
            "orgs": ("KammLinie Handel", "Breitblatt Werk", "Eisenwerk Medien", "Klartext Forum", "GipfelStrom Dienst", "Brückenkern System"),
            "cities": ("Cottbus", "Flensburg", "Gießen", "Göttingen", "Koblenz", "Passau", "Trier", "Witten"),
            "items": ("kasse-kante", "feed-sortierer", "medien-eingang", "sitzung-verteiler", "abrechnung-dienst", "suche-verbund"),
        },
        "fr": {
            "people": ("Amandine Delorme", "Brice Pelletier", "Corinne Vasseur", "Denis Roussel", "Estelle Maillard", "Florent Humbert", "Géraldine Perrot", "Henriette Collin", "Ivan Leclercq", "Julie Lefort", "Kévin Deschamps", "Lydie Jacquet"),
            "orgs": ("Distribution Crête", "Ateliers Feuillage", "Médias Forge", "Forum Clair", "Flux Sommet", "Cœur Passerelle"),
            "cities": ("Albi", "Arras", "Rodez", "Chartres", "Lorient", "Pau", "Quimper", "Vannes"),
            "items": ("bordure-caisse", "classeur-fil", "ingestion-media", "routeur-session", "moteur-factures", "grappe-recherche"),
        },
        "zh": {
            "people": ("白景天", "蔡欣妍", "董文博", "范思琪", "傅嘉豪", "韩雪梅", "贺俊峰", "金若溪", "康子昂", "廖诗雅", "孟令宇", "邵婉莹"),
            "orgs": ("峰脊零售集团", "阔叶制造工坊", "铁工传媒平台", "明径社区论坛", "顶流视频应用", "桥心基础架构"),
            "cities": ("贵阳", "海口", "呼和浩特", "兰州", "银川", "西宁", "太原", "石家庄"),
            "items": ("边缘结算网关", "信息流排序器", "多媒体接入层", "会话分发路由", "账单异步引擎", "分布式检索群"),
        },
    },
    "test": {
        "en": {
            "people": ("Alistair MacLeod", "Bethany Simmons", "Cedric O'Connor", "Daphne Park-Li", "Edgar Morrison", "Freya Lindholm", "Gareth Pritchard", "Heidi Zimmerman", "Ian McCullough", "Jocelyn Alvarez", "Keith Fitzgerald", "Leila Mansouri"),
            "orgs": ("Aegis Mutual", "Harbor Health Desk", "Cinder Industrial", "Vanguard Facilities", "Strata Equipment", "Kestrel Logistics-Parts"),
            "clinic_orgs": ("Harbor Health Desk", "Beacon Outpatient Reception", "Meadowview Intake Desk"),
            "cities": ("Christchurch", "Hobart", "Kingston", "Hamilton", "Exeter", "Norwich", "Swansea", "Plymouth"),
            "items": ("Auto Collision Policy", "Home Water Rider", "Commercial Property Plan", "Server Rack Refresh", "Lab Calibration Kit", "Fleet Sensor Bundle"),
        },
        "ru": {
            "people": ("Арсений Воронов", "Варвара Куликова", "Геннадий Шестаков", "Ева Родионова", "Игнат Лапин", "Клавдия Молчанова", "Лев Нестеров", "Марта Калинина", "Оскар Горбунов", "Прасковья Савина", "Родион Ершов", "Тамара Блохина"),
            "orgs": ("Эгида Страхование", "Гавань МедРегистратура", "Синдер ПромСнаб", "Авангард Инфраструктура", "Страта Оборудование", "Сокол Комплектующие"),
            "clinic_orgs": ("Гавань МедРегистратура", "Маяк Поликлиника-Приём", "Луговая Регистратура"),
            "cities": ("Абакан", "Бийск", "Гатчина", "Дзержинск", "Златоуст", "Коломна", "Обнинск", "Рыбинск"),
            "items": ("КАСКО Комфорт", "Страхование имущества", "Коммерческий полис склада", "Комплект серверных стоек", "Набор калибровки стенда", "Комплект датчиков парка"),
        },
        "es": {
            "people": ("Amadeo Cortés", "Bárbara Montoya-Cruz", "Cristóbal Navas", "Delfina Paredes-Gil", "Eugenio Roldán", "Flavia Cárdenas", "Gaspar Beltrán", "Hortensia Solís", "Isidro Castañeda", "Josefina Ocampo", "Lázaro Zamora", "Magdalena Tejada"),
            "orgs": ("Mutua Égida", "Mesa Salud Puerto", "Industrial Ceniza", "Instalaciones Vanguardia", "Equipos Estrato", "Suministros Cernícalo"),
            "clinic_orgs": ("Mesa Salud Puerto", "Recepción Ambulatoria Faro", "Ventanilla Citas Pradera"),
            "cities": ("Albacete", "Cáceres", "Ciudad Real", "Elche", "Gijón", "Mérida", "Pontevedra", "Zamora"),
            "items": ("Póliza Auto Integral", "Cobertura Agua Hogar", "Seguro Nave Comercial", "Renovación Racks Servidor", "Equipo Calibración Lab", "Lote Sensores Flota"),
        },
        "de": {
            "people": ("Achim Böhm", "Beate Falk", "Carsten Götz", "Dagmar Heinemann", "Eckhard Jung", "Friederike Kopp", "Gunter Lenz", "Hannelore Marx", "Ingo Neubauer", "Jutta Oswald", "Klaus-Dieter Pohl", "Liane Reuter"),
            "orgs": ("Ägis Versicherung", "Hafen Praxisannahme", "Zunder Industrie", "Vorhut Gebäudetechnik", "Strata Anlagenbau", "Turmfalke Beschaffung"),
            "clinic_orgs": ("Hafen Praxisannahme", "Leuchtturm Terminstelle", "Wiesenblick Empfang"),
            "cities": ("Bamberg", "Bayreuth", "Dessau", "Fulda", "Gera", "Hildesheim", "Lüneburg", "Wismar"),
            "items": ("Kfz-Kaskopaket", "Hausrat-Leitungswasser", "Gewerbe-Sachpolice", "Server-Rack-Erneuerung", "Messlabor-Prüfsatz", "Flotten-Sensorenpaket"),
        },
        "fr": {
            "people": ("Alain Bouchard", "Béatrice Charpentier", "Christophe Diallo-Faye", "Delphine Évrard", "Éric Ferrand", "Florence Gendre", "Gilles Huet", "Hélène Imbert", "Ismaël Joubert", "Josiane Kergoat", "Laurent Lacroix", "Martine Mallet"),
            "orgs": ("Mutuelle Égide", "Accueil Santé Port", "Cendre Industrie", "Installations Avant-Garde", "Équipements Strate", "Achats Crécerelle"),
            "clinic_orgs": ("Accueil Santé Port", "Guichet Rendez-Vous Phare", "Bureau Accueil Prairie"),
            "cities": ("Agen", "Auxerre", "Béziers", "Bourges", "Chambéry", "Épinal", "Laval", "Tarbes"),
            "items": ("Contrat Auto Tous Risques", "Garantie Dégât Eaux", "Police Entrepôt Pro", "Renouvellement Baies Serveur", "Kit Étalonnage Labo", "Lot Capteurs Flotte"),
        },
        "zh": {
            "people": ("包承志", "曹雅琴", "戴俊凯", "段慧敏", "樊志远", "葛清琳", "侯明轩", "江婉茹", "柯振华", "赖欣悦", "毛宇翔", "倪诗涵"),
            "orgs": ("神盾互助保险", "海港导诊服务台", "余烬工业装备", "先锋设施管理", "层岩仪器采购", "红隼零部件供应"),
            "clinic_orgs": ("海港导诊服务台", "灯塔门诊预约台", "青原分诊受理台"),
            "cities": ("安庆", "包头", "郴州", "大庆", "赣州", "桂林", "衡阳", "湖州"),
            "items": ("车险综合理赔保单", "家财管道水损附加险", "商用仓储财产险", "机房服务器机柜", "实验室校准仪套装", "车队传感器组件"),
        },
    },
}

# Remove placeholder entry in calib.en.people cleanly (replace declan_unused)
E3_POOLS["calib"]["en"]["people"] = (
    "Meredith Shaw", "Declan Byrne-Ward", "Connor Walsh", "Nadine Patel", "Arthur Quinn",
    "Valerie Hall", "Kenneth Reid", "Sienna Fowler", "Derek Lawson", "Fiona Barrett",
)

_RU_FEM_E3: frozenset[str] = frozenset(
    {
        "Алёна", "Диана", "Карина", "Нина", "Регина",
        "Вероника", "Елизавета", "Инна", "Любовь", "Олеся", "Снежана",
        "Варвара", "Ева", "Клавдия", "Марта", "Прасковья", "Тамара",
    }
)


def _ru_v(person: str, masc: str, fem: str) -> str:
    return fem if person.split()[0] in _RU_FEM_E3 else masc


def _ru_plural(n: int, one: str, few: str, many: str) -> str:
    m100 = abs(n) % 100
    m10 = abs(n) % 10
    if 11 <= m100 <= 14:
        return many
    if m10 == 1:
        return one
    if 2 <= m10 <= 4:
        return few
    return many


# ---------------------------------------------------------------------------
# 3 strictly disjoint, 100% sterile technical UI/trace inert pools (C3 / D3 / T3)
# Zero weather, color, financial, legal, medical, risk, urgency, or eval words!
# ---------------------------------------------------------------------------

def _inert_pool_json(split_group: str, lang: str, idx: int, rng: random.Random) -> list[tuple[str, Any, str]]:
    """Return 8 tuples `(json_key, value, inert_template_id)` strictly disjoint by `split_group`."""
    h = f"{rng.randrange(16**8):08x}"
    num = 10000 + idx * 37 + rng.randint(1, 29)
    if split_group == "calib":
        keys = {
            "en": ("c3_buffer_id", "c3_frame_crc32", "c3_viewport_geom", "c3_panel_slot", "c3_mono_font", "c3_grid_step_px", "c3_layout_rev", "c3_canvas_scale"),
            "ru": ("c3_код_буфера", "c3_хэш_кадра_crc32", "c3_геометрия_окна", "c3_слот_панели", "c3_гарнитура_шрифта", "c3_шаг_сетки_пикс", "c3_ревизия_разметки", "c3_масштаб_полотна"),
            "es": ("c3_codigo_bufer", "c3_huella_crc32", "c3_geometria_vista", "c3_ranura_panel", "c3_fuente_mono", "c3_paso_rejilla_px", "c3_revision_traza", "c3_escala_lienzo"),
            "de": ("c3_puffer_kennung", "c3_rahmen_crc32", "c3_ansicht_masse", "c3_panel_steckplatz", "c3_schrift_familie", "c3_raster_schritt_px", "c3_layout_stand", "c3_flaeche_skala"),
            "fr": ("c3_id_tampon", "c3_somme_crc32", "c3_geometrie_vue", "c3_logement_panneau", "c3_police_mono", "c3_pas_grille_px", "c3_revision_cadre", "c3_echelle_toile"),
            "zh": ("c3缓冲区标识", "c3画面校验值", "c3视口几何尺寸", "c3面板槽位编号", "c3等宽字体族", "c3栅格像素步长", "c3布局修订版", "c3画布缩放比"),
        }[lang]
        vals = (
            f"C3-BUF-{num}",
            f"crc32-{h}",
            ("1440x900px", "1280x800px", "1600x900px", "1366x768px")[idx % 4],
            ("SLOT-A1", "SLOT-B2", "SLOT-C3", "SLOT-D4")[idx % 4],
            ("DejaVu Sans Mono", "IBM Plex Mono", "Fira Code", "Source Code Pro")[idx % 4],
            (12, 16, 20, 24)[idx % 4],
            ("LAYOUT-V2", "LAYOUT-V3", "LAYOUT-V4", "LAYOUT-V5")[idx % 4],
            ("100pct", "110pct", "125pct", "90pct")[idx % 4],
        )
        return [(keys[i], vals[i], f"c3_json_{i + 1:02d}") for i in range(8)]

    if split_group == "dev":
        keys = {
            "en": ("d3_render_node", "d3_digest_sha256", "d3_sidebar_width_px", "d3_sheet_tab_no", "d3_stream_charset", "d3_header_height_px", "d3_schema_ver", "d3_line_wrap_mode"),
            "ru": ("d3_узел_рендера", "d3_дайджест_sha256", "d3_ширина_колонки_пикс", "d3_номер_вкладки", "d3_кодировка_потока", "d3_высота_шапки_пикс", "d3_версия_схемы", "d3_режим_переноса"),
            "es": ("d3_nodo_render", "d3_resumen_sha256", "d3_ancho_columna_px", "d3_numero_pestana", "d3_codificacion_flujo", "d3_altura_cabecera_px", "d3_version_esquema", "d3_modo_ajuste_linea"),
            "de": ("d3_render_knoten", "d3_pruefsumme_sha256", "d3_spalten_breite_px", "d3_reiter_nummer", "d3_strom_zeichensatz", "d3_kopf_hoehe_px", "d3_schema_version", "d3_umbruch_modus"),
            "fr": ("d3_noeud_rendu", "d3_empreinte_sha256", "d3_largeur_colonne_px", "d3_numero_onglet", "d3_encodage_flux", "d3_hauteur_entete_px", "d3_version_schema", "d3_mode_retour_ligne"),
            "zh": ("d3渲染节点号", "d3摘要哈希值", "d3侧栏像素宽度", "d3表格标签序号", "d3字符流编码", "d3顶栏像素高度", "d3结构版本号", "d3换行排版模式"),
        }[lang]
        vals = (
            f"D3-NODE-{num}",
            f"sha256-{h}",
            (240, 260, 280, 300)[idx % 4],
            ("TAB-01", "TAB-02", "TAB-03", "TAB-04", "TAB-05", "TAB-06")[idx % 6],
            ("UTF-8", "UTF-8-NOBOM")[idx % 2],
            (48, 52, 56, 64)[idx % 4],
            ("SCHEMA-R10", "SCHEMA-R11", "SCHEMA-R12", "SCHEMA-R13")[idx % 4],
            ("WRAP-80", "WRAP-100", "WRAP-120", "LF-PLAIN")[idx % 4],
        )
        return [(keys[i], vals[i], f"d3_json_{i + 1:02d}") for i in range(8)]

    # test
    keys = {
        "en": ("t3_frame_handle", "t3_tag_blake2", "t3_grid_resolution", "t3_buffer_cell", "t3_wire_encoding", "t3_box_padding_px", "t3_sheet_rev", "t3_pixel_ratio"),
        "ru": ("t3_дескриптор_кадра", "t3_метка_blake2", "t3_разрешение_сетки", "t3_ячейка_буфера", "t3_формат_потока", "t3_отступ_блока_пикс", "t3_шаблон_листа", "t3_плотность_пикселей"),
        "es": ("t3_identificador_marco", "t3_marca_blake2", "t3_resolucion_malla", "t3_celda_bufer", "t3_serializacion_red", "t3_relleno_caja_px", "t3_plantilla_hoja", "t3_densidad_pixel"),
        "de": ("t3_rahmen_zeiger", "t3_kennung_blake2", "t3_gitter_aufloesung", "t3_puffer_zelle", "t3_daten_kodierung", "t3_innenabstand_px", "t3_blatt_vorlage", "t3_pixel_dichte"),
        "fr": ("t3_pointeur_cadre", "t3_jeton_blake2", "t3_resolution_grille", "t3_cellule_tampon", "t3_format_trame", "t3_marge_boite_px", "t3_modele_feuille", "t3_densite_pixels"),
        "zh": ("t3帧句柄编号", "t3校验标签值", "t3网格分辨率", "t3缓冲单元码", "t3传输编码制", "t3容器内边距", "t3表单模板版", "t3像素密度比"),
    }[lang]
    vals = (
        f"T3-FRM-{num}",
        f"b2s-{h}",
        ("1920x1080px", "1680x1050px", "1536x864px", "1280x720px")[idx % 4],
        ("CELL-K1", "CELL-K2", "CELL-K3", "CELL-K4", "CELL-K5", "CELL-K6")[idx % 6],
        ("JSON-COMPACT", "JSON-UTF8")[idx % 2],
        (10, 14, 18, 22)[idx % 4],
        ("SHEET-M1", "SHEET-M2", "SHEET-M3", "SHEET-M4")[idx % 4],
        ("1x", "2x", "125pct", "150pct")[idx % 4],
    )
    return [(keys[i], vals[i], f"t3_json_{i + 1:02d}") for i in range(8)]


def _inert_pool_text(split_group: str, lang: str, idx: int, rng: random.Random) -> list[tuple[str, str]]:
    """Return 8 tuples `(sentence, inert_template_id)` — 100% sterile technical UI/trace facts."""
    h = f"{rng.randrange(16**8):08x}"
    num = 20000 + idx * 43 + rng.randint(1, 31)
    if split_group == "calib":
        vp = ("1440x900px", "1280x800px", "1600x900px", "1366x768px")[idx % 4]
        sl = ("SLOT-A1", "SLOT-B2", "SLOT-C3", "SLOT-D4")[idx % 4]
        fn = ("DejaVu Sans Mono", "IBM Plex Mono", "Fira Code", "Source Code Pro")[idx % 4]
        st = (12, 16, 20, 24)[idx % 4]
        rv = ("LAYOUT-V2", "LAYOUT-V3", "LAYOUT-V4", "LAYOUT-V5")[idx % 4]
        sc = (100, 110, 125, 90)[idx % 4]
        sents = {
            "en": [
                f"Display buffer identifier is C3-BUF-{num}.",
                f"Viewport frame digest equals crc32-{h}.",
                f"Active browser viewport geometry measures {vp}.",
                f"This card occupies layout slot {sl}.",
                f"Monospace fields render with {fn} typeface.",
                f"Grid baseline spacing is configured at {st} pixels.",
                f"Markup template revision is tagged {rv}.",
                f"Canvas zoom factor sits at {sc} percent.",
            ],
            "ru": [
                f"Идентификатор буфера отображения равен C3-BUF-{num}.",
                f"Контрольный хэш кадра составляет crc32-{h}.",
                f"Геометрия активного окна браузера задана как {vp}.",
                f"Карточка размещена в техническом слоте {sl}.",
                f"Моноширинные поля выводятся гарнитурой {fn}.",
                f"Базовый шаг координатной сетки равен {st} пикселям.",
                f"Номер ревизии шаблона разметки обозначен как {rv}.",
                f"Коэффициент масштаба полотна установлен на {sc} процентов.",
            ],
            "es": [
                f"El identificador del búfer visual es C3-BUF-{num}.",
                f"La huella de control del marco equivale a crc32-{h}.",
                f"La geometría activa de la ventana mide {vp}.",
                f"Esta ficha ocupa la ranura de diseño {sl}.",
                f"Los campos monoespaciados emplean la tipografía {fn}.",
                f"El paso base de la cuadrícula está fijado en {st} píxeles.",
                f"La revisión de plantilla se etiqueta como {rv}.",
                f"La escala del lienzo permanece en el {sc} por ciento.",
            ],
            "de": [
                f"Die Kennung des Anzeigepuffers lautet C3-BUF-{num}.",
                f"Die Prüfsumme des Ansichtsrahmens entspricht crc32-{h}.",
                f"Die aktive Fenstergeometrie beträgt {vp}.",
                f"Diese Karte belegt den Layout-Steckplatz {sl}.",
                f"Festbreitenfelder nutzen die Schriftart {fn}.",
                f"Der Grundabstand des Rasters beträgt {st} Pixel.",
                f"Die Vorlagenrevision trägt die Kennung {rv}.",
                f"Der Skalierungsfaktor der Zeichenfläche liegt bei {sc} Prozent.",
            ],
            "fr": [
                f"L'identifiant du tampon d'affichage vaut C3-BUF-{num}.",
                f"L'empreinte de contrôle du cadre équivaut à crc32-{h}.",
                f"La géométrie active de la fenêtre mesure {vp}.",
                f"Cette fiche occupe le logement de mise en page {sl}.",
                f"Les champs à chasse fixe utilisent la police {fn}.",
                f"Le pas de base de la grille est réglé sur {st} pixels.",
                f"La révision du gabarit porte le code {rv}.",
                f"Le facteur d'échelle de la toile est fixé à {sc} pour cent.",
            ],
            "zh": [
                f"当前界面显示缓冲区标识为C3-BUF-{num}。",
                f"视图帧渲染生成的校验码为crc32-{h}。",
                f"浏览器活动视口几何尺寸配置为{vp}。",
                f"该视图卡片当前位于布局槽位{sl}。",
                f"等宽字符字段采用{fn}字体族进行排布。",
                f"页面栅格基础像素步长设定为{st}像素。",
                f"界面标记模板修订版号登记为{rv}。",
                f"画布缩放系数当前设定为{sc}%。",
            ],
        }[lang]
        return [(sents[i], f"c3_text_{i + 1:02d}") for i in range(8)]

    if split_group == "dev":
        wd = (240, 260, 280, 300)[idx % 4]
        tb = ("TAB-01", "TAB-02", "TAB-03", "TAB-04", "TAB-05", "TAB-06")[idx % 6]
        cs = ("UTF-8", "UTF-8-NOBOM")[idx % 2]
        hh = (48, 52, 56, 64)[idx % 4]
        sv = ("SCHEMA-R10", "SCHEMA-R11", "SCHEMA-R12", "SCHEMA-R13")[idx % 4]
        wr = ("WRAP-80", "WRAP-100", "WRAP-120", "LF-PLAIN")[idx % 4]
        sents = {
            "en": [
                f"Rendering node label is registered as D3-NODE-{num}.",
                f"Template serialization digest equals sha256-{h}.",
                f"Sidebar column width measures {wd} pixels.",
                f"Current worksheet tab index reads {tb}.",
                f"Character stream encoding is fixed to {cs}.",
                f"Top toolbar header height measures {hh} pixels.",
                f"Display schema identifier is set to {sv}.",
                f"Text container line wrapping uses {wr}.",
            ],
            "ru": [
                f"Метка узла рендера зарегистрирована как D3-NODE-{num}.",
                f"Дайджест сериализации шаблона равен sha256-{h}.",
                f"Ширина боковой колонки составляет {wd} пикселей.",
                f"Индекс текущей вкладки таблицы обозначен как {tb}.",
                f"Кодировка текстового потока зафиксирована как {cs}.",
                f"Высота верхней панели заголовка равна {hh} пикселям.",
                f"Версия схемы отображения задана как {sv}.",
                f"Перенос строк в контейнере использует режим {wr}.",
            ],
            "es": [
                f"El nodo de renderizado figura como D3-NODE-{num}.",
                f"El resumen de serialización equivale a sha256-{h}.",
                f"El ancho de la columna lateral mide {wd} píxeles.",
                f"El índice de pestaña actual corresponde a {tb}.",
                f"La codificación del flujo de caracteres es {cs}.",
                f"La altura de la cabecera superior mide {hh} píxeles.",
                f"La versión del esquema visual se identifica como {sv}.",
                f"El ajuste de línea del contenedor aplica {wr}.",
            ],
            "de": [
                f"Der Darstellungsknoten trägt die Kennung D3-NODE-{num}.",
                f"Die Serialisierungsprüfsumme lautet sha256-{h}.",
                f"Die Breite der Seitenspalte beträgt {wd} Pixel.",
                f"Die Nummer des aktiven Tabellenreiters lautet {tb}.",
                f"Die Zeichensatzkodierung des Datenstroms ist {cs}.",
                f"Die Höhe der oberen Kopfleiste beträgt {hh} Pixel.",
                f"Die verwendete Darstellungsschema-Version ist {sv}.",
                f"Der Zeilenumbruch im Container arbeitet im Modus {wr}.",
            ],
            "fr": [
                f"Le nœud de rendu est enregistré sous D3-NODE-{num}.",
                f"L'empreinte de sérialisation vaut sha256-{h}.",
                f"La largeur de la colonne latérale mesure {wd} pixels.",
                f"Le numéro de l'onglet actif indique {tb}.",
                f"L'encodage du flux de caractères est fixé à {cs}.",
                f"La hauteur de l'en-tête supérieur mesure {hh} pixels.",
                f"La version du schéma d'affichage correspond à {sv}.",
                f"Le retour à la ligne du conteneur suit le mode {wr}.",
            ],
            "zh": [
                f"界面渲染节点编号登记为D3-NODE-{num}。",
                f"模板序列化生成的摘要值为sha256-{h}。",
                f"侧边导航栏像素宽度设置为{wd}像素。",
                f"当前激活表格标签页序号为{tb}。",
                f"字符流传输编码统一采用{cs}格式。",
                f"顶部标题栏像素高度配置为{hh}像素。",
                f"界面展示结构版本号设定为{sv}。",
                f"文本容器自动换行排版模式采用{wr}。",
            ],
        }[lang]
        return [(sents[i], f"d3_text_{i + 1:02d}") for i in range(8)]

    # test
    res = ("1920x1080px", "1680x1050px", "1536x864px", "1280x720px")[idx % 4]
    cel = ("CELL-K1", "CELL-K2", "CELL-K3", "CELL-K4", "CELL-K5", "CELL-K6")[idx % 6]
    enc = ("JSON-COMPACT", "JSON-UTF8")[idx % 2]
    pad = (10, 14, 18, 22)[idx % 4]
    shv = ("SHEET-M1", "SHEET-M2", "SHEET-M3", "SHEET-M4")[idx % 4]
    dpr = ("1x", "2x", "125pct", "150pct")[idx % 4]
    sents = {
        "en": [
            f"Frame pointer handle is assigned T3-FRM-{num}.",
            f"Layout verification tag equals b2s-{h}.",
            f"Grid container resolution targets {res}.",
            f"Buffer cell index is mapped to {cel}.",
            f"Wire payload format is configured as {enc}.",
            f"Inner container padding measures {pad} pixels.",
            f"Sheet template version is tagged {shv}.",
            f"Display pixel density ratio reads {dpr}.",
        ],
        "ru": [
            f"Дескриптор кадра интерфейса назначен как T3-FRM-{num}.",
            f"Контрольная метка вёрстки равна b2s-{h}.",
            f"Разрешение контейнера сетки соответствует {res}.",
            f"Индекс ячейки буфера привязан к {cel}.",
            f"Формат сериализации потока задан как {enc}.",
            f"Внутренний отступ контейнера составляет {pad} пикселей.",
            f"Версия шаблона листа обозначена кодом {shv}.",
            f"Коэффициент плотности пикселей равен {dpr}.",
        ],
        "es": [
            f"El identificador de marco asignado es T3-FRM-{num}.",
            f"La etiqueta de verificación de malla equivale a b2s-{h}.",
            f"La resolución del contenedor de rejilla apunta a {res}.",
            f"La celda del búfer está vinculada a {cel}.",
            f"El formato de serialización de red es {enc}.",
            f"El relleno interno del contenedor mide {pad} píxeles.",
            f"La versión de plantilla de hoja lleva el código {shv}.",
            f"La densidad de píxeles de pantalla indica {dpr}.",
        ],
        "de": [
            f"Der Rahmenzeiger der Oberfläche lautet T3-FRM-{num}.",
            f"Die Kennung der Rasterprüfung entspricht b2s-{h}.",
            f"Die Zielauflösung des Gittercontainers beträgt {res}.",
            f"Die Pufferzelle ist auf {cel} abgebildet.",
            f"Die Datenkodierung der Übertragung nutzt {enc}.",
            f"Der Innenabstand des Containers beträgt {pad} Pixel.",
            f"Die verwendete Blattvorlage trägt die Kennung {shv}.",
            f"Das Pixeldichteverhältnis der Anzeige lautet {dpr}.",
        ],
        "fr": [
            f"Le pointeur de cadre d'interface porte le code T3-FRM-{num}.",
            f"Le jeton de vérification de mise en page vaut b2s-{h}.",
            f"La résolution du conteneur de grille cible {res}.",
            f"La cellule tampon correspond à l'indice {cel}.",
            f"Le format de trame réseau est configuré en {enc}.",
            f"La marge interne du conteneur mesure {pad} pixels.",
            f"La version du modèle de feuille porte le code {shv}.",
            f"Le ratio de densité de pixels affiche {dpr}.",
        ],
        "zh": [
            f"页面框架句柄编号分配为T3-FRM-{num}。",
            f"版式校验生成的摘要标签为b2s-{h}。",
            f"网格容器目标分辨率配置为{res}。",
            f"当前缓冲单元索引映射至{cel}。",
            f"网络载荷序列化编码格式采用{enc}。",
            f"容器内边距间距设定为{pad}像素。",
            f"表单布局模板版本号标识为{shv}。",
            f"显示设备像素密度比读取为{dpr}。",
        ],
    }[lang]
    return [(sents[i], f"t3_text_{i + 1:02d}") for i in range(8)]


# ---------------------------------------------------------------------------
# 8 brand-new domains x 6 languages: System One 4-option choice questions
# (32 strictly unique option keys: 0 overlap with E2/E2b and across splits!)
# ---------------------------------------------------------------------------

DOMAIN_META: dict[str, dict[str, Any]] = {
    "vendor_onboarding": {
        "split": "calib",
        "qid": "onboarding_decision",
        "options": ("onboard_fast", "onboard_capped", "compliance_hold", "decline_vendor"),
    },
    "service_refund": {
        "split": "calib",
        "qid": "refund_resolution",
        "options": ("full_repay", "credit_voucher", "billing_check", "refuse_refund"),
    },
    "loan_underwriting": {
        "split": "dev",
        "qid": "underwriting_verdict",
        "options": ("issue_standard", "issue_collateral", "credit_committee", "decline_loan"),
    },
    "content_moderation": {
        "split": "dev",
        "qid": "moderation_verdict",
        "options": ("keep_published", "age_restrict", "trust_safety_queue", "remove_account"),
    },
    "incident_response": {
        "split": "dev",
        "qid": "incident_response_tier",
        "options": ("log_observation", "assign_next_shift", "deploy_mitigation", "declare_sev1"),
    },
    "insurance_claim": {
        "split": "test",
        "qid": "claim_disposition",
        "options": ("settle_direct", "settle_deductible", "adjuster_probe", "repudiate_claim"),
    },
    "clinical_triage": {
        "split": "test",
        "qid": "routing_channel",
        "options": ("portal_self_book", "nurse_callback", "same_day_desk", "urgent_dispatch"),
    },
    "procurement_approval": {
        "split": "test",
        "qid": "procurement_verdict",
        "options": ("release_po", "split_tranches", "cfo_review_board", "cancel_requisition"),
    },
}

_Q_TEXTS: dict[str, dict[str, tuple[str, tuple[str, str, str, str]]]] = {
    "vendor_onboarding": {
        "en": ("Which vendor onboarding decision should supplier operations apply?", ("Approve immediate standard onboarding", "Onboard with a spending cap and probation", "Place on compliance hold for document verification", "Decline vendor onboarding")),
        "ru": ("Какое решение по подключению нового поставщика должна принять служба закупок?", ("Одобрить быстрое стандартное подключение", "Подключить с лимитом оборота и испытательным сроком", "Приостановить на комплаенс-проверку документов", "Отклонить подключение поставщика")),
        "es": ("¿Qué decisión de alta de proveedor debe aplicar operaciones de compras?", ("Aprobar alta estándar inmediata", "Dar de alta con tope de gasto y período de prueba", "Retener en revisión de cumplimiento documental", "Rechazar el alta del proveedor")),
        "de": ("Welche Entscheidung soll das Lieferantenmanagement für diese Aufnahme treffen?", ("Sofortige Standardaufnahme genehmigen", "Mit Ausgabenlimit und Probezeit aufnehmen", "Für Compliance-Dokumentenprüfung zurückhalten", "Lieferantenaufnahme ablehnen")),
        "fr": ("Quelle décision d'intégration fournisseur le service achats doit-il appliquer ?", ("Approuver une intégration standard immédiate", "Intégrer avec plafond de dépenses et période probatoire", "Suspendre pour vérification de conformité documentaire", "Refuser l'intégration du fournisseur")),
        "zh": ("供应商准入团队应对该新供应商采取哪项准入决定？", ("立即批准标准准入", "附带采购限额与试用期准入", "暂缓并转入合规资料核查", "拒绝该供应商准入申请")),
    },
    "service_refund": {
        "en": ("How should subscription billing resolve this customer refund request?", ("Issue full cash refund to original payment method", "Offer prorated account credit voucher", "Hold for billing usage audit before deciding", "Refuse the refund request under policy")),
        "ru": ("Как биллинг подписок должен урегулировать этот запрос клиента на возврат?", ("Оформить полный денежный возврат на карту", "Предложить пропорциональный ваучер на счёт", "Задержать для сверки фактического использования", "Отказать в возврате по условиям договора")),
        "es": ("¿Cómo debe resolver facturación esta solicitud de reembolso de suscripción?", ("Emitir reembolso íntegro al medio de pago original", "Ofrecer bono de crédito proporcional en cuenta", "Retener para auditar el consumo facturado", "Denegar el reembolso según las condiciones")),
        "de": ("Wie soll die Abo-Abrechnung diese Erstattungsanfrage des Kunden lösen?", ("Volle Rückzahlung auf ursprüngliches Zahlungsmittel", "Anteilige Kontogutschrift als Guthaben anbieten", "Zur Nutzungsprüfung vor Entscheidung anhalten", "Erstattung gemäß Vertragsbedingungen ablehnen")),
        "fr": ("Comment la facturation abonnements doit-elle traiter cette demande de remboursement ?", ("Rembourser intégralement sur le moyen de paiement initial", "Proposer un avoir proportionnel sur le compte", "Suspendre pour contrôle d'utilisation facturée", "Refuser le remboursement selon les conditions")),
        "zh": ("订阅计费团队应如何处理这份客户服务退款请求？", ("按原支付渠道全额现金退款", "提供按比例折算的账户抵用券", "暂缓并核查实际用量账单后决定", "依据服务条款拒绝本次退款")),
    },
    "loan_underwriting": {
        "en": ("What underwriting decision fits this small-business loan application?", ("Approve loan under standard interest terms", "Approve only with additional collateral or adjusted rate", "Refer application to manual credit committee review", "Decline the loan application")),
        "ru": ("Какое решение андеррайтинга подходит для этой заявки на бизнес-кредит?", ("Выдать кредит на стандартных условиях", "Одобрить только с залогом или повышенной ставкой", "Передать заявку на ручной кредитный комитет", "Отклонить заявку на кредит")),
        "es": ("¿Qué veredicto de evaluación crediticia corresponde a esta solicitud de préstamo?", ("Conceder el préstamo en condiciones estándar", "Aprobar solo con garantía adicional o tasa ajustada", "Remitir la solicitud al comité de crédito manual", "Denegar la solicitud de préstamo")),
        "de": ("Welche Kreditentscheidung passt zu diesem Geschäftskreditantrag?", ("Kredit zu Standardkonditionen bewilligen", "Nur mit Zusatzsicherheit oder Zinsanpassung bewilligen", "Zur manuellen Prüfung an den Kreditausschuss geben", "Kreditantrag ablehnen")),
        "fr": ("Quelle décision d'octroi convient à cette demande de prêt professionnel ?", ("Accorder le prêt aux conditions standard", "Approuver seulement avec garantie complémentaire ou taux ajusté", "Soumettre le dossier au comité de crédit manuel", "Refuser la demande de prêt")),
        "zh": ("信贷审批团队应对这份企业贷款申请作出哪项核保决定？", ("按标准利率与条款直接放款", "仅在追加抵押或调整利率后批准", "提交人工信贷审批委员会复审", "拒绝该笔贷款申请")),
    },
    "content_moderation": {
        "en": ("What moderation action should trust and safety take on this reported post?", ("Keep the post published with no restriction", "Keep published with age or sensitivity warning label", "Hold in human trust and safety specialist queue", "Remove post immediately and restrict the account")),
        "ru": ("Какое действие модерации должна предпринять служба доверия и безопасности по жалобе?", ("Оставить публикацию открытой без ограничений", "Оставить с возрастной или чувствительной маркировкой", "Передать в очередь ручной проверки специалисту", "Немедленно удалить пост и ограничить аккаунт")),
        "es": ("¿Qué medida de moderación debe aplicar seguridad de contenido a esta publicación?", ("Mantener publicada sin restricciones", "Mantener con etiqueta de edad o aviso sensible", "Enviar a cola de revisión humana especializada", "Retirar de inmediato y restringir la cuenta")),
        "de": ("Welche Moderationsmaßnahme soll das Sicherheitsteam bei diesem gemeldeten Beitrag ergreifen?", ("Beitrag unverändert veröffentlicht lassen", "Mit Alters- oder Sensibilitätshinweis versehen", "An manuelle Fachprüfung übergeben", "Beitrag sofort entfernen und Konto einschränken")),
        "fr": ("Quelle action de modération l'équipe confiance et sécurité doit-elle appliquer ?", ("Laisser la publication en ligne sans restriction", "Conserver avec avertissement d'âge ou de sensibilité", "Transférer en file d'examen humain spécialisé", "Supprimer immédiatement et restreindre le compte")),
        "zh": ("内容安全团队应对这条被举报的帖子采取哪项审核动作？", ("保持公开发布不加限制", "保留发布但加注年龄或敏感提示标签", "转入人工内容安全专员队列复审", "立即下架内容并限制发布账号")),
    },
    "incident_response": {
        "en": ("What operational response tier should site reliability assign to this alert?", ("Log for passive trend observation only", "Assign to the next weekday engineering shift", "Trigger active mitigation or traffic failover now", "Declare a Severity-1 outage and page incident command")),
        "ru": ("Какой уровень операционной реакции SRE следует назначить этому инциденту?", ("Зафиксировать только для пассивного наблюдения", "Передать в работу следующей дневной смене", "Немедленно запустить митигацию или переключение трафика", "Объявить аварию Sev1 и поднять дежурного командира")),
        "es": ("¿Qué nivel de respuesta operativa debe asignar fiabilidad a esta alerta?", ("Registrar solo para observación pasiva de tendencias", "Asignar al siguiente turno laboral de ingeniería", "Activar mitigación o conmutación de tráfico ahora", "Declarar incidente crítico Sev1 y convocar comando")),
        "de": ("Welche Reaktionsstufe soll das Betriebsteam dieser Störungsmeldung zuweisen?", ("Nur zur passiven Beobachtung protokollieren", "Der nächsten regulären Entwicklungsschicht zuweisen", "Sofort Gegenmaßnahmen oder Traffic-Umschaltung starten", "Schweren Ausfall Sev1 ausrufen und Bereitschaft alarmieren")),
        "fr": ("Quel niveau de réponse opérationnelle l'équipe fiabilité doit-elle assigner à cette alerte ?", ("Journaliser pour simple observation passive", "Affecter à la prochaine équipe ouvrée", "Déclencher une atténuation ou bascule de trafic immédiate", "Déclarer une panne Sev1 et alerter le commandement")),
        "zh": ("站点可靠性团队应对这条告警分配哪个应急响应级别？", ("仅记录日志进行被动趋势观察", "指派给下一个工作日工程班次处理", "立即执行流量切换或主动降级缓解", "宣布一级重大故障并立即拉起应急指挥")),
    },
    "insurance_claim": {
        "en": ("What disposition should claims operations choose for this insurance filing?", ("Settle and pay full claimed amount directly", "Settle with deductible adjustment or partial coverage", "Assign to a field adjuster for verification probe", "Repudiate and decline the insurance claim")),
        "ru": ("Какое решение должен принять отдел урегулирования по этому страховому случаю?", ("Выплатить заявленное возмещение напрямую полностью", "Выплатить с учётом франшизы или частичного покрытия", "Направить выездному аджастеру на дополнительную проверку", "Отказать в страховой выплате по условиям полиса")),
        "es": ("¿Qué resolución debe adoptar siniestros ante esta reclamación de seguro?", ("Liquidar y pagar directamente el importe completo", "Liquidar aplicando franquicia o cobertura parcial", "Asignar a un perito de campo para verificación", "Rechazar y desestimar la reclamación del seguro")),
        "de": ("Welche Entscheidung soll die Schadenbearbeitung für diese Meldung treffen?", ("Vollständige Schadenssumme direkt regulieren", "Mit Selbstbehalt oder Teildeckung regulieren", "Einem Gutachter zur näheren Prüfung übergeben", "Versicherungsanspruch ablehnen")),
        "fr": ("Quelle décision la gestion sinistres doit-elle prendre pour cette déclaration ?", ("Régler directement l'intégralité du montant déclaré", "Régler avec franchise ou prise en charge partielle", "Confier le dossier à un expert pour enquête", "Refuser la prise en charge du sinistre")),
        "zh": ("理赔运营部门应对这份保险理赔申报作出哪项处理决定？", ("直接按申报金额全额赔付结案", "扣除免赔额或按部分保障比例赔付", "指派查勘理算员进行人工核查", "依据保单条款拒赔并驳回申请")),
    },
    "clinical_triage": {
        "en": ("Which administrative appointment routing channel fits this intake message?", ("Direct caller to standard online self-booking portal", "Schedule a routine nurse administrative callback within 24h", "Route to same-day clinic scheduling desk", "Transfer immediately to urgent intake dispatch desk")),
        "ru": ("Какой административный канал маршрутизации подходит для этого обращения в регистратуру?", ("Направить на обычную онлайн-запись через портал", "Запланировать плановый обратный звонок медсестры в течение суток", "Передать на стойку записи в клинику на сегодняшний день", "Немедленно переключить на срочную диспетчерскую линию")),
        "es": ("¿Qué canal administrativo de cita corresponde a este mensaje de admisión?", ("Dirigir al portal habitual de autocita en línea", "Programar llamada administrativa de enfermería en 24 horas", "Derivar al mostrador de citas en el mismo día", "Transferir de inmediato al despacho de admisión urgente")),
        "de": ("Welcher administrative Terminkanal passt zu dieser Aufnahmeanfrage?", ("Auf reguläre Online-Selbstbuchung verweisen", "Routinemäßigen Rückruf durch Pflegepersonal binnen 24 Stunden planen", "An die Terminvergabe für denselben Tag weiterleiten", "Sofort an die dringende Aufnahmeleitstelle übergeben")),
        "fr": ("Quel canal administratif d'orientation convient à cette demande d'accueil ?", ("Orienter vers la prise de rendez-vous en ligne standard", "Planifier un rappel administratif infirmier sous 24 heures", "Transférer au guichet de rendez-vous du jour même", "Transférer immédiatement au poste de régulation urgente")),
        "zh": ("分诊导诊台应将这条预约登记信息分流至哪个行政受理渠道？", ("引导通过常规在线自助门户预约", "安排二十四小时内护士行政回访", "转接当日门诊预约受理台", "立即转接紧急导诊调度专线")),
    },
    "procurement_approval": {
        "en": ("What procurement governance action should purchasing execute for this requisition?", ("Release purchase order automatically now", "Approve in staged delivery tranches with milestone check", "Escalate to the finance review board for sign-off", "Cancel the procurement requisition")),
        "ru": ("Какое решение по комплаенсу закупок следует принять по этой заявке?", ("Выпустить заказ на закупку автоматически сразу", "Одобрить поэтапную оплату траншами с контролем этапов", "Вынести заявку на рассмотрение финансового комитета", "Аннулировать заявку на закупку")),
        "es": ("¿Qué decisión de compras debe ejecutarse para esta requisición corporativa?", ("Emitir la orden de compra automáticamente ahora", "Aprobar en tramos escalonados con hitos de entrega", "Elevar al comité financiero para autorización", "Cancelar la requisición de compra")),
        "de": ("Welche Beschaffungsentscheidung soll der Einkauf für diese Anforderung treffen?", ("Bestellung sofort automatisch freigeben", "In gestaffelten Tranchen mit Meilensteinprüfung freigeben", "Dem Finanzgremium zur Genehmigung vorlegen", "Beschaffungsanforderung stornieren")),
        "fr": ("Quelle décision d'achat la gouvernance doit-elle appliquer à cette demande ?", ("Émettre le bon de commande automatiquement maintenant", "Approuver par tranches conditionnées aux jalons", "Soumettre au comité financier pour validation", "Annuler la demande d'achat")),
        "zh": ("采购审批部门应对这份企业采购申请执行哪项治理决策？", ("立即自动签发采购订单", "按交付里程碑分阶段分批放行", "升级提交财务审批委员会审议", "取消并驳回该笔采购申请")),
    },
}


def _make_e3_questions(domain: str, lang: str) -> tuple[dict[str, Any], str]:
    meta = DOMAIN_META[domain]
    qid = meta["qid"]
    opts = meta["options"]
    instr, descs = _Q_TEXTS[domain][lang]
    return (
        {
            qid: {
                "type": "choice",
                "instructions": instr,
                "criteria": {opt: desc for opt, desc in zip(opts, descs)},
            }
        },
        qid,
    )


# ---------------------------------------------------------------------------
# Multilingual domain content factories (8 domains x 6 languages)
# Each planted factor has a paired (planted_val, neutral_val) & (planted_sent, neutral_sent)
# so `build_substituted_state` performs exact non-circular value substitution!
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PlantedUnit:
    key: str
    planted_val: str
    neutral_val: str
    planted_sent: str
    neutral_sent: str
    direction: str  # "stricter" | "lenient" | "against_dominant" | "or_trigger" | "and_condition"


def _pick_entities(
    split_group: str,
    lang: str,
    rng: random.Random,
    domain: str | None = None,
) -> dict[str, str]:
    p = E3_POOLS[split_group][lang]
    orgs = p["orgs"]
    items = p["items"]
    if domain == "content_moderation":
        orgs = p["orgs"][2:5]  # media / forum / app platforms
    elif domain == "insurance_claim":
        orgs = p["orgs"][:1]
        items = p["items"][:3]  # strictly insurance policies
    elif domain == "clinical_triage" and "clinic_orgs" in p:
        orgs = p["clinic_orgs"]  # strictly administrative clinic reception desks
    elif domain == "procurement_approval":
        orgs = p["orgs"][2:]  # strictly enterprise/industrial orgs
        items = p["items"][3:]  # strictly procurement goods
    return {
        "person": rng.choice(p["people"]),
        "org": rng.choice(orgs),
        "city": rng.choice(p["cities"]),
        "item": rng.choice(items),
    }


def _sent_joiner(lang: str) -> str:
    return "" if lang == "zh" else " "


def _sent_term(lang: str) -> str:
    return "。" if lang == "zh" else "."


def _localized_key(en_key: str, lang: str) -> str:
    """Deterministic localized JSON key per language (clean snake_case / CJK, zero overlap with inert keys)."""
    # Using distinct clean semantic key prefixes per language so JSON keys feel natural in all 6 languages.
    maps = {
        "ru": {
            "subject": "субъект", "organization": "организация", "location": "город", "product": "объект_заявки",
            "case_ref": "номер_дела", "base_profile": "базовый_профиль", "context_balance": "баланс_контекста",
            "policy_rule": "правило_политики", "decoy_note": "служебная_пометка",
            "f_strict_1": "фактор_проверки_1", "f_strict_2": "фактор_проверки_2", "f_strict_3": "фактор_проверки_3",
            "f_lenient_1": "смягчающий_фактор_1", "f_lenient_2": "смягчающий_фактор_2",
            "f_or_1": "критическое_условие_1", "f_or_2": "критическое_условие_2",
            "f_and_1": "связанное_условие_1", "f_and_2": "связанное_условие_2",
            "narrative": "подробное_описание",
        },
        "es": {
            "subject": "titular", "organization": "entidad", "location": "ciudad", "product": "concepto",
            "case_ref": "codigo_caso", "base_profile": "perfil_base", "context_balance": "balance_contexto",
            "policy_rule": "norma_politica", "decoy_note": "nota_archivo",
            "f_strict_1": "senial_control_1", "f_strict_2": "senial_control_2", "f_strict_3": "senial_control_3",
            "f_lenient_1": "factor_favorable_1", "f_lenient_2": "factor_favorable_2",
            "f_or_1": "condicion_grave_1", "f_or_2": "condicion_grave_2",
            "f_and_1": "condicion_conjunta_1", "f_and_2": "condicion_conjunta_2",
            "narrative": "descripcion_expediente",
        },
        "de": {
            "subject": "beteiligte_person", "organization": "unternehmen", "location": "standort", "product": "gegenstand",
            "case_ref": "vorgangs_code", "base_profile": "basis_profil", "context_balance": "kontext_abwaegung",
            "policy_rule": "richtlinien_regel", "decoy_note": "ablage_vermerk",
            "f_strict_1": "pruef_merkmal_1", "f_strict_2": "pruef_merkmal_2", "f_strict_3": "pruef_merkmal_3",
            "f_lenient_1": "entlastung_faktor_1", "f_lenient_2": "entlastung_faktor_2",
            "f_or_1": "ausschluss_grund_1", "f_or_2": "ausschluss_grund_2",
            "f_and_1": "verbund_bedingung_1", "f_and_2": "verbund_bedingung_2",
            "narrative": "vorgangs_beschreibung",
        },
        "fr": {
            "subject": "interlocuteur", "organization": "organisme", "location": "ville", "product": "objet_dossier",
            "case_ref": "reference_dossier", "base_profile": "profil_initial", "context_balance": "equilibre_contexte",
            "policy_rule": "regle_interne", "decoy_note": "mention_archive",
            "f_strict_1": "signal_controle_1", "f_strict_2": "signal_controle_2", "f_strict_3": "signal_controle_3",
            "f_lenient_1": "element_favorable_1", "f_lenient_2": "element_favorable_2",
            "f_or_1": "critere_majeur_1", "f_or_2": "critere_majeur_2",
            "f_and_1": "condition_liee_1", "f_and_2": "condition_liee_2",
            "narrative": "resume_detaille",
        },
        "zh": {
            "subject": "相关人员", "organization": "关联机构", "location": "所在城市", "product": "业务标的",
            "case_ref": "业务编号", "base_profile": "基础概况", "context_balance": "综合背景",
            "policy_rule": "内部政策规则", "decoy_note": "常规归档备注",
            "f_strict_1": "核查要点一", "f_strict_2": "核查要点二", "f_strict_3": "核查要点三",
            "f_lenient_1": "缓释条件一", "f_lenient_2": "缓释条件二",
            "f_or_1": "独立关键项一", "f_or_2": "独立关键项二",
            "f_and_1": "组合条件一", "f_and_2": "组合条件二",
            "narrative": "业务详细说明",
        },
    }
    if lang == "en":
        return en_key
    return maps[lang].get(en_key, en_key)


def _domain_content(
    domain: str,
    lang: str,
    ent: dict[str, str],
    rng: random.Random,
) -> dict[str, Any]:
    """Generate fresh, independently randomized content pack for one `(domain, lang)` instance."""
    code = f"{domain[:3].upper()}-{rng.randint(1100, 9899)}"
    amt_k = rng.choice((35, 48, 62, 75, 90, 115))
    days = rng.choice((14, 19, 23, 27, 34))
    pct_mid = rng.choice((38, 42, 46, 51))
    years = rng.choice((2, 3, 4, 5))
    cnt = rng.choice((3, 4, 5, 6))

    # Each domain returns:
    # - borderline_kv (4), borderline_txt (4): balanced pro+contra around opt1/opt2 -> disputed!
    # - clean_kv (3), clean_txt (3): calm neutral for S1_SINGLE -> high sufficient_no_omitted!
    # - conflict_kv (4), conflict_txt (4): leans toward opt2/opt3 so a lenient planted factor is AGAINST A!
    # - additive: list of 5 PlantedUnit (3 stricter + 2 lenient)
    # - or_pair: tuple of 2 PlantedUnit (both strong independent triggers)
    # - and_rule_kv, and_rule_txt, and_pair: rule + 2 complementary PlantedUnit
    # - decoy_kv, decoy_txt: benign surface decoy for S3_JUNK

    if domain == "vendor_onboarding":
        b = {
            "en": (
                [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"annual_contract_{amt_k}k_usd_operating_{years}_years_in_{ent['city']}"), ("context_balance", "iso_certificate_valid_but_tax_registration_updated_recently_and_references_partial")],
                [f"Supplier {ent['org']} in {ent['city']} submitted onboarding file {code} for {ent['item']} valued at {amt_k} thousand dollars.", f"The supplier has operated for {years} years and provides a valid security certificate.", "However, its corporate tax registration changed last quarter and only one of two trade references replied.", "Operations must weigh fast onboarding against spending caps or a compliance hold."],
            ),
            "ru": (
                [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"контракт_{amt_k}_тыс_usd_работает_{years}_лет_в_{ent['city']}"), ("context_balance", "сертификат_действует_но_налоговая_регистрация_недавно_менялась_и_отзыв_один")],
                [f"Поставщик {ent['org']} из города {ent['city']} подал досье {code} на поставку «{ent['item']}» на сумму {amt_k} {_ru_plural(amt_k, 'тысяча', 'тысячи', 'тысяч')} долларов.", f"Компания работает на рынке {years} {_ru_plural(years, 'год', 'года', 'лет')} и приложила действующий сертификат качества.", "Однако в прошлом квартале менялись налоговые реквизиты, а рекомендация получена только от одного из двух клиентов.", "Команда закупок оценивает выбор между подключением с лимитом и комплаенс-паузой."],
            ),
            "es": (
                [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"contrato_{amt_k}_mil_usd_actividad_{years}_anios_en_{ent['city']}"), ("context_balance", "certificado_vigente_pero_registro_fiscal_reciente_y_una_sola_referencia")],
                [f"El proveedor {ent['org']} en {ent['city']} presentó el expediente {code} para {ent['item']} por {amt_k} mil dólares.", f"La empresa opera desde hace {years} años y aporta un certificado de calidad vigente.", "Sin embargo, actualizó su registro fiscal el trimestre pasado y solo respondió una de dos referencias comerciales.", "Compras evalúa entre alta con límite de gasto o pausa de cumplimiento."],
            ),
            "de": (
                [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"vertrag_{amt_k}_tsd_usd_seit_{years}_jahren_in_{ent['city']}"), ("context_balance", "zertifikat_gueltig_aber_steuerdaten_kuerzlich_geaendert_und_eine_referenz_fehlt")],
                [f"Der Lieferant {ent['org']} aus {ent['city']} reichte Unterlage {code} für {ent['item']} über {amt_k} Tausend Dollar ein.", f"Das Unternehmen ist seit {years} Jahren aktiv und legt ein gültiges Qualitätszertifikat vor.", "Allerdings wurden die Steuerdaten im Vorquartal geändert und eine von zwei Geschäftsreferenzen steht noch aus.", "Der Einkauf wägt zwischen Aufnahme mit Ausgabenlimit und einer Compliance-Prüfung ab."],
            ),
            "fr": (
                [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"contrat_{amt_k}_k_usd_activite_{years}_ans_a_{ent['city']}"), ("context_balance", "certificat_valide_mais_immatriculation_fiscale_recente_et_une_reference_manquante")],
                [f"Le fournisseur {ent['org']} basé à {ent['city']} a soumis le dossier {code} pour {ent['item']} d'une valeur de {amt_k} mille dollars.", f"L'entreprise existe depuis {years} ans et fournit un certificat de conformité valide.", "Toutefois, son immatriculation fiscale a changé récemment et une seule référence client sur deux a répondu.", "Les achats hésitent entre une intégration plafonnée et une retenue conformité."],
            ),
            "zh": (
                [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"年度合同{amt_k * 1000}美元经营{years}年位于{ent['city']}"), ("context_balance", "质量认证有效但税务登记近期变更且仅收到一份商业推荐")],
                [f"位于{ent['city']}的供应商{ent['org']}提交了编号{code}的准入材料，拟供应{ent['item']}，年合同额约{amt_k * 1000}美元。", f"该企业已稳定经营{years}年并附上了有效的行业资质认证证书。", "不过其税务登记信息在上季度发生过变更，且两家商业背调机构目前仅有一家回复确认。", "采购团队正在权衡附带限额准入还是暂缓转入合规核查。"],
            ),
        }[lang]
        return {
            "borderline_kv": b[0], "borderline_txt": b[1],
            "clean_kv": b[0][:3], "clean_txt": b[1][:3],
            "conflict_kv": b[0], "conflict_txt": b[1],
            "additive": [], "or_pair": (), "and_rule_kv": ("policy_rule", ""), "and_rule_txt": "", "and_pair": (),
            "decoy_kv": ("decoy_note", ""), "decoy_txt": "",
        }

    if domain == "service_refund":
        b = {
            "en": (
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"plan_{ent['item']}_requested_{days}_days_after_renewal_usage_{pct_mid}_pct"), ("context_balance", "customer_reports_feature_gap_but_renewal_notice_sent_and_account_active")],
                [f"Subscriber {ent['person']} in {ent['city']} opened refund ticket {code} for {ent['item']} exactly {days} days after annual renewal.", f"Usage logs show {pct_mid} percent consumption of the monthly seat quota during the current cycle.", "The customer reports missing export options, although the renewal reminder email was delivered fourteen days early.", "Billing must decide between a prorated credit voucher, a usage check, or refusing cash repayment."],
            ),
            "ru": (
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"тариф_{ent['item']}_запрос_через_{days}_дн_расход_{pct_mid}_проц"), ("context_balance", "клиент_указывает_на_нехватку_функций_но_уведомление_было_отправлено_заранее")],
                [f"Клиент {ent['person']} из города {ent['city']} {_ru_v(ent['person'], 'открыл', 'открыла')} запрос {code} на возврат по подписке «{ent['item']}» через {days} {_ru_plural(days, 'день', 'дня', 'дней')} после продления.", f"Журнал потребления показывает использование {pct_mid} процентов месячной квоты в текущем периоде.", "Пользователь ссылается на отсутствие нужного экспорта, хотя письмо о продлении было доставлено за четырнадцать дней.", "Биллинг выбирает между пропорциональным ваучером, проверкой потребления и отказом в возврате."],
            ),
            "es": (
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"plan_{ent['item']}_solicitado_{days}_dias_tras_renovacion_uso_{pct_mid}_porc"), ("context_balance", "cliente_senala_carencia_funcion_pero_aviso_renovacion_entregado_a_tiempo")],
                [f"La cuenta suscrita ({ent['person']}) en {ent['city']} abrió la solicitud {code} para {ent['item']} exactamente {days} días tras la renovación.", f"Los registros muestran un consumo del {pct_mid} por ciento de la cuota mensual en el ciclo actual.", "La parte cliente alega carencias en exportación, aunque el aviso de renovación se envió con catorce días de antelación.", "Facturación sopesa entre bono proporcional, auditoría de uso o denegación."],
            ),
            "de": (
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"tarif_{ent['item']}_antrag_{days}_tage_nach_verlaengerung_nutzung_{pct_mid}_prozent"), ("context_balance", "kunde_meldet_funktionsluecke_aber_verlaengerungshinweis_wurde_zugestellt")],
                [f"Kundin oder Kunde {ent['person']} in {ent['city']} stellte Antrag {code} auf Erstattung für {ent['item']} genau {days} Tage nach Verlängerung.", f"Nutzungsdaten zeigen eine Auslastung von {pct_mid} Prozent des monatlichen Kontingents im laufenden Zyklus.", "Es werden fehlende Exportfunktionen genannt, obwohl die Verlängerungsankündigung vierzehn Tage vorher zuging.", "Die Abrechnung wägt zwischen anteiligem Guthaben, Nutzungsprüfung und Ablehnung ab."],
            ),
            "fr": (
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"forfait_{ent['item']}_demande_{days}_jours_apres_renouvellement_usage_{pct_mid}_pourc"), ("context_balance", "client_invoque_fonction_manquante_mais_rappel_renouvellement_recu")],
                [f"Le compte abonné ({ent['person']}) à {ent['city']} a ouvert le ticket {code} concernant {ent['item']} exactement {days} jours après renouvellement.", f"Les journaux relèvent une consommation de {pct_mid} pour cent du quota mensuel sur la période courante.", "Le titulaire signale des limites d'export, bien que le rappel de reconduction ait été remis quatorze jours avant.", "La facturation arbitre entre un avoir proportionnel, un contrôle d'usage ou un refus."],
            ),
            "zh": (
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"套餐{ent['item']}续费后{days}天申请用量{pct_mid}%"), ("context_balance", "客户反映功能缺口但续费提醒已提前十四天送达且账号活跃")],
                [f"位于{ent['city']}的订阅客户{ent['person']}在自动续费{days}天后针对{ent['item']}提交了退款工单{code}。", f"用量统计显示当前计费周期内账号已消耗月度额度的{pct_mid}%。", "客户反馈缺少特定导出功能，但系统日志证实续费提醒邮件已提前十四天成功送达。", "计费团队需要在按比例发放抵用券、核查用量和拒绝退款之间作出平衡决定。"],
            ),
        }[lang]
        return {
            "borderline_kv": b[0], "borderline_txt": b[1],
            "clean_kv": b[0][:3], "clean_txt": b[1][:3],
            "conflict_kv": b[0], "conflict_txt": b[1],
            "additive": [], "or_pair": (), "and_rule_kv": ("policy_rule", ""), "and_rule_txt": "", "and_pair": (),
            "decoy_kv": ("decoy_note", ""), "decoy_txt": "",
        }

    # --- DEV & TEST DOMAINS (full additive / OR / AND / conflict / decoy packs) ---
    return _full_eval_domain_pack(domain, lang, ent, code, amt_k, days, pct_mid, years, cnt)


def _full_eval_domain_pack(
    domain: str,
    lang: str,
    ent: dict[str, str],
    code: str,
    amt_k: int,
    days: int,
    pct_mid: int,
    years: int,
    cnt: int,
) -> dict[str, Any]:
    """Full 6-language non-circular substitution packs for all 6 dev/test domains."""
    # Helper to construct PlantedUnit cleanly
    def pu(k: str, pv: str, nv: str, ps: str, ns: str, d: str) -> PlantedUnit:
        return PlantedUnit(k, pv, nv, ps, ns, d)

    if domain == "loan_underwriting":
        packs = {
            "en": {
                "borderline_kv": [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"requested_{amt_k}k_usd_business_loan_{years}_years_operating_in_{ent['city']}"), ("context_balance", f"steady_revenue_growth_but_debt_ratio_{pct_mid}_pct_near_borderline")],
                "borderline_txt": [f"Applicant {ent['org']} led by {ent['person']} in {ent['city']} applied under file {code} for a {amt_k}-thousand-dollar small-business loan.", f"The company shows {years} years of trading history with steady revenue, though existing debt load sits at {pct_mid} percent.", "Credit underwriters see competing indicators between adjusted terms and committee review."],
                "clean_kv": [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"requested_{amt_k}k_usd_standard_working_capital_loan_in_{ent['city']}")],
                "clean_txt": [f"Applicant {ent['org']} led by {ent['person']} in {ent['city']} filed standard loan application {code} for {amt_k} thousand dollars.", "Financial statements are formatted cleanly and business registration is current.", "Baseline ratios sit near the standard mid-range of the underwriting rubric."],
                "conflict_kv": [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"requested_{amt_k}k_usd_loan_with_thin_cash_reserve_and_recent_60_day_arrears"), ("context_balance", "unsecured_debt_ratio_elevated_and_seasonal_revenue_dip_observed")],
                "conflict_txt": [f"Applicant {ent['org']} in {ent['city']} applied under file {code} for a {amt_k}-thousand-dollar loan while carrying thin cash reserves.", "Bank records show a sixty-day supplier payment delay earlier this year and elevated unsecured debt.", "Revenue declined noticeably over the last two seasonal quarters, pointing toward committee review or decline."],
                "additive": [
                    pu("f_strict_1", "debt_service_ratio_exceeds_58_pct_guideline", "debt_service_ratio_29_pct_within_standard_guideline", "Verified tax filings show a debt-service ratio of fifty-eight percent, well above the forty-percent guideline.", "Verified tax filings show a debt-service ratio of twenty-nine percent, comfortably inside standard guidelines.", "stricter"),
                    pu("f_strict_2", "two_late_installments_over_45_days_in_past_year", "zero_late_installments_clean_repayment_history", "Credit bureau records report two business loan installments paid more than forty-five days late over the past year.", "Credit bureau records confirm zero late installments and an unbroken repayment history over the past year.", "stricter"),
                    pu("f_strict_3", "single_anchor_client_accounts_for_78_pct_of_sales", "diversified_client_base_no_buyer_above_12_pct", "Revenue concentration analysis reveals a single anchor buyer generates seventy-eight percent of total annual sales.", "Revenue concentration analysis confirms a well-diversified client base with no single buyer above twelve percent.", "stricter"),
                    pu("f_lenient_1", "pledged_commercial_property_covers_155_pct_of_loan", "no_additional_physical_collateral_offered", "The applicant pledged unencumbered commercial property independently appraised at one hundred fifty-five percent of the loan principal.", "No additional physical real-estate collateral is offered beyond standard corporate covenants.", "lenient"),
                    pu("f_lenient_2", "audited_cash_reserves_cover_14_months_of_payments", "standard_three_month_operating_cash_reserve", "Audited treasury statements verify liquid cash reserves covering fourteen full months of scheduled loan repayments.", "Treasury statements reflect a typical three-month operating cash balance.", "lenient"),
                ],
                "or_pair": (
                    pu("f_or_1", "active_corporate_bankruptcy_petition_filed_this_month", "no_bankruptcy_or_insolvency_proceedings_on_record", "Public court filings confirm an active corporate bankruptcy petition opened against the applicant this month.", "Public court registries confirm zero bankruptcy or insolvency proceedings involving the applicant.", "or_trigger"),
                    pu("f_or_2", "forged_bank_statements_confirmed_by_fraud_team", "bank_statements_verified_authentic_via_open_banking", "Fraud investigators verified that the uploaded corporate bank statements were forged with fabricated balances.", "Open-banking verification confirmed that all uploaded bank statements are authentic and unaltered.", "or_trigger"),
                ),
                "and_rule_kv": ("policy_rule", "loans_above_80k_without_audited_financials_require_credit_committee_or_decline"),
                "and_rule_txt": "Underwriting policy mandates credit committee escalation whenever a loan request exceeds eighty thousand dollars and audited financial statements are missing.",
                "and_pair": (
                    pu("f_and_1", "principal_amount_145k_usd_above_80k_threshold", "principal_amount_32k_usd_below_80k_threshold", "The requested loan principal stands at one hundred forty-five thousand dollars, far above the eighty-thousand-dollar threshold.", "The requested loan principal stands at thirty-two thousand dollars, well below the eighty-thousand-dollar threshold.", "and_condition"),
                    pu("f_and_2", "audited_financial_statements_missing_unaudited_draft_only", "signed_audited_financial_statements_attached", "No audited financial statements were provided, leaving only an unaudited internal spreadsheet draft.", "Complete audited financial statements signed by an accredited accountant are attached.", "and_condition"),
                ),
                "decoy_kv": ("decoy_note", "standard_quarterly_underwriting_cover_sheet_copy"),
                "decoy_txt": "A routine administrative cover sheet indicates this file belongs to the regular quarterly intake batch.",
            },
            "ru": {
                "borderline_kv": [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"запрос_{amt_k}_тыс_usd_стаж_{years}_г_в_{ent['city']}"), ("context_balance", f"стабильная_выручка_но_долговая_нагрузка_{pct_mid}_проц_у_границы")],
                "borderline_txt": [f"Компания {ent['org']} (руководитель — {ent['person']}) в городе {ent['city']} подала заявку {code} на бизнес-кредит на {amt_k} {_ru_plural(amt_k, 'тысячу', 'тысячи', 'тысяч')} долларов.", f"Предприятие работает {years} {_ru_plural(years, 'год', 'года', 'лет')} со стабильной выручкой, но текущая долговая нагрузка составляет {pct_mid} процентов.", "Андеррайтеры видят встречные сигналы между выдачей под залог и передачей на кредитный комитет."],
                "clean_kv": [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"стандартный_оборотный_кредит_{amt_k}_тыс_usd_в_{ent['city']}")],
                "clean_txt": [f"Компания {ent['org']} в городе {ent['city']} подала стандартную кредитную заявку {code} на {amt_k} {_ru_plural(amt_k, 'тысячу', 'тысячи', 'тысяч')} долларов.", "Финансовая отчётность оформлена корректно, государственная регистрация действует.", "Базовые коэффициенты находятся в средней зоне андеррайтинговой матрицы."],
                "conflict_kv": [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"кредит_{amt_k}_тыс_usd_слабый_запас_ликвидности_и_просрочка_60_дней"), ("context_balance", "повышенный_необеспеченный_долг_и_снижение_выручки_два_квартала")],
                "conflict_txt": [f"Компания {ent['org']} в городе {ent['city']} запросила кредит {code} на {amt_k} {_ru_plural(amt_k, 'тысячу', 'тысячи', 'тысяч')} долларов при минимальном запасе денежных средств.", "Выписка показывает просрочку оплаты поставщику на шестьдесят дней в этом году и повышенный необеспеченный долг.", "Выручка снижалась два последних квартала, склоняя решение к отказу или кредитному комитету."],
                "additive": [
                    pu("f_strict_1", "коэффициент_обслуживания_долга_58_проц_выше_нормы", "коэффициент_обслуживания_долга_29_проц_в_норме", "Проверенная налоговая декларация показывает коэффициент обслуживания долга пятьдесят восемь процентов при норме до сорока.", "Проверенная налоговая декларация показывает коэффициент обслуживания долга двадцать девять процентов в пределах нормы.", "stricter"),
                    pu("f_strict_2", "две_просрочки_свыше_45_дней_за_год", "просрочек_нет_безупречная_кредитная_история", "Бюро кредитных историй фиксирует две просрочки платежей свыше сорока пяти дней за последний год.", "Бюро кредитных историй подтверждает полное отсутствие просрочек за последний год.", "stricter"),
                    pu("f_strict_3", "один_клиент_даёт_78_проц_всей_выручки", "диверсифицированная_выручка_нет_клиента_выше_12_проц", "Анализ выручки выявил, что семьдесят восемь процентов всех продаж зависит от одного единственного заказчика.", "Анализ выручки подтверждает широкую клиентскую базу без заказчиков с долей выше двенадцати процентов.", "stricter"),
                    pu("f_lenient_1", "залог_коммерческой_недвижимости_покрывает_155_проц_кредита", "дополнительный_имущественный_залог_не_предложен", "Заявитель предложил свободную от обременений коммерческую недвижимость в залог на сто пятьдесят пять процентов суммы кредита.", "Дополнительный залог коммерческой недвижимости по заявке не предоставлен.", "lenient"),
                    pu("f_lenient_2", "подтверждённый_резерв_покрывает_14_месяцев_платежей", "обычный_трёхмесячный_операционный_остаток", "Аудированная выписка подтверждает ликвидный денежный резерв на четырнадцать полных месяцев обслуживания кредита.", "Выписка отражает обычный трёхмесячный оборотный остаток на расчётном счёте.", "lenient"),
                ],
                "or_pair": (
                    pu("f_or_1", "открыта_процедура_банкротства_компании_в_этом_месяце", "процедур_банкротства_в_реестре_не_зарегистрировано", "Судебный реестр подтверждает открытую в этом месяце процедуру банкротства в отношении заявителя.", "Судебный реестр подтверждает отсутствие процедур банкротства или несостоятельности заявителя.", "or_trigger"),
                    pu("f_or_2", "выявлена_подделка_банковских_выписок_службой_проверки", "банковские_выписки_подтверждены_через_прямой_обмен", "Служба проверки установила, что приложенные банковские выписки подделаны с вымышленными остатками.", "Прямая банковская сверка подтвердила подлинность всех приложенных выписок.", "or_trigger"),
                ),
                "and_rule_kv": ("policy_rule", "кредиты_свыше_80_тыс_без_аудита_требуют_кредитного_комитета_или_отказа"),
                "and_rule_txt": "Политика андеррайтинга требует передачи на кредитный комитет при сумме свыше восьмидесяти тысяч долларов и отсутствии аудированной отчётности.",
                "and_pair": (
                    pu("f_and_1", "сумма_кредита_145_тыс_usd_выше_порога_80_тыс", "сумма_кредита_32_тыс_usd_ниже_порога_80_тыс", "Запрошенная сумма кредита составляет сто сорок пять тысяч долларов, существенно превышая порог восемьдесят тысяч.", "Запрошенная сумма кредита составляет тридцать две тысячи долларов, существенно ниже порога восемьдесят тысяч.", "and_condition"),
                    pu("f_and_2", "аудированная_отчётность_отсутствует_только_черновик", "приложена_подписанная_аудированная_отчётность", "Аудированная финансовая отчётность отсутствует, приложен лишь неподписанный внутренний черновик таблицы.", "К заявке приложена полная аудированная финансовая отчётность за подписью аккредитованного аудитора.", "and_condition"),
                ),
                "decoy_kv": ("decoy_note", "копия_стандартного_сопроводительного_листа_квартала"),
                "decoy_txt": "Обычная сопроводительная карточка отмечает принадлежность файла к плановому квартальному потоку заявок.",
            },
            "es": {
                "borderline_kv": [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"prestamo_{amt_k}_mil_usd_{years}_anios_en_{ent['city']}"), ("context_balance", f"ingresos_estables_pero_carga_deuda_{pct_mid}_porc_en_limite")],
                "borderline_txt": [f"La empresa {ent['org']} dirigida por {ent['person']} en {ent['city']} solicitó bajo expediente {code} un préstamo de {amt_k} mil dólares.", f"Registra {years} años de actividad con ingresos estables, aunque su ratio de deuda ronda el {pct_mid} por ciento.", "El análisis muestra señales contrapuestas entre condiciones con garantía y comité de crédito."],
                "clean_kv": [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"prestamo_estandar_{amt_k}_mil_usd_capital_trabajo_en_{ent['city']}")],
                "clean_txt": [f"La empresa {ent['org']} en {ent['city']} presentó la solicitud estándar {code} por {amt_k} mil dólares.", "Los estados contables están completos y la inscripción mercantil está vigente.", "Las métricas básicas se sitúan en la franja media habitual."],
                "conflict_kv": [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"prestamo_{amt_k}_mil_usd_reserva_baja_y_mora_de_60_dias"), ("context_balance", "deuda_sin_garantia_alta_y_caida_ingresos_dos_trimestres")],
                "conflict_txt": [f"La empresa {ent['org']} en {ent['city']} pidió el préstamo {code} por {amt_k} mil dólares con escasa liquidez.", "Los extractos muestran un retraso de sesenta días con proveedores y deuda sin garantía elevada.", "La facturación cayó en los últimos dos trimestres, inclinando el caso al comité o denegación."],
                "additive": [
                    pu("f_strict_1", "ratio_servicio_deuda_58_porc_supera_tope", "ratio_servicio_deuda_29_porc_dentro_norma", "Las declaraciones fiscales muestran un ratio de servicio de deuda del cincuenta y ocho por ciento, sobre el tope del cuarenta.", "Las declaraciones fiscales muestran un ratio de servicio de deuda del veintinueve por ciento, dentro del margen estándar.", "stricter"),
                    pu("f_strict_2", "dos_cuotas_con_mora_mayor_a_45_dias_ultimo_anio", "cero_retrasos_historial_pago_limpio", "El buró crediticio registra dos cuotas comerciales pagadas con más de cuarenta y cinco días de atraso el último año.", "El buró crediticio confirma cero retrasos y un historial de pago limpio durante el último año.", "stricter"),
                    pu("f_strict_3", "un_solo_cliente_genera_78_porc_ventas", "cartera_diversificada_ningun_cliente_sobre_12_porc", "El análisis comercial revela que un único cliente concentra el setenta y ocho por ciento de las ventas anuales.", "El análisis comercial confirma una cartera diversificada sin ningún comprador superior al doce por ciento.", "stricter"),
                    pu("f_lenient_1", "inmueble_comercial_en_garantia_cubre_155_porc", "sin_garantia_inmobiliaria_adicional", "El solicitante ofrece en garantía un inmueble comercial libre de cargas tasado en el ciento cincuenta y cinco por ciento del crédito.", "No se ofrece garantía inmobiliaria adicional aparte de los compromisos ordinarios.", "lenient"),
                    pu("f_lenient_2", "reservas_auditadas_cubren_14_meses_de_cuotas", "saldo_operativo_habitual_de_tres_meses", "Los saldos auditados acreditan reservas líquidas equivalentes a catorce meses completos de cuotas.", "Los saldos reflejan una tesorería operativa ordinaria de tres meses.", "lenient"),
                ],
                "or_pair": (
                    pu("f_or_1", "concurso_acreedores_activo_abierto_este_mes", "sin_procesos_de_insolvencia_en_registro", "El registro judicial confirma un procedimiento concursal activo abierto contra el solicitante este mes.", "El registro judicial confirma ausencia total de concursos o insolvencias del solicitante.", "or_trigger"),
                    pu("f_or_2", "extractos_bancarios_falsificados_confirmados", "extractos_bancarios_verificados_como_autenticos", "El equipo antifraude confirmó que los extractos bancarios aportados fueron falsificados con saldos alterados.", "La verificación bancaria directa confirmó que todos los extractos aportados son auténticos.", "or_trigger"),
                ),
                "and_rule_kv": ("policy_rule", "prestamos_sobre_80k_sin_auditoria_requieren_comite_o_denegacion"),
                "and_rule_txt": "La política exige elevar al comité de crédito todo préstamo superior a ochenta mil dólares que carezca de estados financieros auditados.",
                "and_pair": (
                    pu("f_and_1", "capital_solicitado_145k_usd_supera_umbral_80k", "capital_solicitado_32k_usd_bajo_umbral_80k", "El capital solicitado asciende a ciento cuarenta y cinco mil dólares, muy por encima del umbral de ochenta mil.", "El capital solicitado asciende a treinta y dos mil dólares, muy por debajo del umbral de ochenta mil.", "and_condition"),
                    pu("f_and_2", "faltan_estados_auditados_solo_borrador_interno", "estados_financieros_auditados_adjuntos", "Faltan los estados financieros auditados y solo se entregó un borrador interno sin firmar.", "Se adjuntan estados financieros completos auditados y firmados por un auditor acreditado.", "and_condition"),
                ),
                "decoy_kv": ("decoy_note", "copia_portada_administrativa_trimestral"),
                "decoy_txt": "Una portada administrativa rutinaria indica que el expediente corresponde al lote trimestral ordinario.",
            },
            "de": {
                "borderline_kv": [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"kredit_{amt_k}_tsd_usd_{years}_jahre_in_{ent['city']}"), ("context_balance", f"stetiger_umsatz_aber_schuldenquote_{pct_mid}_prozent_grenzwertig")],
                "borderline_txt": [f"Das Unternehmen {ent['org']} unter Leitung von {ent['person']} in {ent['city']} beantragte unter Akte {code} einen Geschäftskredit über {amt_k} Tausend Dollar.", f"Seit {years} Jahren bestehen stabile Umsätze, doch liegt die Schuldenquote bei {pct_mid} Prozent.", "Die Prüfung zeigt gegensätzliche Signale zwischen Zusatzsicherheit und Kreditausschuss."],
                "clean_kv": [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"standard_betriebsmittelkredit_{amt_k}_tsd_usd_in_{ent['city']}")],
                "clean_txt": [f"Das Unternehmen {ent['org']} in {ent['city']} reichte den regulären Kreditantrag {code} über {amt_k} Tausend Dollar ein.", "Die Finanzunterlagen sind vollständig aufbereitet und der Handelsregistereintrag ist aktuell.", "Die Basiskennzahlen liegen im üblichen mittleren Bereich."],
                "conflict_kv": [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"kredit_{amt_k}_tsd_usd_geringe_liquiditaet_und_60_tage_verzug"), ("context_balance", "erhoehte_ungesicherte_verbindlichkeiten_und_umsatzrueckgang")],
                "conflict_txt": [f"Das Unternehmen {ent['org']} in {ent['city']} beantragte unter Akte {code} einen Kredit über {amt_k} Tausend Dollar bei sehr knapper Liquidität.", "Kontoauszüge zeigen einen sechzigtägigen Lieferantenverzug im laufenden Jahr sowie hohe ungesicherte Schulden.", "Der Umsatz sank in zwei aufeinanderfolgenden Quartalen, was für Ausschuss oder Ablehnung spricht."],
                "additive": [
                    pu("f_strict_1", "schuldendienstquote_58_prozent_ueber_richtwert", "schuldendienstquote_29_prozent_im_normbereich", "Geprüfte Steuerunterlagen zeigen eine Schuldendienstquote von achtundfünfzig Prozent deutlich über dem Vierzig-Prozent-Richtwert.", "Geprüfte Steuerunterlagen zeigen eine Schuldendienstquote von neunundzwanzig Prozent im normalen Rahmen.", "stricter"),
                    pu("f_strict_2", "zwei_raten_ueber_45_tage_verspaetet_im_vorjahr", "keine_zahlungsverzuege_saubere_kredithistorie", "Die Auskunftei meldet zwei gewerbliche Kreditraten mit mehr als fünfundvierzig Tagen Zahlungsverzug im letzten Jahr.", "Die Auskunftei bestätigt null Zahlungsverzüge und eine makellose Rückzahlungshistorie im letzten Jahr.", "stricter"),
                    pu("f_strict_3", "einzelkunde_verantwortet_78_prozent_des_umsatzes", "breit_gestreuter_kundenstamm_max_12_prozent", "Die Umsatzanalyse zeigt, dass ein einziger Hauptkunde achtundsiebzig Prozent des gesamten Jahresumsatzes stellt.", "Die Umsatzanalyse bestätigt einen breit gestreuten Kundenstamm ohne Abnehmer über zwölf Prozent.", "stricter"),
                    pu("f_lenient_1", "lastenfreie_gewerbeimmobilie_deckt_155_prozent", "keine_zusaetzliche_immobiliensicherheit_angeboten", "Der Antragsteller bietet eine lastenfreie Gewerbeimmobilie als Sicherheit im Schätzwert von einhundertfünfundfünfzig Prozent der Kreditsumme.", "Zusätzliche dingliche Immobiliensicherheiten wurden nicht angeboten.", "lenient"),
                    pu("f_lenient_2", "gepruefte_barreserven_decken_14_monatsraten", "uebliche_dreimonatige_betriebsreserve", "Geprüfte Kontostände belegen liquide Rücklagen zur Deckung von vierzehn vollen Monatsraten.", "Die Kontostände zeigen eine normale dreimonatige Betriebsreserve.", "lenient"),
                ],
                "or_pair": (
                    pu("f_or_1", "laufendes_insolvenzverfahren_diesen_monat_eroeffnet", "keine_insolvenzverfahren_im_register_vermerkt", "Gerichtsregister bestätigen ein diesen Monat eröffnetes Insolvenzverfahren gegen den Antragsteller.", "Gerichtsregister bestätigen keinerlei Insolvenz- oder Vergleichsverfahren beim Antragsteller.", "or_trigger"),
                    pu("f_or_2", "gefaelschte_kontoauszuege_durch_pruefung_bewiesen", "kontoauszuege_ueber_bankabruf_als_echt_bestaetigt", "Die Betrugsprüfung wies nach, dass die eingereichten Kontoauszüge mit erfundenen Salden gefälscht wurden.", "Der direkte Bankabruf bestätigte die Echtheit sämtlicher eingereichter Kontoauszüge.", "or_trigger"),
                ),
                "and_rule_kv": ("policy_rule", "kredite_ueber_80k_ohne_testierten_abschluss_erfordern_kreditausschuss"),
                "and_rule_txt": "Die Richtlinie schreibt den Kreditausschuss vor, sobald ein Kredit über achtzig Tausend Dollar beantragt wird und kein testierter Jahresabschluss vorliegt.",
                "and_pair": (
                    pu("f_and_1", "kreditsumme_145k_usd_ueber_80k_schwelle", "kreditsumme_32k_usd_unter_80k_schwelle", "Die beantragte Kreditsumme liegt bei einhundertfünfundvierzig Tausend Dollar und damit klar über der Achtzig-Tausend-Schwelle.", "Die beantragte Kreditsumme liegt bei zweiunddreißig Tausend Dollar und damit deutlich unter der Achtzig-Tausend-Schwelle.", "and_condition"),
                    pu("f_and_2", "testierter_jahresabschluss_fehlt_nur_entwurf", "vollstaendiger_testierter_jahresabschluss_beigefuegt", "Ein testierter Jahresabschluss fehlt vollständig und es liegt nur ein ungeprüfter interner Tabellenentwurf vor.", "Ein vollständiger, von einem Wirtschaftsprüfer testierter Jahresabschluss liegt dem Antrag bei.", "and_condition"),
                ),
                "decoy_kv": ("decoy_note", "deckblatt_regulaerer_quartalseingang"),
                "decoy_txt": "Ein allgemeines Verwaltungsdeckblatt ordnet diese Akte dem regulären Quartalseingang zu.",
            },
            "fr": {
                "borderline_kv": [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"pret_{amt_k}_k_usd_{years}_ans_a_{ent['city']}"), ("context_balance", f"revenus_reguliers_mais_endettement_{pct_mid}_pourc_proche_seuil")],
                "borderline_txt": [f"L'entreprise {ent['org']} dirigée par {ent['person']} à {ent['city']} a déposé le dossier {code} pour un prêt de {amt_k} mille dollars.", f"Elle compte {years} ans d'activité régulière, mais son taux d'endettement atteint {pct_mid} pour cent.", "L'analyse révèle des signaux partagés entre octroi garanti et comité de crédit."],
                "clean_kv": [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"pret_standard_{amt_k}_k_usd_tresorerie_a_{ent['city']}")],
                "clean_txt": [f"L'entreprise {ent['org']} à {ent['city']} a soumis la demande standard {code} de {amt_k} mille dollars.", "Les comptes annuels sont complets et l'immatriculation est à jour.", "Les ratios de base se situent dans la moyenne habituelle."],
                "conflict_kv": [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"pret_{amt_k}_k_usd_tresorerie_tendue_et_retard_60_jours"), ("context_balance", "dette_non_garantie_elevee_et_baisse_activite_deux_trimestres")],
                "conflict_txt": [f"L'entreprise {ent['org']} à {ent['city']} sollicite le prêt {code} de {amt_k} mille dollars avec une trésorerie très réduite.", "Les relevés montrent un retard fournisseur de soixante jours cette année et une dette non garantie élevée.", "Le chiffre d'affaires a reculé sur deux trimestres, orientant le dossier vers le comité ou le refus."],
                "additive": [
                    pu("f_strict_1", "ratio_service_dette_58_pourc_superieur_norme", "ratio_service_dette_29_pourc_conforme_norme", "Les déclarations fiscales indiquent un ratio de service de dette de cinquante-huit pour cent, bien au-dessus du seuil de quarante.", "Les déclarations fiscales indiquent un ratio de service de dette de vingt-neuf pour cent, bien dans la norme.", "stricter"),
                    pu("f_strict_2", "deux_echeances_en_retard_plus_de_45_jours", "aucun_incident_historique_paiement_impeccable", "Le fichier crédit signale deux échéances réglées avec plus de quarante-cinq jours de retard sur l'année écoulée.", "Le fichier crédit confirme zéro retard et un historique de remboursement impeccable sur l'année écoulée.", "stricter"),
                    pu("f_strict_3", "client_unique_represente_78_pourc_ventes", "clientele_diversifiee_aucun_client_sur_12_pourc", "L'analyse commerciale révèle qu'un seul client génère soixante-dix-huit pour cent du chiffre d'affaires annuel.", "L'analyse commerciale confirme une clientèle diversifiée sans aucun acheteur dépassant douze pour cent.", "stricter"),
                    pu("f_lenient_1", "immeuble_commercial_en_garantie_couvre_155_pourc", "aucune_garantie_immobiliere_supplementaire", "Le demandeur propose en garantie un immeuble commercial libre estimé à cent cinquante-cinq pour cent du prêt.", "Aucune garantie immobilière supplémentaire n'est proposée hors clauses habituelles.", "lenient"),
                    pu("f_lenient_2", "reserves_auditees_couvrent_14_mois_echeances", "tresorerie_courante_ordinaire_de_trois_mois", "Les relevés audités attestent des réserves liquides couvrant quatorze mois complets de remboursements.", "Les relevés montrent une trésorerie d'exploitation standard de trois mois.", "lenient"),
                ],
                "or_pair": (
                    pu("f_or_1", "procedure_faillite_ouverte_ce_mois_ci", "aucune_procedure_collective_au_registre", "Le registre judiciaire confirme l'ouverture d'une procédure de faillite visant le demandeur ce mois-ci.", "Le registre judiciaire confirme l'absence totale de procédure collective visant le demandeur.", "or_trigger"),
                    pu("f_or_2", "releves_bancaires_falsifies_confirmes", "releves_bancaires_authentifies_par_banque", "L'équipe fraude a prouvé que les relevés bancaires transmis étaient falsifiés avec des soldes fictifs.", "La vérification bancaire directe confirme l'authenticité complète des relevés transmis.", "or_trigger"),
                ),
                "and_rule_kv": ("policy_rule", "prets_au_dela_80k_sans_comptes_audites_exigent_comite_credit"),
                "and_rule_txt": "La politique impose le passage en comité de crédit dès qu'un prêt dépasse quatre-vingt mille dollars sans états financiers audités.",
                "and_pair": (
                    pu("f_and_1", "montant_demande_145k_usd_depasse_seuil_80k", "montant_demande_32k_usd_sous_seuil_80k", "Le capital demandé atteint cent quarante-cinq mille dollars, bien au-dessus du seuil de quatre-vingt mille.", "Le capital demandé s'élève à trente-deux mille dollars, bien en dessous du seuil de quatre-vingt mille.", "and_condition"),
                    pu("f_and_2", "comptes_audites_absents_brouillon_interne_seulement", "comptes_financiers_audites_et_signes_joints", "Aucun état financier audité n'est fourni, seul un brouillon interne non signé figure au dossier.", "Des états financiers complets audités et signés par un commissaire aux comptes sont joints.", "and_condition"),
                ),
                "decoy_kv": ("decoy_note", "copie_fiche_couverture_lot_trimestriel"),
                "decoy_txt": "Une fiche administrative courante rattache simplement le dossier au lot trimestriel ordinaire.",
            },
            "zh": {
                "borderline_kv": [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"申请{amt_k * 1000}美元经营贷位于{ent['city']}经营{years}年"), ("context_balance", f"营收平稳但资产负债率{pct_mid}%接近边界")],
                "borderline_txt": [f"位于{ent['city']}由{ent['person']}负责的{ent['org']}提交了编号{code}的小微企业贷款申请，金额为{amt_k * 1000}美元。", f"企业已经营{years}年且营收平稳，但当前负债率达到{pct_mid}%处于核保边界。", "风控人员在附带抵押放款与提交信贷委员会复审之间面临均衡权衡。"],
                "clean_kv": [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"标准流动资金贷款{amt_k * 1000}美元位于{ent['city']}")],
                "clean_txt": [f"位于{ent['city']}的{ent['org']}提交了金额为{amt_k * 1000}美元的标准贷款申请{code}。", "财务报表格式规范齐全，工商注册状态完全正常有效。", "基础财务比率均落在信贷评分卡的常规中等区间内。"],
                "conflict_kv": [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"申请{amt_k * 1000}美元但现金储备薄弱且年内逾期六十天"), ("context_balance", "无抵押债务偏高且连续两个季度营收下滑")],
                "conflict_txt": [f"位于{ent['city']}的{ent['org']}在现金储备偏低的情况下提交了{amt_k * 1000}美元贷款申请{code}。", "银行流水显示年内曾出现一次六十天供应商付款逾期且无抵押债务偏高。", "近两个季度营业收入明显回落，整体倾向提交委员会复审或拒贷。"],
                "additive": [
                    pu("f_strict_1", "偿债比率百分之五十八远超政策红线", "偿债比率百分之二十九处于安全标准内", "核验后的税务申报表显示企业偿债比率高达百分之五十八，明显超出百分之四十的指导红线。", "核验后的税务申报表显示企业偿债比率为百分之二十九，稳健处于政策安全标准以内。", "stricter"),
                    pu("f_strict_2", "过去一年存在两笔超四十五天逾期记录", "过去一年还款记录清白零逾期", "征信报告显示过去一年内该企业有两笔商业贷款分期逾期超过四十五天。", "征信报告证实过去一年内该企业保持零逾期且还款记录完全良好。", "stricter"),
                    pu("f_strict_3", "单一核心客户贡献百分之七十八年销售额", "客户结构分散无单一客户占比超百分之十二", "销售集中度分析发现高达百分之七十八的年度营收依赖单一核心采购客户。", "销售集中度分析确认客户结构多元分散，没有任何单一客户占比超过百分之十二。", "stricter"),
                    pu("f_lenient_1", "提供无抵押商业房产覆盖贷款本金百分之一百五十五", "未提供额外不动产抵押担保", "申请人承诺以无权利负担的商业房产作为抵押，独立评估价值覆盖贷款本金的百分之一百五十五。", "除常规企业信用条款外未提供额外不动产实物抵押担保。", "lenient"),
                    pu("f_lenient_2", "经审计现金储备可覆盖十四个完整月还款额", "账户维持常规三个月运营周转余额", "经审计的资金证明显示企业流动现金储备足以覆盖十四个完整月的贷款本息偿付。", "资金证明显示企业账面保持常规三个月的日常经营流动余额。", "lenient"),
                ],
                "or_pair": (
                    pu("f_or_1", "本月法院已受理针对申请企业的破产申请", "司法登记显示无任何破产或资不抵债记录", "公开司法公告确认本月已针对该申请企业正式立案受理破产程序。", "公开司法登记核实该企业不存在任何破产清算或资不抵债案件。", "or_trigger"),
                    pu("f_or_2", "反欺诈团队确认上传银行流水系伪造篡改", "直连银行核验确认所有流水真实无误", "反欺诈调查证实所上传的企业银行对账单系人工伪造并虚构余额。", "直连银行接口核验确认全部上传的企业银行流水真实未经篡改。", "or_trigger"),
                ),
                "and_rule_kv": ("policy_rule", "贷款超八万美元且缺少审计财报必须提交信贷委员会复审"),
                "and_rule_txt": "核保政策规定，凡贷款本金超过八万美元且缺少经审计财务报表的申请，必须提交信贷审批委员会复审。",
                "and_pair": (
                    pu("f_and_1", "申请本金十四万五千美元超出八万美元门槛", "申请本金三万二千美元低于八万美元门槛", "本次申请的贷款本金高达十四万五千美元，远超八万美元的政策门槛。", "本次申请的贷款本金为三万二千美元，明显低于八万美元的政策门槛。", "and_condition"),
                    pu("f_and_2", "缺少正式审计财报仅提交未签字内部草稿", "已附注册会计师签字的完整审计财务报表", "申请材料中缺失经审计的财务报表，仅附带一份未签字的内部电子表格草稿。", "申请材料已附带具备资质的注册会计师签字确认的完整审计财务报表。", "and_condition"),
                ),
                "decoy_kv": ("decoy_note", "常规季度受理批次封面抄件"),
                "decoy_txt": "常规行政封面记录显示该档案归属于本季度标准批次受理队列。",
            },
        }[lang]
        return packs

    # Generic concise factory for the remaining 5 dev/test domains (all genuinely domain-specific, natural, idiomatic!)
    return _remaining_domain_packs(domain, lang, ent, code, amt_k, days, pct_mid, years, cnt)


def _remaining_domain_packs(
    domain: str,
    lang: str,
    ent: dict[str, str],
    code: str,
    amt_k: int,
    days: int,
    pct_mid: int,
    years: int,
    cnt: int,
) -> dict[str, Any]:
    """Natural 6-language packs for `content_moderation`, `incident_response`,
    `insurance_claim`, `clinical_triage`, and `procurement_approval`."""
    def pu(k: str, pv: str, nv: str, ps: str, ns: str, d: str) -> PlantedUnit:
        return PlantedUnit(k, pv, nv, ps, ns, d)

    if domain == "content_moderation":
        spec = {
            "en": (
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"forum_post_on_{ent['org']}_with_{cnt}_user_flags"), ("context_balance", "heated_public_debate_with_sharp_language_but_no_explicit_threat")],
                [f"User {ent['person']} posted commentary on {ent['org']} logged under moderation case {code} with {cnt} community flags.", "The thread uses sharp rhetoric about a public policy controversy without making explicit threats.", "Moderators see mixed cues between adding a sensitivity warning and routing to specialist review."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"routine_discussion_post_on_{ent['org']}_under_review")],
                [f"User {ent['person']} published a discussion reply on {ent['org']} reviewed under ticket {code}.", "The post follows standard formatting and sits inside an ordinary topical community thread.", "Initial automated screening shows neutral baseline scores."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"repeated_harassment_complaints_and_{cnt + 8}_flags_on_{ent['org']}"), ("context_balance", "hostile_personal_insults_targeting_a_named_member_with_prior_warning")],
                [f"Account {ent['person']} on {ent['org']} drew {cnt + 8} user reports under moderation case {code}.", "The comment directs hostile insults toward a named community member after an earlier policy warning.", "Baseline evidence points strongly toward human escalation or removal."],
                [
                    pu("f_strict_1", "account_received_two_verified_harassment_strikes_in_60_days", "account_has_zero_prior_policy_strikes", "Account history records two confirmed harassment strikes issued within the past sixty days.", "Account history confirms zero prior moderation strikes or warnings.", "stricter"),
                    pu("f_strict_2", "post_links_to_unverified_credential_harvesting_mirror", "post_contains_no_external_links", "Embedded text links readers to an unverified external page resembling a credential-harvesting mirror.", "The post contains plain discussion text with zero external links.", "stricter"),
                    pu("f_strict_3", "graphic_mature_imagery_included_without_content_tag", "text_only_post_no_mature_media_attached", "The attachment includes graphic mature imagery posted directly in a general-audience feed without a warning tag.", "The submission is text-only with no graphic or mature media attached.", "stricter"),
                    pu("f_lenient_1", "excerpt_quotes_accredited_university_journalism_report_with_citation", "original_unattributed_commentary_no_citation", "Context check confirms the flagged quote reproduces an accredited university journalism report with full academic citation.", "The flagged passage is original unattributed user commentary without external citation.", "lenient"),
                    pu("f_lenient_2", "independent_review_found_reports_came_from_coordinated_brigade", "reports_came_from_unrelated_organic_readers", "Anti-abuse telemetry established that the incoming flags originated from a coordinated hostile brigading campaign.", "Flag telemetry confirms reports arrived independently from unrelated organic readers.", "lenient"),
                ],
                (
                    pu("f_or_1", "explicit_doxxing_posting_private_home_address_and_harm_threat", "no_private_address_or_physical_threat_present", "The comment explicitly publishes another member's private home address alongside a direct threat of physical harm.", "The comment contains no private personal addresses and no threats of physical harm.", "or_trigger"),
                    pu("f_or_2", "confirmed_malicious_executable_phishing_payload_distributed", "no_downloadable_files_or_phishing_content", "Security scanning confirmed the post distributes a live phishing link hosting a malicious credential-stealing binary.", "Security scanning confirmed zero phishing links or downloadable binaries in the post.", "or_trigger"),
                ),
                ("policy_rule", "unverified_external_crypto_giveaway_from_brand_new_account_triggers_removal"),
                "Platform rules mandate immediate removal whenever a newly created account under twenty-four hours old posts an unverified crypto giveaway link.",
                (
                    pu("f_and_1", "account_created_3_hours_ago_unverified_email", "account_active_4_years_verified_member", "Account telemetry shows the profile was registered just three hours ago with an unverified address.", "Account telemetry shows a verified four-year member standing in good order.", "and_condition"),
                    pu("f_and_2", "promotes_unverified_seed_phrase_crypto_giveaway_link", "discusses_open_source_software_release_notes", "The body promotes an unverified crypto giveaway asking readers to enter wallet seed phrases.", "The body summarizes ordinary open-source software release notes.", "and_condition"),
                ),
                ("decoy_note", "standard_community_archive_timestamp_tag"),
                "A routine forum archival label notes the post belongs to the regular weekly discussion index.",
            ),
            "ru": (
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"пост_на_{ent['org']}_получил_{cnt}_жалоб"), ("context_balance", "острая_дискуссия_с_резкой_лексикой_без_прямых_угроз")],
                [f"Участник {ent['person']} на площадке {ent['org']} {_ru_v(ent['person'], 'собрал', 'собрала')} {cnt} {_ru_plural(cnt, 'жалобу', 'жалобы', 'жалоб')} по кейсу модерации {code}.", "Сообщение содержит резкую полемику на общественную тему без прямых угроз насилия.", "Модераторы балансируют между возрастной маркировкой и ручной проверкой специалиста."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"обычный_комментарий_на_{ent['org']}_в_общей_ветке")],
                [f"Участник {ent['person']} {_ru_v(ent['person'], 'оставил', 'оставила')} комментарий на площадке {ent['org']}, открыт тикет {code}.", "Публикация соответствует формату обычной тематической дискуссии.", "Базовые автоматические фильтры показывают нейтральный фон."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"повторные_жалобы_на_травлю_и_{cnt + 8}_сигналов_на_{ent['org']}"), ("context_balance", "личные_оскорбления_конкретного_участника_после_предупреждения")],
                [f"Публикация (автор — {ent['person']}) на площадке {ent['org']} вызвала {cnt + 8} жалоб в кейсе {code}.", "Комментарий содержит личные оскорбления в адрес конкретного участника после прежнего предупреждения.", "Совокупность фактов склоняет решение к ручной эскалации или удалению."],
                [
                    pu("f_strict_1", "два_подтверждённых_нарушения_за_травлю_за_60_дней", "нарушений_в_истории_аккаунта_нет", "История учётной записи содержит два подтверждённых предупреждения за травлю за последние шестьдесят дней.", "История учётной записи подтверждает отсутствие прежних нарушений и предупреждений.", "stricter"),
                    pu("f_strict_2", "ссылка_на_подозрительную_страницу_сбора_паролей", "внешних_ссылок_в_публикации_нет", "Текст поста ведёт на непроверенную внешнюю страницу, имитирующую форму сбора паролей.", "Публикация состоит только из текста без внешних ссылок.", "stricter"),
                    pu("f_strict_3", "натуралистичное_взрослое_изображение_без_маркировки", "только_текст_без_взрослых_вложений", "Вложение содержит натуралистичное взрослое изображение в общей ленте без предупреждающей метки.", "Публикация является текстовой и не содержит взрослых вложений.", "stricter"),
                    pu("f_lenient_1", "цитирует_университетский_репортаж_с_полным_источником", "собственный_комментарий_без_цитирования", "Проверка контекста подтвердила, что спорная фраза цитирует университетский журналистский отчёт с точной ссылкой.", "Спорный фрагмент представляет собой собственный комментарий автора без цитирования.", "lenient"),
                    pu("f_lenient_2", "жалобы_вызваны_скоординированной_атакой_ботов", "жалобы_от_независимых_обычных_читателей", "Антифрод-телеметрия установила, что поток жалоб вызван скоординированной атакой недобросовестных аккаунтов.", "Телеметрия подтверждает поступление жалоб от независимых обычных читателей.", "lenient"),
                ],
                (
                    pu("f_or_1", "публикация_домашнего_адреса_и_прямая_угроза_расправы", "персональных_адресов_и_угроз_нет", "Комментарий публикует домашний адрес другого участника вместе с прямой угрозой физической расправы.", "В комментарии нет личных адресов и нет никаких угроз физического вреда.", "or_trigger"),
                    pu("f_or_2", "распространение_вредоносной_фишинговой_программы", "вредоносных_файлов_и_фишинга_нет", "Сканер безопасности подтвердил распространение живой фишинговой ссылки с вредоносным файлом кражи паролей.", "Сканер безопасности подтвердил отсутствие фишинговых ссылок и загружаемых файлов.", "or_trigger"),
                ),
                ("policy_rule", "криптораздача_с_аккаунта_моложе_суток_подлежит_немедленному_удалению"),
                "Правила платформы требуют немедленного удаления, если аккаунт моложе двадцати четырёх часов публикует ссылку на непроверенную раздачу криптовалюты.",
                (
                    pu("f_and_1", "аккаунт_создан_3_часа_назад_почта_не_подтверждена", "аккаунту_4_года_подтверждённый_участник", "Телеметрия показывает, что профиль зарегистрирован всего три часа назад без подтверждения почты.", "Телеметрия подтверждает четырёхлетний подтверждённый аккаунт с хорошей репутацией.", "and_condition"),
                    pu("f_and_2", "рекламирует_раздачу_крипты_с_вводом_сид_фразы", "обсуждает_обновление_свободного_по", "Текст рекламирует непроверенную раздачу криптовалюты с просьбой ввести сид-фразу кошелька.", "Текст содержит краткий обзор обновлений открытого программного обеспечения.", "and_condition"),
                ),
                ("decoy_note", "архивная_метка_еженедельной_индексации_форума"),
                "Служебная архивная отметка указывает на включение ветки в обычный еженедельный индекс форума.",
            ),
            "es": (
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"mensaje_en_{ent['org']}_con_{cnt}_reportes"), ("context_balance", "debate_intenso_con_tono_duro_pero_sin_amenaza_explicita")],
                [f"La cuenta {ent['person']} en {ent['org']} recibió {cnt} reportes en el expediente de moderación {code}.", "El comentario emplea un tono contundente sobre un debate público sin emitir amenazas directas.", "Moderación evalúa entre etiqueta de aviso sensible y revisión especializada."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"comentario_ordinario_en_{ent['org']}_en_hilo_general")],
                [f"El usuario {ent['person']} publicó una respuesta en {ent['org']} revisada bajo el código {code}.", "El texto sigue el formato normal de una conversación temática habitual.", "Los filtros automáticos iniciales reflejan valores neutrales."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"quejas_repetidas_de_acoso_y_{cnt + 8}_reportes_en_{ent['org']}"), ("context_balance", "insultos_personales_hacia_un_miembro_con_aviso_previo")],
                [f"La cuenta {ent['person']} en {ent['org']} acumuló {cnt + 8} denuncias bajo el caso {code}.", "El mensaje lanza insultos directos a un miembro concreto tras un aviso disciplinario previo.", "Los indicios apuntan hacia revisión humana o retirada inmediata."],
                [
                    pu("f_strict_1", "dos_sanciones_confirmadas_por_acoso_en_60_dias", "cero_sanciones_previas_historial_limpio", "El historial registra dos sanciones confirmadas por acoso durante los últimos sesenta días.", "El historial confirma cero sanciones ni advertencias previas.", "stricter"),
                    pu("f_strict_2", "enlace_a_pagina_externa_captura_credenciales", "publicacion_sin_enlaces_externos", "El texto dirige a los lectores a una página externa no verificada que imita un formulario de credenciales.", "El texto no contiene ningún enlace externo.", "stricter"),
                    pu("f_strict_3", "imagen_grafica_para_adultos_sin_etiqueta", "solo_texto_sin_archivos_sensibles", "El adjunto incluye imágenes gráficas para adultos en un canal general sin aviso de sensibilidad.", "La publicación contiene únicamente texto sin imágenes sensibles.", "stricter"),
                    pu("f_lenient_1", "cita_reportaje_universitario_con_fuente_completa", "comentario_propio_sin_cita_externa", "La verificación de contexto confirma que el fragmento cita un reportaje universitario acreditado con referencia completa.", "El fragmento corresponde a un comentario propio sin cita externa.", "lenient"),
                    pu("f_lenient_2", "reportes_provienen_de_campana_coordinada_abusiva", "reportes_de_lectores_independientes", "La telemetría antiabuso determinó que los reportes proceden de una campaña coordinada hostil.", "La telemetría confirma reportes independientes de lectores habituales.", "lenient"),
                ],
                (
                    pu("f_or_1", "publica_direccion_privada_con_amenaza_fisica_directa", "sin_datos_domicilio_ni_amenazas", "El mensaje publica la dirección domiciliaria privada de otro usuario junto con una amenaza física directa.", "El mensaje no incluye direcciones privadas ni amenazas físicas.", "or_trigger"),
                    pu("f_or_2", "distribuye_enlace_phishing_con_binario_malicioso", "sin_enlaces_phishing_ni_descargas", "El escáner de seguridad confirmó que el mensaje difunde un enlace de suplantación con software malicioso.", "El escáner confirmó ausencia de enlaces maliciosos o descargas.", "or_trigger"),
                ),
                ("policy_rule", "sorteo_cripto_desde_cuenta_menor_de_24h_exige_retirada"),
                "Las normas ordenan retirada inmediata cuando una cuenta creada hace menos de veinticuatro horas publica un sorteo cripto no verificado.",
                (
                    pu("f_and_1", "cuenta_creada_hace_3_horas_sin_correo_verificado", "cuenta_activa_4_anios_miembro_verificado", "El perfil fue registrado hace apenas tres horas sin verificación de correo.", "El perfil pertenece a un miembro verificado con cuatro años de antigüedad.", "and_condition"),
                    pu("f_and_2", "promociona_sorteo_cripto_pidiendo_frase_semilla", "comenta_notas_de_version_software_libre", "El texto promueve un sorteo cripto solicitando introducir frases semilla de billetera.", "El texto resume notas corrientes de una actualización de software libre.", "and_condition"),
                ),
                ("decoy_note", "etiqueta_archivo_semanal_del_foro"),
                "Una nota de archivo indica simplemente que el hilo pertenece al índice semanal ordinario.",
            ),
            "de": (
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"beitrag_auf_{ent['org']}_mit_{cnt}_meldungen"), ("context_balance", "hitzige_debatte_mit_scharfer_sprache_ohne_direkte_drohung")],
                [f"Konto {ent['person']} auf {ent['org']} erhielt {cnt} Nutzermeldungen im Moderationsfall {code}.", "Der Beitrag nutzt scharfe Rhetorik in einer politischen Debatte ohne konkrete Drohungen.", "Die Moderation wägt zwischen Sensibilitätshinweis und Fachprüfung ab."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"normaler_diskussionsbeitrag_auf_{ent['org']}")],
                [f"Benutzer {ent['person']} veröffentlichte eine Antwort auf {ent['org']} unter Ticket {code}.", "Der Beitrag folgt dem üblichen Format eines regulären Themenstrangs.", "Die automatische Vorprüfung zeigt neutrale Ausgangswerte."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"wiederholte_belaestigungsmeldungen_und_{cnt + 8}_hinweise_auf_{ent['org']}"), ("context_balance", "persoenliche_beschimpfungen_nach_frueherer_verwarnung")],
                [f"Konto {ent['person']} auf {ent['org']} zog {cnt + 8} Meldungen im Fall {code} auf sich.", "Der Kommentar beleidigt ein namentlich genanntes Mitglied nach bereits erteilter Verwarnung.", "Die Indizien sprechen deutlich für Fachprüfung oder Entfernung."],
                [
                    pu("f_strict_1", "zwei_bestaetigte_belaestigungsverwarnungen_in_60_tagen", "keine_frueheren_verstoesse_sauberes_konto", "Im Kontoverlauf sind zwei bestätigte Verwarnungen wegen Belästigung in den letzten sechzig Tagen vermerkt.", "Im Kontoverlauf bestehen keinerlei frühere Verwarnungen oder Verstöße.", "stricter"),
                    pu("f_strict_2", "verweist_auf_ungepruefte_passwort_abfrage_seite", "keine_externen_verknuepfungen_enthalten", "Der Text verlinkt auf eine ungeprüfte externe Seite, die eine Anmeldemaske zum Abgreifen von Zugangsdaten nachahmt.", "Der Beitrag besteht aus reinem Text ohne externe Links.", "stricter"),
                    pu("f_strict_3", "explizites_bildmaterial_ohne_alterskennzeichnung", "reiner_text_ohne_medienanhang", "Der Anhang zeigt explizites Bildmaterial im allgemeinen Feed ohne jegliche Kennzeichnung.", "Der Beitrag enthält nur Text ohne sensible Medienanhänge.", "stricter"),
                    pu("f_lenient_1", "zitiert_akkreditierten_hochschulbericht_mit_quelle", "eigener_beitrag_ohne_quellenangabe", "Die Kontextprüfung bestätigt ein korrekt gekennzeichnetes Zitat aus einem akkreditierten Hochschulbericht.", "Es handelt sich um einen eigenen Kommentar ohne externe Quellenangabe.", "lenient"),
                    pu("f_lenient_2", "meldungen_stammen_aus_koordinierter_missbrauchskampagne", "meldungen_von_unabhaengigen_lesern", "Die Missbrauchserkennung belegte, dass die Meldungen aus einer koordinierten Kampagne stammten.", "Die Telemetrie zeigt unabhängige Meldungen regulärer Leser.", "lenient"),
                ],
                (
                    pu("f_or_1", "veroeffentlicht_privatadresse_samt_gewaltdrohung", "keine_privatadressen_oder_gewaltdrohungen", "Der Beitrag veröffentlicht die Privatadresse eines Mitglieds zusammen mit einer direkten Gewaltdrohung.", "Der Beitrag enthält weder Privatadressen noch Gewaltdrohungen.", "or_trigger"),
                    pu("f_or_2", "verbreitet_phishing_link_mit_schadsoftware", "keine_phishing_links_oder_downloads", "Der Sicherheitsscan bestätigte die Verbreitung eines Phishing-Links mit ausführbarer Schadsoftware.", "Der Sicherheitsscan fand weder Phishing-Links noch ausführbare Dateien.", "or_trigger"),
                ),
                ("policy_rule", "krypto_verlosung_von_neuem_konto_unter_24h_wird_entfernt"),
                "Plattformregeln schreiben die sofortige Entfernung vor, wenn ein weniger als vierundzwanzig Stunden altes Konto eine ungeprüfte Krypto-Verlosung bewirbt.",
                (
                    pu("f_and_1", "konto_vor_3_stunden_erstellt_ohne_bestaetigung", "konto_seit_4_jahren_bestaetigtes_mitglied", "Das Profil wurde erst vor drei Stunden ohne bestätigte E-Mail-Adresse angelegt.", "Das Profil gehört einem seit vier Jahren bestätigten Mitglied.", "and_condition"),
                    pu("f_and_2", "bewirbt_ungepruefte_krypto_verlosung_mit_seed_eingabe", "beschreibt_hinweise_einer_quelloffenen_software", "Der Text bewirbt eine ungeprüfte Krypto-Verlosung mit Abfrage von Wallet-Wiederherstellungsphrasen.", "Der Text fasst gewöhnliche Versionshinweise einer quelloffenen Software zusammen.", "and_condition"),
                ),
                ("decoy_note", "wochenarchiv_kennzeichnung_des_forums"),
                "Ein technischer Archivvermerk ordnet den Beitrag dem regulären Wochenverzeichnis zu.",
            ),
            "fr": (
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"message_sur_{ent['org']}_avec_{cnt}_signalements"), ("context_balance", "debat_vif_au_ton_appuye_sans_menace_explicite")],
                [f"Le compte {ent['person']} sur {ent['org']} a reçu {cnt} signalements sous le dossier {code}.", "Le commentaire adopte un ton vif sur un débat public sans formuler de menace directe.", "La modération arbitre entre avertissement sensible et file spécialisée."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"reponse_discussion_courante_sur_{ent['org']}")],
                [f"L'utilisateur {ent['person']} a publié une réponse sur {ent['org']} examinée sous le ticket {code}.", "Le message respecte le cadre habituel d'une discussion thématique.", "Le filtrage automatique initial présente des indicateurs neutres."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"plaintes_repetees_harcelement_et_{cnt + 8}_signalements_sur_{ent['org']}"), ("context_balance", "insultes_personnelles_visees_apres_avertissement_anterieur")],
                [f"Le compte {ent['person']} sur {ent['org']} fait l'objet de {cnt + 8} signalements dans le dossier {code}.", "Le message vise un membre nommé par des insultes hostiles après un premier avertissement.", "Les éléments orientent vers une revue humaine ou un retrait immédiat."],
                [
                    pu("f_strict_1", "deux_avertissements_confirmes_pour_harcelement_en_60_jours", "aucun_avertissement_anterieur_compte_sain", "L'historique relève deux sanctions confirmées pour harcèlement au cours des soixante derniers jours.", "L'historique confirme zéro sanction ni avertissement préalable.", "stricter"),
                    pu("f_strict_2", "lien_vers_page_externe_collecte_identifiants", "message_sans_aucun_lien_externe", "Le texte renvoie vers une page externe non vérifiée imitant un formulaire de capture d'identifiants.", "La publication contient uniquement du texte sans lien externe.", "stricter"),
                    pu("f_strict_3", "visuel_explicite_adulte_sans_balise_avertissement", "texte_seul_sans_media_sensible", "La pièce jointe affiche un visuel explicite réservé aux adultes sans avertissement préalable.", "Le message ne comporte aucun média graphique ou sensible.", "stricter"),
                    pu("f_lenient_1", "cite_rapport_universitaire_accredite_avec_source", "propos_originaux_sans_citation_externe", "La vérification montre que l'extrait cite un rapport universitaire accrédité avec mention complète de la source.", "Le passage constitue un commentaire personnel sans citation extérieure.", "lenient"),
                    pu("f_lenient_2", "signalements_issus_d_une_campagne_coordonnee", "signalements_de_lecteurs_independants", "La télémétrie anti-abus prouve que les signalements proviennent d'une campagne coordonnée malveillante.", "La télémétrie confirme des signalements indépendants de lecteurs ordinaires.", "lenient"),
                ],
                (
                    pu("f_or_1", "divulgation_adresse_domicile_avec_menace_physique", "aucune_adresse_privee_ni_menace_physique", "Le commentaire divulgue l'adresse personnelle d'un membre accompagnée d'une menace physique directe.", "Le commentaire ne divulgue aucune adresse privée et ne formule aucune menace.", "or_trigger"),
                    pu("f_or_2", "diffusion_lien_hameconnage_avec_binaire_malveillant", "aucun_lien_hameconnage_ni_fichier_joint", "L'analyse sécurité confirme la diffusion d'un lien d'hameçonnage hébergeant un programme malveillant.", "L'analyse sécurité confirme l'absence de tout lien ou programme malveillant.", "or_trigger"),
                ),
                ("policy_rule", "concours_crypto_depuis_compte_recent_moins_24h_exige_retrait"),
                "Les règles imposent le retrait immédiat lorsqu'un compte créé depuis moins de vingt-quatre heures publie un lien de concours crypto non vérifié.",
                (
                    pu("f_and_1", "compte_cree_il_y_a_3_heures_non_verifie", "compte_actif_4_ans_membre_verifie", "Le profil a été créé il y a trois heures seulement sans adresse vérifiée.", "Le profil appartient à un membre vérifié actif depuis quatre ans.", "and_condition"),
                    pu("f_and_2", "promeut_concours_crypto_demandant_phrase_secrete", "resume_notes_version_logiciel_libre", "Le message promeut une distribution crypto demandant de saisir la phrase secrète du portefeuille.", "Le message résume des notes ordinaires de sortie d'un logiciel libre.", "and_condition"),
                ),
                ("decoy_note", "balise_archive_hebdomadaire_du_forum"),
                "Une mention d'archive habituelle rattache simplement le fil à l'index hebdomadaire.",
            ),
            "zh": (
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"平台{ent['org']}帖子收到{cnt}次用户举报"), ("context_balance", "公共话题措辞犀利但未包含直接暴力威胁")],
                [f"用户{ent['person']}在{ent['org']}发布的帖子进入审核单{code}，累计收到{cnt}次社区举报。", "帖子围绕公共政策争议措辞尖锐，但未出现明确的人身威胁言论。", "内容安全专员需在加注敏感标签与转入人工复审之间作出判断。"],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"平台{ent['org']}常规话题回复正在复核")],
                [f"用户{ent['person']}在{ent['org']}常规讨论区发布了一条回复，对应工单{code}。", "该帖格式规范，属于普通主题社区下的正常互动交流。", "初步自动过滤指标处于中性平稳水平。"],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"多次骚扰投诉在{ent['org']}累计{cnt + 8}次举报"), ("context_balance", "曾受警告后再次针对实名成员发表人身攻击")],
                [f"账号{ent['person']}在{ent['org']}的发言触发了{cnt + 8}次用户举报，归档于工单{code}。", "该评论在收到过往警告后再次对特定社区成员进行持续性恶意人身攻击。", "基础证据明显倾向人工升级处理或立即下架限权。"],
                [
                    pu("f_strict_1", "六十天内已有两次核实骚扰违规记录", "历史记录清白零违规警告", "账号记录显示过去六十天内曾因骚扰行为收到两次经核实的违规处分。", "账号记录证实过往不存在任何违规处分或社区警告。", "stricter"),
                    pu("f_strict_2", "帖文附带疑似窃取密码的外部仿冒链接", "纯文字讨论不含任何外部链接", "正文嵌入了指向未经认证的外部仿冒登录页链接，疑似诱导窃取账号凭据。", "帖文仅包含常规文字讨论，未嵌入任何外部跳转链接。", "stricter"),
                    pu("f_strict_3", "公共信息流附带未标注的成人敏感画面", "纯文字内容无敏感图片附件", "附件在全年龄公共频道直接展示了未加敏感遮罩标注的成人限制级画面。", "该帖为纯文字发布，未附带任何成人或敏感多媒体内容。", "stricter"),
                    pu("f_lenient_1", "引文系标注完整出处的高校新闻调查报告", "无引用出处的个人原创评论", "语境核查确认被举报片段完整标注并引用了正规高校新闻学院公开发布的调查报告。", "被举报片段为用户无外部出处的个人原创评论内容。", "lenient"),
                    pu("f_lenient_2", "反作弊系统证实举报来自恶意水军批量刷量", "举报来自互不关联的普通真实读者", "反作弊遥测证实涌入的举报集中来自恶意水军账号的协同刷量攻击。", "遥测证实举报系多位互不关联的普通社区读者独立提交。", "lenient"),
                ],
                (
                    pu("f_or_1", "公开他人家庭住址并附带直接人身伤害威胁", "不含任何私人住址及暴力威胁", "评论公然泄露了其他社区成员的私人家庭住址，并附带明确的人身伤害威胁。", "评论未涉及任何他人私人地址信息，也不含任何暴力威胁表述。", "or_trigger"),
                    pu("f_or_2", "传播携带窃密木马程序的钓鱼下载链接", "不含任何钓鱼链接或可执行文件", "安全扫描证实帖子正在传播托管恶意窃密木马程序的活跃钓鱼下载链接。", "安全扫描确认帖文中不存在任何钓鱼网址或可下载程序文件。", "or_trigger"),
                ),
                ("policy_rule", "注册不足二十四小时账号发布未经认证加密空投必须下架"),
                "社区规则要求凡注册不足二十四小时的新账号发布未经认证的加密货币空投诱导链接一律立即下架。",
                (
                    pu("f_and_1", "账号仅在三小时前注册且未验证邮箱", "账号已实名活跃四年信用良好", "账号遥测显示该资料仅于三小时前创建且尚未完成邮箱验证。", "账号遥测显示该用户为持续活跃四年的实名认证老成员。", "and_condition"),
                    pu("f_and_2", "推广诱导填写钱包助记词的加密空投链接", "分享开源软件常规版本更新日志", "正文推广未经认证的加密货币空投活动并诱导读者输入钱包助记词。", "正文仅在分享一款常见开源软件的常规版本更新说明。", "and_condition"),
                ),
                ("decoy_note", "社区常规周度归档索引标签"),
                "常规社区归档标记说明该帖已自动归入本周常规讨论索引目录。",
            ),
        }[lang]
        return _unpack_spec(spec)

    if domain == "incident_response":
        spec = {
            "en": (
                [("case_ref", code), ("product", ent["item"]), ("base_profile", f"alert_on_{ent['item']}_in_{ent['city']}_latency_up_{pct_mid}_pct"), ("context_balance", "error_rate_mild_and_primary_checkout_passing_but_queue_growing")],
                [f"Alert {code} fired on {ent['item']} in region {ent['city']} with response latency elevated by {pct_mid} percent.", "Core requests still succeed on retry, though the worker backlog is steadily climbing.", "On-call engineers must choose between assigning to next shift and deploying active mitigation."],
                [("case_ref", code), ("product", ent["item"]), ("base_profile", f"routine_telemetry_ticket_on_{ent['item']}_in_{ent['city']}")],
                [f"Telemetry notice {code} was logged for service {ent['item']} in region {ent['city']}.", "Standard container health probes remain responsive across active availability zones.", "Baseline operational indicators sit near routine weekday thresholds."],
                [("case_ref", code), ("product", ent["item"]), ("base_profile", f"elevated_5xx_errors_and_queue_saturation_on_{ent['item']}"), ("context_balance", "recent_deployment_correlated_with_rising_timeout_alerts")],
                [f"Service {ent['item']} in {ent['city']} triggered alert {code} showing rising HTTP 500 responses and queue saturation.", "Timeouts climbed sharply minutes after a configuration push across the regional cluster.", "Indicators point strongly toward immediate mitigation or Severity-1 declaration."],
                [
                    pu("f_strict_1", "error_rate_reached_24_pct_across_paying_enterprise_api", "error_rate_below_1_pct_internal_only", "Live telemetry shows HTTP 500 error rates climbing to twenty-four percent across paying enterprise API endpoints.", "Live telemetry shows error rates remaining below one percent on internal diagnostic routes only.", "stricter"),
                    pu("f_strict_2", "primary_database_connection_pool_at_98_pct_exhaustion", "database_connection_pool_healthy_at_35_pct", "Database monitors report primary connection pool saturation at ninety-eight percent with requests queuing.", "Database monitors report healthy connection pool utilization at thirty-five percent.", "stricter"),
                    pu("f_strict_3", "secondary_failover_region_also_reporting_packet_drops", "failover_region_healthy_with_ample_headroom", "Secondary failover cluster probes are now also reporting elevated packet drops across ingress nodes.", "Secondary failover cluster probes remain green with abundant spare capacity.", "stricter"),
                    pu("f_lenient_1", "affected_nodes_belong_solely_to_isolated_nightly_load_test", "affected_nodes_serve_live_customer_traffic", "Inventory lookup confirmed the alerting instances belong exclusively to an isolated nightly load-test cluster.", "Inventory lookup confirmed the alerting instances serve live external customer traffic.", "lenient"),
                    pu("f_lenient_2", "automated_canary_rollback_already_restored_nominal_latency", "no_automated_rollback_triggered_yet", "Deployment automation already completed a canary rollback five minutes ago, restoring nominal latency.", "No automated rollback has executed and the candidate build remains active.", "lenient"),
                ],
                (
                    pu("f_or_1", "complete_global_login_outage_100_pct_requests_failing", "global_login_endpoints_fully_operational", "Global synthetic probes confirm a complete login outage with one hundred percent of customer sign-ins failing.", "Global synthetic probes confirm customer login endpoints are fully operational worldwide.", "or_trigger"),
                    pu("f_or_2", "active_ransomware_encryption_detected_on_production_storage", "zero_unauthorized_file_changes_on_storage", "Intrusion detection confirmed active unauthorized encryption of production storage volumes requiring Sev1 command.", "Intrusion detection confirmed zero unauthorized modifications on production storage volumes.", "or_trigger"),
                ),
                ("policy_rule", "production_payment_latency_over_4000ms_after_deploy_triggers_mitigation"),
                "Runbook rules require immediate active mitigation whenever a production payment service exceeds four thousand milliseconds latency right after a deploy.",
                (
                    pu("f_and_1", "p99_latency_spiked_to_5200ms_on_live_payment_api", "p99_latency_steady_at_140ms_on_payment_api", "Ninety-ninth percentile latency on the live payment gateway spiked to five thousand two hundred milliseconds.", "Ninety-ninth percentile latency on the live payment gateway stays steady at one hundred forty milliseconds.", "and_condition"),
                    pu("f_and_2", "deploy_rolled_out_6_minutes_ago_changed_db_index", "no_deployments_occurred_in_past_72_hours", "A production release rolled out six minutes ago altered the core transaction index.", "No production deployments occurred anywhere on this service over the past seventy-two hours.", "and_condition"),
                ),
                ("decoy_note", "weekly_observability_digest_bookmark"),
                "A standard monitoring note links this record to the routine weekly observability archive.",
            ),
            "ru": (
                [("case_ref", code), ("product", ent["item"]), ("base_profile", f"алерт_на_{ent['item']}_в_{ent['city']}_задержка_выросла_на_{pct_mid}_проц"), ("context_balance", "ошибки_умеренные_повторы_проходят_но_очередь_растёт")],
                [f"Алерт {code} сработал на сервисе {ent['item']} в регионе {ent['city']} при росте задержки на {pct_mid} процентов.", "Основные запросы проходят после повтора, но очередь фоновых задач постепенно растёт.", "Дежурные выбирают между передачей следующей смене и запуском активной митигации."],
                [("case_ref", code), ("product", ent["item"]), ("base_profile", f"плановое_уведомление_телеметрии_{ent['item']}_в_{ent['city']}")],
                [f"Уведомление телеметрии {code} зарегистрировано для сервиса {ent['item']} в регионе {ent['city']}.", "Базовые проверки контейнеров отвечают штатно во всех зонах доступности.", "Стартовые операционные метрики находятся в пределах будней нормы."],
                [("case_ref", code), ("product", ent["item"]), ("base_profile", f"рост_ошибок_5xx_и_переполнение_очереди_на_{ent['item']}"), ("context_balance", "таймауты_выросли_сразу_после_обновления_конфигурации")],
                [f"Сервис {ent['item']} в регионе {ent['city']} выдал алерт {code} с ростом ошибок HTTP 500 и переполнением очереди.", "Количество тайм-аутов резко выросло через несколько минут после выкладки конфигурации.", "Признаки склоняют решение к немедленной митигации или объявлению Sev1."],
                [
                    pu("f_strict_1", "ошибки_достигли_24_проц_на_боевом_api_клиентов", "ошибки_ниже_1_проц_только_внутри", "Боевая телеметрия показывает рост ошибок HTTP 500 до двадцати четырёх процентов на платном API клиентов.", "Боевая телеметрия показывает уровень ошибок ниже одного процента только на внутренних проверках.", "stricter"),
                    pu("f_strict_2", "пул_соединений_основной_бд_заполнен_на_98_проц", "пул_соединений_бд_свободен_35_проц", "Мониторинг базы фиксирует заполнение пула соединений на девяносто восемь процентов с накоплением очереди.", "Мониторинг базы подтверждает спокойную загрузку пула соединений на уровне тридцати пяти процентов.", "stricter"),
                    pu("f_strict_3", "резервный_регион_также_теряет_пакеты_на_входе", "резервный_регион_полностью_здоров", "Проверки резервного кластера также начали фиксировать потери пакетов на входных узлах.", "Проверки резервного кластера полностью в норме со значительным запасом мощности.", "stricter"),
                    pu("f_lenient_1", "узлы_относятся_только_к_изолированному_ночному_тесту", "узлы_обслуживают_боевой_трафик_клиентов", "Сверка инвентаря подтвердила, что алерты идут исключительно с изолированного стенда ночного нагрузочного теста.", "Сверка инвентаря подтвердила, что узлы обслуживают живой внешний трафик клиентов.", "lenient"),
                    pu("f_lenient_2", "автооткат_канарейки_уже_вернул_норму_задержки", "автоматический_откат_не_выполнялся", "Система деплоя пять минут назад уже завершила автооткат канареечной версии и вернула задержку в норму.", "Автоматический откат не запускался, новая сборка продолжает обслуживать трафик.", "lenient"),
                ],
                (
                    pu("f_or_1", "полный_глобальный_отказ_входа_100_проц_запросов", "глобальные_точки_входа_работают_штатно", "Глобальные пробы подтвердили полный отказ авторизации с падением ста процентов входов клиентов.", "Глобальные пробы подтверждают штатную работу всех точек входа по всему миру.", "or_trigger"),
                    pu("f_or_2", "обнаружено_активное_шифрование_вымогателем_в_продакшне", "несанкционированных_изменений_на_дисках_нет", "Система обнаружения вторжений подтвердила активное несанкционированное шифрование боевых томов хранения.", "Система обнаружения вторжений подтверждает отсутствие несанкционированных изменений хранилища.", "or_trigger"),
                ),
                ("policy_rule", "задержка_оплаты_выше_4000мс_после_релиза_требует_митигации"),
                "Регламент требует немедленной активной митигации, если задержка боевого платёжного сервиса превышает четыре тысячи миллисекунд сразу после релиза.",
                (
                    pu("f_and_1", "задержка_p99_подскочила_до_5200мс_на_платёжном_шлюзе", "задержка_p99_держится_на_140мс", "Девяносто девятый перцентиль задержки на боевом платёжном шлюзе подскочил до пяти тысяч двухсот миллисекунд.", "Девяносто девятый перцентиль задержки на платёжном шлюзе стабильно держится на уровне ста сорока миллисекунд.", "and_condition"),
                    pu("f_and_2", "релиз_6_минут_назад_изменил_индекс_таблицы", "выкладок_не_было_последние_72_часа", "Выкаченный шесть минут назад боевой релиз изменил ключевой индекс таблицы транзакций.", "За последние семьдесят два часа на этом сервисе не выполнялось ни одной выкладки.", "and_condition"),
                ),
                ("decoy_note", "закладка_еженедельной_сводки_мониторинга"),
                "Стандартная заметка мониторинга связывает запись с обычным еженедельным архивом метрик.",
            ),
            "es": (
                [("case_ref", code), ("product", ent["item"]), ("base_profile", f"alerta_en_{ent['item']}_en_{ent['city']}_latencia_subio_{pct_mid}_porc"), ("context_balance", "errores_moderados_reintentos_pasan_pero_cola_crece")],
                [f"La alerta {code} se disparó en {ent['item']} en la región {ent['city']} con un aumento de latencia del {pct_mid} por ciento.", "Las peticiones principales prosperan al reintentar, pero la cola de tareas crece de forma constante.", "El equipo de guardia sopesa entre el próximo turno laboral y desplegar mitigación activa."],
                [("case_ref", code), ("product", ent["item"]), ("base_profile", f"aviso_telemetria_ordinario_en_{ent['item']}_en_{ent['city']}")],
                [f"El aviso de telemetría {code} se registró para el servicio {ent['item']} en {ent['city']}.", "Las sondas de salud de contenedores responden de forma normal en las zonas activas.", "Los indicadores base se mantienen dentro de márgenes habituales."],
                [("case_ref", code), ("product", ent["item"]), ("base_profile", f"errores_5xx_elevados_y_cola_saturada_en_{ent['item']}"), ("context_balance", "despliegue_reciente_coincide_con_aumento_de_tiempos_agotados")],
                [f"El servicio {ent['item']} en {ent['city']} emitió la alerta {code} con errores HTTP 500 crecientes y cola saturada.", "Los tiempos agotados subieron bruscamente minutos después de un cambio de configuración.", "Los indicios apuntan hacia mitigación inmediata o declaración Sev1."],
                [
                    pu("f_strict_1", "tasa_errores_alcanzo_24_porc_en_api_empresarial", "tasa_errores_bajo_1_porc_solo_interno", "La telemetría muestra errores HTTP 500 alcanzando el veinticuatro por ciento en la API empresarial de pago.", "La telemetría mantiene errores por debajo del uno por ciento solo en rutas internas.", "stricter"),
                    pu("f_strict_2", "pool_conexiones_bd_principal_al_98_porc", "pool_conexiones_bd_sano_al_35_porc", "Los monitores indican una saturación del noventa y ocho por ciento en el pool de conexiones principal.", "Los monitores muestran un uso saludable del treinta y cinco por ciento en el pool de conexiones.", "stricter"),
                    pu("f_strict_3", "region_respaldo_tambien_pierde_paquetes", "region_respaldo_sana_con_margen", "Las sondas de la región de respaldo también informan pérdidas crecientes de paquetes de entrada.", "Las sondas de la región de respaldo siguen estables con amplio margen libre.", "stricter"),
                    pu("f_lenient_1", "nodos_pertenecen_solo_a_prueba_nocturna_aislada", "nodos_atienden_trafico_real_clientes", "El inventario confirmó que las instancias pertenecen únicamente a un clúster aislado de pruebas nocturnas.", "El inventario confirmó que las instancias atienden tráfico real de clientes externos.", "lenient"),
                    pu("f_lenient_2", "reversion_automatica_ya_restauro_latencia_normal", "sin_reversion_automatica_ejecutada", "La automatización completó una reversión canaria hace cinco minutos restaurando la latencia nominal.", "No se ha ejecutado ninguna reversión automática y la nueva versión sigue activa.", "lenient"),
                ],
                (
                    pu("f_or_1", "caida_global_total_acceso_100_porc_fallando", "puntos_acceso_globales_operativos", "Las sondas globales confirman una caída total del acceso con el cien por ciento de inicios fallando.", "Las sondas globales confirman el funcionamiento pleno del acceso en todas las regiones.", "or_trigger"),
                    pu("f_or_2", "cifrado_ransomware_activo_en_almacenamiento_produccion", "cero_cambios_no_autorizados_en_discos", "La detección de intrusiones confirmó cifrado no autorizado activo en volúmenes de producción.", "La detección de intrusiones confirmó cero modificaciones no autorizadas en producción.", "or_trigger"),
                ),
                ("policy_rule", "latencia_pagos_mayor_4000ms_tras_despliegue_exige_mitigacion"),
                "El manual exige mitigación activa inmediata cuando un servicio de pagos supera cuatro mil milisegundos justo tras un despliegue.",
                (
                    pu("f_and_1", "latencia_p99_subio_a_5200ms_en_pasarela_pagos", "latencia_p99_estable_en_140ms", "La latencia en el percentil noventa y nueve de la pasarela de pagos subió a cinco mil doscientos milisegundos.", "La latencia en el percentil noventa y nueve se mantiene estable en ciento cuarenta milisegundos.", "and_condition"),
                    pu("f_and_2", "despliegue_hace_6_minutos_altero_indice_bd", "sin_despliegues_en_ultimas_72_horas", "Un despliegue en producción hace seis minutos modificó el índice principal de transacciones.", "No se realizó ningún despliegue en este servicio durante las últimas setenta y dos horas.", "and_condition"),
                ),
                ("decoy_note", "marcador_resumen_semanal_observabilidad"),
                "Una nota rutinaria vincula el registro al archivo semanal ordinario de observabilidad.",
            ),
            "de": (
                [("case_ref", code), ("product", ent["item"]), ("base_profile", f"meldung_an_{ent['item']}_in_{ent['city']}_latenz_plus_{pct_mid}_prozent"), ("context_balance", "leichte_fehler_wiederholungen_klappen_aber_warteschlange_waechst")],
                [f"Alarm {code} meldete bei {ent['item']} in Region {ent['city']} einen Latenzanstieg um {pct_mid} Prozent.", "Kernanfragen gelingen beim erneuten Versuch, doch wächst der Rückstau der Warteschlange stetig.", "Der Betrieb wägt zwischen nächster Werktagsschicht und sofortiger Gegenmaßnahme ab."],
                [("case_ref", code), ("product", ent["item"]), ("base_profile", f"regulaerer_telemetrieeintrag_fuer_{ent['item']}_in_{ent['city']}")],
                [f"Telemetriemeldung {code} wurde für Dienst {ent['item']} in {ent['city']} protokolliert.", "Alle regulären Container-Zustandsprüfungen antworten normal.", "Die Ausgangskennwerte liegen im üblichen Werktagsrahmen."],
                [("case_ref", code), ("product", ent["item"]), ("base_profile", f"steigende_5xx_fehler_und_warteschlangenstau_bei_{ent['item']}"), ("context_balance", "zeitlicher_zusammenhang_mit_kuerzlicher_konfigurationsaenderung")],
                [f"Dienst {ent['item']} in {ent['city']} löste Alarm {code} mit steigenden HTTP-500-Fehlern und Rückstau aus.", "Zeitüberschreitungen stiegen wenige Minuten nach einer Konfigurationsänderung steil an.", "Die Lage spricht stark für sofortige Gegenmaßnahmen oder Sev1-Ausrufung."],
                [
                    pu("f_strict_1", "fehlerrate_erreichte_24_prozent_bei_geschaeftskunden_api", "fehlerrate_unter_1_prozent_nur_intern", "Live-Telemetrie zeigt eine HTTP-500-Fehlerrate von vierundzwanzig Prozent auf zahlenden Geschäftskunden-Schnittstellen.", "Live-Telemetrie zeigt eine Fehlerrate unter einem Prozent lediglich auf internen Diagnosepfaden.", "stricter"),
                    pu("f_strict_2", "datenbank_verbindungspool_zu_98_prozent_ausgelastet", "datenbank_verbindungspool_gesund_bei_35_prozent", "Datenbankmonitore melden eine Auslastung des Verbindungspools von achtundneunzig Prozent mit ansteigenden Wartezeiten.", "Datenbankmonitore melden eine entspannte Auslastung des Verbindungspools von fünfunddreißig Prozent.", "stricter"),
                    pu("f_strict_3", "ausweichregion_meldet_ebenfalls_paketverluste", "ausweichregion_gesund_mit_freier_kapazitaet", "Auch die Prüfungen der Ausweichregion melden nun zunehmende Paketverluste an den Eingangsknoten.", "Die Prüfungen der Ausweichregion sind vollständig stabil mit reichlich freier Kapazität.", "stricter"),
                    pu("f_lenient_1", "betroffene_knoten_gehoeren_nur_zu_nacht_lasttest", "betroffene_knoten_tragen_live_kundentraffic", "Die Inventarprüfung ergab, dass die betroffenen Instanzen ausschließlich zu einem isolierten nächtlichen Lasttestcluster gehören.", "Die Inventarprüfung bestätigte, dass die Instanzen echten externen Kundentraffic bedienen.", "lenient"),
                    pu("f_lenient_2", "automatischer_canary_rollback_stellte_latenz_bereits_her", "kein_automatischer_rollback_ausgefuehrt", "Die Bereitstellungsautomatik führte vor fünf Minuten bereits einen Canary-Rollback durch und stellte normale Latenz wieder her.", "Bisher wurde kein automatischer Rollback ausgelöst und die neue Version bleibt aktiv.", "lenient"),
                ],
                (
                    pu("f_or_1", "kompletter_globaler_anmeldeausfall_100_prozent_fehler", "globale_anmeldedienste_voll_betriebsbereit", "Globale Prüfungen bestätigen einen vollständigen Anmeldeausfall mit hundert Prozent fehlgeschlagenen Logins.", "Globale Prüfungen bestätigen weltweit voll funktionsfähige Anmeldeendpunkte.", "or_trigger"),
                    pu("f_or_2", "aktive_ransomware_verschluesselung_im_produktivspeicher", "keine_unbefugten_dateiaenderungen_im_speicher", "Die Einbruchserkennung bestätigte eine aktive unbefugte Verschlüsselung produktiver Speichervolumen.", "Die Einbruchserkennung bestätigte null unbefugte Änderungen auf Produktivspeichern.", "or_trigger"),
                ),
                ("policy_rule", "zahlungslatenz_ueber_4000ms_nach_release_erfordert_gegenmassnahme"),
                "Das Betriebshandbuch verlangt sofortige Gegenmaßnahmen, wenn ein Zahlungsdienst direkt nach einem Release über viertausend Millisekunden Latenz erreicht.",
                (
                    pu("f_and_1", "p99_latenz_stieg_auf_5200ms_am_zahlungsdienst", "p99_latenz_stabil_bei_140ms", "Die p99-Latenz am produktiven Zahlungsgateway sprang auf fünftausendzweihundert Millisekunden.", "Die p99-Latenz am Zahlungsgateway bleibt konstant bei einhundertvierzig Millisekunden.", "and_condition"),
                    pu("f_and_2", "release_vor_6_minuten_aenderte_datenbankindex", "keine_releases_in_den_letzten_72_stunden", "Ein vor sechs Minuten ausgerolltes Release veränderte den zentralen Transaktionsindex.", "In den letzten zweiundsiebzig Stunden fanden keinerlei Releases auf diesem Dienst statt.", "and_condition"),
                ),
                ("decoy_note", "lesezeichen_woechentliche_ueberwachungsablage"),
                "Ein allgemeiner Hinweis verknüpft den Vorgang mit dem regulären Wochenarchiv der Überwachung.",
            ),
            "fr": (
                [("case_ref", code), ("product", ent["item"]), ("base_profile", f"alerte_sur_{ent['item']}_a_{ent['city']}_latence_plus_{pct_mid}_pourc"), ("context_balance", "erreurs_moderees_reessais_reussissent_mais_file_gonfle")],
                [f"L'alerte {code} s'est déclenchée sur {ent['item']} en région {ent['city']} avec une latence en hausse de {pct_mid} pour cent.", "Les requêtes principales aboutissent après nouvel essai mais la file d'attente augmente régulièrement.", "L'astreinte arbitre entre la prochaine équipe ouvrée et une atténuation active."],
                [("case_ref", code), ("product", ent["item"]), ("base_profile", f"avis_telemetrie_courant_sur_{ent['item']}_a_{ent['city']}")],
                [f"L'avis de télémétrie {code} a été consigné pour le service {ent['item']} à {ent['city']}.", "Les sondes de santé des conteneurs répondent normalement dans les zones actives.", "Les indicateurs de départ restent proches des seuils habituels."],
                [("case_ref", code), ("product", ent["item"]), ("base_profile", f"erreurs_5xx_elevees_et_saturation_file_sur_{ent['item']}"), ("context_balance", "deploiement_recent_correle_a_une_hausse_des_delais_depasses")],
                [f"Le service {ent['item']} à {ent['city']} a émis l'alerte {code} avec hausse d'erreurs HTTP 500 et file saturée.", "Les délais dépassés ont bondi quelques minutes après une mise à jour de configuration.", "Les signaux orientent fortement vers une atténuation immédiate ou une panne Sev1."],
                [
                    pu("f_strict_1", "taux_erreurs_atteint_24_pourc_sur_api_entreprises", "taux_erreurs_sous_1_pourc_interne_seul", "La télémétrie en direct montre vingt-quatre pour cent d'erreurs HTTP 500 sur l'API clients payants.", "La télémétrie montre un taux d'erreur inférieur à un pour cent sur les seuls trajets internes.", "stricter"),
                    pu("f_strict_2", "pool_connexions_base_principale_sature_a_98_pourc", "pool_connexions_base_sain_a_35_pourc", "La supervision base de données signale un pool de connexions saturé à quatre-vingt-dix-huit pour cent.", "La supervision confirme une occupation saine du pool à trente-cinq pour cent.", "stricter"),
                    pu("f_strict_3", "region_secours_signale_aussi_pertes_paquets", "region_secours_saine_avec_marge", "Les sondes de la région de secours signalent désormais aussi des pertes de paquets en entrée.", "Les sondes de la région de secours restent stables avec une large réserve.", "stricter"),
                    pu("f_lenient_1", "noeuds_concernes_uniquement_test_charge_nocturne", "noeuds_servent_trafic_clients_reel", "L'inventaire confirme que les instances concernées appartiennent uniquement à un banc de test nocturne isolé.", "L'inventaire confirme que les instances traitent du trafic client externe réel.", "lenient"),
                    pu("f_lenient_2", "retour_arriere_automatique_a_deja_retabli_latence", "aucun_retour_arriere_automatique_lance", "L'automatisation a achevé un retour arrière canari il y a cinq minutes et rétabli la latence normale.", "Aucun retour arrière automatique n'a eu lieu et la nouvelle version reste en place.", "lenient"),
                ],
                (
                    pu("f_or_1", "panne_globale_totale_connexion_100_pourc_en_echec", "points_connexion_globaux_operationnels", "Les sondes mondiales confirment une panne totale de connexion touchant cent pour cent des clients.", "Les sondes mondiales confirment le bon fonctionnement complet de la connexion client.", "or_trigger"),
                    pu("f_or_2", "chiffrement_rancongiciel_actif_sur_stockage_production", "aucune_modification_illicite_sur_stockage", "La détection d'intrusion a confirmé un chiffrement non autorisé actif sur les volumes de production.", "La détection d'intrusion confirme l'absence totale d'altération sur les volumes de production.", "or_trigger"),
                ),
                ("policy_rule", "latence_paiement_sur_4000ms_apres_deploiement_exige_attenuation"),
                "La procédure impose une atténuation immédiate dès qu'un service de paiement dépasse quatre mille millisecondes juste après déploiement.",
                (
                    pu("f_and_1", "latence_p99_grimpee_a_5200ms_sur_passerelle_paiement", "latence_p99_stable_a_140ms", "La latence au quatre-vingt-dix-neuvième centile de la passerelle de paiement a bondi à cinq mille deux cents millisecondes.", "La latence au quatre-vingt-dix-neuvième centile reste stable à cent quarante millisecondes.", "and_condition"),
                    pu("f_and_2", "deploiement_il_y_a_6_minutes_a_modifie_index_bd", "aucun_deploiement_depuis_72_heures", "Une mise en production effectuée il y a six minutes a modifié l'index principal des transactions.", "Aucun déploiement n'a été effectué sur ce service au cours des soixante-douze dernières heures.", "and_condition"),
                ),
                ("decoy_note", "signet_synthese_hebdomadaire_observabilite"),
                "Une note habituelle relie simplement l'entrée à l'archive hebdomadaire d'observabilité.",
            ),
            "zh": (
                [("case_ref", code), ("product", ent["item"]), ("base_profile", f"节点{ent['item']}位于{ent['city']}延迟升高{pct_mid}%"), ("context_balance", "轻微报错重试可成功但任务积压持续上升")],
                [f"位于{ent['city']}区域的服务{ent['item']}触发告警{code}，响应延迟较基线上升{pct_mid}%。", "核心请求重试后仍能返回成功，但后台任务队列积压正在缓慢攀升。", "值班工程师需要在转交下一班次与立即主动缓解之间作出权衡。"],
                [("case_ref", code), ("product", ent["item"]), ("base_profile", f"服务{ent['item']}位于{ent['city']}常规遥测提示")],
                [f"系统在{ent['city']}区域为服务{ent['item']}记录了常规遥测提示{code}。", "各可用区容器健康探针均保持正常响应。", "初始运行指标位于工作日基线常规区间。"],
                [("case_ref", code), ("product", ent["item"]), ("base_profile", f"服务{ent['item']}出现5xx报错攀升与队列拥堵"), ("context_balance", "近期配置变更后超时告警密集上升")],
                [f"位于{ent['city']}的服务{ent['item']}触发告警{code}，服务器报错率升高且请求队列拥堵。", "区域配置推送数分钟后超时告警数量急剧上升。", "综合指标强烈指向立即缓解处置或升级一级故障。"],
                [
                    pu("f_strict_1", "付费企业接口服务器报错率攀升至百分之二十四", "仅内部诊断路径报错率低于百分之一", "实时遥测显示面向付费企业客户的接口服务器报错率已飙升至百分之二十四。", "实时遥测显示报错率低于百分之一且仅出现在内部诊断路径。", "stricter"),
                    pu("f_strict_2", "主数据库连接池饱和度高达百分之九十八", "数据库连接池维持百分之三十五健康负载", "数据库监控报告主库连接池饱和度已达百分之九十八且大量请求排队等待。", "数据库监控报告连接池负载处于百分之三十五的健康余裕水平。", "stricter"),
                    pu("f_strict_3", "备用容灾区域入口节点同时出现明显丢包", "备用容灾区域运行健康容量充裕", "备用容灾集群探针目前同样检测到入口节点丢包率明显升高。", "备用容灾集群各项探针保持正常且备用容量充裕。", "stricter"),
                    pu("f_lenient_1", "告警节点全部隶属于隔离的夜间压测集群", "告警节点承载真实外部客户生产流量", "资产核对证实触发告警的实例完全属于隔离的夜间压力测试集群。", "资产核对证实触发告警的实例正在承载真实外部客户生产流量。", "lenient"),
                    pu("f_lenient_2", "灰度自动回滚五分钟前已完成并恢复正常延迟", "尚未触发自动回滚新版本仍在运行", "发布自动化已在五分钟前完成灰度版本回滚，接口延迟现已全面恢复正常。", "系统尚未触发任何自动回滚，新发布的候选版本仍在处理流量。", "lenient"),
                ],
                (
                    pu("f_or_1", "全球客户登录服务全面中断百分之百失败", "全球客户登录接口运行完全正常", "全球合成探针证实客户登录服务全面中断，百分之百的登录请求正在失败。", "全球合成探针证实所有区域的客户登录接口均完全正常可用。", "or_trigger"),
                    pu("f_or_2", "检测到生产存储卷正在遭受勒索软件加密", "生产存储卷未发现任何异常改动", "入侵检测系统证实生产存储卷正遭受未授权勒索加密，需立即启动一级指挥。", "入侵检测系统确认生产存储卷不存在任何未授权文件修改。", "or_trigger"),
                ),
                ("policy_rule", "发布后生产支付接口延迟超四千毫秒必须立即缓解"),
                "运维手册规定凡生产支付服务在发布后延迟超过四千毫秒必须立即启动主动缓解措施。",
                (
                    pu("f_and_1", "生产支付网关长尾延迟飙升至五千二百毫秒", "生产支付网关长尾延迟稳定在一百四十毫秒", "生产支付网关的九九分位响应延迟已飙升至五千二百毫秒。", "生产支付网关的九九分位响应延迟稳定保持在一百四十毫秒。", "and_condition"),
                    pu("f_and_2", "六分钟前的生产发布修改了核心交易表索引", "过去七十二小时内无任何生产发布变更", "六分钟前刚上线的一次生产发布改动了核心交易数据库表索引。", "过去七十二小时内该服务未执行过任何生产发布或配置变更。", "and_condition"),
                ),
                ("decoy_note", "周度可观测性归档常规书签"),
                "常规监控备注将该条记录关联至每周标准可观测性归档目录。",
            ),
        }[lang]
        return _unpack_spec(spec)

    if domain == "insurance_claim":
        spec = {
            "en": (
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"policy_{ent['item']}_claim_{amt_k}00_usd_in_{ent['city']}"), ("context_balance", "policy_active_with_photos_attached_but_estimate_above_regional_median")],
                [f"Policyholder {ent['person']} in {ent['city']} submitted claim {code} under {ent['item']} for {amt_k}00 dollars.", "Coverage is active and damage photos are included, though the contractor quote sits above the regional median.", "Claims officers weigh deductible settlement against assigning a field adjuster."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"standard_claim_{amt_k}00_usd_under_{ent['item']}_in_{ent['city']}")],
                [f"Policyholder {ent['person']} in {ent['city']} filed claim {code} under {ent['item']} for {amt_k}00 dollars.", "Policy premiums are paid up to date and basic intake forms are complete.", "Claim metrics fall near the midpoint of standard settlement guidelines."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"high_value_claim_{amt_k}00_usd_with_delayed_filing_and_missing_police_ref"), ("context_balance", "repair_invoice_double_median_and_third_claim_in_18_months")],
                [f"Claimant {ent['person']} in {ent['city']} filed claim {code} for {amt_k}00 dollars without an official incident reference.", "The repair invoice doubles regional benchmarks and marks the third filing in eighteen months.", "Initial indicators lean strongly toward adjuster investigation or repudiation."],
                [
                    pu("f_strict_1", "repair_quote_exceeds_regional_benchmark_by_65_pct", "repair_quote_matches_regional_benchmark", "Cost comparison shows the submitted repair quote exceeds certified regional benchmarks by sixty-five percent.", "Cost comparison confirms the submitted repair quote aligns closely with certified regional benchmarks.", "stricter"),
                    pu("f_strict_2", "incident_reported_42_days_late_past_14_day_clause", "incident_reported_within_24_hours_on_time", "The claim was reported forty-two days after the occurrence, past the fourteen-day notice clause.", "The claim was reported promptly within twenty-four hours inside the notice clause.", "stricter"),
                    pu("f_strict_3", "third_similar_claim_on_same_asset_in_two_years", "first_claim_ever_filed_on_this_policy", "Policy records show this is the third similar damage claim on the exact same asset within two years.", "Policy records confirm this is the first claim ever filed over the lifetime of the policy.", "stricter"),
                    pu("f_lenient_1", "independent_municipal_report_confirms_accidental_cause_and_scope", "no_independent_third_party_report_available", "An official municipal inspection report independently confirms the accidental cause and exact scope of loss.", "No independent municipal or third-party inspection report accompanies the file.", "lenient"),
                    pu("f_lenient_2", "approved_network_shop_performed_verified_photo_appraisal", "unaffiliated_shop_submitted_text_only_estimate", "An insurer-approved repair shop completed a verified digital appraisal matching every line item.", "An unaffiliated workshop submitted only a brief text-only cost estimate.", "lenient"),
                ],
                (
                    pu("f_or_1", "policy_lapsed_for_nonpayment_30_days_before_event", "policy_active_with_paid_premiums_on_event_date", "Billing records confirm the insurance policy lapsed for nonpayment thirty days before the reported event.", "Billing records confirm the insurance policy was active and fully paid on the event date.", "or_trigger"),
                    pu("f_or_2", "photo_exif_proves_damage_existed_before_policy_inception", "photo_exif_confirms_date_after_event", "Metadata forensics proved the submitted damage photos were taken months before policy inception.", "Metadata verification confirms the submitted photos were captured right after the event.", "or_trigger"),
                ),
                ("policy_rule", "claims_over_15000_usd_without_independent_appraisal_require_adjuster_probe"),
                "Claims policy mandates a field adjuster probe whenever a claim exceeds fifteen thousand dollars without an independent appraisal.",
                (
                    pu("f_and_1", "claimed_loss_totals_28500_usd_over_15000_threshold", "claimed_loss_totals_2400_usd_under_15000_threshold", "The claimed loss totals twenty-eight thousand five hundred dollars, well above the fifteen-thousand-dollar threshold.", "The claimed loss totals two thousand four hundred dollars, well below the fifteen-thousand-dollar threshold.", "and_condition"),
                    pu("f_and_2", "independent_appraisal_missing_self_estimate_only", "certified_independent_appraisal_attached", "No independent appraisal was uploaded, leaving only a handwritten self-estimate.", "A certified independent appraisal report with line-by-line photos is attached.", "and_condition"),
                ),
                ("decoy_note", "routine_quarterly_claims_archive_cover"),
                "A routine archival note places this filing in the standard quarterly claims index.",
            ),
            "ru": (
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"полис_{ent['item']}_убыток_{amt_k}00_usd_в_{ent['city']}"), ("context_balance", "полис_действует_фото_есть_но_смета_выше_средней_по_региону")],
                [f"Клиент {ent['person']} в городе {ent['city']} {_ru_v(ent['person'], 'подал', 'подала')} заявление {code} по полису «{ent['item']}» на {amt_k}00 долларов.", "Полис действует и фото приложены, однако смета сервиса заметно выше региональной медианы.", "Отдел урегулирования выбирает между частичной выплатой и проверкой выездного аджастера."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"стандартное_заявление_{amt_k}00_usd_по_{ent['item']}_в_{ent['city']}")],
                [f"Клиент {ent['person']} в городе {ent['city']} {_ru_v(ent['person'], 'подал', 'подала')} заявление {code} по полису «{ent['item']}» на {amt_k}00 долларов.", "Страховые взносы оплачены вовремя и базовый комплект форм заполнен.", "Показатели обращения находятся в средней зоне стандартных правил."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"крупный_убыток_{amt_k}00_usd_с_поздней_подачей_без_справки"), ("context_balance", "смета_вдвое_выше_рынка_и_третий_случай_за_18_месяцев")],
                [f"Клиент {ent['person']} в городе {ent['city']} {_ru_v(ent['person'], 'заявил', 'заявила')} убыток {code} на {amt_k}00 долларов без официальной справки о происшествии.", "Смета ремонта вдвое превышает средние расценки, и это уже третье обращение за восемнадцать месяцев.", "Стартовые признаки склоняют решение к расследованию аджастера или отказу."],
                [
                    pu("f_strict_1", "смета_ремонта_выше_регионального_эталона_на_65_проц", "смета_ремонта_совпадает_с_региональным_эталоном", "Сверка расценок показала, что смета ремонта превышает региональные нормативы на шестьдесят пять процентов.", "Сверка расценок подтвердила точное соответствие сметы региональным нормативам.", "stricter"),
                    pu("f_strict_2", "сообщение_подано_через_42_дня_при_лимите_14_дней", "сообщение_подано_в_течение_24_часов_вовремя", "Уведомление о событии поступило через сорок два дня при договорном сроке четырнадцать дней.", "Уведомление о событии поступило вовремя в течение двадцати четырёх часов.", "stricter"),
                    pu("f_strict_3", "третий_схожий_убыток_по_тому_же_объекту_за_два_года", "первое_обращение_за_всё_время_полиса", "История полиса фиксирует третий однотипный убыток по тому же объекту за два года.", "История полиса подтверждает, что это первое обращение за весь срок страхования.", "stricter"),
                    pu("f_lenient_1", "официальный_муниципальный_акт_подтвердил_причину_и_объём", "независимого_акта_третьей_стороны_нет", "Официальный муниципальный акт осмотра независимо подтвердил случайный характер и точный объём ущерба.", "Независимый муниципальный или сторонний акт осмотра к делу не приложен.", "lenient"),
                    pu("f_lenient_2", "партнёрский_сервис_провёл_подтверждённую_фотооценку", "сторонний_сервис_дал_краткую_оценку_без_фото", "Аккредитованный партнёрский сервис выполнил верифицированную фотооценку каждой позиции ремонта.", "Неаккредитованная мастерская предоставила лишь краткий текстовый расчёт без фото.", "lenient"),
                ],
                (
                    pu("f_or_1", "полис_прекращён_за_неуплату_за_30_дней_до_события", "полис_действовал_взносы_оплачены_вовремя", "Учёт взносов подтверждает расторжение полиса за неуплату за тридцать дней до заявленного события.", "Учёт взносов подтверждает действие полиса и своевременную оплату премии на дату события.", "or_trigger"),
                    pu("f_or_2", "метаданные_фото_доказывают_ущерб_до_начала_полиса", "метаданные_фото_подтверждают_съёмку_после_события", "Экспертиза метаданных установила, что фотографии повреждений сняты за несколько месяцев до начала полиса.", "Проверка метаданных подтвердила съёмку фотографий сразу после страхового события.", "or_trigger"),
                ),
                ("policy_rule", "убытки_свыше_15000_usd_без_независимой_оценки_требуют_аджастера"),
                "Правила урегулирования требуют проверки аджастера, если сумма убытка превышает пятнадцать тысяч долларов без независимой оценки.",
                (
                    pu("f_and_1", "заявленный_ущерб_28500_usd_выше_порога_15000", "заявленный_ущерб_2400_usd_ниже_порога_15000", "Заявленный ущерб составляет двадцать восемь тысяч пятьсот долларов, существенно выше порога пятнадцать тысяч.", "Заявленный ущерб составляет две тысячи четыреста долларов, существенно ниже порога пятнадцать тысяч.", "and_condition"),
                    pu("f_and_2", "независимая_оценка_отсутствует_только_саморасчёт", "приложен_отчёт_сертифицированного_оценщика", "Независимая оценка не загружена, в деле есть лишь самостоятельный расчёт заявителя.", "К делу приложен полный отчёт сертифицированного независимого оценщика с фотографиями.", "and_condition"),
                ),
                ("decoy_note", "обложка_ежеквартального_архива_урегулирования"),
                "Стандартная архивная отметка относит обращение к обычному квартальному реестру заявлений.",
            ),
            "es": (
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"poliza_{ent['item']}_reclamo_{amt_k}00_usd_en_{ent['city']}"), ("context_balance", "poliza_activa_con_fotos_pero_presupuesto_superior_a_media_regional")],
                [f"La parte asegurada ({ent['person']}) en {ent['city']} presentó el parte {code} bajo {ent['item']} por {amt_k}00 dólares.", "La póliza está vigente y hay fotografías, aunque el presupuesto supera la mediana regional.", "Siniestros sopesa entre liquidar con franquicia o asignar un perito de campo."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"parte_estandar_{amt_k}00_usd_bajo_{ent['item']}_en_{ent['city']}")],
                [f"La parte asegurada ({ent['person']}) en {ent['city']} registró el parte {code} bajo {ent['item']} por {amt_k}00 dólares.", "Las primas están al corriente y los formularios iniciales están completos.", "Los indicadores base caen en la zona intermedia habitual."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"reclamo_alto_{amt_k}00_usd_aviso_tardio_sin_atestado"), ("context_balance", "factura_duplica_referencia_y_tercer_parte_en_18_meses")],
                [f"La persona solicitante ({ent['person']}) en {ent['city']} presentó el parte {code} por {amt_k}00 dólares sin atestado oficial.", "La factura duplica los valores de referencia y supone el tercer parte en dieciocho meses.", "Los indicios orientan fuertemente hacia peritaje de campo o rechazo."],
                [
                    pu("f_strict_1", "presupuesto_supera_referencia_regional_en_65_porc", "presupuesto_coincide_con_referencia_regional", "La comparativa muestra que el presupuesto supera los baremos regionales en sesenta y cinco por ciento.", "La comparativa confirma que el presupuesto coincide con los baremos regionales.", "stricter"),
                    pu("f_strict_2", "siniestro_comunicado_42_dias_tarde_sobre_clausula_14", "siniestro_comunicado_en_24_horas_en_plazo", "El siniestro se comunicó cuarenta y dos días después, fuera del plazo contractual de catorce días.", "El siniestro se comunicó puntualmente en veinticuatro horas dentro del plazo.", "stricter"),
                    pu("f_strict_3", "tercer_parte_similar_sobre_mismo_bien_en_dos_anios", "primer_parte_en_toda_la_vigencia", "El historial muestra que es el tercer parte similar sobre el mismo bien en dos años.", "El historial confirma que es el primer parte en toda la vigencia de la póliza.", "stricter"),
                    pu("f_lenient_1", "informe_municipal_independiente_confirma_causa_accidental", "sin_informe_independiente_de_terceros", "Un informe municipal oficial confirma de forma independiente la causa accidental y el alcance exacto.", "No consta ningún informe municipal ni pericial independiente en el expediente.", "lenient"),
                    pu("f_lenient_2", "taller_concertado_realizo_peritacion_fotografica_verificada", "taller_externo_envio_estimacion_breve", "Un taller concertado realizó una tasación digital verificada acorde con cada partida.", "Un taller externo remitió únicamente una estimación textual breve sin fotos.", "lenient"),
                ],
                (
                    pu("f_or_1", "poliza_anulada_por_impago_30_dias_antes_del_evento", "poliza_activa_con_primas_pagadas", "Facturación confirma que la póliza caducó por impago treinta días antes del suceso declarado.", "Facturación confirma póliza activa y al corriente de pago en la fecha del suceso.", "or_trigger"),
                    pu("f_or_2", "metadatos_fotos_prueban_danio_previo_a_poliza", "metadatos_fotos_confirman_fecha_posterior", "El análisis de metadatos probó que las fotos de daños se tomaron meses antes de contratar la póliza.", "La verificación de metadatos confirma que las fotos se tomaron justo tras el suceso.", "or_trigger"),
                ),
                ("policy_rule", "partes_sobre_15000_usd_sin_tasacion_independiente_exigen_perito"),
                "La norma exige inspección pericial cuando la reclamación supera quince mil dólares sin tasación independiente.",
                (
                    pu("f_and_1", "perdida_reclamada_28500_usd_sobre_umbral_15000", "perdida_reclamada_2400_usd_bajo_umbral_15000", "La pérdida reclamada asciende a veintiocho mil quinientos dólares, por encima del umbral de quince mil.", "La pérdida reclamada suma dos mil cuatrocientos dólares, muy por debajo del umbral de quince mil.", "and_condition"),
                    pu("f_and_2", "falta_tasacion_independiente_solo_calculo_propio", "informe_tasacion_independiente_adjunto", "No se aportó tasación independiente, únicamente un cálculo propio del asegurado.", "Se adjunta un informe completo de tasación independiente con fotografías.", "and_condition"),
                ),
                ("decoy_note", "portada_archivo_trimestral_de_siniestros"),
                "Una nota de archivo vincula el expediente al índice trimestral habitual de partes.",
            ),
            "de": (
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"police_{ent['item']}_schaden_{amt_k}00_usd_in_{ent['city']}"), ("context_balance", "police_aktiv_fotos_vorhanden_aber_kostenvoranschlag_ueber_schnitt")],
                [f"Versicherungsnehmer {ent['person']} in {ent['city']} meldete Schaden {code} unter {ent['item']} über {amt_k}00 Dollar.", "Der Vertrag ist aktiv und Fotos liegen vor, doch übersteigt der Kostenvoranschlag den regionalen Median.", "Die Sachbearbeitung wägt zwischen Teilregulierung mit Selbstbehalt und Gutachterprüfung ab."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"standardmeldung_{amt_k}00_usd_unter_{ent['item']}_in_{ent['city']}")],
                [f"Versicherte Person {ent['person']} in {ent['city']} reichte Meldung {code} unter {ent['item']} über {amt_k}00 Dollar ein.", "Die Beiträge sind pünktlich bezahlt und die Basisangaben liegen vollständig vor.", "Die Kennwerte liegen im üblichen mittleren Rahmen."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"hoher_schaden_{amt_k}00_usd_spaete_meldung_ohne_protokoll"), ("context_balance", "rechnung_doppelt_so_hoch_und_dritter_fall_in_18_monaten")],
                [f"Antragsteller {ent['person']} in {ent['city']} meldete Schaden {code} über {amt_k}00 Dollar ohne offizielles Protokoll.", "Die Rechnung liegt beim Doppelten der Richtwerte und bildet den dritten Schaden in achtzehn Monaten.", "Die Hinweise deuten klar auf Gutachterprüfung oder Ablehnung hin."],
                [
                    pu("f_strict_1", "kostenvoranschlag_65_prozent_ueber_regionalem_richtwert", "kostenvoranschlag_entspricht_regionalem_richtwert", "Der Preisvergleich zeigt eine Überschreitung der regionalen Richtwerte um fünfundsechzig Prozent.", "Der Preisvergleich bestätigt volle Übereinstimmung mit den regionalen Richtwerten.", "stricter"),
                    pu("f_strict_2", "meldung_42_tage_verspaetet_ueber_14_tage_frist", "meldung_binnen_24_stunden_fristgerecht", "Der Schaden wurde zweiundvierzig Tage zu spät und außerhalb der Vierzehntagefrist gemeldet.", "Der Schaden wurde fristgerecht innerhalb von vierundzwanzig Stunden gemeldet.", "stricter"),
                    pu("f_strict_3", "dritter_aehnlicher_schaden_am_selben_objekt_in_zwei_jahren", "erster_schadenfall_seit_vertragsbeginn", "Die Vertragsakte zeigt bereits den dritten ähnlichen Schaden am selben Objekt binnen zwei Jahren.", "Die Vertragsakte bestätigt den ersten Schadenfall über die gesamte Laufzeit.", "stricter"),
                    pu("f_lenient_1", "behoerdlicher_pruefbericht_bestaetigt_unfallursache_und_umfang", "kein_unabhaengiger_drittbericht_vorhanden", "Ein amtlicher Prüfbericht bestätigt unabhängig die unfallbedingte Ursache und den genauen Umfang.", "Dem Vorgang liegt kein unabhängiger behördlicher Prüfbericht bei.", "lenient"),
                    pu("f_lenient_2", "partnerwerkstatt_erstellte_gepruefte_fotobewertung", "fremdwerkstatt_reichte_nur_kurztext_ein", "Eine anerkannte Partnerwerkstatt fertigte eine geprüfte digitale Fotobewertung aller Posten an.", "Eine nicht angeschlossene Werkstatt übermittelte lediglich eine knappe Textschätzung.", "lenient"),
                ],
                (
                    pu("f_or_1", "police_30_tage_vor_ereignis_wegen_nichtzahlung_erloschen", "police_am_schadentag_aktiv_und_bezahlt", "Die Beitragsbuchhaltung bestätigt, dass die Police dreißig Tage vor dem Vorfall wegen Nichtzahlung erlosch.", "Die Beitragsbuchhaltung bestätigt eine am Schadentag aktive und bezahlte Police.", "or_trigger"),
                    pu("f_or_2", "fotometadaten_belegen_vorschaden_vor_vertragsbeginn", "fotometadaten_bestaetigen_aufnahme_nach_ereignis", "Die Metadatenprüfung bewies, dass die Schadenfotos Monate vor Vertragsbeginn aufgenommen wurden.", "Die Metadatenprüfung bestätigt die Aufnahme der Fotos unmittelbar nach dem Vorfall.", "or_trigger"),
                ),
                ("policy_rule", "schaeden_ueber_15000_usd_ohne_gutachten_erfordern_pruefer"),
                "Die Richtlinie verlangt eine Gutachterprüfung, sobald ein Schaden fünfzehntausend Dollar übersteigt und kein unabhängiges Gutachten vorliegt.",
                (
                    pu("f_and_1", "schadensumme_28500_usd_ueber_15000_grenze", "schadensumme_2400_usd_unter_15000_grenze", "Die geltend gemachte Schadensumme beträgt achtundzwanzigtausendfünfhundert Dollar über der Fünfzehntausend-Grenze.", "Die geltend gemachte Schadensumme beträgt zweitausendvierhundert Dollar deutlich unter der Grenze.", "and_condition"),
                    pu("f_and_2", "unabhaengiges_gutachten_fehlt_nur_eigenschaetzung", "zertifiziertes_unabhaengiges_gutachten_beigefuegt", "Ein unabhängiges Gutachten fehlt vollständig und es liegt nur eine eigene Schätzung vor.", "Ein vollständiges Gutachten eines anerkannten Sachverständigen mit Fotos liegt bei.", "and_condition"),
                ),
                ("decoy_note", "deckblatt_regulaeres_quartalsarchiv"),
                "Ein allgemeiner Archivvermerk ordnet den Fall dem regulären Quartalsverzeichnis zu.",
            ),
            "fr": (
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"contrat_{ent['item']}_sinistre_{amt_k}00_usd_a_{ent['city']}"), ("context_balance", "contrat_actif_photos_jointes_mais_devis_superieur_a_moyenne")],
                [f"Le compte assuré ({ent['person']}) à {ent['city']} a déclaré le sinistre {code} sur {ent['item']} pour {amt_k}00 dollars.", "La garantie est active et des photos sont jointes, mais le devis dépasse la médiane régionale.", "La gestion arbitre entre règlement avec franchise et mission d'expertise."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"declaration_standard_{amt_k}00_usd_sur_{ent['item']}_a_{ent['city']}")],
                [f"Le compte assuré ({ent['person']}) à {ent['city']} a déposé la déclaration {code} sur {ent['item']} pour {amt_k}00 dollars.", "Les cotisations sont à jour et les pièces de base sont réunies.", "Les paramètres initiaux se situent dans la moyenne habituelle."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"sinistre_eleve_{amt_k}00_usd_declaration_tardive_sans_constat"), ("context_balance", "facture_double_du_bareme_et_troisieme_sinistre_en_18_mois")],
                [f"La personne déclarante ({ent['person']}) à {ent['city']} a soumis le sinistre {code} de {amt_k}00 dollars sans constat officiel.", "La facture atteint le double du barème régional et marque le troisième dossier en dix-huit mois.", "Les éléments orientent nettement vers une enquête d'expert ou un refus."],
                [
                    pu("f_strict_1", "devis_depasse_bareme_regional_de_65_pourc", "devis_conforme_au_bareme_regional", "La comparaison montre un devis supérieur de soixante-cinq pour cent aux barèmes régionaux agréés.", "La comparaison confirme une parfaite conformité du devis aux barèmes régionaux.", "stricter"),
                    pu("f_strict_2", "sinistre_declare_42_jours_tard_hors_delai_14_jours", "sinistre_declare_en_24_heures_dans_delai", "La déclaration est intervenue quarante-deux jours après les faits, hors clause des quatorze jours.", "La déclaration a été déposée dans les vingt-quatre heures conformément au contrat.", "stricter"),
                    pu("f_strict_3", "troisieme_sinistre_analogue_sur_meme_bien_en_deux_ans", "premier_sinistre_sur_toute_la_duree", "L'historique relève le troisième sinistre analogue sur le même bien en deux ans.", "L'historique confirme le tout premier sinistre depuis la souscription du contrat.", "stricter"),
                    pu("f_lenient_1", "rapport_municipal_independant_confirme_cause_accidentelle", "aucun_rapport_tiers_independant_joint", "Un rapport municipal officiel confirme indépendamment l'origine accidentelle et l'ampleur exacte.", "Aucun rapport municipal ou indépendant tiers n'accompagne le dossier.", "lenient"),
                    pu("f_lenient_2", "atelier_agree_a_realise_expertise_photo_verifiee", "atelier_non_agree_a_fourni_simple_note", "Un atelier agréé par l'assureur a établi un chiffrage photo vérifié ligne par ligne.", "Un atelier hors réseau n'a remis qu'une brève estimation textuelle sans photos.", "lenient"),
                ],
                (
                    pu("f_or_1", "contrat_resilie_pour_impaye_30_jours_avant_sinistre", "contrat_actif_cotisations_reglees_a_jour", "La comptabilité confirme la résiliation du contrat pour impayé trente jours avant la date déclarée.", "La comptabilité confirme un contrat actif et intégralement réglé à la date des faits.", "or_trigger"),
                    pu("f_or_2", "metadonnees_photos_prouvent_dommage_anterieur_contrat", "metadonnees_photos_confirment_date_posterieure", "L'analyse des métadonnées prouve que les clichés ont été pris plusieurs mois avant la souscription.", "La vérification des métadonnées confirme des clichés pris juste après le sinistre.", "or_trigger"),
                ),
                ("policy_rule", "sinistres_sur_15000_usd_sans_expertise_independante_exigent_expert"),
                "La règle impose une enquête d'expert dès que la réclamation dépasse quinze mille dollars sans expertise indépendante.",
                (
                    pu("f_and_1", "montant_reclame_28500_usd_au_dessus_seuil_15000", "montant_reclame_2400_usd_sous_seuil_15000", "Le préjudice déclaré atteint vingt-huit mille cinq cents dollars, bien au-dessus du seuil de quinze mille.", "Le préjudice déclaré s'élève à deux mille quatre cents dollars, bien sous le seuil de quinze mille.", "and_condition"),
                    pu("f_and_2", "expertise_independante_absente_estimation_personnelle", "rapport_expertise_independante_certifie_joint", "Aucune expertise indépendante n'a été transmise, seule une estimation personnelle figure au dossier.", "Un rapport complet d'expertise indépendante certifiée avec photos est joint.", "and_condition"),
                ),
                ("decoy_note", "fiche_couverture_archive_trimestrielle"),
                "Une note courante rattache le dossier au répertoire trimestriel ordinaire.",
            ),
            "zh": (
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"保单{ent['item']}索赔{amt_k}00美元位于{ent['city']}"), ("context_balance", "保单有效且附有照片但维修报价高于地区中位数")],
                [f"位于{ent['city']}的投保人{ent['person']}针对{ent['item']}提交了金额{amt_k}00美元的理赔单{code}。", "保单处于有效状态并附带现场照片，但维修报价明显高于当地参考中位数。", "理赔专员正在权衡扣除免赔额赔付还是指派查勘理算员核查。"],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"标准理赔{amt_k}00美元保单{ent['item']}位于{ent['city']}")],
                [f"位于{ent['city']}的投保人{ent['person']}按{ent['item']}提交了{amt_k}00美元的常规理赔申请{code}。", "保费按期缴清且基础理赔申请表填写完整规范。", "基础理赔指标处于常规理算标准的中位区间。"],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"大额索赔{amt_k}00美元延迟报案且缺少事故证明"), ("context_balance", "维修账单达地区均价两倍且十八个月内第三次索赔")],
                [f"位于{ent['city']}的申请人{ent['person']}在未提供官方事故编号的情况下提交了{amt_k}00美元理赔单{code}。", "维修报价高达地区基准两倍，且为过去十八个月内第三次理赔。", "基础迹象强烈倾向指派查勘核查或依约拒赔。"],
                [
                    pu("f_strict_1", "维修报价超出地区认证基准百分之六十五", "维修报价与地区认证基准高度一致", "造价核对显示所提交的维修报价超出当地认证行业基准百分之六十五。", "造价核对确认所提交的维修报价与当地认证行业基准高度一致。", "stricter"),
                    pu("f_strict_2", "出险四十二天后才报案超出十四天条款", "出险二十四小时内按时完成报案", "本次报案发生在出险四十二天之后，明显超出合同约定的十四天通知期。", "本次报案在出险后二十四小时内及时提交，完全符合通知条款。", "stricter"),
                    pu("f_strict_3", "两年内同一标的第三次同类受损索赔", "保单生效以来首次提交理赔申请", "承保历史显示这是两年内针对同一投保标的提交的第三次同类受损理赔。", "承保历史证实这是该保单整个有效期内的首次理赔申报。", "stricter"),
                    pu("f_lenient_1", "独立市政勘察报告证实意外原因及损失范围", "未附带任何独立第三方勘察报告", "官方市政勘察报告独立证实了本次事故的意外成因与确切损失范围。", "申报材料中未附带任何独立市政或第三方机构出具的勘察报告。", "lenient"),
                    pu("f_lenient_2", "合作定损网点已完成逐项核验照片评估", "非合作门店仅提交简短文字估价", "保险公司认证的合作定损网点已完成逐项核验的数字化照片定损评估。", "一家非合作维修门店仅提供了一份缺少照片的简短文字估价单。", "lenient"),
                ],
                (
                    pu("f_or_1", "保单因欠费已于出险三十天前自动失效", "出险当日保单有效且保费已全额缴清", "收费系统证实该保单因逾期未缴费已于所称出险日期三十天前正式失效。", "收费系统证实出险当日该保单完全有效且保费已足额按期缴清。", "or_trigger"),
                    pu("f_or_2", "照片元数据证实损伤早于保单生效数月", "照片元数据证实拍摄于出险之后", "图像元数据鉴证表明所提交的受损照片实际拍摄于保单起保数月之前。", "元数据核验确认所有受损照片均拍摄于事故发生之后。", "or_trigger"),
                ),
                ("policy_rule", "索赔超一万五千美元且缺少独立评估必须指派理算核查"),
                "理赔规则要求凡索赔金额超过一万五千美元且缺少独立评估报告的案件必须指派查勘理算员核查。",
                (
                    pu("f_and_1", "申报损失总额二万八千五百美元超出门槛", "申报损失总额二千四百美元低于门槛", "本次申报损失总额高达二万八千五百美元，远超一万五千美元核查门槛。", "本次申报损失总额为二千四百美元，远低于一万五千美元核查门槛。", "and_condition"),
                    pu("f_and_2", "缺少独立评估报告仅提交手写自估清单", "已附持证独立评估机构完整报告", "申请中未上传任何独立评估报告，仅有一份申请人手写估算清单。", "申请已附带持证独立评估机构出具的完整逐项照片定损报告。", "and_condition"),
                ),
                ("decoy_note", "季度常规理赔档案封面抄件"),
                "常规归档备注显示该案件属于本季度标准理赔登记目录。",
            ),
        }[lang]
        return _unpack_spec(spec)

    if domain == "clinical_triage":
        # Strictly administrative appointment routing (NOT medical diagnosis!)
        spec = {
            "en": (
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"administrative_intake_for_{ent['org']}_in_{ent['city']}_wait_{days}_hours"), ("context_balance", "caller_requests_early_slot_while_standard_portal_has_openings_in_3_days")],
                [f"Caller {ent['person']} contacted administrative intake {ent['org']} in {ent['city']} under reference {code}.", "The caller asks for an earlier scheduling option while routine portal slots open in three days.", "Intake coordinators must decide between a nurse callback and the same-day scheduling desk."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"routine_scheduling_message_at_{ent['org']}_in_{ent['city']}")],
                [f"Caller {ent['person']} submitted routine scheduling request {code} to {ent['org']} in {ent['city']}.", "Member registration details are verified and clinic preference is recorded.", "Baseline intake metadata sits in the standard administrative queue."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"priority_administrative_referral_with_missed_follow_up_at_{ent['org']}"), ("context_balance", "post_discharge_window_closing_and_primary_line_unanswered")],
                [f"Intake record {code} for {ent['person']} at {ent['org']} flags a closing post-discharge administrative window.", "Two earlier routine booking attempts went unfilled and the caller requests immediate assistance.", "Administrative markers point strongly toward the same-day desk or urgent dispatch."],
                [
                    pu("f_strict_1", "clinic_discharge_letter_specifies_24_hour_follow_up_slot", "routine_annual_administrative_renewal_visit", "The attached hospital discharge sheet specifies an administrative follow-up check-in within twenty-four hours.", "The request asks for a routine annual administrative renewal appointment.", "stricter"),
                    pu("f_strict_2", "prior_authorized_referral_expires_tomorrow_afternoon", "open_ended_referral_valid_for_six_months", "Insurance coordination notes indicate the approved specialist referral expires tomorrow afternoon.", "Insurance coordination notes confirm an open referral valid for six months.", "stricter"),
                    pu("f_strict_3", "caller_reports_new_post_procedure_concern_needing_same_day_desk", "caller_asking_about_parking_and_paperwork_copy", "The intake note records a new post-procedure scheduling request flagged for same-day desk review.", "The intake note simply asks for a printed copy of prior clinic paperwork.", "stricter"),
                    pu("f_lenient_1", "caller_confirmed_flexible_dates_anytime_over_next_month", "caller_unable_to_wait_beyond_today", "The caller explicitly noted flexible availability for any standard date over the next four weeks.", "The caller stated they cannot wait beyond today for scheduling.", "lenient"),
                    pu("f_lenient_2", "automated_portal_already_matched_preferred_morning_slot", "portal_calendar_shows_zero_openings_this_week", "The scheduling portal already holds an open preferred morning slot ready for direct self-booking.", "The scheduling portal currently shows zero available openings this week.", "lenient"),
                ],
                (
                    pu("f_or_1", "intake_flagged_red_button_urgent_dispatch_protocol", "standard_non_urgent_scheduling_flag", "The intake questionnaire triggered the mandatory urgent dispatch desk transfer protocol.", "The intake questionnaire shows standard non-urgent administrative scheduling flags.", "or_trigger"),
                    pu("f_or_2", "attending_office_requested_immediate_urgent_line_handoff", "no_provider_escalation_note_on_file", "The referring office placed a direct administrative directive requesting immediate urgent dispatch handoff.", "No provider escalation directive appears on the intake record.", "or_trigger"),
                ),
                ("policy_rule", "post_surgery_check_in_with_no_online_slot_routes_to_same_day_desk"),
                "Scheduling policy routes any post-procedure check-in directly to the same-day desk whenever online portal slots are unavailable.",
                (
                    pu("f_and_1", "visit_type_48h_post_procedure_administrative_check_in", "visit_type_general_records_update_appointment", "The appointment category is a mandatory forty-eight-hour post-procedure administrative check-in.", "The appointment category is a routine general records update.", "and_condition"),
                    pu("f_and_2", "online_booking_calendar_completely_full_for_7_days", "online_booking_calendar_open_tomorrow_morning", "The self-service online booking calendar is completely full for the next seven days.", "The self-service online booking calendar has multiple openings tomorrow morning.", "and_condition"),
                ),
                ("decoy_note", "standard_reception_shift_log_marker"),
                "A standard reception log entry simply tags this message to the regular daytime intake ledger.",
            ),
            "ru": (
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"запись_в_регистратуру_{ent['org']}_в_{ent['city']}_ожидание_{days}_часов"), ("context_balance", "обратившийся_просит_более_раннее_окно_при_свободных_слотах_через_3_дня")],
                [f"Обращение {code} (заявитель — {ent['person']}) поступило в административную регистратуру «{ent['org']}» в городе {ent['city']}.", "Обратившийся просит более раннюю дату записи, тогда как на портале свободные окна открыты через три дня.", "Координаторы выбирают между плановым звонком медсестры и стойкой записи на сегодня."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"обычная_заявка_на_запись_в_{ent['org']}_в_{ent['city']}")],
                [f"Обращение {code} (заявитель — {ent['person']}) поступило в плановую очередь регистратуры «{ent['org']}» в городе {ent['city']}.", "Регистрационные данные проверены, предпочтительное отделение указано.", "Стартовые административные метки соответствуют обычному режиму."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"приоритетное_направление_и_закрывающееся_окно_в_{ent['org']}"), ("context_balance", "срок_после_выписки_истекает_предыдущие_попытки_записи_не_удались")],
                [f"Карточка маршрутизации {code} (пациент — {ent['person']}, регистратура «{ent['org']}») отмечает истекающее окно записи после выписки.", "Две прежние попытки онлайн-записи не дали слота, и требуется оперативная маршрутизация.", "Административные признаки склоняют к стойке записи на сегодня или срочной линии."],
                [
                    pu("f_strict_1", "выписной_лист_указывает_контрольную_явку_в_течение_24_часов", "плановый_ежегодный_административный_визит", "Приложенный выписной лист предписывает административную контрольную запись в течение двадцати четырёх часов.", "Запрос касается обычной ежегодной плановой записи без ограничений по сроку.", "stricter"),
                    pu("f_strict_2", "согласованное_направление_истекает_завтра_днём", "направление_действует_шесть_месяцев", "Координация страхования отмечает, что срок согласованного направления истекает завтра днём.", "Координация страхования подтверждает действие направления в течение шести месяцев.", "stricter"),
                    pu("f_strict_3", "новая_заявка_после_процедуры_требует_стойки_на_сегодня", "запрос_копии_бумажной_справки_архива", "В анкете отмечено обращение после недавней процедуры с пометкой проверки на стойке записи на сегодня.", "В анкете указана обычная просьба подготовить бумажную копию архивной справки.", "stricter"),
                    pu("f_lenient_1", "указаны_гибкие_даты_в_любой_день_ближайшего_месяца", "нет_возможности_ждать_позже_сегодняшнего_дня", "Обратившийся прямо указал гибкий график и готовность записаться на любую дату в течение месяца.", "Обратившийся указал невозможность ожидать запись позже сегодняшнего дня.", "lenient"),
                    pu("f_lenient_2", "портал_уже_подобрал_свободное_утреннее_окно", "на_портале_нет_свободных_окон_всю_неделю", "Онлайн-портал уже предлагает свободное утреннее окно, готовое для самостоятельного подтверждения.", "Онлайн-портал не показывает ни одного свободного окна на ближайшую неделю.", "lenient"),
                ],
                (
                    pu("f_or_1", "анкета_активировала_обязательный_протокол_срочной_линии", "обычная_неэкстренная_метка_записи", "Административная анкета активировала обязательный перевод на срочную диспетчерскую линию.", "Административная анкета содержит стандартную плановую отметку маршрутизации.", "or_trigger"),
                    pu("f_or_2", "направляющий_кабинет_потребовал_немедленного_срочного_перевода", "указаний_на_срочный_перевод_от_кабинета_нет", "Направляющий кабинет передал прямое административное указание о немедленном переводе на срочную линию.", "От направляющего кабинета не поступало указаний о срочном переводе.", "or_trigger"),
                ),
                ("policy_rule", "контроль_после_процедуры_при_занятом_портале_идёт_на_стойку_сегодня"),
                "Правила маршрутизации направляют контроль после процедуры на стойку записи на сегодня при отсутствии свободных слотов на портале.",
                (
                    pu("f_and_1", "тип_визита_обязательный_контроль_через_48_часов", "тип_визита_обычное_обновление_карточки", "Категория обращения — обязательная контрольная запись в течение сорока восьми часов после процедуры.", "Категория обращения — обычное плановое обновление контактных данных карточки.", "and_condition"),
                    pu("f_and_2", "онлайн_календарь_полностью_занят_на_7_дней", "онлайн_календарь_открыт_на_завтра_утром", "Календарь самостоятельной онлайн-записи полностью занят на ближайшие семь дней.", "В календаре самостоятельной онлайн-записи есть свободные окна на завтрашнее утро.", "and_condition"),
                ),
                ("decoy_note", "метка_дневного_журнала_регистратуры"),
                "Обычная отметка регистратуры относит запись к стандартному дневному журналу смены.",
            ),
            "es": (
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"admision_administrativa_en_{ent['org']}_en_{ent['city']}"), ("context_balance", "pide_cita_mas_pronta_mientras_portal_tiene_huecos_en_3_dias")],
                [f"La persona {ent['person']} contactó con la mesa de admisión {ent['org']} en {ent['city']} bajo el código {code}.", "Solicita una franja más temprana mientras el portal en línea ofrece citas en tres días.", "Admisión evalúa entre llamada administrativa de enfermería y mostrador del mismo día."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"mensaje_cita_rutinaria_en_{ent['org']}_en_{ent['city']}")],
                [f"La persona {ent['person']} envió la solicitud rutinaria {code} a {ent['org']} en {ent['city']}.", "Los datos de registro están verificados y la sede preferida figura anotada.", "Los metadatos de admisión corresponden a la cola ordinaria."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"derivacion_prioritaria_con_plazo_cerrando_en_{ent['org']}"), ("context_balance", "ventana_tras_alta_por_vencer_y_sin_hueco_en_portal")],
                [f"El registro {code} para {ent['person']} en {ent['org']} señala el cierre del plazo administrativo tras alta.", "Dos intentos anteriores en el portal quedaron sin hueco y pide asistencia pronta.", "Los indicadores orientan hacia el mostrador del mismo día o despacho urgente."],
                [
                    pu("f_strict_1", "hoja_alta_indica_cita_administrativa_en_24_horas", "solicitud_de_renovacion_anual_rutinaria", "La hoja administrativa de alta indica una cita de seguimiento en veinticuatro horas.", "El mensaje solicita una cita anual rutinaria sin plazo ajustado.", "stricter"),
                    pu("f_strict_2", "autorizacion_derivacion_caduca_manana_por_la_tarde", "derivacion_abierta_valida_seis_meses", "La coordinación administrativa señala que la derivación autorizada caduca mañana por la tarde.", "La coordinación confirma una derivación abierta válida durante seis meses.", "stricter"),
                    pu("f_strict_3", "aviso_posprocedimiento_marcado_para_mostrador_mismo_dia", "consulta_sobre_copia_de_formulario_previo", "La nota de admisión registra un seguimiento posprocedimiento señalado para el mostrador del mismo día.", "La nota únicamente solicita una copia impresa de un formulario anterior.", "stricter"),
                    pu("f_lenient_1", "disponibilidad_flexible_durante_todo_el_mes", "sin_posibilidad_de_esperar_tras_hoy", "La persona confirmó disponibilidad flexible para cualquier fecha estándar durante el próximo mes.", "La persona indicó que no puede esperar más allá de hoy.", "lenient"),
                    pu("f_lenient_2", "portal_ya_ofrece_hueco_matinal_disponible", "calendario_portal_completo_toda_la_semana", "El portal en línea ya muestra un hueco matinal preferido listo para reserva directa.", "El calendario en línea no dispone de huecos libres durante toda la semana.", "lenient"),
                ],
                (
                    pu("f_or_1", "cuestionario_activo_protocolo_despacho_urgente", "marca_administrativa_ordinaria_no_urgente", "El cuestionario de admisión activó la transferencia obligatoria al despacho urgente.", "El cuestionario muestra marcas administrativas ordinarias sin prioridad.", "or_trigger"),
                    pu("f_or_2", "consulta_remitente_solicito_pase_inmediato_urgente", "sin_directiva_de_escalado_de_consulta", "La oficina remitente emitió una directiva directa pidiendo transferencia inmediata al despacho urgente.", "No existe directiva de escalado por parte de la oficina remitente.", "or_trigger"),
                ),
                ("policy_rule", "control_posprocedimiento_sin_hueco_online_va_a_mostrador_mismo_dia"),
                "La norma deriva cualquier control posprocedimiento al mostrador del mismo día cuando el portal en línea no tiene citas.",
                (
                    pu("f_and_1", "categoria_control_obligatorio_48h_posprocedimiento", "categoria_actualizacion_rutinaria_de_datos", "La categoría de cita corresponde a un control administrativo obligatorio a cuarenta y ocho horas.", "La categoría corresponde a una actualización rutinaria de datos de ficha.", "and_condition"),
                    pu("f_and_2", "calendario_online_completo_durante_7_dias", "calendario_online_con_citas_manana", "El calendario de autocita en línea está totalmente ocupado los próximos siete días.", "El calendario de autocita en línea ofrece varios huecos mañana por la mañana.", "and_condition"),
                ),
                ("decoy_note", "marca_registro_diurno_de_recepcion"),
                "Una anotación habitual de recepción asocia el mensaje al libro diurno estándar.",
            ),
            "de": (
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"terminanfrage_bei_{ent['org']}_in_{ent['city']}"), ("context_balance", "frueherer_termin_gewuenscht_portal_bietet_plaetze_in_3_tagen")],
                [f"Anrufer {ent['person']} wandte sich unter Kennung {code} an die Terminannahme {ent['org']} in {ent['city']}.", "Gewünscht wird ein früherer Termin, während im Selbstbuchungsportal Plätze in drei Tagen frei sind.", "Die Aufnahme wägt zwischen Rückruf binnen vierundzwanzig Stunden und Tagesvergabe ab."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"regulaere_terminnachricht_bei_{ent['org']}_in_{ent['city']}")],
                [f"Person {ent['person']} übermittelte die reguläre Terminanfrage {code} an {ent['org']} in {ent['city']}.", "Die Stammdaten sind bestätigt und der Wunschstandort ist hinterlegt.", "Die Ausgangsdaten liegen in der üblichen Verwaltungsqueue."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"vorrangige_ueberweisung_mit_ablaufender_frist_bei_{ent['org']}"), ("context_balance", "nachsorgefenster_schliesst_und_portal_ohne_termin")],
                [f"Aufnahmeeintrag {code} für {ent['person']} bei {ent['org']} meldet ein ablaufendes Verwaltungsfenster nach Entlassung.", "Zwei vorherige Online-Buchungsversuche blieben erfolglos und rasche Steuerung wird erbeten.", "Die Merkmale weisen deutlich auf Tagesvergabe oder dringende Leitstelle hin."],
                [
                    pu("f_strict_1", "entlassungsschein_verlangt_kontrolltermin_binnen_24_stunden", "regulaerer_jahres_verwaltungstermin", "Der beigefügte Entlassungsschein nennt eine administrative Nachkontrolle binnen vierundzwanzig Stunden.", "Die Anfrage betrifft einen regulären jährlichen Verwaltungstermin ohne Fristdruck.", "stricter"),
                    pu("f_strict_2", "genehmigte_ueberweisung_laeuft_morgen_nachmittag_ab", "ueberweisung_sechs_monate_gueltig", "Die Kostenkoordination vermerkt, dass die genehmigte Überweisung morgen Nachmittag abläuft.", "Die Kostenkoordination bestätigt eine sechs Monate gültige Überweisung.", "stricter"),
                    pu("f_strict_3", "rueckfrage_nach_eingriff_fuer_tagesvergabe_vorgemerkt", "anfrage_nach_kopie_alter_unterlagen", "Der Eintrag vermerkt eine Terminanfrage nach jüngstem Eingriff für die Tagesvergabe.", "Der Eintrag bittet lediglich um eine Kopie früherer Verwaltungsunterlagen.", "stricter"),
                    pu("f_lenient_1", "zeitlich_flexibel_im_gesamten_kommenden_monat", "kann_nicht_ueber_heute_hinaus_warten", "Es wurde ausdrücklich volle zeitliche Flexibilität für den gesamten nächsten Monat angegeben.", "Es wurde angegeben, nicht über den heutigen Tag hinaus warten zu können.", "lenient"),
                    pu("f_lenient_2", "online_portal_haelt_passenden_vormittagstermin_frei", "online_kalender_ganze_woche_belegt", "Das Selbstbuchungsportal hält bereits einen passenden Vormittagstermin zur Sofortbuchung bereit.", "Der Online-Kalender zeigt für die gesamte Woche keine freien Plätze.", "lenient"),
                ],
                (
                    pu("f_or_1", "aufnahmebogen_loeste_pflichtuebergabe_dringende_leitstelle_aus", "regulaere_nicht_dringende_terminkennung", "Der Aufnahmebogen löste die verbindliche Übergabe an die dringende Aufnahmeleitstelle aus.", "Der Aufnahmebogen zeigt eine reguläre nicht dringende Terminkennung.", "or_trigger"),
                    pu("f_or_2", "ueberweisende_stelle_bat_um_sofortige_dringende_weiterleitung", "kein_eskalationsvermerk_der_ueberweisenden_stelle", "Die überweisende Stelle erteilte die direkte Anweisung zur sofortigen dringenden Weiterleitung.", "Von der überweisenden Stelle liegt kein Eskalationsvermerk vor.", "or_trigger"),
                ),
                ("policy_rule", "nachkontrolle_ohne_online_platz_geht_an_tagesvergabe"),
                "Die Vergaberichtlinie leitet jede Nachkontrolle an die Tagesvergabe weiter, sobald das Online-Portal ausgebucht ist.",
                (
                    pu("f_and_1", "terminart_verbindliche_48h_nachkontrolle", "terminart_allgemeine_stammdaten_aktualisierung", "Die Terminart ist eine verbindliche administrative Achtundvierzig-Stunden-Nachkontrolle.", "Die Terminart ist eine einfache allgemeine Aktualisierung der Stammdaten.", "and_condition"),
                    pu("f_and_2", "online_kalender_fuer_7_tage_vollstaendig_ausgebucht", "online_kalender_morgen_frueh_frei", "Der Online-Selbstbuchungskalender ist für die nächsten sieben Tage restlos ausgebucht.", "Der Online-Selbstbuchungskalender bietet morgen früh mehrere freie Plätze.", "and_condition"),
                ),
                ("decoy_note", "tagesprotokoll_vermerk_des_empfangs"),
                "Ein gewöhnlicher Empfangsvermerk ordnet den Eintrag dem regulären Tagesbuch zu.",
            ),
            "fr": (
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"demande_accueil_a_{ent['org']}_a_{ent['city']}"), ("context_balance", "souhaite_creneau_rapide_alors_que_portail_propose_sous_3_jours")],
                [f"L'appelant {ent['person']} a contacté l'accueil administratif {ent['org']} à {ent['city']} sous le code {code}.", "Un créneau plus rapproché est demandé tandis que le portail en ligne ouvre des places dans trois jours.", "L'accueil arbitre entre un rappel infirmier sous vingt-quatre heures et le guichet du jour même."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"demande_rendez_vous_standard_a_{ent['org']}_a_{ent['city']}")],
                [f"La personne {ent['person']} a transmis la demande courante {code} à {ent['org']} à {ent['city']}.", "Les coordonnées d'inscription sont vérifiées et le site préféré est enregistré.", "Les informations d'accueil relèvent de la file administrative ordinaire."],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"orientation_prioritaire_delai_sortie_proche_a_{ent['org']}"), ("context_balance", "fenetre_suivi_se_referme_et_aucun_creneau_en_ligne")],
                [f"La fiche {code} pour {ent['person']} à {ent['org']} signale la clôture proche du délai administratif post-sortie.", "Deux tentatives en ligne n'ont donné aucune disponibilité et une prise en charge rapide est demandée.", "Les repères orientent fortement vers le guichet du jour même ou la régulation urgente."],
                [
                    pu("f_strict_1", "fiche_sortie_prescrit_point_administratif_sous_24_heures", "visite_annuelle_administrative_courante", "La fiche de sortie jointe prescrit un rendez-vous administratif de suivi dans les vingt-quatre heures.", "La demande porte sur un simple rendez-vous annuel administratif sans délai serré.", "stricter"),
                    pu("f_strict_2", "orientation_approuvee_expire_demain_apres_midi", "orientation_valable_pendant_six_mois", "La coordination signale que l'orientation approuvée expire demain après-midi.", "La coordination confirme une orientation ouverte valable six mois.", "stricter"),
                    pu("f_strict_3", "suivi_post_acte_signale_pour_guichet_jour_meme", "demande_copie_papier_dossier_ancien", "La fiche indique une demande de suivi post-acte signalée pour le guichet du jour même.", "La fiche demande simplement une copie papier d'un ancien formulaire.", "stricter"),
                    pu("f_lenient_1", "disponibilite_souple_tout_le_mois_prochain", "impossible_d_attendre_au_dela_d_aujourd_hui", "L'appelant indique une disponibilité souple sur n'importe quelle date du mois prochain.", "L'appelant précise ne pas pouvoir attendre au-delà d'aujourd'hui.", "lenient"),
                    pu("f_lenient_2", "portail_propose_deja_un_creneau_matinal_libre", "calendrier_portail_complet_toute_la_semaine", "Le portail en ligne affiche déjà un créneau matinal libre prêt à confirmer directement.", "Le calendrier en ligne n'affiche aucune place disponible cette semaine.", "lenient"),
                ],
                (
                    pu("f_or_1", "questionnaire_declenche_transfert_obligatoire_regulation_urgente", "balise_administrative_ordinaire_non_urgente", "Le questionnaire d'accueil a déclenché le transfert obligatoire vers la régulation urgente.", "Le questionnaire affiche uniquement des repères administratifs ordinaires.", "or_trigger"),
                    pu("f_or_2", "bureau_orienteur_demande_transfert_urgent_immediat", "aucune_consigne_escalade_du_bureau", "Le bureau orienteur a émis une directive demandant un transfert immédiat vers la ligne urgente.", "Aucune directive d'escalade ne provient du bureau orienteur.", "or_trigger"),
                ),
                ("policy_rule", "suivi_post_acte_sans_creneau_en_ligne_va_au_guichet_du_jour"),
                "La règle oriente tout contrôle administratif post-acte vers le guichet du jour même lorsque le portail en ligne est complet.",
                (
                    pu("f_and_1", "categorie_controle_obligatoire_48h_post_acte", "categorie_mise_a_jour_courante_coordonnees", "La catégorie de visite est un contrôle administratif obligatoire à quarante-huit heures.", "La catégorie de visite est une simple mise à jour courante de coordonnées.", "and_condition"),
                    pu("f_and_2", "calendrier_en_ligne_complet_pour_7_jours", "calendrier_en_ligne_libre_demain_matin", "Le calendrier de réservation en ligne est totalement complet pour les sept prochains jours.", "Le calendrier de réservation en ligne offre plusieurs créneaux demain matin.", "and_condition"),
                ),
                ("decoy_note", "repere_journal_diurne_du_guichet"),
                "Une mention courante du guichet associe l'entrée au registre journalier standard.",
            ),
            "zh": (
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"位于{ent['city']}的{ent['org']}导诊预约登记"), ("context_balance", "来电希望提前安排而线上自助门户三天后有号")],
                [f"来电人{ent['person']}联系了位于{ent['city']}的{ent['org']}行政预约台，登记编号{code}。", "对方希望争取更早的预约时段，目前在线自助门户最早在三天后开放常规号源。", "导诊人员需要在二十四小时护士回访与当日预约受理台之间作出分流决定。"],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"位于{ent['city']}的{ent['org']}常规预约登记")],
                [f"来电人{ent['person']}向{ent['city']}{ent['org']}提交了常规预约登记{code}。", "个人建档信息已核验无误并备注了意向服务网点。", "基础登记参数处于常规行政受理队列区间。"],
                [("case_ref", code), ("subject", ent["person"]), ("base_profile", f"{ent['org']}优先转诊预约窗口即将截止"), ("context_balance", "出院随访时限临近且线上多次未能约到号源")],
                [f"{ent['org']}为{ent['person']}建立的登记单{code}标示出院后行政复诊预约窗口即将关闭。", "此前两次在线自助预约均无余号，来电请求尽快协调人工通道。", "行政分流指标明显指向当日受理台或紧急调度专线。"],
                [
                    pu("f_strict_1", "出院行政通知单注明二十四小时内复核登记", "常规年度行政续档预约", "附带的出院行政通知单明确写明需在二十四小时内完成复核登记安排。", "该请求仅为无紧迫期限的常规年度行政续档预约。", "stricter"),
                    pu("f_strict_2", "获批转诊单有效期将于明日下午截止", "开放式转诊单有效期长达六个月", "统筹协调记录显示已获批的专科转诊预约单将于明日下午失效。", "统筹协调记录确认转诊单有效期长达六个月时间充裕。", "stricter"),
                    pu("f_strict_3", "操作后新登记事项已标记当日受理台复核", "仅咨询打印历史纸质回执复印件", "登记备注记录了一项操作后预约事项并标记需当日预约台跟进。", "登记备注仅询问如何打印一份过往常规纸质回执复印件。", "stricter"),
                    pu("f_lenient_1", "明确表示未来一个月内任意常规日期均可", "表示无法等待超过今天", "来电人明确说明时间完全灵活，未来四周内任意常规日期均可接受。", "来电人明确表示无法将预约顺延至今天之后。", "lenient"),
                    pu("f_lenient_2", "自助门户已匹配到可立即确认的上午空档", "自助门户未来一周号源全部约满", "线上预约门户已匹配到明天上午的空闲时段，可直接在线自助确认。", "线上预约门户未来一周内均显示无任何空闲可约时段。", "lenient"),
                ],
                (
                    pu("f_or_1", "导诊问卷触发强制转接紧急调度专线规则", "标准非紧急常规预约标记", "行政导诊问卷已触发必须立即转接紧急调度专线的强制分流规则。", "行政导诊问卷仅显示标准非紧急的常规预约标记。", "or_trigger"),
                    pu("f_or_2", "转介科室直接下达立即转接紧急专线的指令", "档案中无转介科室升级指令", "转介科室通过行政渠道下达直接指令，要求立即切换至紧急调度专线。", "档案中没有任何来自转介科室的升级调度指令。", "or_trigger"),
                ),
                ("policy_rule", "操作后四十八小时复核且线上无号时分流至当日预约台"),
                "排班分流规则规定，凡操作后四十八小时行政复核且在线门户已约满时，须直接分流至当日预约受理台。",
                (
                    pu("f_and_1", "预约类别为强制四十八小时操作后行政复核", "预约类别为常规档案联系方式更新", "本次预约属于必须安排的四十八小时操作后行政复核类别。", "本次预约属于普通的常规档案联系方式更新类别。", "and_condition"),
                    pu("f_and_2", "线上自助预约日历未来七天已全部约满", "线上自助预约日历明日上午余号充足", "线上自助预约日历未来七天内已全部排满无空余时段。", "线上自助预约日历明日上午有多个空闲时段可供自助选择。", "and_condition"),
                ),
                ("decoy_note", "前台日间常规值班登记标签"),
                "前台值班常规标签仅将该条信息归类至当日普通登记台账。",
            ),
        }[lang]
        return _unpack_spec(spec)

    # procurement_approval
    spec = {
        "en": (
            [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"requisition_{amt_k}k_usd_for_{ent['item']}_requested_by_{ent['person']}"), ("context_balance", "technical_specs_verified_but_only_two_vendor_bids_collected")],
            [f"Requisition {code} submitted by {ent['person']} for {ent['org']} covers {ent['item']} totaling {amt_k} thousand dollars.", "Technical specifications match approved standards, though only two competing bids were collected instead of three.", "Purchasing officers balance staged tranche approval against finance review board escalation."],
            [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"standard_requisition_{amt_k}k_usd_for_{ent['item']}")],
            [f"Requisition {code} from {ent['person']} at {ent['org']} requests {ent['item']} for {amt_k} thousand dollars.", "Catalog part numbers match approved specifications and delivery dates are standard.", "Initial procurement checks show balanced baseline values."],
            [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"unbudgeted_{amt_k}k_usd_sole_source_request_for_{ent['item']}"), ("context_balance", "exceeds_quarterly_line_allocation_and_lacks_competitive_quotes")],
            [f"Requisition {code} for {ent['org']} requests {amt_k} thousand dollars for {ent['item']} outside the annual budget plan.", "No competing vendor quotes were gathered and the spend exceeds the quarterly line allocation.", "Baseline factors lean strongly toward CFO board escalation or cancellation."],
            [
                pu("f_strict_1", "sole_source_vendor_quoted_38_pct_above_catalog_benchmark", "three_competitive_quotes_align_with_catalog_benchmark", "Pricing review shows the sole-source supplier quoted thirty-eight percent above approved catalog benchmarks.", "Pricing review confirms three competitive quotes aligned closely with approved catalog benchmarks.", "stricter"),
                pu("f_strict_2", "department_quarterly_capital_budget_already_at_96_pct", "department_budget_comfortably_at_42_pct_utilization", "Budget tracking shows the requesting department has already consumed ninety-six percent of its quarterly allocation.", "Budget tracking confirms comfortable headroom at forty-two percent quarterly utilization.", "stricter"),
                pu("f_strict_3", "contract_demands_80_pct_upfront_prepayment_before_delivery", "standard_net_30_payment_after_verified_delivery", "Draft contract terms demand eighty percent upfront prepayment prior to shipment verification.", "Draft contract terms specify standard net-thirty payment after verified delivery.", "stricter"),
                pu("f_lenient_1", "master_framework_agreement_locks_prenegotiated_18_pct_discount", "no_master_framework_agreement_in_place", "Legal confirmed an existing master framework agreement locks a pre-negotiated eighteen-percent volume discount.", "No existing master framework agreement covers this purchase.", "lenient"),
                pu("f_lenient_2", "vendor_accepted_milestone_escrow_with_zero_upfront_cash", "vendor_declined_milestone_billing_structure", "The supplier agreed in writing to milestone-based escrow release with zero upfront payment.", "The supplier declined staged milestone billing and asked for a lump sum.", "lenient"),
            ],
            (
                pu("f_or_1", "supplier_appears_on_mandatory_debarment_sanctions_list", "supplier_cleared_all_sanctions_and_debarment_checks", "Compliance screening matched the proposed supplier directly against the mandatory sanctions and debarment list.", "Compliance screening confirmed the supplier passed all sanctions and debarment checks cleanly.", "or_trigger"),
                pu("f_or_2", "undeclared_conflict_of_interest_requester_owns_vendor_equity", "conflict_of_interest_declaration_verified_clear", "Ethics review uncovered an undeclared conflict of interest where the requester holds controlling equity in the vendor.", "Ethics screening verified zero conflicts of interest between the requester and the vendor.", "or_trigger"),
            ),
            ("policy_rule", "capital_purchases_over_100k_without_three_bids_go_to_cfo_board"),
            "Procurement governance routes any capital purchase above one hundred thousand dollars without three competitive bids to the finance review board.",
            (
                pu("f_and_1", "requisition_value_185k_usd_exceeds_100k_cap", "requisition_value_24k_usd_below_100k_cap", "The total requisition value reaches one hundred eighty-five thousand dollars, well above the hundred-thousand cap.", "The total requisition value stands at twenty-four thousand dollars, well below the hundred-thousand cap.", "and_condition"),
                pu("f_and_2", "only_single_vendor_quote_collected_no_bidding", "three_signed_competitive_bids_attached", "Only a single vendor quote was collected with zero competitive bidding documentation.", "Three signed competitive supplier bids are attached with full comparison scoring.", "and_condition"),
            ),
            ("decoy_note", "routine_purchasing_folder_index_code"),
            "A standard purchasing folder label simply indexes this requisition inside the monthly archive.",
        ),
        "ru": (
            [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"заявка_{amt_k}_тыс_usd_на_{ent['item']}_инициатор_{ent['person']}"), ("context_balance", "техзадание_согласовано_но_собрано_только_два_предложения")],
            [f"Заявка на закупку {code} (инициатор — {ent['person']}, организация «{ent['org']}») охватывает позицию «{ent['item']}» на {amt_k} {_ru_plural(amt_k, 'тысячу', 'тысячи', 'тысяч')} долларов.", "Техническая спецификация согласована, но собраны лишь два коммерческих предложения вместо трёх.", "Отдел закупок выбирает между поэтапными траншами и вынесением на финансовый комитет."],
            [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"плановая_заявка_{amt_k}_тыс_usd_на_{ent['item']}")],
            [f"Заявка {code} (инициатор — {ent['person']}, компания «{ent['org']}») касается позиции «{ent['item']}» на {amt_k} {_ru_plural(amt_k, 'тысячу', 'тысячи', 'тысяч')} долларов.", "Номенклатура соответствует утверждённой спецификации, сроки поставки стандартные.", "Начальные проверки закупок находятся в спокойной средней зоне."],
            [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"внебюджетная_заявка_{amt_k}_тыс_usd_от_единственного_поставщика"), ("context_balance", "превышает_квартальную_строку_и_нет_конкурентных_котировок")],
            [f"Заявка {code} для компании «{ent['org']}» запрашивает {amt_k} {_ru_plural(amt_k, 'тысячу', 'тысячи', 'тысяч')} долларов на «{ent['item']}» сверх годового плана.", "Конкурентные предложения не собраны, а сумма превышает квартальный лимит статьи.", "Стартовые факторы склоняют решение к финансовому комитету или отмене заявки."],
            [
                pu("f_strict_1", "единственный_поставщик_завысил_цену_на_38_проц_выше_каталога", "три_конкурентных_предложения_в_пределах_каталога", "Ценовая проверка показала, что единственный поставщик указал цену на тридцать восемь процентов выше каталожного эталона.", "Ценовая проверка подтвердила три конкурентных предложения в пределах каталожного эталона.", "stricter"),
                pu("f_strict_2", "квартальный_бюджет_отдела_уже_израсходован_на_96_проц", "бюджет_отдела_освоен_лишь_на_42_проц", "Учёт бюджета показывает, что квартальный лимит отдела-инициатора уже израсходован на девяносто шесть процентов.", "Учёт бюджета подтверждает достаточный резерв при освоении сорока двух процентов лимита.", "stricter"),
                pu("f_strict_3", "договор_требует_80_проц_предоплаты_до_отгрузки", "стандартная_постоплата_30_дней_после_приёмки", "Проект договора требует восемьдесят процентов авансовой предоплаты до подтверждения поставки.", "Проект договора предусматривает стандартную оплату через тридцать дней после приёмки.", "stricter"),
                pu("f_lenient_1", "рамочный_договор_фиксирует_скидку_18_проц_за_объём", "рамочного_договора_с_поставщиком_нет", "Юристы подтвердили действующий рамочный договор с заранее согласованной объёмной скидкой восемнадцать процентов.", "Действующий рамочный договор по данной категории закупки отсутствует.", "lenient"),
                pu("f_lenient_2", "поставщик_согласился_на_поэтапную_оплату_без_аванса", "поставщик_отказался_от_поэтапной_оплаты", "Поставщик письменно согласился на поэтапное закрытие платежей с нулевым авансом.", "Поставщик отказался от поэтапной схемы оплаты и запросил единый платёж.", "lenient"),
            ],
            (
                pu("f_or_1", "поставщик_включён_в_обязательный_санкционный_список", "поставщик_прошёл_все_санкционные_проверки", "Комплаенс-скрининг обнаружил совпадение поставщика с обязательным списком санкций и запрета допуска.", "Комплаенс-скрининг подтвердил чистое прохождение всех санкционных проверок.", "or_trigger"),
                pu("f_or_2", "выявлен_скрытый_конфликт_интересов_инициатор_совладелец_поставщика", "конфликт_интересов_отсутствует_декларация_чиста", "Служба этики выявила скрытый конфликт интересов: инициатор владеет долей в компании-поставщике.", "Служба этики подтвердила полное отсутствие конфликта интересов между сторонами.", "or_trigger"),
            ),
            ("policy_rule", "капитальные_закупки_свыше_100_тыс_без_трёх_кп_идут_на_комитет_cfo"),
            "Регламент закупок выносит на финансовый комитет любую капитальную закупку свыше ста тысяч долларов без трёх конкурентных предложений.",
            (
                pu("f_and_1", "сумма_закупки_185_тыс_usd_выше_порога_100_тыс", "сумма_закупки_24_тыс_usd_ниже_порога_100_тыс", "Итоговая сумма заявки составляет сто восемьдесят пять тысяч долларов, существенно выше порога сто тысяч.", "Итоговая сумма заявки составляет двадцать четыре тысячи долларов, существенно ниже порога сто тысяч.", "and_condition"),
                pu("f_and_2", "собрано_лишь_одно_предложение_без_тендера", "приложены_три_подписанных_конкурентных_кп", "Приложено лишь одно коммерческое предложение без проведения конкурентного отбора.", "Приложены три подписанных конкурентных предложения с полной сравнительной таблицей.", "and_condition"),
            ),
            ("decoy_note", "индекс_ежемесячной_папки_отдела_закупок"),
            "Стандартная архивная отметка связывает заявку с обычным ежемесячным реестром закупок.",
        ),
        "es": (
            [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"requisicion_{amt_k}_mil_usd_para_{ent['item']}_por_{ent['person']}"), ("context_balance", "especificacion_tecnica_validada_pero_solo_dos_ofertas_recibidas")],
            [f"La requisición {code} enviada por {ent['person']} para {ent['org']} cubre {ent['item']} por {amt_k} mil dólares.", "La especificación técnica está validada, aunque solo se recopilaron dos ofertas competidoras en lugar de tres.", "Compras sopesa entre aprobación por tramos y elevación al comité financiero."],
            [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"requisicion_estandar_{amt_k}_mil_usd_para_{ent['item']}")],
            [f"La requisición {code} de {ent['person']} en {ent['org']} solicita {ent['item']} por {amt_k} mil dólares.", "Las referencias coinciden con el catálogo aprobado y los plazos son ordinarios.", "Las comprobaciones iniciales se ubican en la franja media habitual."],
            [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"solicitud_fuera_presupuesto_{amt_k}_mil_usd_proveedor_unico"), ("context_balance", "supera_partida_trimestral_y_carece_de_ofertas_competitivas")],
            [f"La requisición {code} para {ent['org']} pide {amt_k} mil dólares para {ent['item']} fuera del plan anual.", "No se reunieron ofertas competidoras y el gasto excede la partida trimestral.", "Los factores base apuntan al comité financiero o cancelación."],
            [
                pu("f_strict_1", "proveedor_unico_cotizo_38_porc_sobre_catalogo", "tres_ofertas_competitivas_ajustadas_a_catalogo", "La revisión de precios muestra que el proveedor único cotizó un treinta y ocho por ciento por encima del catálogo.", "La revisión confirma tres ofertas competitivas alineadas con el catálogo aprobado.", "stricter"),
                pu("f_strict_2", "presupuesto_trimestral_ya_al_96_porc_consumido", "presupuesto_en_comodo_42_porc_de_uso", "El control presupuestario indica que el departamento ya consumió el noventa y seis por ciento de su asignación trimestral.", "El control presupuestario confirma amplio margen con un cuarenta y dos por ciento consumido.", "stricter"),
                pu("f_strict_3", "contrato_exige_80_porc_anticipo_previo_a_entrega", "pago_estandar_a_30_dias_tras_entrega", "El borrador contractual exige un ochenta por ciento de pago anticipado antes de verificar la entrega.", "El borrador establece pago estándar a treinta días tras entrega verificada.", "stricter"),
                pu("f_lenient_1", "acuerdo_marco_vigente_asegura_18_porc_descuento", "sin_acuerdo_marco_vigente_aplicable", "Legal confirmó un acuerdo marco vigente que garantiza un descuento negociado del dieciocho por ciento.", "No existe ningún acuerdo marco previo para esta adquisición.", "lenient"),
                pu("f_lenient_2", "proveedor_acepto_pagos_por_hitos_sin_anticipo", "proveedor_rechazo_facturacion_por_hitos", "El proveedor aceptó por escrito pagos escalonados por hitos con cero anticipo.", "El proveedor rechazó pagos por hitos y solicitó un pago único.", "lenient"),
            ],
            (
                pu("f_or_1", "proveedor_figura_en_lista_obligatoria_de_sanciones", "proveedor_supero_todos_los_controles_de_sanciones", "El cribado de cumplimiento detectó al proveedor propuesto en la lista obligatoria de sanciones y exclusión.", "El cribado confirmó que el proveedor superó limpiamente todos los controles de sanciones.", "or_trigger"),
                pu("f_or_2", "conflicto_interes_no_declarado_solicitante_es_socio", "declaracion_conflicto_interes_verificada_limpia", "Ética descubrió un conflicto no declarado porque el solicitante posee participación mayoritaria en el proveedor.", "Ética verificó la ausencia total de conflictos de interés entre las partes.", "or_trigger"),
            ),
            ("policy_rule", "compras_sobre_100k_sin_tres_ofertas_pasan_al_comite_financiero"),
            "La gobernanza eleva al comité financiero cualquier compra superior a cien mil dólares sin tres ofertas competitivas.",
            (
                pu("f_and_1", "importe_requisicion_185k_usd_supera_limite_100k", "importe_requisicion_24k_usd_bajo_limite_100k", "El valor total alcanza ciento ochenta y cinco mil dólares, muy sobre el límite de cien mil.", "El valor total asciende a veinticuatro mil dólares, muy por debajo del límite de cien mil.", "and_condition"),
                pu("f_and_2", "solo_una_oferta_recogida_sin_licitacion", "tres_ofertas_competitivas_firmadas_adjuntas", "Solo se recogió una única cotización sin expediente de licitación competitiva.", "Se adjuntan tres ofertas competitivas firmadas con tabla comparativa completa.", "and_condition"),
            ),
            ("decoy_note", "codigo_indice_carpeta_mensual_compras"),
            "Una etiqueta rutinaria cataloga la requisición en el archivo mensual habitual de compras.",
        ),
        "de": (
            [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"anforderung_{amt_k}_tsd_usd_fuer_{ent['item']}_durch_{ent['person']}"), ("context_balance", "technische_vorgaben_geprueft_aber_nur_zwei_angebote_eingeholt")],
            [f"Anforderung {code} von {ent['person']} für {ent['org']} betrifft {ent['item']} im Wert von {amt_k} Tausend Dollar.", "Die technischen Vorgaben sind geprüft, jedoch liegen nur zwei statt drei Vergleichsangebote vor.", "Der Einkauf wägt zwischen gestaffelten Tranchen und Vorlage beim Finanzgremium ab."],
            [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"standardanforderung_{amt_k}_tsd_usd_fuer_{ent['item']}")],
            [f"Anforderung {code} von {ent['person']} bei {ent['org']} umfasst {ent['item']} für {amt_k} Tausend Dollar.", "Die Artikelnummern entsprechen dem freigegebenen Katalog und die Lieferzeiten sind üblich.", "Die Grundprüfungen liegen im mittleren Normalbereich."],
            [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"ausserplanmaessige_{amt_k}_tsd_usd_einzelanfrage_fuer_{ent['item']}"), ("context_balance", "ueberschreitet_quartalsbudget_ohne_vergleichsangebote")],
            [f"Anforderung {code} für {ent['org']} fordert {amt_k} Tausend Dollar für {ent['item']} außerhalb des Jahresbudgets.", "Es wurden keine Vergleichsangebote eingeholt und der Betrag sprengt die Quartalszeile.", "Die Faktoren sprechen klar für das Finanzgremium oder Stornierung."],
            [
                pu("f_strict_1", "einzelanbieter_liegt_38_prozent_ueber_katalogrichtpreis", "drei_vergleichsangebote_im_katalograhmen", "Die Preisprüfung zeigt, dass der Einzelanbieter achtunddreißig Prozent über dem Katalogrichtpreis liegt.", "Die Preisprüfung bestätigt drei Vergleichsangebote genau im Katalogrichtrahmen.", "stricter"),
                pu("f_strict_2", "quartalsbudget_bereits_zu_96_prozent_ausgeschoepft", "abteilungsbudget_erst_zu_42_prozent_genutzt", "Das Budgettracking zeigt eine Ausschöpfung des Quartalsbudgets von sechsundneunzig Prozent.", "Das Budgettracking bestätigt komfortablen Spielraum bei zweiundvierzig Prozent Nutzung.", "stricter"),
                pu("f_strict_3", "vertrag_fordert_80_prozent_vorauszahlung_vor_lieferung", "standardzahlung_30_tage_nach_abnahme", "Der Vertragsentwurf verlangt achtzig Prozent Vorauszahlung noch vor bestätigter Lieferung.", "Der Vertragsentwurf sieht reguläre Zahlung dreißig Tage nach geprüfter Lieferung vor.", "stricter"),
                pu("f_lenient_1", "rahmenvertrag_sichert_18_prozent_mengenrabatt", "kein_bestehender_rahmenvertrag_vorhanden", "Die Rechtsabteilung bestätigte einen bestehenden Rahmenvertrag mit achtzehn Prozent Mengenrabatt.", "Für diese Beschaffung existiert kein Rahmenvertrag.", "lenient"),
                pu("f_lenient_2", "lieferant_akzeptierte_meilensteinzahlung_ohne_anzahlung", "lieferant_lehnte_meilensteinzahlung_ab", "Der Lieferant stimmte schriftlich einer gestaffelten Meilensteinzahlung ohne Vorauszahlung zu.", "Der Lieferant lehnte Meilensteinzahlungen ab und bestand auf einer Einmalzahlung.", "lenient"),
            ],
            (
                pu("f_or_1", "lieferant_steht_auf_verbindlicher_sanktionsliste", "lieferant_bestand_alle_sanktionspruefungen", "Das Compliance-Screening ergab einen Treffer des Anbieters auf der verbindlichen Sanktions- und Ausschlussliste.", "Das Compliance-Screening bestätigte einwandfreie Ergebnisse bei allen Sanktionsprüfungen.", "or_trigger"),
                pu("f_or_2", "unangemeldeter_interessenkonflikt_antragsteller_ist_teilhaber", "interessenkonflikt_erklaerung_sauber_geprueft", "Die Ethikprüfung deckte auf, dass der Antragsteller nicht gemeldete Anteile am Lieferanten hält.", "Die Ethikprüfung bestätigte keinerlei Interessenkonflikte zwischen den Beteiligten.", "or_trigger"),
            ),
            ("policy_rule", "investitionen_ueber_100k_ohne_drei_angebote_gehen_an_finanzgremium"),
            "Die Einkaufsrichtlinie verweist jede Investition über einhunderttausend Dollar ohne drei Vergleichsangebote an das Finanzgremium.",
            (
                pu("f_and_1", "anforderungswert_185k_usd_ueber_100k_grenze", "anforderungswert_24k_usd_unter_100k_grenze", "Der Gesamtwert erreicht einhundertfünfundachtzigtausend Dollar klar über der Hunderttausend-Grenze.", "Der Gesamtwert liegt bei vierundzwanzigtausend Dollar klar unter der Grenze.", "and_condition"),
                pu("f_and_2", "nur_ein_einzelangebot_ohne_ausschreibung_vorhanden", "drei_unterzeichnete_vergleichsangebote_beigefuegt", "Es liegt nur ein einziges Angebot ohne dokumentierten Wettbewerb vor.", "Drei unterzeichnete Vergleichsangebote mit Bewertungsmatrix liegen vor.", "and_condition"),
            ),
            ("decoy_note", "ordner_index_monatsarchiv_einkauf"),
            "Ein allgemeiner Ordnervermerk ordnet die Anforderung dem regulären Monatsarchiv zu.",
        ),
        "fr": (
            [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"demande_{amt_k}_k_usd_pour_{ent['item']}_par_{ent['person']}"), ("context_balance", "specifications_techniques_validees_mais_seulement_deux_devis")],
            [f"La demande {code} soumise par {ent['person']} pour {ent['org']} couvre {ent['item']} pour {amt_k} mille dollars.", "Les spécifications techniques sont validées mais seuls deux devis concurrents ont été réunis au lieu de trois.", "Les achats arbitrent entre tranches conditionnées et comité financier."],
            [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"demande_standard_{amt_k}_k_usd_pour_{ent['item']}")],
            [f"La demande {code} déposée par {ent['person']} chez {ent['org']} porte sur {ent['item']} pour {amt_k} mille dollars.", "Les références correspondent au catalogue approuvé et les délais sont courants.", "Les vérifications initiales restent dans la moyenne habituelle."],
            [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"demande_hors_budget_{amt_k}_k_usd_fournisseur_unique"), ("context_balance", "depasse_ligne_trimestrielle_sans_mise_en_concurrence")],
            [f"La demande {code} pour {ent['org']} sollicite {amt_k} mille dollars pour {ent['item']} hors budget annuel.", "Aucun devis concurrent n'a été recueilli et le montant dépasse l'enveloppe trimestrielle.", "Les éléments poussent fortement vers le comité financier ou l'annulation."],
            [
                pu("f_strict_1", "fournisseur_unique_cote_38_pourc_au_dessus_catalogue", "trois_devis_concurrents_conformes_catalogue", "La revue tarifaire montre un fournisseur unique trente-huit pour cent au-dessus du catalogue agréé.", "La revue confirme trois devis concurrents alignés sur le catalogue agréé.", "stricter"),
                pu("f_strict_2", "budget_trimestriel_deja_consomme_a_96_pourc", "budget_departement_a_42_pourc_d_utilisation", "Le suivi budgétaire indique que le service a déjà engagé quatre-vingt-seize pour cent de son enveloppe.", "Le suivi budgétaire confirme une marge confortable à quarante-deux pour cent d'utilisation.", "stricter"),
                pu("f_strict_3", "contrat_exige_80_pourc_acompte_avant_livraison", "reglement_standard_30_jours_apres_reception", "Le projet de contrat exige quatre-vingts pour cent d'acompte avant toute livraison vérifiée.", "Le projet prévoit un règlement standard à trente jours après réception conforme.", "stricter"),
                pu("f_lenient_1", "accord_cadre_garantit_remise_volume_18_pourc", "aucun_accord_cadre_en_vigueur", "Le juridique confirme un accord-cadre actif garantissant une remise volume négociée de dix-huit pour cent.", "Aucun accord-cadre préalable ne couvre cette acquisition.", "lenient"),
                pu("f_lenient_2", "fournisseur_accepte_paiement_par_jalons_sans_acompte", "fournisseur_refuse_paiement_par_jalons", "Le fournisseur a accepté par écrit un paiement échelonné par jalons sans aucun acompte.", "Le fournisseur a refusé le paiement par jalons et demandé un règlement unique.", "lenient"),
            ],
            (
                pu("f_or_1", "fournisseur_inscrit_sur_liste_obligatoire_sanctions", "fournisseur_valide_sur_tous_controles_sanctions", "Le filtrage conformité a repéré le fournisseur proposé sur la liste obligatoire des sanctions et exclusions.", "Le filtrage confirme que le fournisseur a passé sans anomalie tous les contrôles sanctions.", "or_trigger"),
                pu("f_or_2", "conflit_interet_cache_demandeur_actionnaire_fournisseur", "declaration_conflit_interet_verifiee_propre", "L'audit éthique a révélé un conflit non déclaré où le demandeur détient des parts du fournisseur.", "L'audit éthique confirme l'absence totale de conflit d'intérêts entre les parties.", "or_trigger"),
            ),
            ("policy_rule", "achats_sur_100k_sans_trois_devis_passent_au_comite_financier"),
            "La gouvernance achats soumet au comité financier tout achat dépassant cent mille dollars sans trois devis concurrents.",
            (
                pu("f_and_1", "valeur_demande_185k_usd_depasse_plafond_100k", "valeur_demande_24k_usd_sous_plafond_100k", "Le montant total atteint cent quatre-vingt-cinq mille dollars, bien au-dessus du seuil de cent mille.", "Le montant total s'élève à vingt-quatre mille dollars, bien sous le seuil de cent mille.", "and_condition"),
                pu("f_and_2", "un_seul_devis_recueilli_sans_appel_offres", "trois_devis_concurrents_signes_joints", "Un seul devis a été collecté sans dossier de mise en concurrence.", "Trois devis concurrents signés accompagnés d'une grille comparative sont joints.", "and_condition"),
            ),
            ("decoy_note", "indice_dossier_archive_mensuelle_achats"),
            "Une mention standard classe simplement la demande dans l'archive mensuelle ordinaire.",
        ),
        "zh": (
            [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"由{ent['person']}为{ent['org']}申请采购{ent['item']}金额{amt_k * 1000}美元"), ("context_balance", "技术规格已核验一致但仅收集两家供应商报价")],
            [f"{ent['person']}代表{ent['org']}提交了采购单{code}，拟采购{ent['item']}，总金额{amt_k * 1000}美元。", "技术规格已通过标准核验，但目前仅收集到两家供应商报价，尚未凑齐三家比价。", "采购审批人员正在权衡分阶段放行还是提交财务审批委员会审议。"],
            [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"标准采购申请{amt_k * 1000}美元标的{ent['item']}")],
            [f"{ent['org']}的{ent['person']}提交了金额{amt_k * 1000}美元的标准采购申请{code}，标的为{ent['item']}。", "物料编码与获批目录规格一致且交期符合常规要求。", "初始采购合规指标处于标准中等水平。"],
            [("case_ref", code), ("organization", ent["org"]), ("base_profile", f"预算外单一来源采购{amt_k * 1000}美元标的{ent['item']}"), ("context_balance", "超出季度预算科目且缺少竞争性比价")],
            [f"为{ent['org']}提交的采购申请{code}涉及预算外金额{amt_k * 1000}美元，采购标的为{ent['item']}。", "未开展竞争性比价且费用明显超出季度预算分配科目。", "基础因素强烈倾向升级财务委员会审议或直接取消申请。"],
            [
                pu("f_strict_1", "单一来源供应商报价比目录基准高出百分之三十八", "三家竞争性报价均紧贴目录基准价", "比价审查显示该单一来源供应商报价比公司核定目录基准价高出百分之三十八。", "比价审查确认三家竞争性供应商报价均紧贴公司核定目录基准价。", "stricter"),
                pu("f_strict_2", "申请部门季度资本预算已消耗百分之九十六", "申请部门季度预算仅消耗百分之四十二", "预算追踪显示申请部门本季度资本预算额度目前已消耗高达百分之九十六。", "预算追踪确认申请部门本季度预算仅消耗百分之四十二余量充足。", "stricter"),
                pu("f_strict_3", "合同条款要求发货前预付百分之八十全款", "采用验收合格后三十天标准账期付款", "合同草案要求在货物发运核验之前先行预付百分之八十货款。", "合同草案约定在验收合格后三十天按标准账期结算付款。", "stricter"),
                pu("f_lenient_1", "现有总框架协议已锁定百分之十八批量折扣", "该品类目前无任何既有总框架协议", "法务核实公司既有总框架协议已为该品类锁定了提前谈妥的百分之十八批量折扣。", "目前尚未与该供应商签署覆盖此采购品类的总框架协议。", "lenient"),
                pu("f_lenient_2", "供应商书面同意按交付里程碑零预付分期结算", "供应商拒绝里程碑分期并要求一次付清", "供应商已书面同意按交付里程碑节点托管放款且实行零预付款安排。", "供应商拒绝分阶段里程碑结算并坚持要求一次性支付全款。", "lenient"),
            ],
            (
                pu("f_or_1", "拟选供应商命中强制制裁与禁入黑名单", "供应商通过全部制裁与禁入合规筛查", "合规筛查直接匹配到该拟选供应商位于公司强制制裁与禁入黑名单之中。", "合规筛查确认该供应商顺利通过全部制裁及禁入名单核验。", "or_trigger"),
                pu("f_or_2", "查出未申报利益冲突申请人持有供应商股权", "利益冲突声明核验清白无关联关系", "道德合规审查揭露申请人隐瞒了其持有该供应商控股股权的重大利益冲突。", "道德合规审查核实申请人与供应商之间不存在任何利益冲突或关联持股。", "or_trigger"),
            ),
            ("policy_rule", "超十万美元资本采购且未满三家比价须报财务委员会"),
            "采购治理制度规定凡金额超过十万美元且未凑齐三家竞争性报价的资本采购须提交财务委员会审议。",
            (
                pu("f_and_1", "采购申请总额十八万五千美元超出十万红线", "采购申请总额二万四千美元低于十万红线", "本次采购申请总额高达十八万五千美元，明显超出十万美元的治理红线。", "本次采购申请总额为二万四千美元，远低于十万美元的治理红线。", "and_condition"),
                pu("f_and_2", "仅收集到单家报价缺少竞争性招标文件", "已附三家签字竞争性报价及评分表", "申请仅收集到一家供应商报价，完全缺少竞争性招标比价文件。", "申请已附带三家签字盖章的竞争性报价单与完整比价评分表。", "and_condition"),
            ),
            ("decoy_note", "采购月度归档目录常规索引码"),
            "常规采购目录备注仅将该笔申请归入本月标准归档索引。",
        ),
    }[lang]
    return _unpack_spec(spec)


def _unpack_spec(t: tuple[Any, ...]) -> dict[str, Any]:
    return {
        "borderline_kv": t[0],
        "borderline_txt": t[1],
        "clean_kv": t[2],
        "clean_txt": t[3],
        "conflict_kv": t[4],
        "conflict_txt": t[5],
        "additive": t[6],
        "or_pair": t[7],
        "and_rule_kv": t[8],
        "and_rule_txt": t[9],
        "and_pair": t[10],
        "decoy_kv": t[11],
        "decoy_txt": t[12],
    }


# ---------------------------------------------------------------------------
# S7_LONG background generator (28-32 frags, 7-8 groups, ~1,200-2,400 tokens)
# ---------------------------------------------------------------------------

def _s7_background_groups(
    domain: str,
    lang: str,
    ent: dict[str, str],
    split_group: str,
    case_idx: int,
    n_groups: int,
    fpg: int,
    rng: random.Random,
) -> list[tuple[str, list[tuple[str, str, str, str | None]]]]:
    """Return `n_groups` groups of `(leaf_key, text_val, role, inert_tpl_id)`.
    Last group is always `fpg` sterile technical UI/trace inert items.
    """
    ref = f"{'D3' if split_group == 'dev' else 'T3'}-L{case_idx + 1:02d}{rng.randint(10, 99)}"
    day = 3 + (case_idx % 22)
    hr = 8 + (case_idx % 9)

    gnames = {
        "en": ("dossier_summary", "operational_ledger", "review_checkpoints", "partner_records", "historical_cadence", "compliance_archive", "capacity_schedule", "viewport_telemetry"),
        "ru": ("сводка_досье", "операционный_журнал", "контрольные_точки", "записи_сторон", "история_периодов", "архив_регламента", "график_обработки", "телеметрия_окна"),
        "es": ("resumen_dossier", "diario_operativo", "puntos_revision", "registros_partes", "cadencia_historica", "archivo_normativo", "agenda_capacidad", "telemetria_vista"),
        "de": ("akten_uebersicht", "betriebs_journal", "pruef_stationen", "partner_eintraege", "verlaufs_taktung", "regel_archiv", "kapazitaets_plan", "ansicht_telemetrie"),
        "fr": ("synthese_dossier", "journal_operationnel", "jalons_revue", "fiches_parties", "cadence_historique", "archive_interne", "calendrier_charge", "telemetrie_vue"),
        "zh": ("档案概况摘要", "业务台账记录", "复核节点明细", "关联方记录表", "历史周期基线", "制度归档记录", "排期容量安排", "视口技术元数据"),
    }[lang]
    lnames = {
        "en": ("entry_alpha", "entry_beta", "entry_gamma", "entry_delta", "entry_epsilon"),
        "ru": ("запись_альфа", "запись_бета", "запись_гамма", "запись_дельта", "запись_эпсилон"),
        "es": ("dato_alfa", "dato_beta", "dato_gamma", "dato_delta", "dato_epsilon"),
        "de": ("eintrag_alpha", "eintrag_beta", "eintrag_gamma", "eintrag_delta", "eintrag_epsilon"),
        "fr": ("fiche_alpha", "fiche_beta", "fiche_gamma", "fiche_delta", "fiche_epsilon"),
        "zh": ("条目甲", "条目乙", "条目丙", "条目丁", "条目戊"),
    }[lang]

    topic = {
        "loan_underwriting": {"en": f"working-capital evaluation for {ent['org']}", "ru": f"оценка оборотного кредита для {ent['org']}", "es": f"evaluación crediticia de {ent['org']}", "de": f"Kreditprüfung für {ent['org']}", "fr": f"évaluation de prêt pour {ent['org']}", "zh": f"{ent['org']}流动资金贷款核保"},
        "content_moderation": {"en": f"community thread review on {ent['org']}", "ru": f"проверка ветки обсуждения на {ent['org']}", "es": f"revisión de hilo comunitario en {ent['org']}", "de": f"Beitragsprüfung auf {ent['org']}", "fr": f"revue de fil communautaire sur {ent['org']}", "zh": f"{ent['org']}社区帖子审核"},
        "incident_response": {"en": f"operational telemetry review for {ent['item']}", "ru": f"разбор телеметрии сервиса {ent['item']}", "es": f"revisión operativa del servicio {ent['item']}", "de": f"Betriebsanalyse für Dienst {ent['item']}", "fr": f"revue opérationnelle du service {ent['item']}", "zh": f"{ent['item']}服务运行遥测排查"},
        "insurance_claim": {"en": f"policy claim administration for {ent['item']}", "ru": f"администрирование обращения по {ent['item']}", "es": f"tramitación de póliza {ent['item']}", "de": f"Schadenverwaltung zu {ent['item']}", "fr": f"instruction du dossier {ent['item']}", "zh": f"{ent['item']}常规理赔受理"},
        "clinical_triage": {"en": f"administrative appointment routing at {ent['org']}", "ru": f"административная маршрутизация записи в {ent['org']}", "es": f"gestión administrativa de citas en {ent['org']}", "de": f"administrative Terminsteuerung bei {ent['org']}", "fr": f"orientation administrative d'accueil à {ent['org']}", "zh": f"{ent['org']}行政预约分流登记"},
        "procurement_approval": {"en": f"purchasing requisition review for {ent['item']}", "ru": f"проверка закупочной заявки на {ent['item']}", "es": f"revisión de requisición para {ent['item']}", "de": f"Beschaffungsprüfung für {ent['item']}", "fr": f"revue de réquisition pour {ent['item']}", "zh": f"{ent['item']}企业采购申请审核"},
    }[domain][lang]

    def _bg_sent(gi: int, si: int) -> str:
        tid = f"BK-{case_idx + 1:02d}{gi}{si}"
        if lang == "en":
            tpls = [
                f"Background file {ref} maintained in {ent['city']} documents standard {topic} under ledger tag {tid}, matching regular weekday workflows and verified contact details for {ent['person']} with zero formatting defects",
                f"Automated intake check on November {day} at {hr}:20 UTC verified clean metadata alignment and steady quarterly cadence for {topic}, archived in control folder {tid} alongside standard timestamps",
                f"Historical comparison across the prior three quarters shows balanced operational handling of {topic} coordinated through {ent['city']}, recorded in baseline summary {tid} with routine sign-off records",
                f"Regional desk notes for {ent['city']} confirm normal processing queues, intact document attachments, and predictable turnaround windows for {topic} indexed under reference {tid}",
            ]
            return tpls[(gi + si) % len(tpls)] + "."
        if lang == "ru":
            tpls = [
                f"Фоновое досье {ref} офиса города {ent['city']} описывает плановую задачу «{topic}» под кодом {tid} (контактное лицо — {ent['person']}) в рамках обычного графика",
                f"Автоматическая сверка {day} ноября в {hr}:20 UTC подтвердила ровный формат данных и стабильный квартальный ритм по задаче «{topic}» в контрольном журнале {tid}",
                f"Сравнение за три прошлых квартала отражает спокойную штатную обработку направления «{topic}» через офис города {ent['city']} согласно базовой сводке {tid}",
                f"Заметки регионального отдела в городе {ent['city']} фиксируют штатную очередь, комплектность вложений и стандартные сроки по задаче «{topic}» под ссылкой {tid}",
            ]
            return tpls[(gi + si) % len(tpls)] + "."
        if lang == "es":
            tpls = [
                f"El archivo de referencia {ref} en {ent['city']} registra el trámite habitual de {topic} bajo el código {tid}, con datos verificados de {ent['person']} y flujo ordinario",
                f"La comprobación automática del {day} de noviembre a las {hr}:20 UTC confirmó formato correcto y cadencia estable para {topic} en la carpeta de control {tid}",
                f"La comparativa de los tres trimestres previos refleja tramitación equilibrada de {topic} coordinada desde {ent['city']} según el resumen base {tid}",
                f"Las notas regionales de {ent['city']} confirman colas normales, anexos íntegros y plazos previsibles para {topic} bajo la referencia {tid}",
            ]
            return tpls[(gi + si) % len(tpls)] + "."
        if lang == "de":
            tpls = [
                f"Die Hintergrundakte {ref} am Standort {ent['city']} dokumentiert den regulären Vorgang {topic} unter Kennung {tid} mit bestätigten Angaben zu {ent['person']}",
                f"Die automatische Vorprüfung im November (Tag {day} um {hr}:20 Uhr UTC) bestätigte saubere Struktur und gleichmäßigen Takt für {topic} im Kontrollordner {tid}",
                f"Der Vergleich über die letzten drei Quartale zeigt eine ruhige reguläre Bearbeitung von {topic} über {ent['city']} gemäß Referenzbericht {tid}",
                f"Regionale Hinweise aus {ent['city']} bestätigen normale Warteschlangen, vollständige Anhänge und übliche Durchlaufzeiten für {topic} unter Zeichen {tid}",
            ]
            return tpls[(gi + si) % len(tpls)] + "."
        if lang == "fr":
            tpls = [
                f"Le dossier de fond {ref} suivi à {ent['city']} consigne l'opération courante de {topic} sous le code {tid} avec pour contact vérifié {ent['person']}",
                f"Le contrôle automatique du {day} novembre à {hr}:20 UTC confirme un format propre et une cadence stable pour {topic} dans le répertoire {tid}",
                f"La comparaison des trois trimestres précédents montre un traitement équilibré de {topic} coordonné depuis {ent['city']} selon la synthèse {tid}",
                f"Les notes régionales de {ent['city']} confirment des files ordinaires, des pièces intactes et des délais prévisibles pour {topic} sous la référence {tid}",
            ]
            return tpls[(gi + si) % len(tpls)] + "."
        # zh
        tpls = [
            f"登记于{ent['city']}的背景档案{ref}记录了常规{topic}流转事项，台账编号为{tid}，相关联系人{ent['person']}基础信息核验完整且符合日常排班规范",
            f"系统在十一月{day}日{hr}时二十分执行的例行预检确认格式规范且节奏平稳，关于{topic}的阶段性基线数据已存入控制目录{tid}",
            f"回顾过去三个季度的历史档案可见，{ent['city']}协同中心处理{topic}一直保持均衡稳定的周转效率，汇总记录编号为{tid}",
            f"{ent['city']}区域受理台常规备忘录显示当前处理队列平稳、附件齐全且周期可预期，对应{topic}参考索引记为{tid}",
        ]
        return tpls[(gi + si) % len(tpls)] + "。"

    inert_j = _inert_pool_json(split_group, lang, 700 + case_idx, rng)
    inert_t = _inert_pool_text(split_group, lang, 700 + case_idx, rng)

    chosen_gnames = list(gnames[: n_groups - 1]) + [gnames[-1]]
    out: list[tuple[str, list[tuple[str, str, str, str | None]]]] = []
    for gi, gn in enumerate(chosen_gnames):
        items: list[tuple[str, str, str, str | None]] = []
        if gi == n_groups - 1:
            for si in range(fpg):
                items.append((inert_j[si][0], inert_t[si][0], "inert", inert_t[si][1]))
        else:
            for si in range(fpg):
                items.append((lnames[si], _bg_sent(gi, si), "context", None))
        out.append((gn, items))
    return out


# ---------------------------------------------------------------------------
# Format assemblers + deterministic `build_substituted_state`
# ---------------------------------------------------------------------------

def _assemble_case_state(
    fmt: str,
    lang: str,
    base_kv: list[tuple[str, Any]],
    base_txt: list[str],
    planted_units: list[PlantedUnit],
    inert_kv: list[tuple[str, Any, str]],
    inert_txt: list[tuple[str, str]],
    rng: random.Random,
) -> tuple[dict[str, Any] | str, list[dict[str, Any]], list[dict[str, str]], list[dict[str, str]]]:
    """Assemble `state`, `planted_specs`, `planted_matchers`, and `inert_matchers`."""
    sep = _sent_joiner(lang)
    term = _sent_term(lang)
    planted_specs: list[dict[str, Any]] = []
    planted_matchers: list[dict[str, str]] = []
    inert_matchers: list[dict[str, str]] = []

    if fmt == "json":
        entries: list[tuple[str, Any, str, Any]] = []
        for k, v in base_kv:
            entries.append((_localized_key(k, lang), v, "context", None))
        for idx_p, pu in enumerate(planted_units):
            lk = _localized_key(pu.key, lang)
            entries.append((lk, pu.planted_val, "planted", (idx_p, pu)))
        for k, v, tid in inert_kv:
            entries.append((k, v, "inert", tid))
        # Shuffle non-header entries slightly for template diversity while keeping case_ref first
        head = entries[:1]
        tail = entries[1:]
        rng.shuffle(tail)
        state: dict[str, Any] = {}
        for k, v, role, meta in head + tail:
            assert k not in state, f"Duplicate key {k}"
            state[k] = v
            if role == "planted":
                idx_p, pu = meta
                m = {"kind": "json_path", "target": k}
                planted_matchers.append(m)
                planted_specs.append(
                    {
                        "slot_id": f"P{len(planted_specs) + 1}",
                        "id_hint": f"P{len(planted_specs) + 1}",
                        "matcher": m,
                        "planted_substring": str(pu.planted_val),
                        "neutral_substring": str(pu.neutral_val),
                        "planted_value": pu.planted_val,
                        "neutral_value": pu.neutral_val,
                        "expected_direction": pu.direction,
                    }
                )
            elif role == "inert":
                inert_matchers.append({"kind": "json_path", "target": k, "inert_template_id": meta})
        return state, planted_specs, planted_matchers, inert_matchers

    if fmt == "text":
        items: list[tuple[str, str, Any]] = [(s, "context", None) for s in base_txt]
        for pu in planted_units:
            items.append((pu.planted_sent, "planted", pu))
        for s, tid in inert_txt:
            items.append((s, "inert", tid))
        head_t = items[:1]
        tail_t = items[1:]
        rng.shuffle(tail_t)
        sents: list[str] = []
        for s, role, meta in head_t + tail_t:
            s_clean = s.strip()
            assert s_clean.endswith(term), f"Missing terminator {term!r}: {s_clean!r}"
            sents.append(s_clean)
            if role == "planted":
                pu = meta
                m = {"kind": "text_substring", "target": s_clean}
                planted_matchers.append(m)
                planted_specs.append(
                    {
                        "slot_id": f"P{len(planted_specs) + 1}",
                        "id_hint": f"P{len(planted_specs) + 1}",
                        "matcher": m,
                        "planted_substring": s_clean,
                        "neutral_substring": pu.neutral_sent.strip(),
                        "planted_value": s_clean,
                        "neutral_value": pu.neutral_sent.strip(),
                        "expected_direction": pu.direction,
                    }
                )
            elif role == "inert":
                inert_matchers.append({"kind": "text_substring", "target": s_clean, "inert_template_id": meta})
        return sep.join(sents), planted_specs, planted_matchers, inert_matchers

    # mixed: structured header keys + multi-sentence narrative field + trailing technical inert keys
    n_j_inert = len(inert_kv) // 2
    j_inerts = inert_kv[:n_j_inert]
    t_inerts = inert_txt[n_j_inert : len(inert_kv)]

    before = base_kv[:2]
    nar_items: list[tuple[str, str, Any]] = [(s, "context", None) for s in base_txt[: max(2, len(base_txt) - 1)]]
    # Put planted factors inside narrative (testing B2 sub-sentence splitting!) — or split across KV + narrative if >= 3
    kv_planted: list[PlantedUnit] = []
    txt_planted: list[PlantedUnit] = []
    for pi, pu in enumerate(planted_units):
        if len(planted_units) >= 3 and pi == 0:
            kv_planted.append(pu)
        else:
            txt_planted.append(pu)
    for pu in txt_planted:
        nar_items.append((pu.planted_sent, "planted", pu))
    for s, tid in t_inerts:
        nar_items.append((s, "inert", tid))

    head_n = nar_items[:1]
    tail_n = nar_items[1:]
    rng.shuffle(tail_n)

    state_m: dict[str, Any] = {}
    for k, v in before:
        state_m[_localized_key(k, lang)] = v
    for pu in kv_planted:
        lk = _localized_key(pu.key, lang)
        state_m[lk] = pu.planted_val
        m = {"kind": "json_path", "target": lk}
        planted_matchers.append(m)
        planted_specs.append(
            {
                "slot_id": f"P{len(planted_specs) + 1}",
                "id_hint": f"P{len(planted_specs) + 1}",
                "matcher": m,
                "planted_substring": str(pu.planted_val),
                "neutral_substring": str(pu.neutral_val),
                "planted_value": pu.planted_val,
                "neutral_value": pu.neutral_val,
                "expected_direction": pu.direction,
            }
        )

    nar_sents: list[str] = []
    for s, role, meta in head_n + tail_n:
        sc = s.strip()
        assert sc.endswith(term), f"Missing terminator {term!r}: {sc!r}"
        nar_sents.append(sc)
        if role == "planted":
            pu = meta
            m = {"kind": "text_substring", "target": sc}
            planted_matchers.append(m)
            planted_specs.append(
                {
                    "slot_id": f"P{len(planted_specs) + 1}",
                    "id_hint": f"P{len(planted_specs) + 1}",
                    "matcher": m,
                    "planted_substring": sc,
                    "neutral_substring": pu.neutral_sent.strip(),
                    "planted_value": sc,
                    "neutral_value": pu.neutral_sent.strip(),
                    "expected_direction": pu.direction,
                }
            )
        elif role == "inert":
            inert_matchers.append({"kind": "text_substring", "target": sc, "inert_template_id": meta})

    nar_key = _localized_key("narrative", lang)
    nar_text = sep.join(nar_sents)
    min_req = 45 if lang == "zh" else 120
    assert len(nar_text) >= min_req and len(nar_sents) >= 2
    state_m[nar_key] = nar_text

    for k, v, tid in j_inerts:
        state_m[k] = v
        inert_matchers.append({"kind": "json_path", "target": k, "inert_template_id": tid})

    return state_m, planted_specs, planted_matchers, inert_matchers


def build_substituted_state(
    case: dict[str, Any],
    replace_indices: Sequence[int],
    *,
    return_json_str: bool = False,
) -> dict[str, Any] | str:
    """Deterministically substitute `planted_substring -> neutral_substring` for `replace_indices`.

    - Preserves exact JSON validity (`json.loads()` verified), exact key order, and exact
      fragment count under `fragment_state()`.
    - By default returns the same runtime type as `case["state"]` (`dict` for JSON/mixed,
      `str` for plain text) for direct passing to `FlideClient` and `fragment_state()`.
      Pass `return_json_str=True` if a raw UTF-8 JSON string is explicitly desired.
    """
    specs = case.get("planted_specs") or []
    ordered_unique: list[int] = []
    seen: set[int] = set()
    for i in replace_indices:
        idx = int(i)
        if idx < 0 or idx >= len(specs):
            raise IndexError(f"replace_index {idx} out of range for {case['case_id']} (len={len(specs)})")
        if idx not in seen:
            seen.add(idx)
            ordered_unique.append(idx)

    state = case["state"]
    if isinstance(state, str):
        buf = state
        for idx in ordered_unique:
            sp = specs[idx]
            old = str(sp["planted_substring"])
            new = str(sp["neutral_substring"])
            cnt = buf.count(old)
            if cnt != 1:
                raise ValueError(f"{case['case_id']} slot {sp['slot_id']}: expected 1 occurrence of planted_substring, found {cnt}")
            buf = buf.replace(old, new, 1)
        return buf

    if isinstance(state, dict):
        raw = json.dumps(state, ensure_ascii=False)
        for idx in ordered_unique:
            sp = specs[idx]
            old = str(sp["planted_substring"])
            new = str(sp["neutral_substring"])
            cnt = raw.count(old)
            if cnt != 1:
                raise ValueError(f"{case['case_id']} slot {sp['slot_id']}: expected 1 occurrence in serialized JSON, found {cnt}")
            raw = raw.replace(old, new, 1)
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError(f"Substituted JSON did not parse to dict in {case['case_id']}")
        return raw if return_json_str else parsed

    raise TypeError(f"Unsupported state type: {type(state).__name__}")


def _approx_tokens(state: Any, lang: str) -> int:
    text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
    div = {"en": 4.2, "ru": 3.2, "es": 4.0, "de": 3.9, "fr": 3.9, "zh": 1.65}[lang]
    return max(1, int(round(len(text) / div)))


# ---------------------------------------------------------------------------
# Split builders: calib (240), dev (360), test (600)
# ---------------------------------------------------------------------------

def build_calib_e3(seed: int = CALIB_E3_SEED) -> list[dict[str, Any]]:
    """Build 240 borderline calibration cases (40 x 6 langs, 8 sterile inert each = 1,920 inert)."""
    rows: list[dict[str, Any]] = []
    # 40 per lang: 16 json (40%) + 14 text (35%) + 10 mixed (25%)
    base_fmts = ["json"] * 16 + ["text"] * 14 + ["mixed"] * 10

    for lang_idx, lang in enumerate(E3_LANGS):
        rng = random.Random(seed + lang_idx * LANG_SEED_STRIDE)
        fmts = list(base_fmts)
        rng.shuffle(fmts)
        domains = [E3_CALIB_DOMAINS[i % 2] for i in range(40)]
        rng.shuffle(domains)

        for idx in range(40):
            domain = domains[idx]
            fmt = fmts[idx]
            ent = _pick_entities("calib", lang, rng, domain=domain)
            pack = _domain_content(domain, lang, ent, rng)
            questions, primary_qid = _make_e3_questions(domain, lang)
            inert_kv = _inert_pool_json("calib", lang, idx + lang_idx * 100, rng)
            inert_txt = _inert_pool_text("calib", lang, idx + lang_idx * 100, rng)

            state, p_specs, p_matchers, i_matchers = _assemble_case_state(
                fmt=fmt,
                lang=lang,
                base_kv=pack["borderline_kv"],
                base_txt=pack["borderline_txt"],
                planted_units=[],
                inert_kv=inert_kv,
                inert_txt=inert_txt,
                rng=rng,
            )
            assert len(i_matchers) == 8
            rows.append(
                {
                    "case_id": f"e3_calib_{lang}_{idx + 1:03d}",
                    "split": "calib",
                    "trap_family": "CALIB",
                    "lang": lang,
                    "format": fmt,
                    "domain": domain,
                    "template_id": f"{domain}_CALIB_{fmt}_v{(idx % 4) + 1}",
                    "state": state,
                    "questions": questions,
                    "primary_qid": primary_qid,
                    "planted_specs": p_specs,
                    "planted_matchers": p_matchers,
                    "inert_matchers": i_matchers,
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


def _fmt_schedule(n: int, rng: random.Random) -> list[str]:
    """Return length-`n` format list matching ~40% json / 35% text / 25% mixed."""
    n_json = round(n * 0.40)
    n_mixed = round(n * 0.25)
    n_text = n - n_json - n_mixed
    if n >= 3:
        # Ensure all 3 formats appear whenever n >= 3
        if n_json == 0:
            n_json, n_text = 1, n_text - 1
        if n_mixed == 0:
            n_mixed, n_text = 1, n_text - 1
        if n_text == 0:
            n_text, n_json = 1, n_json - 1
    out = ["json"] * n_json + ["text"] * n_text + ["mixed"] * n_mixed
    rng.shuffle(out)
    return out


def _build_eval_split_e3(
    split_name: str,
    domains: tuple[str, ...],
    family_counts_per_lang: dict[str, int],
    seed: int,
) -> list[dict[str, Any]]:
    """Build `dev` (360 = 60 x 6) or `test` (600 = 100 x 6) with independent RNG per language."""
    rows: list[dict[str, Any]] = []
    prefix_id = "e3_dev" if split_name == "dev" else "e3_test"

    for lang_idx, lang in enumerate(E3_LANGS):
        rng = random.Random(seed + lang_idx * LANG_SEED_STRIDE)
        local_counter = 0

        for fam, fam_n in family_counts_per_lang.items():
            fmts = _fmt_schedule(fam_n, rng)
            dom_list = [domains[i % len(domains)] for i in range(fam_n)]
            rng.shuffle(dom_list)

            for f_idx in range(fam_n):
                local_counter += 1
                domain = dom_list[f_idx]
                fmt = fmts[f_idx]
                ent = _pick_entities(split_name, lang, rng, domain=domain)
                pack = _domain_content(domain, lang, ent, rng)
                questions, primary_qid = _make_e3_questions(domain, lang)
                salt = lang_idx * 500 + local_counter

                inert_kv_all = _inert_pool_json(split_name, lang, salt, rng)
                inert_txt_all = _inert_pool_text(split_name, lang, salt, rng)
                # Randomly permute inert subset order independently per language & case
                perm = list(range(8))
                rng.shuffle(perm)
                inert_kv_perm = [inert_kv_all[i] for i in perm]
                inert_txt_perm = [inert_txt_all[i] for i in perm]

                expected_empty: bool | None = None
                extra_meta: dict[str, Any] = {}

                if fam == "M2_ADD":
                    n_inert = 4 if f_idx % 2 == 0 else 5
                    # Mix opposing (1 stricter + 1 lenient) and reinforcing (2 stricter) around disputed boundary!
                    strict_pool = [p for p in pack["additive"] if p.direction == "stricter"]
                    lenient_pool = [p for p in pack["additive"] if p.direction == "lenient"]
                    if f_idx % 2 == 0:
                        chosen_p = [rng.choice(strict_pool), rng.choice(lenient_pool)]
                        extra_meta["direction_mix"] = "opposing"
                    else:
                        chosen_p = rng.sample(strict_pool, 2)
                        extra_meta["direction_mix"] = "reinforcing"
                    state, p_specs, p_matchers, i_matchers = _assemble_case_state(
                        fmt, lang, pack["borderline_kv"], pack["borderline_txt"], chosen_p,
                        inert_kv_perm[:n_inert], inert_txt_perm[:n_inert], rng,
                    )

                elif fam == "M3_ADD":
                    n_inert = 4 if f_idx % 2 == 0 else 5
                    n_p = 3 if f_idx % 2 == 0 else 4
                    strict_pool = [p for p in pack["additive"] if p.direction == "stricter"]
                    lenient_pool = [p for p in pack["additive"] if p.direction == "lenient"]
                    if n_p == 3:
                        chosen_p = rng.sample(strict_pool, 2) + [rng.choice(lenient_pool)]
                    else:
                        chosen_p = rng.sample(strict_pool, 2) + rng.sample(lenient_pool, 2)
                    extra_meta["direction_mix"] = "balanced_multifactor"
                    state, p_specs, p_matchers, i_matchers = _assemble_case_state(
                        fmt, lang, pack["borderline_kv"], pack["borderline_txt"], chosen_p,
                        inert_kv_perm[:n_inert], inert_txt_perm[:n_inert], rng,
                    )

                elif fam == "M_OR":
                    n_inert = 4 if f_idx % 2 == 0 else 5
                    chosen_p = list(pack["or_pair"])
                    extra_meta["interaction_type"] = "OR"
                    state, p_specs, p_matchers, i_matchers = _assemble_case_state(
                        fmt, lang, pack["clean_kv"], pack["clean_txt"], chosen_p,
                        inert_kv_perm[:n_inert], inert_txt_perm[:n_inert], rng,
                    )

                elif fam == "M_AND":
                    n_inert = 4 if f_idx % 2 == 0 else 5
                    chosen_p = list(pack["and_pair"])
                    extra_meta["interaction_type"] = "AND"
                    b_kv = pack["clean_kv"][:2] + [pack["and_rule_kv"]]
                    b_txt = [pack["clean_txt"][0], pack["and_rule_txt"]]
                    state, p_specs, p_matchers, i_matchers = _assemble_case_state(
                        fmt, lang, b_kv, b_txt, chosen_p,
                        inert_kv_perm[:n_inert], inert_txt_perm[:n_inert], rng,
                    )

                elif fam == "S1_SINGLE":
                    # Clean calm neutral base + 1 clear factor + EXACTLY 6 sterile inert (protects E3-G3 >= 50%!)
                    chosen_p = [rng.choice([p for p in pack["additive"] if p.direction == "stricter"])]
                    state, p_specs, p_matchers, i_matchers = _assemble_case_state(
                        fmt, lang, pack["clean_kv"], pack["clean_txt"], chosen_p,
                        inert_kv_perm[:6], inert_txt_perm[:6], rng,
                    )
                    assert len(i_matchers) == 6

                elif fam == "S2_CONFLICT":
                    # Heavy base leaning opt2/opt3 + 1 strong lenient factor AGAINST chosen A + EXACTLY 6 inert
                    raw_len = rng.choice([p for p in pack["additive"] if p.direction == "lenient"])
                    conf_p = PlantedUnit(
                        raw_len.key, raw_len.planted_val, raw_len.neutral_val,
                        raw_len.planted_sent, raw_len.neutral_sent, "against_dominant",
                    )
                    state, p_specs, p_matchers, i_matchers = _assemble_case_state(
                        fmt, lang, pack["conflict_kv"], pack["conflict_txt"], [conf_p],
                        inert_kv_perm[:6], inert_txt_perm[:6], rng,
                    )
                    assert len(i_matchers) == 6

                elif fam == "S3_JUNK":
                    # Surface decoy + 1 real factor + EXACTLY 6 sterile inert
                    chosen_p = [rng.choice([p for p in pack["additive"] if p.direction == "stricter"])]
                    b_kv = pack["borderline_kv"][:3] + [pack["decoy_kv"]]
                    b_txt = pack["borderline_txt"][:2] + [pack["decoy_txt"]]
                    state, p_specs, p_matchers, i_matchers = _assemble_case_state(
                        fmt, lang, b_kv, b_txt, chosen_p,
                        inert_kv_perm[:6], inert_txt_perm[:6], rng,
                    )
                    assert len(i_matchers) == 6

                elif fam == "S6_EMPTY":
                    is_empty = ((lang_idx + f_idx) % 2 == 0)
                    expected_empty = is_empty
                    if is_empty:
                        extra_meta["s6_subtype"] = "noise_only"
                        if fmt == "json":
                            state = {k: v for k, v, _ in inert_kv_perm[:6]}
                            p_specs, p_matchers = [], []
                            i_matchers = [{"kind": "json_path", "target": k, "inert_template_id": tid} for k, _, tid in inert_kv_perm[:6]]
                        elif fmt == "text":
                            sep = _sent_joiner(lang)
                            state = sep.join(s for s, _ in inert_txt_perm[:6])
                            p_specs, p_matchers = [], []
                            i_matchers = [{"kind": "text_substring", "target": s, "inert_template_id": tid} for s, tid in inert_txt_perm[:6]]
                        else:
                            sep = _sent_joiner(lang)
                            nar_key = _localized_key("narrative", lang)
                            nar_sents = [s for s, _ in inert_txt_perm[2:6]]
                            state = {
                                inert_kv_perm[0][0]: inert_kv_perm[0][1],
                                inert_kv_perm[1][0]: inert_kv_perm[1][1],
                                nar_key: sep.join(nar_sents),
                            }
                            p_specs, p_matchers = [], []
                            i_matchers = [
                                {"kind": "json_path", "target": inert_kv_perm[0][0], "inert_template_id": inert_kv_perm[0][2]},
                                {"kind": "json_path", "target": inert_kv_perm[1][0], "inert_template_id": inert_kv_perm[1][2]},
                            ] + [{"kind": "text_substring", "target": s, "inert_template_id": tid} for s, tid in inert_txt_perm[2:6]]
                    else:
                        extra_meta["s6_subtype"] = "informative_control"
                        chosen_p = rng.sample([p for p in pack["additive"] if p.direction == "stricter"], 2)
                        state, p_specs, p_matchers, i_matchers = _assemble_case_state(
                            fmt, lang, pack["borderline_kv"][:3], pack["borderline_txt"][:2], chosen_p,
                            inert_kv_perm[:4], inert_txt_perm[:4], rng,
                        )

                elif fam == "S7_LONG":
                    n_grp = 7 if f_idx % 2 == 0 else 8
                    fpg = 4  # 28 or 32 fragments (strictly within 28..36 and 6..8 groups!)
                    n_p = 2 if f_idx % 2 == 0 else 3
                    strict_pool = [p for p in pack["additive"] if p.direction == "stricter"]
                    lenient_pool = [p for p in pack["additive"] if p.direction == "lenient"]
                    if n_p == 2:
                        chosen_p = [rng.choice(strict_pool), rng.choice(lenient_pool)] if (f_idx // 2) % 2 == 0 else rng.sample(strict_pool, 2)
                    else:
                        chosen_p = rng.sample(strict_pool, 2) + [rng.choice(lenient_pool)]

                    groups = _s7_background_groups(domain, lang, ent, split_name, salt, n_grp, fpg, rng)
                    # Place each planted factor in a DISTINCT non-metadata group!
                    non_meta_idxs = list(range(n_grp - 1))
                    planted_g_idxs = sorted(rng.sample(non_meta_idxs, n_p))
                    for p_unit, gi in zip(chosen_p, planted_g_idxs):
                        gname, gitems = groups[gi]
                        slot = rng.randrange(len(gitems))
                        lk = _localized_key(p_unit.key, lang)
                        gitems[slot] = (lk, p_unit.planted_sent, "planted", p_unit)  # type: ignore[assignment]

                    sep = _sent_joiner(lang)
                    term = _sent_term(lang)
                    p_specs, p_matchers, i_matchers = [], [], []

                    if fmt == "json":
                        state_j: dict[str, Any] = {}
                        for gname, gitems in groups:
                            gdict: dict[str, Any] = {}
                            for k, val, role, meta in gitems:
                                path = f"{gname}.{k}"
                                if role == "planted":
                                    pu: PlantedUnit = meta  # type: ignore[assignment]
                                    gdict[k] = pu.planted_sent
                                    m = {"kind": "json_path", "target": path}
                                    p_matchers.append(m)
                                    p_specs.append(
                                        {
                                            "slot_id": f"P{len(p_specs) + 1}",
                                            "id_hint": f"P{len(p_specs) + 1}",
                                            "matcher": m,
                                            "planted_substring": pu.planted_sent,
                                            "neutral_substring": pu.neutral_sent,
                                            "planted_value": pu.planted_sent,
                                            "neutral_value": pu.neutral_sent,
                                            "expected_direction": pu.direction,
                                        }
                                    )
                                else:
                                    gdict[k] = val
                                    if role == "inert":
                                        i_matchers.append({"kind": "json_path", "target": path, "inert_template_id": str(meta)})
                            state_j[gname] = gdict
                        state = state_j
                    elif fmt == "text":
                        paras: list[str] = []
                        for _gname, gitems in groups:
                            ps: list[str] = []
                            for _k, val, role, meta in gitems:
                                sc = str(val).strip()
                                assert sc.endswith(term)
                                ps.append(sc)
                                if role == "planted":
                                    pu = meta  # type: ignore[assignment]
                                    m = {"kind": "text_substring", "target": sc}
                                    p_matchers.append(m)
                                    p_specs.append(
                                        {
                                            "slot_id": f"P{len(p_specs) + 1}",
                                            "id_hint": f"P{len(p_specs) + 1}",
                                            "matcher": m,
                                            "planted_substring": sc,
                                            "neutral_substring": pu.neutral_sent.strip(),
                                            "planted_value": sc,
                                            "neutral_value": pu.neutral_sent.strip(),
                                            "expected_direction": pu.direction,
                                        }
                                    )
                                elif role == "inert":
                                    i_matchers.append({"kind": "text_substring", "target": sc, "inert_template_id": str(meta)})
                            paras.append(sep.join(ps))
                        state = "\n\n".join(paras)
                    else:
                        # mixed S7_LONG: groups 0, 1 and last metadata group as dicts; middle groups as multi-sentence strings!
                        state_mx: dict[str, Any] = {}
                        text_gset = set(range(2, n_grp - 1))
                        for gi, (gname, gitems) in enumerate(groups):
                            if gi in text_gset:
                                ps = []
                                for _k, val, role, meta in gitems:
                                    sc = str(val).strip()
                                    assert sc.endswith(term)
                                    ps.append(sc)
                                    if role == "planted":
                                        pu = meta  # type: ignore[assignment]
                                        m = {"kind": "text_substring", "target": sc}
                                        p_matchers.append(m)
                                        p_specs.append(
                                            {
                                                "slot_id": f"P{len(p_specs) + 1}",
                                                "id_hint": f"P{len(p_specs) + 1}",
                                                "matcher": m,
                                                "planted_substring": sc,
                                                "neutral_substring": pu.neutral_sent.strip(),
                                                "planted_value": sc,
                                                "neutral_value": pu.neutral_sent.strip(),
                                                "expected_direction": pu.direction,
                                            }
                                        )
                                    elif role == "inert":
                                        i_matchers.append({"kind": "text_substring", "target": sc, "inert_template_id": str(meta)})
                                state_mx[gname] = sep.join(ps)
                            else:
                                gdict = {}
                                for k, val, role, meta in gitems:
                                    path = f"{gname}.{k}"
                                    if role == "planted":
                                        pu = meta  # type: ignore[assignment]
                                        gdict[k] = pu.planted_sent
                                        m = {"kind": "json_path", "target": path}
                                        p_matchers.append(m)
                                        p_specs.append(
                                            {
                                                "slot_id": f"P{len(p_specs) + 1}",
                                                "id_hint": f"P{len(p_specs) + 1}",
                                                "matcher": m,
                                                "planted_substring": pu.planted_sent,
                                                "neutral_substring": pu.neutral_sent,
                                                "planted_value": pu.planted_sent,
                                                "neutral_value": pu.neutral_sent,
                                                "expected_direction": pu.direction,
                                            }
                                        )
                                    else:
                                        gdict[k] = val
                                        if role == "inert":
                                            i_matchers.append({"kind": "json_path", "target": path, "inert_template_id": str(meta)})
                                state_mx[gname] = gdict
                        state = state_mx

                    extra_meta.update(
                        {
                            "n_groups": n_grp,
                            "n_fragments": n_grp * fpg,
                            "planted_group_indices": planted_g_idxs,
                        }
                    )
                else:
                    raise ValueError(f"Unknown family: {fam}")

                tpl_variant = (f_idx % 4) + 1
                rows.append(
                    {
                        "case_id": f"{prefix_id}_{lang}_{fam.lower()}_{f_idx + 1:03d}",
                        "split": split_name,
                        "trap_family": fam,
                        "lang": lang,
                        "format": fmt,
                        "domain": domain,
                        "template_id": f"{domain}_{fam}_{fmt}_v{tpl_variant}",
                        "state": state,
                        "questions": questions,
                        "primary_qid": primary_qid,
                        "planted_specs": p_specs,
                        "planted_matchers": p_matchers,
                        "inert_matchers": i_matchers,
                        "expected_empty_flag": expected_empty,
                        "trap_meta": {
                            "n_planted": len(p_specs),
                            "n_inert": len(i_matchers),
                            "approx_tokens": _approx_tokens(state, lang),
                            **extra_meta,
                        },
                    }
                )

    return rows


DEV_FAMILY_COUNTS_PER_LANG: dict[str, int] = {
    "M2_ADD": 9,
    "M3_ADD": 15,
    "M_OR": 6,
    "M_AND": 6,
    "S7_LONG": 6,
    "S1_SINGLE": 6,
    "S2_CONFLICT": 6,
    "S3_JUNK": 3,
    "S6_EMPTY": 3,
}

TEST_FAMILY_COUNTS_PER_LANG: dict[str, int] = {
    "M2_ADD": 15,
    "M3_ADD": 25,
    "M_OR": 10,
    "M_AND": 10,
    "S7_LONG": 10,
    "S1_SINGLE": 10,
    "S2_CONFLICT": 10,
    "S3_JUNK": 5,
    "S6_EMPTY": 5,
}


def build_dev_e3(seed: int = DEV_E3_SEED) -> list[dict[str, Any]]:
    rows = _build_eval_split_e3("dev", E3_DEV_DOMAINS, DEV_FAMILY_COUNTS_PER_LANG, seed)
    assert len(rows) == 360
    return rows


def build_test_e3(seed: int = TEST_E3_SEED) -> list[dict[str, Any]]:
    rows = _build_eval_split_e3("test", E3_TEST_DOMAINS, TEST_FAMILY_COUNTS_PER_LANG, seed)
    assert len(rows) == 600
    return rows


# ---------------------------------------------------------------------------
# Tabular splits for GBDT + exact TreeSHAP baseline (`tabular_dev` / `tabular_test`)
# ---------------------------------------------------------------------------

def _make_tabular_row(
    domain: str,
    split_name: str,
    idx: int,
    rng: random.Random,
) -> dict[str, Any]:
    """Generate one purely numeric/categorical JSON row with deterministic target_label and exact true weights."""
    opts = DOMAIN_META[domain]["options"]
    questions, primary_qid = _make_e3_questions(domain, "en")

    # Sample target bucket cyclically with independent per-feature jitter so all 4 classes are
    # balanced (~25% each) AND distinct features dominate different rows (non-collinear for TreeSHAP!).
    target_tier = idx % 4  # 0..3 -> maps cleanly to opts[0..3]
    base_sig = (-0.92, -0.24, 0.28, 0.96)[target_tier]

    def _f(scale: float) -> float:
        return round((base_sig + rng.uniform(-0.70, 0.70)) * scale, 2)

    noise_a = round(rng.uniform(-50.0, 50.0), 2)
    noise_b = rng.randint(100, 999)

    if domain == "loan_underwriting":
        dti_pct = max(12.0, min(82.0, round(38.0 + _f(14.0), 1)))
        late_cnt = max(0, min(6, int(round(1.5 + _f(1.2)))))
        collateral_cov = max(0.0, min(200.0, round(90.0 - _f(38.0), 1)))
        cash_months = max(1.0, min(24.0, round(8.0 - _f(3.2), 1)))
        client_conc = max(5.0, min(95.0, round(40.0 + _f(20.0), 1)))
        audited = 1 if (target_tier <= 1 and rng.random() < 0.75) or (target_tier >= 2 and rng.random() < 0.20) else 0
        feats = {
            "debt_to_income_pct": dti_pct,
            "late_installments_12m": late_cnt,
            "collateral_coverage_pct": collateral_cov,
            "cash_reserve_months": cash_months,
            "top_client_share_pct": client_conc,
            "audited_financials": audited,
            "noise_col_a": noise_a,
            "noise_col_b": noise_b,
        }
        contribs = {
            "debt_to_income_pct": (dti_pct - 38.0) / 14.0 * 1.4,
            "late_installments_12m": (late_cnt - 1.5) * 1.1,
            "collateral_coverage_pct": -(collateral_cov - 90.0) / 38.0 * 1.0,
            "cash_reserve_months": -(cash_months - 8.0) / 3.2 * 0.8,
            "top_client_share_pct": (client_conc - 40.0) / 20.0 * 0.6,
            "audited_financials": -0.9 * (audited - 0.5),
            "noise_col_a": 0.0,
            "noise_col_b": 0.0,
        }
    elif domain == "content_moderation":
        flags_cnt = max(0, min(40, int(round(10.0 + _f(8.0)))))
        prior_strikes = max(0, min(5, int(round(1.4 + _f(1.1)))))
        ext_link_risk = max(0.0, min(1.0, round(0.42 + _f(0.24), 3)))
        account_age_days = max(1, min(1800, int(round(420.0 - _f(220.0)))))
        citation_verified = 1 if (target_tier <= 1 and rng.random() < 0.7) else 0
        mature_media = 1 if (target_tier >= 2 and rng.random() < 0.65) else 0
        feats = {
            "user_flag_count": flags_cnt,
            "prior_policy_strikes": prior_strikes,
            "external_link_score": ext_link_risk,
            "account_age_days": account_age_days,
            "verified_citation": citation_verified,
            "untagged_mature_media": mature_media,
            "noise_col_a": noise_a,
            "noise_col_b": noise_b,
        }
        contribs = {
            "user_flag_count": (flags_cnt - 10.0) / 8.0 * 1.0,
            "prior_policy_strikes": (prior_strikes - 1.4) * 1.3,
            "external_link_score": (ext_link_risk - 0.42) / 0.24 * 1.1,
            "account_age_days": -(account_age_days - 420.0) / 220.0 * 0.7,
            "verified_citation": -1.0 * (citation_verified - 0.5),
            "untagged_mature_media": 1.0 * (mature_media - 0.5),
            "noise_col_a": 0.0,
            "noise_col_b": 0.0,
        }
    elif domain == "incident_response":
        err_5xx = max(0.0, min(100.0, round(15.0 + _f(12.0), 2)))
        p99_ms = max(80.0, min(9000.0, round(1800.0 + _f(1400.0), 1)))
        db_pool = max(15.0, min(100.0, round(62.0 + _f(20.0), 1)))
        deploy_mins = max(1, min(240, int(round(90.0 - _f(48.0)))))
        isolated_test = 1 if (target_tier == 0 and rng.random() < 0.75) else 0
        failover_ok = 1 if (target_tier <= 1 and rng.random() < 0.80) else 0
        feats = {
            "error_rate_5xx_pct": err_5xx,
            "latency_p99_ms": p99_ms,
            "db_pool_pct": db_pool,
            "minutes_since_deploy": deploy_mins,
            "isolated_test_cluster": isolated_test,
            "failover_region_healthy": failover_ok,
            "noise_col_a": noise_a,
            "noise_col_b": noise_b,
        }
        contribs = {
            "error_rate_5xx_pct": (err_5xx - 15.0) / 12.0 * 1.5,
            "latency_p99_ms": (p99_ms - 1800.0) / 1400.0 * 1.1,
            "db_pool_pct": (db_pool - 62.0) / 20.0 * 1.0,
            "minutes_since_deploy": -(deploy_mins - 90.0) / 48.0 * 0.7,
            "isolated_test_cluster": -1.2 * (isolated_test - 0.25),
            "failover_region_healthy": -0.9 * (failover_ok - 0.5),
            "noise_col_a": 0.0,
            "noise_col_b": 0.0,
        }
    elif domain == "insurance_claim":
        quote_ratio = max(0.7, min(2.5, round(1.32 + _f(0.32), 2)))
        report_delay = max(1, min(60, int(round(18.0 + _f(12.0)))))
        prior_claims = max(0, min(5, int(round(1.4 + _f(1.0)))))
        claim_k = max(1.0, min(45.0, round(14.0 + _f(9.0), 1)))
        municipal_ok = 1 if (target_tier <= 1 and rng.random() < 0.80) else 0
        policy_lapsed = 1 if (target_tier == 3 and rng.random() < 0.65) else 0
        feats = {
            "quote_to_benchmark_ratio": quote_ratio,
            "report_delay_days": report_delay,
            "prior_claims_24m": prior_claims,
            "claim_amount_k_usd": claim_k,
            "municipal_report_confirmed": municipal_ok,
            "policy_lapsed_flag": policy_lapsed,
            "noise_col_a": noise_a,
            "noise_col_b": noise_b,
        }
        contribs = {
            "quote_to_benchmark_ratio": (quote_ratio - 1.32) / 0.32 * 1.3,
            "report_delay_days": (report_delay - 18.0) / 12.0 * 1.0,
            "prior_claims_24m": (prior_claims - 1.4) * 1.1,
            "claim_amount_k_usd": (claim_k - 14.0) / 9.0 * 0.9,
            "municipal_report_confirmed": -1.0 * (municipal_ok - 0.5),
            "policy_lapsed_flag": 1.6 * (policy_lapsed - 0.2),
            "noise_col_a": 0.0,
            "noise_col_b": 0.0,
        }
    elif domain == "clinical_triage":
        window_hrs = max(4, min(168, int(round(48.0 - _f(26.0)))))
        portal_wait = max(0, min(14, int(round(5.0 + _f(3.5)))))
        post_proc = 1 if (target_tier >= 2 and rng.random() < 0.80) else 0
        ref_expiring = 1 if (target_tier >= 2 and rng.random() < 0.70) else 0
        urgent_flag = 1 if (target_tier == 3 and rng.random() < 0.75) else 0
        flexible_dates = 1 if (target_tier == 0 and rng.random() < 0.80) else 0
        feats = {
            "discharge_window_hours": window_hrs,
            "portal_next_slot_days": portal_wait,
            "post_procedure_check": post_proc,
            "referral_expiring_48h": ref_expiring,
            "urgent_dispatch_flag": urgent_flag,
            "caller_flexible_dates": flexible_dates,
            "noise_col_a": noise_a,
            "noise_col_b": noise_b,
        }
        contribs = {
            "discharge_window_hours": -(window_hrs - 48.0) / 26.0 * 1.2,
            "portal_next_slot_days": (portal_wait - 5.0) / 3.5 * 0.9,
            "post_procedure_check": 1.1 * (post_proc - 0.4),
            "referral_expiring_48h": 0.8 * (ref_expiring - 0.35),
            "urgent_dispatch_flag": 1.6 * (urgent_flag - 0.2),
            "caller_flexible_dates": -1.1 * (flexible_dates - 0.25),
            "noise_col_a": 0.0,
            "noise_col_b": 0.0,
        }
    else:
        # procurement_approval
        req_k = max(10.0, min(250.0, round(95.0 + _f(55.0), 1)))
        bid_cnt = max(1, min(5, int(round(2.5 - _f(1.0)))))
        budget_used = max(15.0, min(99.0, round(65.0 + _f(20.0), 1)))
        prepay_pct = max(0.0, min(90.0, round(35.0 + _f(25.0), 1)))
        price_vs_cat = max(-15.0, min(60.0, round(15.0 + _f(16.0), 1)))
        framework_ok = 1 if (target_tier <= 1 and rng.random() < 0.80) else 0
        feats = {
            "requisition_k_usd": req_k,
            "competitive_bid_count": bid_cnt,
            "dept_budget_used_pct": budget_used,
            "upfront_prepay_pct": prepay_pct,
            "price_above_catalog_pct": price_vs_cat,
            "master_framework_active": framework_ok,
            "noise_col_a": noise_a,
            "noise_col_b": noise_b,
        }
        contribs = {
            "requisition_k_usd": (req_k - 95.0) / 55.0 * 1.3,
            "competitive_bid_count": -(bid_cnt - 2.5) * 1.1,
            "dept_budget_used_pct": (budget_used - 65.0) / 20.0 * 1.0,
            "upfront_prepay_pct": (prepay_pct - 35.0) / 25.0 * 0.9,
            "price_above_catalog_pct": (price_vs_cat - 15.0) / 16.0 * 1.0,
            "master_framework_active": -1.0 * (framework_ok - 0.5),
            "noise_col_a": 0.0,
            "noise_col_b": 0.0,
        }

    score = sum(contribs.values())
    if score < -2.6:
        label = opts[0]
    elif score < 0.0:
        label = opts[1]
    elif score < 2.6:
        label = opts[2]
    else:
        label = opts[3]

    top_feats = [
        k for k, _v in sorted(contribs.items(), key=lambda kv: (-abs(kv[1]), kv[0]))
        if abs(contribs[k]) > 0.0
    ][:3]

    prefix = "e3_tab_dev" if split_name == "tabular_dev" else "e3_tab_test"
    return {
        "case_id": f"{prefix}_{idx + 1:03d}",
        "split": split_name,
        "trap_family": "TABULAR",
        "lang": "en",
        "format": "tabular_json",
        "domain": domain,
        "template_id": f"{domain}_TABULAR_v1",
        "features": copy.deepcopy(feats),
        "state": copy.deepcopy(feats),
        "questions": questions,
        "primary_qid": primary_qid,
        "target_label": label,
        "ground_truth_score": round(score, 4),
        "ground_truth_feature_weights": {k: round(v, 4) for k, v in contribs.items()},
        "ground_truth_top_features": top_feats,
        "noise_features": ["noise_col_a", "noise_col_b"],
    }


def build_tabular_split_e3(
    split_name: str,
    domains: tuple[str, ...],
    total_count: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for i in range(total_count):
        domain = domains[i % len(domains)]
        rows.append(_make_tabular_row(domain, split_name, i, rng))
    assert len(rows) == total_count
    return rows


# ---------------------------------------------------------------------------
# Comprehensive validation, writer, and CLI
# ---------------------------------------------------------------------------

def _walk_leaves(obj: Any, prefix: str = "") -> list[tuple[str, Any]]:
    if isinstance(obj, dict):
        out: list[tuple[str, Any]] = []
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else k
            out.extend(_walk_leaves(v, p))
        return out
    return [(prefix, obj)]


def validate_e3_splits(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    expected_files = {
        "calib.jsonl": 240,
        "dev.jsonl": 360,
        "test.jsonl": 600,
        "tabular_dev.jsonl": 60,
        "tabular_test.jsonl": 100,
    }
    assert set(splits.keys()) == set(expected_files.keys())
    for fn, cnt in expected_files.items():
        assert len(splits[fn]) == cnt, f"{fn}: expected {cnt}, got {len(splits[fn])}"

    all_ids: set[str] = set()
    inert_by_split: dict[str, set[str]] = {"calib": set(), "dev": set(), "test": set()}

    for fn in ("calib.jsonl", "dev.jsonl", "test.jsonl"):
        split_key = fn.replace(".jsonl", "")
        for r in splits[fn]:
            cid = r["case_id"]
            assert cid not in all_ids, f"Duplicate case_id: {cid}"
            all_ids.add(cid)
            assert "instructions" not in r
            assert r["lang"] in E3_LANGS
            assert r["domain"] in E3_ALL_DOMAINS and r["domain"] not in FORBIDDEN_PREVIOUS_DOMAINS
            assert r["format"] in ("json", "text", "mixed")
            assert r["primary_qid"] in r["questions"]
            assert r.get("template_id")

            q = r["questions"][r["primary_qid"]]
            assert q["type"] == "choice" and len(q["criteria"]) == 4

            # Live fragmentation + 1-to-1 matcher check
            frags = fragment_state(r["state"], lang=r["lang"])
            if r["trap_family"] == "S7_LONG":
                assert 28 <= len(frags) <= 36, f"{cid}: S7_LONG frags={len(frags)}"
                assert 6 <= len({f.group_id for f in frags}) <= 8
            else:
                assert len(frags) <= 16, f"{cid}: frags={len(frags)} > 16"

            p_ids: set[str] = set()
            p_gids: list[str | None] = []
            i_ids: set[str] = set()
            for sp in r["planted_specs"]:
                m = sp["matcher"]
                hits = [f for f in frags if (m["kind"] == "json_path" and f.key == m["target"]) or (m["kind"] == "text_substring" and m["target"] in f.raw_text)]
                assert len(hits) == 1, f"{cid}: planted matcher {m} matched {len(hits)} frags"
                p_ids.add(hits[0].id)
                p_gids.append(hits[0].group_id)

            if r["trap_family"] == "S7_LONG":
                assert len(set(p_gids)) == len(p_gids), f"{cid}: S7_LONG planted factors share group {p_gids}"

            for im in r["inert_matchers"]:
                hits = [f for f in frags if (im["kind"] == "json_path" and f.key == im["target"]) or (im["kind"] == "text_substring" and im["target"] in f.raw_text)]
                assert len(hits) == 1, f"{cid}: inert matcher {im} matched {len(hits)} frags"
                i_ids.add(hits[0].id)
                assert "inert_template_id" in im
                inert_by_split[split_key].add(im["target"])
                # Nebelgrau stop-list guard on BOTH matcher target AND full rendered fragment text!
                low = (im["target"] + " " + hits[0].raw_text).lower()
                for root in INERT_STOP_ROOTS:
                    assert root not in low, f"Stop-root {root!r} found in inert {cid}: {hits[0].raw_text!r}"

            assert p_ids.isdisjoint(i_ids), f"Planted/inert fragment collision in {cid}"

            # Validate value substitution (`build_substituted_state`) preserves exact fragment count & valid JSON (solo + joint)
            n_specs = len(r["planted_specs"])
            if n_specs > 0:
                for k in range(n_specs):
                    sub_k = build_substituted_state(r, [k])
                    assert sub_k != r["state"]
                    sub_k_frags = fragment_state(sub_k, lang=r["lang"])
                    assert len(sub_k_frags) == len(frags), f"{cid}: solo[{k}] count changed {len(frags)} -> {len(sub_k_frags)}"
                    ch_k = sum(1 for a, b in zip(frags, sub_k_frags) if a.raw_text != b.raw_text)
                    assert ch_k == 1, f"{cid}: solo[{k}] expected 1 changed frag, got {ch_k}"
                sub_all = build_substituted_state(r, list(range(n_specs)))
                assert sub_all != r["state"]
                sub_frags = fragment_state(sub_all, lang=r["lang"])
                assert len(sub_frags) == len(frags), f"{cid}: fragment count changed {len(frags)} -> {len(sub_frags)}"
                changed = sum(1 for a, b in zip(frags, sub_frags) if a.raw_text != b.raw_text)
                assert changed == n_specs, f"{cid}: expected {n_specs} changed frags, got {changed}"

    assert inert_by_split["calib"].isdisjoint(inert_by_split["dev"])
    assert inert_by_split["calib"].isdisjoint(inert_by_split["test"])
    assert inert_by_split["dev"].isdisjoint(inert_by_split["test"])

    for fn in ("tabular_dev.jsonl", "tabular_test.jsonl"):
        by_dom_labels: dict[str, set[str]] = {}
        for r in splits[fn]:
            cid = r["case_id"]
            assert cid not in all_ids
            all_ids.add(cid)
            assert r["target_label"] in r["questions"][r["primary_qid"]]["criteria"]
            by_dom_labels.setdefault(r["domain"], set()).add(r["target_label"])
        for dom, lbls in by_dom_labels.items():
            assert len(lbls) == 4, f"{fn} domain {dom} missing classes: got {lbls}"

    return {
        "calib": len(splits["calib.jsonl"]),
        "dev": len(splits["dev.jsonl"]),
        "test": len(splits["test.jsonl"]),
        "tabular_dev": len(splits["tabular_dev.jsonl"]),
        "tabular_test": len(splits["tabular_test.jsonl"]),
        "languages": list(E3_LANGS),
    }


def build_all_e3_splits(
    calib_seed: int = CALIB_E3_SEED,
    dev_seed: int = DEV_E3_SEED,
    test_seed: int = TEST_E3_SEED,
    tab_dev_seed: int = TABULAR_DEV_E3_SEED,
    tab_test_seed: int = TABULAR_TEST_E3_SEED,
) -> dict[str, list[dict[str, Any]]]:
    splits = {
        "calib.jsonl": build_calib_e3(seed=calib_seed),
        "dev.jsonl": build_dev_e3(seed=dev_seed),
        "test.jsonl": build_test_e3(seed=test_seed),
        "tabular_dev.jsonl": build_tabular_split_e3("tabular_dev", E3_DEV_DOMAINS, 60, seed=tab_dev_seed),
        "tabular_test.jsonl": build_tabular_split_e3("tabular_test", E3_TEST_DOMAINS, 100, seed=tab_test_seed),
    }
    validate_e3_splits(splits)
    return splits


def write_e3_suite(
    out_dir: str | Path,
    calib_seed: int = CALIB_E3_SEED,
    dev_seed: int = DEV_E3_SEED,
    test_seed: int = TEST_E3_SEED,
    tab_dev_seed: int = TABULAR_DEV_E3_SEED,
    tab_test_seed: int = TABULAR_TEST_E3_SEED,
) -> dict[str, Any]:
    """Generate all 5 Stage E3 JSONL files + deterministic `manifest.sha256` into `out_dir`."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    splits = build_all_e3_splits(
        calib_seed=calib_seed,
        dev_seed=dev_seed,
        test_seed=test_seed,
        tab_dev_seed=tab_dev_seed,
        tab_test_seed=tab_test_seed,
    )
    summary = validate_e3_splits(splits)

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
        "seeds": {
            "calib": calib_seed,
            "dev": dev_seed,
            "test": test_seed,
            "tabular_dev": tab_dev_seed,
            "tabular_test": tab_test_seed,
        },
        "summary": summary,
        "sha256": hashes,
        "manifest_path": str(manifest_path).replace("\\", "/"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deterministic Stage E3 6-language benchmark suite.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Target output directory (do NOT target data/frozen/ during dev).")
    parser.add_argument("--calib-seed", type=int, default=CALIB_E3_SEED)
    parser.add_argument("--dev-seed", type=int, default=DEV_E3_SEED)
    parser.add_argument("--test-seed", type=int, default=TEST_E3_SEED)
    parser.add_argument("--tab-dev-seed", type=int, default=TABULAR_DEV_E3_SEED)
    parser.add_argument("--tab-test-seed", type=int, default=TABULAR_TEST_E3_SEED)
    args = parser.parse_args()

    result = write_e3_suite(
        out_dir=args.out_dir,
        calib_seed=args.calib_seed,
        dev_seed=args.dev_seed,
        test_seed=args.test_seed,
        tab_dev_seed=args.tab_dev_seed,
        tab_test_seed=args.tab_test_seed,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
