# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Write the case study's synthetic data into labs/data/. Standard library only, fixed seed.

The municipality's request intake receives free-text requests in English, Modern Standard
Arabic and Gulf dialect. Every request is invented: the city, its districts, streets and
landmarks are numbered codes (District 7, Street 412, School 14), assets carry letter-prefixed
codes (LP-0412), requesters are citizen file codes (CF-004512) and the contact numbers use the
unassigned country code +999, so none of them can be a real number. No person or place names.

    uv run prepare_data.py            # from labs/

Files written (all UTF-8, LF):
    data/requests.jsonl      2,000 labelled and annotated requests with a supplied group split
    data/queries.jsonl       50 search queries (25 English, 25 Arabic) with their relevant requests
    data/parallel.jsonl      50 parallel triples: English, Modern Standard Arabic, Gulf dialect
    data/departments.json    the eight departments and what each handles
Planted problems are listed in the course README, under "Case study".
"""
from __future__ import annotations

import json
import random
from pathlib import Path

SEED = 20270
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

DEPARTMENTS = {
    "ROADS": "Roads and pavements: potholes, broken asphalt, damaged pavement tiles",
    "LIGHT": "Street lighting: lamps that are off, flickering or on in daytime",
    "WASTE": "Waste collection: full containers, uncollected rubbish, dumped items, smells",
    "PARKS": "Parks and green spaces: trees, irrigation, playground equipment",
    "DRAIN": "Stormwater drainage: flooding, blocked drains, missing manhole covers",
    "BUILD": "Building control: unlicensed construction, unsafe buildings, construction debris",
    "FOOD": "Food and health inspection: hygiene in restaurants and shops, expired food, pests",
    "SIGNS": "Traffic signs and signals: faulty signals, fallen signs, faded road markings",
}

# Asset code prefix per department (None: the department's requests carry no asset code)
ASSET_PREFIX = {"LIGHT": "LP", "WASTE": "WC", "DRAIN": "MH", "SIGNS": "TS"}

# Hand-written templates. {loc}: a location phrase; {asset}: an asset code; {when}: a time phrase.
# Keys: en, msa (Modern Standard Arabic), gulf (Gulf dialect).
ISSUES = {
    "pothole": ("ROADS", {
        "en": ["There is a deep pothole {loc}, it has been there {when}.",
               "Big hole in the road {loc}, cars swerve to avoid it."],
        "msa": ["توجد حفرة عميقة {loc} {when}.",
                "حفرة كبيرة في الشارع {loc} تسبب خطرا على السيارات."],
        "gulf": ["فيه حفرة كبيرة {loc} {when} والسيارات تتضرر."]}),
    "asphalt": ("ROADS", {
        "en": ["The asphalt is cracked and broken {loc} {when}.",
               "Road surface is breaking up {loc}, the tyres get damaged."],
        "msa": ["الأسفلت متشقق ومتكسر {loc} {when}."],
        "gulf": ["الزفلت مكسر {loc} {when}."]}),
    "pavement": ("ROADS", {
        "en": ["The pavement tiles are broken {loc}, people trip on them."],
        "msa": ["بلاط الرصيف مكسور {loc} ويتعثر به المشاة."],
        "gulf": ["بلاط الرصيف مكسر {loc} والناس تطيح."]}),
    "lamp_out": ("LIGHT", {
        "en": ["Street light {asset} is not working {loc} {when}.",
               "The lights are off {loc}, the street is dark at night."],
        "msa": ["عمود الإنارة {asset} لا يعمل {loc} {when}.",
                "الإنارة مطفأة {loc} والشارع مظلم ليلا."],
        "gulf": ["عمود الإنارة {asset} طافي {loc} {when}.",
                 "الشارع ظلام {loc}، اللمبات كلها طافية."]}),
    "lamp_flicker": ("LIGHT", {
        "en": ["The lamp on pole {asset} keeps flickering {loc}."],
        "msa": ["مصباح العمود {asset} يومض باستمرار {loc}."],
        "gulf": ["لمبة العمود {asset} تطفي وتشتغل {loc}."]}),
    "lamp_day": ("LIGHT", {
        "en": ["Street lights stay on during the day {loc} {when}."],
        "msa": ["أعمدة الإنارة تبقى مضاءة في النهار {loc} {when}."],
        "gulf": ["الأنوار شغالة طول النهار {loc} {when}."]}),
    "bin_full": ("WASTE", {
        "en": ["The waste container {asset} is overflowing {loc} {when}.",
               "Rubbish has not been collected {loc} {when}."],
        "msa": ["حاوية النفايات {asset} ممتلئة وتفيض {loc} {when}.",
                "لم تجمع النفايات {loc} {when}."],
        "gulf": ["الحاوية {asset} مليانة وطافحة {loc} {when}.",
                 "الزبالة ما انشالت {loc} {when}."]}),
    "dumping": ("WASTE", {
        "en": ["Someone dumped old furniture on the pavement {loc}."],
        "msa": ["تم رمي أثاث قديم على الرصيف {loc}."],
        "gulf": ["أحد رمى عفش قديم على الرصيف {loc}."]}),
    "bin_smell": ("WASTE", {
        "en": ["Bad smell from the bins {loc} {when}."],
        "msa": ["رائحة كريهة من الحاويات {loc} {when}."],
        "gulf": ["ريحة الحاويات مو طبيعية {loc} {when}."]}),
    "tree": ("PARKS", {
        "en": ["A tree branch has fallen across the path {loc}."],
        "msa": ["سقط غصن شجرة على الممر {loc}."],
        "gulf": ["غصن شجرة طاح على الممشى {loc}."]}),
    "irrigation": ("PARKS", {
        "en": ["The sprinklers in the garden are broken and water is wasted {loc} {when}."],
        "msa": ["رشاشات الري في الحديقة معطلة والماء يهدر {loc} {when}."],
        "gulf": ["رشاشات الحديقة خربانة والموية تهدر {loc} {when}."]}),
    "playground": ("PARKS", {
        "en": ["A swing in the playground is broken {loc}, children could get hurt."],
        "msa": ["إحدى الأراجيح في ملعب الأطفال مكسورة {loc}."],
        "gulf": ["المرجيحة في ملعب الأطفال مكسورة {loc} وخطر على العيال."]}),
    "flooding": ("DRAIN", {
        "en": ["Rain water is pooling and the street is flooded {loc} {when}."],
        "msa": ["تتجمع مياه الأمطار والشارع غارق {loc} {when}."],
        "gulf": ["موية المطر متجمعة والشارع غرقان {loc} {when}."]}),
    "drain_block": ("DRAIN", {
        "en": ["The drain is blocked {loc} and water does not go down."],
        "msa": ["فتحة تصريف المياه مسدودة {loc}."],
        "gulf": ["البالوعة مسدودة {loc} والموية ما تنزل."]}),
    "manhole": ("DRAIN", {
        "en": ["Manhole cover {asset} is missing on the road {loc}, it is dangerous."],
        "msa": ["غطاء غرفة التفتيش {asset} مفقود في الطريق {loc} وهذا خطر."],
        "gulf": ["غطا المنهول {asset} مو موجود بالطريق {loc}، خطر."]}),
    "unlicensed": ("BUILD", {
        "en": ["Construction work without a visible permit {loc}, they work late at night."],
        "msa": ["أعمال بناء دون ترخيص ظاهر {loc} ويعملون حتى وقت متأخر ليلا."],
        "gulf": ["فيه بناء بدون رخصة {loc} ويشتغلون لين آخر الليل."]}),
    "unsafe_wall": ("BUILD", {
        "en": ["A wall of an old building is leaning and may fall {loc}."],
        "msa": ["جدار مبنى قديم مائل وقد يسقط {loc}."],
        "gulf": ["جدار بيت قديم مايل وبيطيح {loc}."]}),
    "debris": ("BUILD", {
        "en": ["Building debris and rubble left on the street after construction {loc} {when}."],
        "msa": ["مخلفات بناء متروكة في الشارع بعد أعمال إنشاء {loc} {when}."],
        "gulf": ["مخلفات بناء مرمية بالشارع بعد الشغل {loc} {when}."]}),
    "hygiene": ("FOOD", {
        "en": ["The restaurant {loc} is dirty and the kitchen staff wear no gloves."],
        "msa": ["المطعم {loc} غير نظيف والعاملون في المطبخ لا يلبسون القفازات."],
        "gulf": ["المطعم {loc} وصخ والعمال ما يلبسون قفازات."]}),
    "expired": ("FOOD", {
        "en": ["A shop {loc} sells expired food, I bought a product past its date {when}."],
        "msa": ["محل {loc} يبيع أغذية منتهية الصلاحية {when}."],
        "gulf": ["البقالة {loc} تبيع أغراض منتهية {when}."]}),
    "pests": ("FOOD", {
        "en": ["I saw cockroaches in the bakery {loc}."],
        "msa": ["شاهدت صراصير في المخبز {loc}."],
        "gulf": ["شفت صراصير في المخبز {loc}."]}),
    "signal": ("SIGNS", {
        "en": ["Traffic signal {asset} is stuck on red {loc} {when}."],
        "msa": ["إشارة المرور {asset} عالقة على الأحمر {loc} {when}."],
        "gulf": ["الإشارة {asset} واقفة على الأحمر {loc} {when}."]}),
    "sign_down": ("SIGNS", {
        "en": ["The stop sign has fallen down {loc}."],
        "msa": ["سقطت لوحة قف {loc}."],
        "gulf": ["لوحة قف طايحة {loc}."]}),
    "crossing": ("SIGNS", {
        "en": ["The pedestrian crossing paint has faded {loc}, drivers do not stop."],
        "msa": ["طلاء ممر المشاة باهت {loc} ولا يتوقف السائقون."],
        "gulf": ["خطوط المشاة ممسوحة {loc} والسواقين ما يوقفون."]}),
}

# Indirect phrasings: the problem told by its effect, without the department's usual words. They occur
# in the dev and test splits only (new citizens phrase things differently from the labelled history);
# the course encoder's separate pretraining corpus holds them in English and Modern Standard Arabic.
HINTS = {
    "ROADS": {"en": ["My car tyre burst because of the road {loc} {when}.",
                     "Driving {loc} shakes the whole car, please fix it."],
              "msa": ["انفجر إطار سيارتي بسبب الطريق {loc} {when}.",
                      "القيادة {loc} صعبة جدا والسيارة تهتز."],
              "gulf": ["كفر سيارتي انفجر من الطريق {loc} {when}."]},
    "LIGHT": {"en": ["It is pitch dark at night {loc}, we cannot see anything {when}.",
                     "Nobody walks {loc} after sunset because it is completely dark."],
              "msa": ["المكان مظلم تماما في الليل {loc} ولا نرى شيئا {when}.",
                      "لا أحد يمشي {loc} بعد الغروب بسبب الظلام."],
              "gulf": ["الدنيا ظلمة بالليل {loc} وما نشوف شي {when}."]},
    "WASTE": {"en": ["Cats and flies everywhere around the corner {loc}, it has been like this {when}.",
                     "Bags pile up next to the houses {loc} and nobody takes them."],
              "msa": ["القطط والذباب في كل مكان عند الزاوية {loc} {when}.",
                      "الأكياس تتكدس بجانب البيوت {loc} ولا أحد يأخذها."],
              "gulf": ["القطاوة والذبان مالية المكان {loc} {when}."]},
    "PARKS": {"en": ["The grass in the garden has turned yellow and dry {loc}.",
                     "Children cannot play {loc}, the equipment is unsafe."],
              "msa": ["العشب في الحديقة اصفر وجف {loc}.",
                      "لا يستطيع الأطفال اللعب {loc} لأن الألعاب غير آمنة."],
              "gulf": ["الزرع بالحديقة يبس {loc}."]},
    "DRAIN": {"en": ["After every rain we cannot leave the house {loc}, water reaches the door.",
                     "Water comes up from under the street {loc} {when}."],
              "msa": ["بعد كل مطر لا نستطيع الخروج من البيت {loc} والماء يصل إلى الباب.",
                      "الماء يخرج من تحت الشارع {loc} {when}."],
              "gulf": ["كل ما مطرت ما نقدر نطلع من البيت {loc} والموية توصل الباب."]},
    "BUILD": {"en": ["Drilling and hammering every night {loc}, the neighbours added a floor {when}.",
                     "Cracks are spreading on the building next to us {loc}, we are afraid."],
              "msa": ["حفر وطرق كل ليلة {loc} والجيران أضافوا طابقا {when}.",
                      "تنتشر الشقوق في المبنى المجاور {loc} ونحن خائفون."],
              "gulf": ["دق وتكسير كل ليلة {loc} والجيران زادوا دور {when}."]},
    "FOOD": {"en": ["My children got sick after eating from a shop {loc} {when}.",
                    "The meat sold {loc} smelled bad and the fridge was off."],
             "msa": ["مرض أطفالي بعد الأكل من محل {loc} {when}.",
                     "اللحم المباع {loc} رائحته سيئة والثلاجة مطفأة."],
             "gulf": ["عيالي تعبوا بعد ما أكلوا من محل {loc} {when}."]},
    "SIGNS": {"en": ["Cars do not stop at the junction {loc}, someone will get hurt {when}.",
                     "Drivers are confused at the junction {loc} because nothing tells them who goes first."],
              "msa": ["السيارات لا تتوقف عند التقاطع {loc} وسيصاب أحد {when}.",
                      "السائقون في حيرة عند التقاطع {loc} لأنه لا شيء يبين الأولوية."],
              "gulf": ["السيارات ما توقف عند التقاطع {loc} وبيصير حادث {when}."]},
}
HINT_SHARE = 0.35  # share of dev and test requests written in an indirect phrasing

# How often each issue occurs (FOOD and BUILD are rare on purpose)
ISSUE_WEIGHT = {"pothole": 9, "asphalt": 5, "pavement": 4, "lamp_out": 10, "lamp_flicker": 4, "lamp_day": 3,
                "bin_full": 10, "dumping": 4, "bin_smell": 4, "tree": 4, "irrigation": 4, "playground": 3,
                "flooding": 6, "drain_block": 4, "manhole": 3, "unlicensed": 2, "unsafe_wall": 1, "debris": 2,
                "hygiene": 2, "expired": 2, "pests": 1, "signal": 5, "sign_down": 3, "crossing": 3}

LANDMARKS = {"en": ["School", "Market", "Health Centre", "Mosque", "Park"],
             "msa": ["المدرسة", "السوق", "المركز الصحي", "المسجد", "الحديقة"],
             "gulf": ["مدرسة", "سوق", "المستوصف", "مسجد", "حديقة"]}

WHEN = {"en": ["since yesterday", "for three days", "since last week", "this morning", "for two weeks", "since Friday"],
        "msa": ["منذ أمس", "منذ ثلاثة أيام", "منذ الأسبوع الماضي", "صباح اليوم", "منذ أسبوعين", "منذ يوم الجمعة"],
        "gulf": ["من أمس", "من ثلاث أيام", "من الأسبوع اللي فات", "الصبح", "من أسبوعين", "من يوم الجمعة"]}

REPEAT = {"en": "I reported this {k} times already.", "msa": "أبلغت عن هذا {k} مرات.", "gulf": "بلغت عنها {k} مرات."}
CONTACT = {"en": ["Call me on {phone}.", "My file number is {file}."],
           "msa": ["رقم هاتفي {phone}.", "رقم ملفي {file}."],
           "gulf": ["هذا رقمي {phone}.", "رقم الملف {file}."]}
RESUBMIT = {"en": ["Again: ", "Second request: "], "msa": ["مرة أخرى: ", "طلب ثان: "], "gulf": ["مرة ثانية: ", "للمرة الثانية: "]}

AR_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
DIACRITICS = ["َ", "ُ", "ِ", "ْ"]  # fatha, damma, kasra, sukun
CONFUSABLE = {"ROADS": "DRAIN", "DRAIN": "ROADS", "LIGHT": "SIGNS", "SIGNS": "LIGHT", "WASTE": "BUILD",
              "BUILD": "WASTE", "PARKS": "WASTE", "FOOD": "WASTE"}


class Incident:
    def __init__(self, rng: random.Random, iid: int):
        self.id = f"I-{iid:04d}"
        names = list(ISSUE_WEIGHT)
        self.issue = rng.choices(names, weights=[ISSUE_WEIGHT[n] for n in names])[0]
        self.dept = ISSUES[self.issue][0]
        self.district = rng.randint(1, 12)
        self.street = rng.randint(100, 899)
        self.landmark = (rng.randrange(5), rng.randint(1, 30))
        prefix = ASSET_PREFIX.get(self.dept)
        self.asset = f"{prefix}-{rng.randint(100, 9999):04d}" if prefix else None
        self.day = rng.randint(1, 26)  # February 2027


def location(rng: random.Random, inc: Incident, variety: str):
    """Return (text, spans) for a location phrase; spans are (start, end, type) within the text."""
    form = rng.choices(["street_district", "landmark_district", "district", "street"], weights=[4, 3, 2, 1])[0]
    lm_kind, lm_num = inc.landmark
    lm = f"{LANDMARKS[variety][lm_kind]} {lm_num}"
    if variety == "en":
        dist, street = f"District {inc.district}", f"Street {inc.street}"
        parts = {"street_district": ["on ", ("STREET", street), " in ", ("DIST", dist)],
                 "landmark_district": ["near ", ("LANDMARK", lm), " in ", ("DIST", dist)],
                 "district": ["in ", ("DIST", dist)],
                 "street": ["on ", ("STREET", street)]}[form]
    elif variety == "msa":
        dist, street = f"الحي {inc.district}", f"شارع {inc.street}"
        parts = {"street_district": ["في ", ("STREET", street), " في ", ("DIST", dist)],
                 "landmark_district": ["قرب ", ("LANDMARK", lm), " في ", ("DIST", dist)],
                 "district": ["في ", ("DIST", dist)],
                 "street": ["في ", ("STREET", street)]}[form]
    else:
        dist, street = f"حي {inc.district}", f"شارع {inc.street}"
        parts = {"street_district": ["في ", ("STREET", street), " ", ("DIST", dist)],
                 "landmark_district": ["عند ", ("LANDMARK", lm), " في ", ("DIST", dist)],
                 "district": ["في ", ("DIST", dist)],
                 "street": ["في ", ("STREET", street)]}[form]
    text, spans = "", []
    for p in parts:
        if isinstance(p, tuple):
            spans.append((len(text), len(text) + len(p[1]), p[0]))
            text += p[1]
        else:
            text += p
    return text, spans


def phone(rng: random.Random) -> str:
    # +999 is not assigned to any country, and the number has 9 digits after it: never a real number
    return f"+999 {rng.randint(10, 99)} {rng.randint(100, 999)} {rng.randint(1000, 9999)}"


def typo(rng: random.Random, text: str) -> str:
    """Swap two neighbouring letters inside one longer English word, as fast typing does."""
    words = text.split(" ")
    long = [i for i, w in enumerate(words) if len(w) > 5 and w.isalpha()]
    if not long:
        return text
    i = rng.choice(long)
    w = words[i]
    j = rng.randrange(1, len(w) - 2)
    words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return " ".join(words)


def render(rng: random.Random, inc: Incident, variety: str, file_code: str, template_index=None, extras=True,
           hint=False):
    """Render one request for an incident. Returns text and entity spans."""
    templates = HINTS[inc.dept][variety] if hint else ISSUES[inc.issue][1][variety]
    tpl = templates[template_index % len(templates)] if template_index is not None else rng.choice(templates)
    loc_text, loc_spans = location(rng, inc, variety)
    when = rng.choice(WHEN[variety])
    text, spans, i = "", [], 0
    while i < len(tpl):
        if tpl.startswith("{loc}", i):
            spans += [(len(text) + s, len(text) + e, t) for s, e, t in loc_spans]
            text += loc_text
            i += 5
        elif tpl.startswith("{when}", i):
            spans.append((len(text), len(text) + len(when), "DATE"))
            text += when
            i += 6
        elif tpl.startswith("{asset}", i):
            spans.append((len(text), len(text) + len(inc.asset), "ASSET"))
            text += inc.asset
            i += 7
        else:
            text += tpl[i]
            i += 1
    r = rng.random() if extras else 1.0
    if r < 0.12:
        text += " " + REPEAT[variety].format(k=rng.randint(2, 5))
    elif r < 0.30:
        text += " " + rng.choice(CONTACT[variety]).format(phone=phone(rng), file=file_code)
    return text, spans


def arabic_noise(rng: random.Random, text: str, spans):
    """Orthographic variation that Arabic typing shows: plain alef, final ha for ta marbuta,
    Arabic-Indic digits, and diacritics or tatweel inserted inside words. Inserted characters
    shift the offsets, so the spans are recomputed from a position map."""
    out, pos_map = [], []
    words_with_marks = rng.random() < 0.15
    tatweel = rng.random() < 0.10
    plain_alef = rng.random() < 0.35
    final_ha = rng.random() < 0.20
    indic = rng.random() < 0.35
    for i, ch in enumerate(text):
        pos_map.append(len(out))
        c = ch
        if plain_alef and c in "أإآ":
            c = "ا"
        if final_ha and c == "ة" and (i + 1 == len(text) or not ("؀" <= text[i + 1] <= "ۿ")):
            c = "ه"
        if indic and c.isdigit() and c.isascii():
            c = c.translate(AR_DIGITS)
        out.append(c)
        is_letter = "ء" <= ch <= "ي"
        nxt_letter = i + 1 < len(text) and "ء" <= text[i + 1] <= "ي"
        if is_letter and nxt_letter:
            if words_with_marks and rng.random() < 0.25:
                out.append(rng.choice(DIACRITICS))
            elif tatweel and ch not in "اأإآدذرزوةى" and rng.random() < 0.06:
                out.append("ـ")
    pos_map.append(len(out))
    # a mark is only inserted between two letters, so the end of a span maps to pos_map[end]
    return "".join(out), [(pos_map[s], pos_map[e], t) for s, e, t in spans]


def build(seed: int = SEED, n_requests: int = 2000, varieties=("en", "msa", "gulf"), variety_weights=(4, 4, 2)):
    rng = random.Random(seed)
    incidents, requests = [], []
    files = [f"CF-{n:06d}" for n in rng.sample(range(1000, 99999), 1400)]
    # the split is by citizen file and fixed before any text is written
    order = files[:]
    rng.shuffle(order)
    split_of = {f: ("train" if i < 980 else "dev" if i < 1120 else "test") for i, f in enumerate(order)}
    while len(requests) < n_requests:
        inc = Incident(rng, len(incidents) + 1)
        incidents.append(inc)
        n_reports = min(rng.choices([1, 2, 3, 4, 5, 6], weights=[30, 25, 18, 12, 9, 6])[0], n_requests - len(requests))
        for _ in range(n_reports):
            variety = rng.choices(varieties, weights=variety_weights)[0]
            f = rng.choice(files)
            hint = split_of[f] != "train" and rng.random() < HINT_SHARE
            text, spans = render(rng, inc, variety, f, hint=hint)
            if variety != "en":
                text, spans = arabic_noise(rng, text, spans)
            elif rng.random() < 0.15:
                typo_text = typo(rng, text)
                if len(typo_text) == len(text):
                    text = typo_text
            requests.append({"incident": inc.id, "file": f, "variety": variety, "text": text, "dept": inc.dept,
                             "issue": inc.issue, "phrasing": "indirect" if hint else "direct", "split": split_of[f],
                             "created": f"2027-02-{inc.day:02d}", "entities": spans})
            # a resubmission by the same citizen file: a near-duplicate of the request just written
            if rng.random() < 0.09 and len(requests) < n_requests:
                prefix = rng.choice(RESUBMIT[variety])
                requests.append({**requests[-1], "text": prefix + text,
                                 "entities": [(s + len(prefix), e + len(prefix), t) for s, e, t in spans],
                                 "created": f"2027-02-{min(inc.day + rng.randint(1, 3), 28):02d}"})
    return rng, incidents, requests[:n_requests]


def main() -> None:
    rng, incidents, requests = build()
    noisy = 0
    for i, r in enumerate(requests):
        r["id"] = f"R-{i + 1:04d}"
        r["lang"] = "en" if r["variety"] == "en" else "ar"
        # planted: a dispatcher filed some training requests under a look-alike department
        if r["split"] == "train" and rng.random() < 0.03:
            r["dept_as_filed"] = CONFUSABLE[r["dept"]]
            noisy += 1
        else:
            r["dept_as_filed"] = r["dept"]
    DATA.mkdir(parents=True, exist_ok=True)
    keys = ["id", "file", "incident", "created", "lang", "variety", "phrasing", "text", "label", "issue", "entities", "split"]
    with open(DATA / "requests.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for r in requests:
            row = {**r, "label": r["dept_as_filed"], "entities": [list(s) for s in r["entities"]]}
            fh.write(json.dumps({k: row[k] for k in keys}, ensure_ascii=False) + "\n")

    # 50 queries: a new report of an incident that has at least two reports in the stream
    by_inc = {}
    for r in requests:
        by_inc.setdefault(r["incident"], []).append(r["id"])
    inc_of = {inc.id: inc for inc in incidents}
    candidates = sorted(i for i, ids in by_inc.items() if 2 <= len(ids) <= 8)
    picked = rng.sample(candidates, 50)
    with open(DATA / "queries.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for n, iid in enumerate(picked):
            variety = "en" if n < 25 else rng.choice(["msa", "msa", "gulf"])
            text, _ = render(rng, inc_of[iid], variety, "", extras=False)
            q = {"qid": f"Q-{n + 1:02d}", "lang": "en" if variety == "en" else "ar", "variety": variety,
                 "text": text, "relevant": by_inc[iid]}
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")

    # 50 parallel triples for the tokeniser lab: one incident, one template slot each, three varieties
    prng = random.Random(SEED + 1)
    with open(DATA / "parallel.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for n in range(50):
            inc = Incident(prng, 9000 + n)
            row = {"pid": f"P-{n + 1:02d}", "issue": inc.issue}
            for v in ("en", "msa", "gulf"):
                state = prng.getstate()
                sub = random.Random(n)  # the same location form and time slot in all three
                row[v], _ = render(sub, inc, v, "", template_index=0, extras=False)
                prng.setstate(state)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(DATA / "departments.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(DEPARTMENTS, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    print(f"requests: {len(requests)} from {len(by_inc)} incidents; planted label noise in train: {noisy}")


if __name__ == "__main__":
    main()
