"""Turns the raw phrases into training cases: one utterance, one menu, one answer.

Every case gets a menu drawn from its own trade, in random order, under randomly chosen
names for the three answers all menus share. The point is that the only way to get a case
right is to read the utterance against what each option says.
"""
import argparse
import json
import random
import re
import unicodedata
from pathlib import Path

import domains
import finance  # domains put the benchmark directory on sys.path
from generate import FINANCE_MENU_KINDS  # the finance-v2 kinds and the answer each carries

HERE = Path(__file__).parent
RAW = HERE / "raw"
# The five sets of the first benchmark, named: a glob would also pick up the finance sets and
# change the default build, which has to stay byte for byte the one `v5` was trained on.
TESTS = [HERE.parent / "data" / f"{name}.jsonl" for name in (
    "cases", "clinic", "frustration", "independent_cases", "independent_clinic")]
# With --finance every finance set is a reference too, and all of them must exist: building
# finance training data before its test sentences are frozen is the leak the filter prevents.
FINANCE_TESTS = [HERE.parent / "data" / f"{name}.jsonl" for name in (
    "finance_external_bank", "finance_external_coop",
    "finance_bank", "finance_coop", "finance_bank_en",
    "finance_dev_bank", "finance_dev_coop", "finance_dev_bank_en",
    "finance_dev2_bank", "finance_dev2_coop", "finance_dev2_bank_en",
    "finance_human_bank", "finance_human_coop",
    "finance_human2_bank", "finance_human2_coop")]
# The dev trio is optional (it is written only to tune a recipe); when it exists it is a
# reference like every test set, so no training sentence is close to it either.
FINANCE_OPTIONAL = {"finance_dev_bank", "finance_dev_coop", "finance_dev_bank_en",
                    "finance_dev2_bank", "finance_dev2_coop", "finance_dev2_bank_en",
                    "finance_human_bank", "finance_human_coop",
                    "finance_human2_bank", "finance_human2_coop"}

# Sentences written by people (the maintainer's template), as TRAINING data. --human-train adds the
# training half of the second delivery (build_finance_human2.py); the test half and the whole first
# delivery stay test sets. --human-final adds every people-written sentence, both test sets
# included, for the checkpoint that ships once a recipe is measured: that build cannot be measured
# on those sets any more, so they stop being references for it and nothing of theirs is dropped.
HUMAN_TRAIN = HERE.parent / "data" / "finance_human_train.csv"
HUMAN_FINAL = [HERE.parent / "data" / name for name in (
    "finance_human_source.csv", "finance_human2_source.csv")]
HUMAN_SETS = {"finance_human_bank", "finance_human_coop", "finance_human2_bank", "finance_human2_coop"}
HUMAN_MENU = {"banco": "bank", "coop": "coop"}
# A person's sentence is worth more than a generated one and there are few of them: each is seen
# HUMAN_COPIES times, the copies through the speech-recognition noise half the time.
HUMAN_COPIES = 3

NEGATION = re.compile(r"\b(no|ni|nunca|tampoco|sin|nada|nadie|ningun[oa]?)\b")

# Negated transfers, written by hand. The destination is NAMED and refused in the same
# breath, which is the sentence a keyword reader gets wrong with full confidence.
NEGATED_LEADS = [
    "No me pase con {d}",
    "No quiero hablar con {d}",
    "No necesito {d}",
    "No es para {d}",
    "No, con {d} no",
    "Todavía no me pase con {d}",
    "No me transfiera a {d}",
    "No me comunique con {d}",
    "Con {d} no, por favor",
    "No hace falta que me pase con {d}",
    "No busco {d}",
    "Mire, no es con {d}",
    "No quiero que me manden a {d}",
    "A {d} no me pase",
    "No, no, con {d} no es",
    "Yo no pedí {d}",
    "Ya hablé con {d}, no me vuelva a pasar",
    "No ocupo {d}",
]
NEGATED_TAILS = [
    ", solo quiero saber el horario.",
    ", solo tengo una pregunta.",
    ", prefiero que me lo diga usted.",
    ", primero explíqueme usted.",
    ", era otra cosa.",
    ", solo quería saber dónde están ubicados.",
    ".",
    ", por favor.",
    ", solo una consulta rápida.",
    ", nada más quería preguntar algo.",
    ", quiero que me atienda usted.",
    ", déjeme terminar de explicarle.",
    ", solo necesito un dato.",
    ", gracias.",
]
# One area turned down and another one asked for, in the same sentence. Without these the
# fine-tuned model learned "a refusal means keep talking" and sent "not sales, I need
# support" nowhere: 1 of 6 on the independent test, where the language model got 6 of 6.
REDIRECT_LEADS = [
    "No me pase con {a}, ", "Con {a} no, ", "No es con {a}, ", "No quiero {a}, ",
    "No me mande a {a}, ", "A {a} no, ", "Ya hablé con {a} y no era ahí, ",
    "No busco {a}, ", "No me comunique con {a}, ", "Yo no pedí {a}, ",
]
REDIRECT_ASKS = [
    "páseme con {b}.", "comuníqueme con {b}, por favor.", "necesito hablar con {b}.",
    "lo que ocupo es {b}.", "es con {b}.", "quiero {b}.", "mejor con {b}.",
]
REDIRECT_AFTER = [
    "Necesito hablar con {b}, no con {a}.", "Páseme con {b}, con {a} no.",
    "Es para {b}, no para {a}.", "Quiero {b}, no {a}.",
]
GREETING_START = re.compile(
    r"^(hola|buen[oa]s|oiga|oye|disculpe|saludos|alo|aló|mire|fíjese|fijese)\b", re.I)
# A refusal that also asks for someone is not a refusal to keep talking: it is a request,
# and the generator cannot know for whom. It stays out of the refusals.
ASKS_FOR_SOMEONE = re.compile(
    r"\b(p[aá]se(me|nme)|comun[ií]que(me|nme)|necesito hablar|quiero hablar|"
    r"transfi[eé]ra(me|nme)|con[eé]cte(me|nme))\b", re.I)

FILLERS = ["eh", "este", "bueno", "mire", "a ver", "si", "alo", "oiga", "fijese que"]


def normalize(text):
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9ñ ]+", " ", text).split()


def too_close(tokens, references):
    """A training phrase that is a test phrase with two words changed is the test."""
    mine = set(tokens)
    if not mine:
        return True
    for theirs in references:
        if len(mine & theirs) / len(mine | theirs) >= 0.7:
            return True
    return False


def as_recognised(rng, text):
    """What a speech recogniser hands over: no capitals, no punctuation, a false start."""
    out = re.sub(r"[¿?¡!.,;:«»\"()]+", " ", text.lower())
    if rng.random() < 0.5:
        out = "".join(c for c in unicodedata.normalize("NFD", out)
                      if unicodedata.category(c) != "Mn" or c == "̃")
        out = unicodedata.normalize("NFC", out)
    words = out.split()
    if words and rng.random() < 0.3:
        words.insert(0, rng.choice(FILLERS))
    if len(words) > 3 and rng.random() < 0.2:
        at = rng.randrange(0, min(3, len(words)))
        words.insert(at, words[at])
    return " ".join(words)


def menu(rng, domain_key, must_have, gold_kind):
    """Builds the options. `must_have` are destinations the case cannot be asked without."""
    departments = domains.DOMAINS[domain_key]["departments"]
    chosen = list(must_have)
    others = [d for d in departments if d not in chosen]
    rng.shuffle(others)
    chosen += others[: rng.randint(1, len(others))] if others else []

    human = rng.choice(domains.HUMAN)
    hang_up = rng.choice(domains.HANG_UP)
    keep = rng.choice(domains.KEEP_TALKING)

    options = [(d, departments[d]) for d in chosen]
    if gold_kind == "human" or rng.random() < 0.85:
        options.append(human)
    if gold_kind == "hang_up" or rng.random() < 0.85:
        options.append(hang_up)
    options.append(keep)
    rng.shuffle(options)

    # One menu in eight is written without descriptions: some tenants will only give names.
    bare = rng.random() < 0.125
    criteria = {label: (None if bare else text) for label, text in options}
    special = {"human": human[0], "hang_up": hang_up[0], "keep": keep[0]}
    return criteria, special


def case(rng, text, domain_key, gold_kind, department=None, must_have=(), weight=0.9):
    criteria, special = menu(rng, domain_key, must_have, gold_kind)
    gold = department if gold_kind == "department" else special[gold_kind]
    labels = list(criteria)
    rest = (1.0 - weight) / (len(labels) - 1)
    probabilities = {label: (weight if label == gold else rest) for label in labels}
    return {
        "state": text,
        "questions": {"accion": {
            "type": "choice", "instructions": rng.choice(domains.INSTRUCTIONS),
            "criteria": criteria}},
        "gold": {"accion": {"label": gold, "probabilities": probabilities}},
        "meta": {"domain": domain_key, "kind": gold_kind, "department": department},
    }


def load(name):
    path = RAW / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))["phrases"] if path.exists() else []


# How sure the target is, by where the sentence came from. A sentence built to name its
# destination leaves no room for doubt; one a language model wrote to a brief can miss the
# brief. Targets of 0.9 across the board capped the fine-tuned model's confidence near
# 0.85 whether it was right or wrong, which makes a confidence gate useless.
CERTAIN, LIKELY = 0.98, 0.94


# --- Finance menus ----------------------------------------------------------------------------
# A finance case is read against the menu exactly as the voice agent sends it (finance.MENUS:
# the administrator's labels and descriptions, `colgar` and `ninguno` with theirs, the fixed
# instruction), in the administrator's order half the time and shuffled the other half. No
# bare menus and no synonyms for the three shared answers: on these menus there is no unseen
# reading to protect, and the strings are the ones the agent sends.
FINANCE_SEED = 20261202
# Of the Spanish pools (pool.*, already in the es-phone part on other menus), the share that is
# also seen against each Spanish finance menu; English has pools of its own, used at this share.
FINANCE_POOL_SHARE = {"es": 0.5, "en": 0.7}

NEGATION_EN = re.compile(r"\b(no|not|never|nobody|nothing|none|neither|nor|without|"
                         r"don'?t|doesn'?t|didn'?t|can'?t|cannot|won'?t|isn'?t|haven'?t|"
                         r"hasn'?t|wasn'?t|aren'?t)\b")
ASKS_FOR_SOMEONE_EN = re.compile(
    r"\b(put me through|transfer me|connect me|i need to (talk|speak) (to|with)|"
    r"i want to (talk|speak) (to|with)|let me (talk|speak) (to|with))\b", re.I)
NEGATED_LEADS_EN = [
    "Don't transfer me to {d}", "I don't want {d}", "I don't need {d}", "It's not for {d}",
    "No, not {d}", "Please don't put me through to {d}", "Not {d}, please",
    "I didn't ask for {d}", "No need to send me to {d}", "I already talked to {d}, don't send me back",
]
NEGATED_TAILS_EN = [
    ", I just want to know your hours.", ", I only have a question.", ", can you tell me?",
    ".", ", please.", ", just a quick question.", ", I'd rather you answer it.", ", thanks.",
]
REDIRECT_LEADS_EN = [
    "Not {a}, ", "Don't transfer me to {a}, ", "It's not for {a}, ", "I don't want {a}, ",
    "I already talked to {a} and that wasn't it, ", "No, not {a}, ",
]
REDIRECT_ASKS_EN = [
    "put me through to {b}.", "connect me with {b}, please.", "I need {b}.", "it's for {b}.",
    "I want {b}.", "{b}, please.",
]
REDIRECT_AFTER_EN = ["I need {b}, not {a}.", "Put me through to {b}, not {a}.",
                     "It's for {b}, not {a}."]
GREETING_START_EN = re.compile(r"^(hi|hello|hey|good (morning|afternoon|evening)|um|uh|so)\b",
                               re.I)
FILLERS_EN = ["uh", "um", "so", "okay", "hello", "yeah", "well"]

# Every pool and the answer it carries; the human answer is the menu's human area.
FINANCE_POOLS = {
    "farewell": "hang_up", "human": "human", "human_with_no": "human",
    "frustration_human": "human", "frustration": "keep", "greeting": "keep",
    "negated_hangup": "keep", "negated_human": "keep",
}


def as_recognised_en(rng, text):
    """The English counterpart of as_recognised: no capitals, no punctuation, a filler."""
    words = re.sub(r"[?!.,;:\"()]+", " ", text.lower()).split()
    if words and rng.random() < 0.3:
        words.insert(0, rng.choice(FILLERS_EN))
    if len(words) > 3 and rng.random() < 0.2:
        at = rng.randrange(0, min(3, len(words)))
        words.insert(at, words[at])
    return " ".join(words)


def finance_case(rng, text, menu_key, gold, weight):
    criteria = list(finance.MENUS[menu_key].items())
    if rng.random() < 0.5:
        rng.shuffle(criteria)
    criteria = dict(criteria)
    rest = (1.0 - weight) / (len(criteria) - 1)
    return {
        "state": text,
        "questions": {"accion": {"type": "choice", "instructions": finance.INSTRUCTIONS,
                                 "criteria": criteria}},
        "gold": {"accion": {"label": gold, "probabilities": {
            label: (weight if label == gold else rest) for label in criteria}}},
    }


def build_finance(references):
    """Cases for domains.FINANCE, with their own seed so the es-phone part is untouched."""
    rng = random.Random(FINANCE_SEED)
    drafts = []  # (phrase, menu, gold, weight, source)
    dropped = {"close_to_test": 0, "negation_missing": 0, "duplicate": 0,
               "refusal_that_asks": 0}
    for menu_key, spec in domains.FINANCE.items():
        english = spec["lang"] == "en"
        negation = NEGATION_EN if english else NEGATION
        asks = ASKS_FOR_SOMEONE_EN if english else ASKS_FOR_SOMEONE
        leads, tails = (NEGATED_LEADS_EN, NEGATED_TAILS_EN) if english else (
            NEGATED_LEADS, NEGATED_TAILS)
        r_leads, r_asks, r_after = (
            (REDIRECT_LEADS_EN, REDIRECT_ASKS_EN, REDIRECT_AFTER_EN) if english else
            (REDIRECT_LEADS, REDIRECT_ASKS, REDIRECT_AFTER))
        greeting = GREETING_START_EN if english else GREETING_START
        prefix = f"finance.{menu_key}"
        human_slug, human = spec["human"]
        gold_of = {"hang_up": "colgar", "keep": "ninguno", "human": human}

        for slug, (label, _) in spec["areas"].items():
            for kind in ("indirect", "direct", "needs_with_no"):
                for phrase in load(f"{prefix}.{slug}.{kind}"):
                    drafts.append((phrase, menu_key, label,
                                   CERTAIN if kind == "direct" else LIKELY, kind))
            for phrase in load(f"{prefix}.{slug}.negated"):
                if not negation.search(phrase.lower()):
                    dropped["negation_missing"] += 1
                    continue
                if asks.search(phrase):
                    dropped["refusal_that_asks"] += 1
                    continue
                drafts.append((phrase, menu_key, "ninguno", LIKELY, "negated"))
            spoken = label if english else label.lower()
            for lead in rng.sample(leads, 5):
                drafts.append((lead.format(d=spoken) + rng.choice(tails), menu_key, "ninguno",
                               CERTAIN, "negated_named"))
        for phrase in load(f"{prefix}.{human_slug}.direct"):
            drafts.append((phrase, menu_key, human, CERTAIN, "direct"))

        # Refuse one area, ask for another of the same menu.
        names = [label for label, _ in spec["areas"].values()]
        slugs = {label: slug for slug, (label, _) in spec["areas"].items()}
        for wanted in names:
            needs = [p for p in load(f"{prefix}.{slugs[wanted]}.indirect")
                     if not greeting.search(p) and len(p) < 120]
            for _ in range(12):
                refused = rng.choice([n for n in names if n != wanted])
                a, b = (refused, wanted) if english else (refused.lower(), wanted.lower())
                roll = rng.random()
                if roll < 0.4 and needs:
                    need = rng.choice(needs)
                    phrase = rng.choice(r_leads).format(a=a) + need[0].lower() + need[1:]
                    weight = LIKELY
                elif roll < 0.75:
                    phrase = rng.choice(r_leads).format(a=a) + rng.choice(r_asks).format(b=b)
                    weight = CERTAIN
                else:
                    phrase = rng.choice(r_after).format(a=a, b=b)
                    weight = CERTAIN
                drafts.append((phrase, menu_key, wanted, weight, "redirected"))

        for phrase in load(f"{prefix}.open"):
            drafts.append((phrase, menu_key, "ninguno", LIKELY, "open"))

        # finance-v2 (train/generate.py finance_v2_jobs). Absent files load as nothing, so a build
        # without them is the finance-v1 build.
        for slug, (label, _) in spec["areas"].items():
            for kind in ("rates", "boundary", "boundary_no", "wants", "boundary_d"):
                for phrase in load(f"{prefix}.{slug}.{kind}"):
                    drafts.append((phrase, menu_key, label, LIKELY, kind))
        for phrase in load(f"{prefix}.human_demand"):
            drafts.append((phrase, menu_key, human, LIKELY, "human_demand"))
        for phrase in load(f"{prefix}.identity"):
            drafts.append((phrase, menu_key, "ninguno", LIKELY, "identity"))
        for phrase in load(f"{prefix}.frustration_named_b"):
            if asks.search(phrase):
                dropped["refusal_that_asks"] += 1
                continue
            drafts.append((phrase, menu_key, "ninguno", LIKELY, "frustration_named"))
        for kind, (_, gold, _) in FINANCE_MENU_KINDS[spec["lang"]].items():
            # finance-v2c reads the product-free open_more2 instead of open_more
            for phrase in load(f"{prefix}.{'open_more2' if kind == 'open_more' else kind}"):
                if kind == "frustration_named" and asks.search(phrase):
                    dropped["refusal_that_asks"] += 1
                    continue
                drafts.append((phrase, menu_key, human if gold == "HUMAN" else gold, LIKELY, kind))

        share = FINANCE_POOL_SHARE[spec["lang"]]
        for name, kind in FINANCE_POOLS.items():
            phrases = load(f"{prefix}.pool.{name}" if english else f"pool.{name}")
            for phrase in rng.sample(phrases, round(len(phrases) * share)):
                if name in ("negated_hangup", "negated_human") and not negation.search(
                        phrase.lower()):
                    dropped["negation_missing"] += 1
                    continue
                if name == "frustration" and asks.search(phrase):
                    dropped["refusal_that_asks"] += 1
                    continue
                drafts.append((phrase, menu_key, gold_of[kind], LIKELY, name))

    seen, cases = set(), []
    for phrase, menu_key, gold, weight, source in drafts:
        tokens = normalize(phrase)
        signature = (menu_key, " ".join(tokens))
        if signature in seen:
            dropped["duplicate"] += 1
            continue
        if too_close(tokens, references):
            dropped["close_to_test"] += 1
            continue
        seen.add(signature)
        english = domains.FINANCE[menu_key]["lang"] == "en"
        text = phrase
        if rng.random() < 0.3:
            text = as_recognised_en(rng, phrase) if english else as_recognised(rng, phrase)
        item = finance_case(rng, text, menu_key, gold, weight)
        item["meta"] = {"domain": f"finance.{menu_key}", "kind": gold, "department": gold,
                        "source": source}
        cases.append(item)
    return cases, dropped


def build_human(references, paths):
    """Cases from people-written sentences: the writer's label, CERTAIN, HUMAN_COPIES each."""
    import csv
    rng = random.Random(FINANCE_SEED + 1)
    cases, dropped = [], {"close_to_test": 0, "duplicate": 0}
    seen = set()
    for path in paths:
        for row in csv.DictReader(path.open(encoding="utf-8")):
            menu_key = HUMAN_MENU.get(row["sheet"])
            if not menu_key or not row["frase"].strip():
                continue
            if row["accion"] not in finance.MENUS[menu_key]:
                raise SystemExit(f"{path.name}: {row['accion']!r} is not a label of {menu_key}")
            tokens = normalize(row["frase"])
            signature = (menu_key, " ".join(tokens))
            if signature in seen:
                dropped["duplicate"] += 1
                continue
            if too_close(tokens, references):
                dropped["close_to_test"] += 1
                continue
            seen.add(signature)
            for copy in range(HUMAN_COPIES):
                text = row["frase"].strip()
                if copy and rng.random() < 0.5:
                    text = as_recognised(rng, text)
                item = finance_case(rng, text, menu_key, row["accion"], CERTAIN)
                item["meta"] = {"domain": f"finance.{menu_key}", "kind": row["accion"],
                                "department": row["accion"], "source": "people"}
                cases.append(item)
    return cases, dropped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="train.jsonl")
    parser.add_argument("--without", default="",
                        help="comma-separated sources to leave out, for ablations")
    parser.add_argument("--finance", action="store_true",
                        help="add the bank and credit-union menus (domains.FINANCE) to the mix")
    parser.add_argument("--human-train", action="store_true",
                        help="with --finance: add the training half of the people-written sentences")
    parser.add_argument("--human-final", action="store_true",
                        help="with --finance: add EVERY people-written sentence (the shipping build)")
    args = parser.parse_args()
    if (args.human_train or args.human_final) and not args.finance:
        raise SystemExit("--human-train and --human-final need --finance")
    without = {name for name in args.without.split(",") if name}

    rng = random.Random(20260929)
    references = []
    tests = list(TESTS)
    if args.finance:
        missing = [path.name for path in FINANCE_TESTS
                   if not path.exists() and path.stem not in FINANCE_OPTIONAL]
        if missing:
            raise SystemExit("finance test sets not written yet: " + ", ".join(missing)
                             + " (run generate_finance_tests.py first)")
        tests += [path for path in FINANCE_TESTS if path.exists()
                  and not (args.human_final and path.stem in HUMAN_SETS)]
    for path in tests:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line:
                references.append(set(normalize(json.loads(line)["text"])))

    drafts, dropped = [], {
        "close_to_test": 0, "negation_missing": 0, "duplicate": 0, "refusal_that_asks": 0}
    domain_keys = list(domains.DOMAINS)

    for key, domain in domains.DOMAINS.items():
        for label in domain["departments"]:
            for kind in ("indirect", "direct", "needs_with_no"):
                for phrase in load(f"{key}.{label}.{kind}"):
                    drafts.append((phrase, key, "department", label, (label,),
                                   CERTAIN if kind == "direct" else LIKELY, kind))
            for phrase in load(f"{key}.{label}.negated"):
                if not NEGATION.search(phrase.lower()):
                    dropped["negation_missing"] += 1
                    continue
                if ASKS_FOR_SOMEONE.search(phrase):
                    dropped["refusal_that_asks"] += 1
                    continue
                drafts.append((phrase, key, "keep", None, (label,), LIKELY, "negated"))
            # The hand-written refusals, with this destination's own name in them.
            for lead in rng.sample(NEGATED_LEADS, 5):
                phrase = lead.format(d=label.replace("_", " ")) + rng.choice(NEGATED_TAILS)
                drafts.append((phrase, key, "keep", None, (label,), CERTAIN, "negated_named"))
        # Refuse one area, ask for another of the same trade.
        names = list(domain["departments"])
        for wanted in names:
            needs = [p for p in load(f"{key}.{wanted}.indirect")
                     if not GREETING_START.search(p) and len(p) < 120]
            for _ in range(12):
                refused = rng.choice([n for n in names if n != wanted])
                a, b = refused.replace("_", " "), wanted.replace("_", " ")
                roll = rng.random()
                if roll < 0.4 and needs:
                    need = rng.choice(needs)
                    phrase = rng.choice(REDIRECT_LEADS).format(a=a) + need[0].lower() + need[1:]
                    weight = LIKELY
                elif roll < 0.75:
                    phrase = rng.choice(REDIRECT_LEADS).format(a=a) + rng.choice(
                        REDIRECT_ASKS).format(b=b)
                    weight = CERTAIN
                else:
                    phrase = rng.choice(REDIRECT_AFTER).format(a=a, b=b)
                    weight = CERTAIN
                drafts.append((phrase, key, "department", wanted, (wanted, refused),
                               weight, "redirected"))
        for phrase in load(f"{key}.open"):
            drafts.append((phrase, key, "keep", None, (), LIKELY, "open"))

    for phrase in load("pool.farewell"):
        drafts.append((phrase, rng.choice(domain_keys), "hang_up", None, (), LIKELY, "farewell"))
    for name in ("human", "human_with_no"):
        for phrase in load(f"pool.{name}"):
            drafts.append((phrase, rng.choice(domain_keys), "human", None, (), LIKELY, "human"))
    for phrase in load("pool.frustration_human"):
        drafts.append((phrase, rng.choice(domain_keys), "human", None, (), LIKELY, "human"))
    for phrase in load("pool.frustration"):
        if ASKS_FOR_SOMEONE.search(phrase):
            dropped["refusal_that_asks"] += 1
            continue
        drafts.append((phrase, rng.choice(domain_keys), "keep", None, (), LIKELY, "frustration"))
    for name in ("greeting", "negated_hangup", "negated_human"):
        for phrase in load(f"pool.{name}"):
            if name != "greeting" and not NEGATION.search(phrase.lower()):
                dropped["negation_missing"] += 1
                continue
            drafts.append((phrase, rng.choice(domain_keys), "keep", None, (), LIKELY, name))

    seen, cases = set(), []
    for phrase, key, gold_kind, department, must_have, weight, source in drafts:
        if source in without:
            continue
        tokens = normalize(phrase)
        signature = " ".join(tokens)
        if signature in seen:
            dropped["duplicate"] += 1
            continue
        if too_close(tokens, references):
            dropped["close_to_test"] += 1
            continue
        seen.add(signature)

        text = as_recognised(rng, phrase) if rng.random() < 0.3 else phrase
        item = case(rng, text, key, gold_kind, department, must_have, weight)
        item["meta"]["source"] = source
        cases.append(item)

    # The pools are small next to the destinations. Seen once each, farewells and greetings
    # would be a rounding error in the loss, and they are most of what a real call is.
    pools = [c for c in cases if c["meta"]["source"] in
             ("farewell", "human", "greeting", "negated_hangup", "negated_human",
              "frustration")]
    for original in pools:
        for _ in range(2):
            text = original["state"]
            if rng.random() < 0.5:
                text = as_recognised(rng, text)
            again = case(rng, text, rng.choice(domain_keys), original["meta"]["kind"],
                         None, (), LIKELY)
            again["meta"]["source"] = original["meta"]["source"]
            cases.append(again)

    rng.shuffle(cases)
    if args.finance:
        finance_cases, finance_dropped = build_finance(references)
        print(f"{len(cases)} es-phone cases + {len(finance_cases)} finance cases "
              f"({len(finance_cases) / (len(cases) + len(finance_cases)):.0%} finance)")
        print("  finance dropped:", finance_dropped)
        cases += finance_cases
        if args.human_train or args.human_final:
            paths = [HUMAN_TRAIN] + (HUMAN_FINAL if args.human_final else [])
            human_cases, human_dropped = build_human(references, paths)
            print(f"  + {len(human_cases)} people-written cases ({HUMAN_COPIES} per sentence), "
                  f"dropped: {human_dropped}")
            cases += human_cases
        random.Random(FINANCE_SEED).shuffle(cases)
    out = HERE / args.out
    out.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases),
                   encoding="utf-8")

    by_source, by_kind = {}, {}
    for c in cases:
        by_source[c["meta"]["source"]] = by_source.get(c["meta"]["source"], 0) + 1
        by_kind[c["meta"]["kind"]] = by_kind.get(c["meta"]["kind"], 0) + 1
    print(f"{len(cases)} cases -> {out.name}")
    print("  by answer:", by_kind)
    print("  by source:", by_source)
    print("  dropped:", dropped)


if __name__ == "__main__":
    main()
