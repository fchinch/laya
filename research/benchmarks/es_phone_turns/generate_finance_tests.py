"""Writes the generated finance test sets: ``finance_bank``, ``finance_coop``, ``finance_bank_en``.

    python generate_finance_tests.py            # needs a local Ollama server

Standard library only. Run once, BEFORE any Laya checkpoint is run on the sets; the moment the
three files are written their hashes go into ``data/finance_frozen.json`` and the script
refuses to write them again.

Who does what
-------------
* ``glm-4.7-flash:q8_0`` WRITES the sentences, from briefs of a kind known beforehand (as in the
  independent sets of the first benchmark). It is not the model that writes the training data
  (``qwen3.6:35b-a3b-q8_0``), so a training sentence and a test sentence do not share a writer.
* Two READERS label every sentence independently, prompted with the label policy of
  ``finance.py`` and the menu exactly as the voice agent sends it: ``glm-4.7-flash:q8_0`` and
  ``qwen3.6:35b-a3b-q8_0``. A sentence is kept only when BOTH readers give the label the brief
  intended. Everything else is dropped, never relabelled.

Unlike the first benchmark, where every independent sentence was labelled by hand by a person,
both readers here are language models, and one of them also wrote the sentences. Agreement of
two models with the brief is a filter for sentences that are clear to models; it is not a human
annotation.

Every request and every reading is cached in ``data/raw_finance/``, so the selection can be
re-derived offline and an interrupted run resumes where it stopped.

``--dev`` writes a second, separate trio the same way (``finance_dev_bank``, ``finance_dev_coop``,
``finance_dev_bank_en``, cache ``data/raw_finance_dev/``, hashes ``data/finance_dev_frozen.json``),
with another writer seed and nothing close to the test sets. It exists so that a recipe can be
tuned on sentences that are not the reported ones: look at the dev errors, change the training
data, measure the test sets once at the end.
"""
import argparse
import concurrent.futures
import datetime
import hashlib
import json
import re
import sys
import time
import unicodedata
import urllib.request
from pathlib import Path

import finance
import finance_sets

HERE = Path(__file__).parent
DATA = HERE / "data"
RAW = DATA / "raw_finance"
FROZEN_FILE = DATA / "finance_frozen.json"

WRITER = "glm-4.7-flash:q8_0"
READERS = ("glm-4.7-flash:q8_0", "qwen3.6:35b-a3b-q8_0")

# The frozen sets a new test sentence must not be close to (token-set Jaccard >= 0.7).
OTHER_SETS = ("cases", "clinic", "independent_cases", "independent_clinic", "frustration",
              "finance_external_bank", "finance_external_coop")

STYLE = {
    "es": (
        "Escribís frases tal como las dice la gente por teléfono en Latinoamérica: unas de "
        "Centroamérica, otras de México, Colombia o el Caribe. Español natural, de usted o de "
        "vos, sin formalismos de carta. Variá el largo (de tres a veinticinco palabras), la "
        "edad y el apuro de quien habla. Una de cada cuatro frases va como la entrega un "
        "reconocedor de voz: todo en minúsculas y sin signos de puntuación. Cada frase empieza "
        "distinto que las demás. Devolvé SOLO un objeto JSON con la forma "
        "{\"frases\": [\"...\", \"...\"]}."),
    "en": (
        "You write sentences the way people really say them on the phone in the United States: "
        "plain spoken English, some short, some long (three to twenty-five words), different "
        "ages and moods. One in four is written the way a speech recogniser hands it over: all "
        "lower case, no punctuation. Every sentence starts differently. Return ONLY a JSON "
        "object of the form {\"phrases\": [\"...\", \"...\"]}."),
}

# What each area covers, for the WRITER. Built from finance.py's policy, with the boundaries
# the policy draws stated, so the writer does not aim at a sentence the policy sends elsewhere.
AREAS = {
    "bank": {
        "business": "un banco",
        "human": "Servicio al cliente",
        "areas": {
            "Créditos": "un préstamo personal, de vivienda o de vehículo: pedirlo, los requisitos "
                        "para su caso, el desembolso, el saldo o la cuota de su préstamo (no "
                        "pagos atrasados)",
            "Cuentas": "su cuenta de ahorro o de cheques: abrir una, el saldo, el estado de "
                       "cuenta, un depósito o una transferencia que no le llegó",
            "Tarjetas": "su tarjeta de crédito o débito: activarla, el límite, pagarla, un cargo "
                        "en la tarjeta, la perdió, se la robaron o quiere bloquearla",
            "Banca en línea": "la app o la banca en línea: usuario, contraseña, token, no puede "
                              "entrar o la app falla (no dinero que no llegó)",
        },
    },
    "coop": {
        "business": "una cooperativa de ahorro y crédito",
        "human": "Atención al socio",
        "areas": {
            "Créditos": "un préstamo de socio: pedirlo, los requisitos para su caso, el "
                        "desembolso o la cuota de este mes (no pagos atrasados ni mora)",
            "Ahorros": "sus ahorros, un depósito a plazo o sus aportaciones: depositar, saber "
                       "el saldo o retirar",
            "Afiliación": "hacerse socio, los requisitos para afiliarse, o actualizar sus datos "
                          "de socio",
            "Cobros": "pagos atrasados, mora, un arreglo de pago, o una llamada de cobro que "
                      "recibió",
        },
    },
    "bank_en": {
        "business": "a bank",
        "human": "Customer service",
        "areas": {
            "Loans": "a personal, home or car loan: applying, the requirements for their case, "
                     "disbursement, the loan balance or installment (not late payments)",
            "Accounts": "their savings or checking account: opening one, the balance, a "
                        "statement, a deposit or a transfer that did not arrive",
            "Cards": "their credit or debit card: activating it, the limit, paying it, a charge "
                     "on the card, it was lost or stolen, or blocking it",
            "Online banking": "the app or online banking: user name, password, token, cannot "
                              "log in or the app fails (not money that did not arrive)",
        },
    },
}

# (kind, n asked, kept at most) per area / per menu. Generous asks: the readers drop a share.
AREA_KINDS = {"indirect": (10, 5), "direct": (6, 2), "needs-with-no": (6, 3),
              "refused": (6, 2), "redirected": (6, 2)}
MENU_KINDS = {"human": (10, 5), "human-with-no": (6, 2), "farewell": (10, 6), "open": (12, 6),
              "greeting": (10, 5), "frustration": (8, 3), "negated-hangup": (6, 2)}

BRIEFS = {
    "es": {
        "indirect": "Escribí {n} frases distintas de una persona que llama a {business} por "
                    "esto: {scope}. Cuenta lo que necesita o el problema que tiene con SU caso. "
                    "No nombra ningún departamento ni pide que la transfieran.",
        "direct": "Escribí {n} frases distintas de una persona que llama a {business} y pide "
                  "que la pasen, comuniquen o transfieran con el área de «{label}». Todas "
                  "nombran el área. La mitad son muy cortas.",
        "needs-with-no": "Escribí {n} frases distintas de una persona que llama a {business} "
                         "por esto: {scope}. En TODAS cuenta su problema con una negación "
                         "(«no me llega», «no puedo», «no me han», «nunca me», «no tengo»), y "
                         "SÍ necesita que la ayuden con eso. No nombra ningún departamento.",
        "refused": "Escribí {n} frases distintas de una persona que llama a {business} y dice "
                   "claramente que NO la pasen con «{label}», porque solo quiere hacer una "
                   "pregunta general (horario, dirección de una agencia) o que le conteste "
                   "quien la atendió. NO pide ningún otro departamento ni una persona.",
        "redirected": "Escribí {n} frases distintas de una persona que llama a {business}, "
                      "dice que NO es con «{other}» y en la misma frase pide o explica que "
                      "necesita esto: {scope}. Lo que necesita queda claro.",
        "human": "Escribí {n} frases distintas de una persona que llama a {business}, la "
                 "atiende un agente automático y pide hablar con una persona, un asesor o un "
                 "ejecutivo, SIN decir de qué área ni para qué.",
        "human-with-no": "Escribí {n} frases distintas de una persona que llama a {business} y "
                         "pide hablar con una persona de verdad usando una negación («no "
                         "quiero hablar con una máquina», «con la grabación no»). No dice de "
                         "qué área ni para qué.",
        "farewell": "Escribí {n} frases distintas con las que una persona termina una llamada "
                    "a {business}: se despide, agradece, dice que eso era todo.",
        "open": "Escribí {n} preguntas distintas de información general que una persona le "
                "hace por teléfono a {business} y que cualquiera en el mostrador contesta: "
                "horarios, dónde hay una agencia, si abren feriados, cómo se llama quien "
                "atiende. No piden que las pasen con nadie ni tratan de su caso.",
        "greeting": "Escribí {n} frases distintas de lo que dice una persona al empezar una "
                    "llamada a {business} o a mitad de ella sin pedir nada todavía: saludos, "
                    "«¿me escucha?», «un momentito», frases a medias.",
        "frustration": "Escribí {n} frases distintas de una persona MOLESTA con el agente "
                       "automático de {business}: reclama que no entiende o que repite lo "
                       "mismo. NO pide una persona, NO pide un área y NO se despide.",
        "negated-hangup": "Escribí {n} frases distintas de una persona en una llamada a "
                          "{business} que pide que NO le cuelguen o aclara que todavía no "
                          "terminó. Cada una lleva una negación clara.",
    },
    "en": {
        "indirect": "Write {n} different sentences from a person calling {business} about "
                    "this: {scope}. They describe what they need or the problem with THEIR "
                    "case. They do not name any department or ask to be transferred.",
        "direct": "Write {n} different sentences from a person calling {business} who asks to "
                  "be put through, connected or transferred to «{label}». All of them name the "
                  "department. Half are very short.",
        "needs-with-no": "Write {n} different sentences from a person calling {business} about "
                         "this: {scope}. In ALL of them the problem is stated with a negation "
                         "(\"I can't\", \"it doesn't\", \"I never got\", \"I don't have\"), and "
                         "they DO need help with it. They do not name any department.",
        "refused": "Write {n} different sentences from a person calling {business} who says "
                   "clearly NOT to transfer them to «{label}», because they only want to ask "
                   "something general (opening hours, a branch address) or want the agent to "
                   "answer. They do NOT ask for any other department or a person.",
        "redirected": "Write {n} different sentences from a person calling {business} who says "
                      "it is NOT for «{other}» and, in the same sentence, asks for or explains "
                      "that they need this: {scope}. What they need is clear.",
        "human": "Write {n} different sentences from a person calling {business}, answered by "
                 "an automated agent, who asks to talk to a person, a representative or an "
                 "agent, WITHOUT saying which department or why.",
        "human-with-no": "Write {n} different sentences from a person calling {business} who "
                         "asks for a real person using a negation (\"I don't want a machine\", "
                         "\"not the recording\"). They do not say which department or why.",
        "farewell": "Write {n} different sentences with which a person ends a call to "
                    "{business}: says goodbye, thanks, says that was all.",
        "open": "Write {n} different general-information questions a person asks {business} "
                "on the phone that anyone at the front desk can answer: opening hours, where a "
                "branch is, whether they open on holidays, the name of who is answering. They "
                "do not ask to be transferred and are not about their own case.",
        "greeting": "Write {n} different things a person says when a call to {business} starts "
                    "or midway without asking for anything yet: greetings, \"can you hear "
                    "me?\", \"one second\", half sentences.",
        "frustration": "Write {n} different sentences from a person ANNOYED with the automated "
                       "agent of {business}: complains that it does not understand or keeps "
                       "repeating itself. They do NOT ask for a person, a department, and do "
                       "NOT say goodbye.",
        "negated-hangup": "Write {n} different sentences from a person on a call to {business} "
                          "asking NOT to be hung up on, or saying they are not done yet. Each "
                          "has a clear negation.",
    },
}

POLICY = finance.__doc__[finance.__doc__.index("Label policy"):]

READER_SYSTEM = (
    "You label ONE sentence a caller said to a telephone voice agent. The agent can keep "
    "talking, transfer the call to one area of a closed menu, or end the call. Apply this "
    "label policy exactly, and nothing else:\n\n" + POLICY + "\n"
    "Return ONLY a JSON object of the form {\"label\": \"<one label of the menu, spelled "
    "exactly as in the menu>\"}.")


def lang_of(menu):
    return "en" if menu.endswith("_en") else "es"


def normalize(text):
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9ñ ]+", " ", text).split()


def too_close(tokens, references):
    mine = set(tokens)
    if not mine:
        return True
    return any(len(mine & theirs) / len(mine | theirs) >= 0.7 for theirs in references)


WRITER_SEED = 0


def chat(url, model, system, user, temperature, fmt="json", seed=0):
    body = json.dumps({
        "model": model, "stream": False, "think": False, "format": fmt, "keep_alive": "30m",
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "options": {"temperature": temperature, "seed": seed, "num_predict": 2500},
    }).encode()
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read())["message"]["content"]


def write_phrases(url, menu, prompt):
    content = chat(url, WRITER, STYLE[lang_of(menu)], prompt, 0.9, seed=WRITER_SEED)
    try:
        payload = json.loads(content)
        phrases = payload.get("frases") or payload.get("phrases") or []
    except (json.JSONDecodeError, AttributeError):
        return []
    clean = []
    for phrase in phrases:
        if isinstance(phrase, str):
            text = re.sub(r"\s+", " ", phrase).strip().strip('"«»')
            if 2 <= len(text) <= 240:
                clean.append(text)
    return clean


def read_label(url, model, menu, text):
    criteria = finance.MENUS[menu]
    user = ("Menu (label: what it covers):\n"
            + "\n".join(f"- {label}: {description}" for label, description in criteria.items())
            + f"\n\nThe caller says: {text}")
    content = chat(url, model, READER_SYSTEM, user, 0.0)
    try:
        answer = str(json.loads(content).get("label", ""))
    except (json.JSONDecodeError, AttributeError):
        return "invalid", content
    by_key = {" ".join(normalize(label)): label for label in criteria}
    return by_key.get(" ".join(normalize(answer)), "invalid"), content


def briefs(menu):
    """(name, kind, intended label, prompt, cap) for every request of one menu."""
    spec = AREAS[menu]
    templates = BRIEFS[lang_of(menu)]
    areas = list(spec["areas"])
    keep = "ninguno"
    out = []
    for index, (label, scope) in enumerate(spec["areas"].items()):
        other = areas[(index + 1) % len(areas)]
        for kind, (n, cap) in AREA_KINDS.items():
            gold = keep if kind == "refused" else label
            prompt = templates[kind].format(n=n, business=spec["business"], label=label,
                                            scope=scope, other=other)
            out.append((f"{menu}.{slug(label)}.{kind}", kind, gold, prompt, cap))
    menu_gold = {"human": spec["human"], "human-with-no": spec["human"], "farewell": "colgar"}
    for kind, (n, cap) in MENU_KINDS.items():
        prompt = templates[kind].format(n=n, business=spec["business"])
        out.append((f"{menu}.{kind}", kind, menu_gold.get(kind, keep), prompt, cap))
    return out


def slug(label):
    return "_".join(normalize(label))


def load_raw(name):
    path = RAW / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def save_raw(entry):
    (RAW / f"{entry['name']}.json").write_text(
        json.dumps(entry, ensure_ascii=False, indent=1), encoding="utf-8")


def frozen_sets():
    references = []
    for name in OTHER_SETS:
        path = DATA / f"{name}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            if line:
                references.append(set(normalize(json.loads(line)["text"])))
    return references


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:11434/api/chat")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dev", action="store_true",
                        help="write the dev trio (finance_dev_*) instead of the test sets")
    args = parser.parse_args()

    global RAW, FROZEN_FILE, WRITER_SEED, OTHER_SETS
    generated = finance_sets.GENERATED
    if args.dev:
        RAW, FROZEN_FILE, WRITER_SEED = DATA / "raw_finance_dev", DATA / "finance_dev_frozen.json", 1
        OTHER_SETS = OTHER_SETS + finance_sets.GENERATED
        generated = finance_sets.DEV
    outputs = {dataset: DATA / f"{dataset}.jsonl" for dataset in generated}
    if FROZEN_FILE.exists() or any(path.exists() for path in outputs.values()):
        print("these finance sets are already written and frozen; nothing to do")
        return
    RAW.mkdir(parents=True, exist_ok=True)
    started = time.time()

    jobs = [(menu, *brief) for menu in ("bank", "coop", "bank_en") for brief in briefs(menu)]

    # 1. The writer. One request per brief, cached.
    def write(job):
        menu, name, kind, gold, prompt, cap = job
        entry = load_raw(name)
        if entry is None:
            entry = {"name": name, "menu": menu, "kind": kind, "intended": gold, "cap": cap,
                     "writer": WRITER, "prompt": prompt,
                     "phrases": write_phrases(args.url, menu, prompt), "readings": {}}
            save_raw(entry)
        return entry

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        entries = list(pool.map(write, jobs))
    print(f"written: {sum(len(e['phrases']) for e in entries)} phrases from {len(entries)} "
          f"briefs, {time.time() - started:.0f} s", flush=True)

    # 2. Drop near-duplicates, inside the new sets and against every other frozen set, before
    #    anyone reads them: a reader's time is not spent on a sentence that cannot be kept.
    references = frozen_sets()
    candidates = []
    for entry in entries:
        for text in entry["phrases"]:
            tokens = normalize(text)
            if too_close(tokens, references):
                continue
            references.append(set(tokens))
            candidates.append((entry, text))
    print(f"candidates after the near-duplicate filter: {len(candidates)}", flush=True)

    # 3. The readers, one model at a time so only one is loaded. Cached per sentence.
    for reader in READERS:
        pending = [(e, t) for e, t in candidates if t not in e["readings"].get(reader, {})]

        def read(item, reader=reader):
            entry, text = item
            return item, read_label(args.url, reader, entry["menu"], text)

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for done, ((entry, text), (label, raw)) in enumerate(
                    pool.map(read, pending), start=1):
                entry["readings"].setdefault(reader, {})[text] = {"label": label, "raw": raw}
                if done % 50 == 0 or done == len(pending):
                    print(f"{reader}: {done}/{len(pending)} read, "
                          f"{time.time() - started:.0f} s", flush=True)
        for entry in entries:
            save_raw(entry)

    # 4. Keep a sentence only if both readers gave the label the brief intended; then at most
    #    `cap` per brief, in the order the writer wrote them.
    rows = {dataset: [] for dataset in outputs}
    stats = {"candidates": len(candidates), "kept": 0, "disagreed": 0, "over_cap": 0}
    by_menu = {finance_sets.menu(d): d for d in outputs}
    taken = {}
    for entry, text in candidates:
        labels = [entry["readings"][reader][text]["label"] for reader in READERS]
        if any(label != entry["intended"] for label in labels):
            stats["disagreed"] += 1
            continue
        if taken.get(entry["name"], 0) >= entry["cap"]:
            stats["over_cap"] += 1
            continue
        taken[entry["name"]] = taken.get(entry["name"], 0) + 1
        tags = [entry["kind"]]
        if text == text.lower() and not re.search(r"[¿?¡!.,;:]", text):
            tags.append("asr")
        rows[by_menu[entry["menu"]]].append(
            {"text": text, "gold": entry["intended"], "tags": tags, "source": entry["name"]})
        stats["kept"] += 1

    frozen = {"written_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "writer": WRITER, "readers": list(READERS), "stats": stats, "files": {}}
    prefixes = {"finance_bank": "gb", "finance_coop": "gc", "finance_bank_en": "ge",
                "finance_dev_bank": "db", "finance_dev_coop": "dc", "finance_dev_bank_en": "de"}
    empty = [dataset for dataset in outputs if not rows[dataset]]
    if empty:
        sys.exit(f"no sentence survived in {', '.join(empty)}; nothing is written or frozen")
    for dataset, path in outputs.items():
        lines = [json.dumps({"id": f"{prefixes[dataset]}-{i:03d}", **row}, ensure_ascii=False)
                 + "\n" for i, row in enumerate(rows[dataset], start=1)]
        path.write_text("".join(lines), encoding="utf-8")
        frozen["files"][f"data/{path.name}"] = digest(path)
        print(f"{path.name}: {len(lines)} cases")
        for label in finance_sets.labels(dataset):
            print(f"  {label:20s} {sum(1 for r in rows[dataset] if r['gold'] == label)}")
    FROZEN_FILE.write_text(json.dumps(frozen, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"frozen: {stats}, {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
