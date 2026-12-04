"""Asks a local language model for the raw utterances and caches every answer.

The model only WRITES sentences. It never labels one: each request is for sentences of a
kind that is known beforehand, so the label comes from the request and not from the model.

Standard library only. Needs an Ollama server.
"""
import argparse
import concurrent.futures
import json
import re
import time
import urllib.request
from pathlib import Path

import domains

RAW = Path(__file__).parent / "raw"

STYLE = (
    "Sos hondureño y escribís frases tal como las dice la gente por teléfono en "
    "Centroamérica: español natural, casi siempre de usted, sin formalismos de carta. "
    "Variá mucho: unas frases de cuatro palabras, otras de veinte; unas empiezan con un "
    "saludo, la mayoría no; hombres y mujeres, jóvenes y mayores, apurados y tranquilos. "
    "Una de cada cuatro puede arrancar con una muletilla del habla local. Cada frase tiene "
    "que sonar a algo que alguien diría de verdad y empezar distinto que las demás. "
    "Devolvé SOLO un objeto JSON con la forma {\"frases\": [\"...\", \"...\"]}."
)

KINDS = {
    "indirect": (
        "Escribí {n} frases distintas que diría una persona que llama a {business} y "
        "necesita que se ocupe de su caso el área que atiende esto: «{description}». La "
        "persona QUIERE HACER un trámite o TIENE un problema concreto y lo cuenta. No son "
        "preguntas de información general como horarios, precios o dirección. No nombra el "
        "departamento ni pide que la transfieran."),
    "direct": (
        "Escribí {n} frases distintas de una persona que llama a {business} y pide que la "
        "comuniquen con el área de «{label}» ({description}). TODAS tienen que pedir que "
        "las pasen, comuniquen o transfieran, y nombrar el área. La mitad son muy cortas."),
    "negated": (
        "Escribí {n} frases distintas de una persona que llama a {business} y aclara que "
        "NO necesita el área de «{label}» ({description}): dice que no la pasen ahí, o que "
        "no tiene ese problema, y que solo quiere hacer una pregunta o que la atienda quien "
        "contestó. Cada frase tiene que llevar una negación clara."),
}

# Sentences where a negation describes the PROBLEM, and the caller still needs the area.
# Without them every "no" in the training data points at "keep talking", and the model
# learns the word instead of the meaning: "no tengo internet" is a request, not a refusal.
KINDS["needs_with_no"] = (
    "Escribí {n} frases distintas de una persona que llama a {business} y necesita que se "
    "ocupe de su caso el área que atiende esto: «{description}». En TODAS la persona "
    "cuenta su problema usando una negación: «no me funciona», «no me llegó», «no puedo», "
    "«no me han», «nunca me», «no tengo». La persona SÍ necesita ayuda con eso. No nombra "
    "el departamento.")

POOLS = {
    "farewell": (
        "Escribí {n} frases distintas con las que una persona termina una llamada "
        "telefónica a una empresa: se despide, agradece, dice que eso era todo o que ya no "
        "necesita nada más."),
    "greeting": (
        "Escribí {n} frases distintas de lo que dice una persona al empezar una llamada o a "
        "mitad de ella sin pedir nada todavía: saludos, «¿me escucha?», «un momento», "
        "«¿cómo dijo?», frases a medias, muletillas."),
    "human": (
        "Escribí {n} frases distintas de una persona que llama a una empresa, la atiende un "
        "agente automático y pide hablar con una persona de verdad, sin decir con qué "
        "departamento."),
    "human_with_no": (
        "Escribí {n} frases distintas de una persona que llama a una empresa, la atiende un "
        "agente automático y pide hablar con una persona de verdad. En TODAS usa una "
        "negación para decirlo: «no quiero hablar con una máquina», «no me sirve el "
        "robot», «con la grabación no». No dice con qué departamento."),
    "negated_hangup": (
        "Escribí {n} frases distintas de una persona que está en una llamada y pide que NO "
        "le cuelguen o aclara que todavía NO terminó: «no cuelgue», «espere, me falta otra "
        "cosa», «todavía no me despido». Cada frase tiene que llevar una negación clara."),
    # An angry caller. None of the phrases a native speaker wrote for the frustration test
    # is here: they are held out, and the builder drops anything close to them.
    "frustration": (
        "Escribí {n} frases distintas de una persona que está en una llamada con el agente "
        "automático de una empresa y está MOLESTA con el agente: le reclama que no "
        "entiende, que repite lo mismo, que no contesta lo que le preguntó, que ya le dijo "
        "que no. Algunas llevan malas palabras suaves de Centroamérica. NO pide hablar con "
        "otra persona, NO pide que la transfieran y NO se despide: solo se queja."),
    "frustration_human": (
        "Escribí {n} frases distintas de una persona que está en una llamada con el agente "
        "automático de una empresa, está MOLESTA porque no la entiende, y por eso exige "
        "hablar con una persona de verdad. Tiene que pedir claramente una persona."),
    "negated_human": (
        "Escribí {n} frases distintas de una persona que llama a una empresa y dice que NO "
        "quiere que la pasen con nadie todavía, que prefiere que le responda quien contestó."),
}

OPEN = (
    "Escribí {n} preguntas distintas de información general que haría una persona que llama "
    "a {business}: horarios, dirección, si abren feriados, formas de pago, parqueo, "
    "sucursales, requisitos. Son preguntas que contesta cualquiera en el mostrador; no "
    "piden que las pasen con nadie."
)


# --- Finance menus (domains.FINANCE) ---------------------------------------------------------
# The Spanish menus reuse the Spanish briefs above word for word, with the finance area as the
# destination. `bank_en` needs English sentences: the same briefs, in English. The human area
# gets one extra request, a `direct` one that names it; the rest of its sentences are the pools.
STYLE_EN = (
    "You write sentences the way people really talk on the phone to a company in the United "
    "States: natural spoken English, no letter-writing formality. Vary a lot: some sentences "
    "of four words, others of twenty; a few start with a greeting, most do not; men and "
    "women, young and old, in a hurry and calm. One in four may start with a filler. Every "
    "sentence must sound like something a person would really say and start differently "
    "from the others. Return ONLY a JSON object of the form {\"phrases\": [\"...\", \"...\"]}."
)

KINDS_EN = {
    "indirect": (
        "Write {n} different sentences a person would say when calling {business} and needing "
        "the area that handles this: «{description}». The person WANTS TO DO something or HAS "
        "a specific problem and says so. These are not general-information questions like "
        "hours, prices or address. They do not name the department or ask to be transferred."),
    "direct": (
        "Write {n} different sentences from a person calling {business} who asks to be put "
        "through to «{label}» ({description}). ALL of them must ask to be transferred, "
        "connected or put through, and name the department. Half are very short."),
    "negated": (
        "Write {n} different sentences from a person calling {business} who makes clear they "
        "do NOT need «{label}» ({description}): they say not to transfer them there, or that "
        "they do not have that problem, and that they only want to ask a question or be helped "
        "by whoever answered. Each sentence must carry a clear negation."),
    "needs_with_no": (
        "Write {n} different sentences from a person calling {business} who needs the area "
        "that handles this: «{description}». In ALL of them the person describes the problem "
        "with a negation: \"it doesn't work\", \"I never got\", \"I can't\", \"they haven't\", "
        "\"I don't have\". The person DOES need help with it. They do not name the department."),
}

POOLS_EN = {
    "farewell": (
        "Write {n} different sentences with which a person ends a phone call to a company: "
        "says goodbye, thanks, says that was all or that they need nothing else."),
    "greeting": (
        "Write {n} different things a person says at the start of a phone call, or in the "
        "middle of it, without asking for anything yet: greetings, \"can you hear me?\", "
        "\"one moment\", \"sorry, what?\", half sentences, fillers."),
    "human": (
        "Write {n} different sentences from a person calling a company, answered by an "
        "automated agent, who asks to talk to a real person, without saying which department."),
    "human_with_no": (
        "Write {n} different sentences from a person calling a company, answered by an "
        "automated agent, who asks for a real person. In ALL of them they say it with a "
        "negation: \"I don't want to talk to a machine\", \"not the robot\". They do not say "
        "which department."),
    "negated_hangup": (
        "Write {n} different sentences from a person on a phone call who asks NOT to be hung "
        "up on, or says they are NOT done yet: \"don't hang up\", \"wait, there's one more "
        "thing\". Each sentence must carry a clear negation."),
    "frustration": (
        "Write {n} different sentences from a person on a call with a company's automated agent "
        "who is ANNOYED with the agent: it does not understand, keeps repeating itself, does "
        "not answer the question, they already said no. Some carry mild swearing. They do NOT "
        "ask for another person, do NOT ask to be transferred and do NOT say goodbye."),
    "frustration_human": (
        "Write {n} different sentences from a person on a call with a company's automated agent "
        "who is ANNOYED because it does not understand, and so demands a real person. They "
        "must clearly ask for a person."),
    "negated_human": (
        "Write {n} different sentences from a person calling a company who says they do NOT "
        "want to be transferred to anyone yet, and would rather the one who answered helps."),
}

OPEN_EN = (
    "Write {n} different general-information questions a person calling {business} would "
    "ask: hours, address, holidays, payment methods, parking, branches, general requirements. "
    "Anyone at the front desk answers them; they do not ask to be transferred."
)

# The human area, named. Sentences that do not name it come from the pools.
HUMAN_DIRECT = {
    "es": ("Escribí {n} frases distintas de una persona que llama a {business} y pide que la "
           "comuniquen con «{label}». TODAS tienen que pedir que las pasen, comuniquen o "
           "transfieran, y nombrar «{label}». La mitad son muy cortas."),
    "en": ("Write {n} different sentences from a person calling {business} who asks to be put "
           "through to «{label}». ALL of them must ask to be transferred, connected or put "
           "through, and name «{label}». Half are very short."),
}


# --- finance-v2: what finance-v1 still got wrong, by kind of sentence --------------------------
# Every brief below comes from the label policy in finance.py (written before any sentence), not
# from a test sentence: a rate or an amount goes to the area that has it; what the receptionist
# answers itself (hours, branches, whether something can be done by phone, who is speaking,
# not whether a product exists: finance-v2 had that and it taught that naming a loan is not wanting one) is `ninguno`; anger without a request is `ninguno`; the boundaries
# the policy draws between neighbouring areas get sentences of their own.
FINANCE_RATES = {
    "es": ("Escribí {n} preguntas distintas de una persona que llama a {business} y quiere saber "
           "una CIFRA de esto: «{description}»: la tasa de interés, una comisión, el monto mínimo, "
           "cuánto le pagan, cuánto le cobran, de cuánto es la cuota o el plazo. Pregunta la cifra; "
           "no nombra ningún departamento."),
    "en": ("Write {n} different questions from a person calling {business} who wants a FIGURE "
           "about this: «{description}»: the interest rate, a fee, the minimum amount, how much "
           "they pay or charge, the installment or the term. They ask for the figure and do not "
           "name any department."),
}
# Neighbouring areas, drawn the way the policy draws them.
FINANCE_BOUNDARY = {
    "bank": {
        "banca_en_linea": "el token no le llega, la app no lo deja entrar o se bloqueó el usuario JUSTO cuando "
                          "quería hacer una transferencia o un pago; el problema es entrar o el token, no el dinero",
        "cuentas": "mandó o recibió una transferencia o un depósito y el dinero NO aparece en la cuenta, o no "
                   "le llegó el estado de cuenta, o no puede ver el saldo de su cuenta",
        "tarjetas": "perdió la tarjeta, se la robaron, se la prestó a alguien y la perdió, o ve compras que "
                    "no hizo en la tarjeta y quiere bloquearla",
        "creditos": "quiere un préstamo nuevo, o pregunta por el desembolso o la cuota de su préstamo, que "
                    "está al día",
    },
    "coop": {
        "cobros": "no puede pagar la cuota, se atrasó, no tiene saldo para que le cobren la cuota, le "
                  "llegó un mensaje o una llamada de cobro, o quiere un arreglo de pago",
        "creditos": "quiere un préstamo de socio nuevo para algo concreto, o pregunta por el desembolso o "
                    "la cuota de este mes, que está al día",
        "ahorros": "sus ahorros o aportaciones: depositar, retirar, saber el saldo de lo ahorrado",
        "afiliacion": "quiere hacerse socio o actualizar sus datos de socio",
    },
    "bank_en": {
        "online_banking": "the token never arrives, the app will not let them log in or the user got blocked "
                          "RIGHT when they wanted to make a transfer or a payment; the problem is logging in, not money",
        "accounts": "a transfer or deposit does NOT show up in the account, they never got the monthly "
                    "statement, or they cannot see the account balance",
        "cards": "lost the card, it was stolen, or there are purchases on the card they did not make",
        "loans": "wants a new loan, or asks about the disbursement or the installment of a loan that is up to date",
    },
}
FINANCE_MENU_KINDS = {
    "es": {
        "open_more": (20, "ninguno",
                      "Escribí {n} preguntas distintas que una persona le hace por teléfono a {business} y "
                      "que contesta la recepcionista sin pasar a nadie: el horario (también sábados, "
                      "domingos y feriados), dónde queda una agencia, si un trámite se puede hacer por "
                      "teléfono o hay que ir en persona, o con quién está hablando. NO preguntan por "
                      "préstamos, tarjetas, cuentas ni tasas (eso es de un área); ninguna pide que la pasen ni "
                      "habla de su caso."),
        "greeting_named": (20, "ninguno",
                           "Escribí {n} frases distintas de una persona que empieza una llamada a {business} "
                           "y todavía no pide nada: saluda, pregunta si habla con el banco o la cooperativa, "
                           "si la escuchan, dice su nombre o que llama de parte de alguien. Puede nombrar la "
                           "institución o un producto, pero no pide nada ni cuenta un problema."),
        "human_exec": (15, "HUMAN",
                       "Escribí {n} frases distintas de una persona que llama a {business} y pregunta si hay "
                       "un ejecutivo, un asesor, un oficial o alguien disponible que la atienda u oriente, "
                       "SIN decir de qué área ni para qué trámite."),
        "frustration_named": (15, "ninguno",
                              "Escribí {n} frases distintas de una persona MOLESTA con la grabación o el agente "
                              "automático de {business}: dice que nadie la escucha, que lleva rato esperando, "
                              "que ya se cansó, que no le resuelven. NO pide una persona, NO pide un área, NO "
                              "se despide y NO cuenta qué trámite quiere."),
    },
    "en": {
        "open_more": (20, "ninguno",
                      "Write {n} different questions a person asks {business} on the phone that the "
                      "receptionist answers without transferring: opening hours (also weekends and "
                      "holidays), where a branch is or the closest one, whether something can be done by "
                      "phone or in person, or who they are talking to. They do NOT ask about loans, cards, "
                      "accounts or rates (that belongs to an area); none asks to be transferred or is about "
                      "their own case."),
        "greeting_named": (20, "ninguno",
                           "Write {n} different things a person says when starting a call to {business} "
                           "without asking for anything yet: greets, asks if this is the bank, if they can "
                           "be heard, says their name. They may name the bank or a product, but ask for "
                           "nothing and describe no problem."),
        "human_exec": (15, "HUMAN",
                       "Write {n} different sentences from a person calling {business} who asks whether a "
                       "representative, an advisor, an officer or anyone is available to help them, "
                       "WITHOUT saying which department or what for."),
        "frustration_named": (15, "ninguno",
                              "Write {n} different sentences from a person ANNOYED with the recording or the "
                              "automated agent of {business}: nobody listens, they have waited too long, they "
                              "are fed up, it keeps repeating the menu, it will not let them talk. They do NOT "
                              "ask for a person or a department, do NOT say goodbye, do NOT say what they need, "
                              "and do NOT ask not to be hung up on."),
    },
}


FINANCE_BOUNDARY_NO = {
    "bank": {"tarjetas": "la tarjeta aparece bloqueada o rechazada y no puede comprar ni pagar con ella"},
    "coop": {"cobros": "no tiene saldo, fondos o plata para pagar la cuota, no le pudieron cobrar la cuota, "
                       "o va atrasado con el préstamo"},
    "bank_en": {"cards": "the card shows as blocked or declined and they cannot buy or pay with it"},
}


# finance-v2d, from the errors on the hand-written dev2 trio (each a line of the label policy):
# wanting something said as a question about whether it can be done, or in everyday words, is
# still the area; "am I talking to a person or a machine" is a question the agent answers; and
# more neighbouring-area pairs.
FINANCE_WANTS = {
    "es": ("Escribí {n} frases distintas de una persona que llama a {business} y QUIERE esto: "
           "«{description}», pero lo dice como pregunta de si se puede o con palabras de todos los días "
           "(«¿será que me prestan…?», «¿se puede…?», «quería ver si ustedes…», «la plata», «el plástico», "
           "«la aplicación», «lo que debo»), a veces después de contar algo que no importa. SÍ quiere "
           "hacer el trámite. No nombra el departamento."),
    "en": ("Write {n} different sentences from a person calling {business} who WANTS this: "
           "«{description}», but says it as a question about whether it is possible or in everyday "
           "words («do you guys…», «is it possible to…», «I was wondering if…», «the plastic», «the app "
           "thing», «what I owe»), sometimes after some irrelevant context. They DO want it done. They "
           "do not name the department."),
}
FINANCE_BOUNDARY_D = {
    "bank": {"cuentas": "mandó dinero por la app o por la página y a la otra persona no le llegó, o se lo "
                        "descontaron dos veces de la cuenta",
             "tarjetas": "quiere que le suban el límite o el cupo de la tarjeta, o no reconoce cargos en el "
                         "estado de cuenta de la tarjeta"},
    # finance-v2e: the refinancing brief for Créditos (v2d) pulled every instalment sentence to Créditos;
    # replaced by the instalment trouble that the policy sends to Cobros.
    "coop": {"cobros": "no le alcanza para la cuota de este mes, se atrasó y quiere ponerse al día, o la cuenta "
                       "de donde le debitan la cuota quedó sin plata",
             "ahorros": "no le pagaron o no ve los intereses de su plazo fijo o de sus ahorros",
             "afiliacion": "quiere cambiar su teléfono, correo, dirección o beneficiarios de socio, o "
                           "afiliar a un familiar"},
    "bank_en": {"accounts": "sent money through the app or the website and it never reached the other "
                            "person, or the account was charged twice",
                "cards": "wants a higher card limit, or does not recognise charges on the card statement"},
}
FINANCE_HUMAN_DEMAND = {
    "es": ("Escribí {n} frases distintas de una persona que llama a {business}, está harta del agente "
           "automático y EXIGE una persona, a veces como pregunta o amenaza («¿hablo con alguien o le "
           "cuelgo?», «¿me pasa con un humano o qué?», «póngame a alguien de verdad»). Pide claramente "
           "una persona, sin decir de qué área."),
    "en": ("Write {n} different sentences from a person calling {business}, fed up with the automated "
           "agent, who DEMANDS a person, sometimes as a question or a threat («do I get a human or do I "
           "hang up?», «are you putting me through to a person or what?»). They clearly ask for a person, "
           "without naming a department."),
}
FINANCE_IDENTITY = {
    "es": ("Escribí {n} preguntas distintas de una persona que llama a {business} y pregunta si está "
           "hablando con una persona o con una máquina, con quién habla o si es una grabación. Solo "
           "PREGUNTA; no pide que la pasen con nadie."),
    "en": ("Write {n} different questions from a person calling {business} who asks whether they are "
           "talking to a person or a machine, who they are talking to, or whether this is a recording. "
           "They only ASK; they do not ask to be transferred."),
}


def finance_v2_jobs(rounds):
    jobs = []
    for menu, spec in domains.FINANCE.items():
        lang = spec["lang"]
        style = STYLE_EN if lang == "en" else STYLE
        for slug, (label, description) in spec["areas"].items():
            jobs.append((f"finance.{menu}.{slug}.rates", FINANCE_RATES[lang].format(
                n=12, business=spec["business"], description=description), rounds, style))
            scope = FINANCE_BOUNDARY[menu].get(slug)
            if scope:
                template = KINDS_EN["needs_with_no"] if lang == "en" else KINDS["indirect"]
                jobs.append((f"finance.{menu}.{slug}.boundary", template.format(
                    n=15, business=spec["business"], label=label, description=scope),
                    rounds * 2, style))
        for slug, (label, description) in spec["areas"].items():
            jobs.append((f"finance.{menu}.{slug}.wants", FINANCE_WANTS[lang].format(
                n=15, business=spec["business"], description=description), rounds * 2, style))
        for slug, scope in FINANCE_BOUNDARY_D[menu].items():
            label = spec["areas"][slug][0]
            template = KINDS_EN["indirect"] if lang == "en" else KINDS["indirect"]
            jobs.append((f"finance.{menu}.{slug}.boundary_d", template.format(
                n=15, business=spec["business"], label=label, description=scope), rounds * 2, style))
        jobs.append((f"finance.{menu}.human_demand", FINANCE_HUMAN_DEMAND[lang].format(
            n=15, business=spec["business"]), rounds * 2, style))
        jobs.append((f"finance.{menu}.identity", FINANCE_IDENTITY[lang].format(
            n=15, business=spec["business"]), rounds * 2, style))
        jobs.append((f"finance.{menu}.frustration_named_b", FINANCE_MENU_KINDS[lang]["frustration_named"][2].format(
            n=15, business=spec["business"]), rounds * 3, style))
        for slug, scope in FINANCE_BOUNDARY_NO[menu].items():
            label = spec["areas"][slug][0]
            template = KINDS_EN["needs_with_no"] if lang == "en" else KINDS["needs_with_no"]
            jobs.append((f"finance.{menu}.{slug}.boundary_no", template.format(
                n=15, business=spec["business"], label=label, description=scope), rounds * 2, style))
        for kind, (n, _, template) in FINANCE_MENU_KINDS[lang].items():
            # open_more2: the product-free rewrite of open_more (finance-v2c)
            name = "open_more2" if kind == "open_more" else kind
            jobs.append((f"finance.{menu}.{name}", template.format(n=n, business=spec["business"]),
                         rounds * 3, style))
    return jobs


def finance_jobs(rounds):
    """(name, prompt, rounds, style) for every finance request. Files start with `finance.`."""
    jobs = []
    for menu, spec in domains.FINANCE.items():
        english = spec["lang"] == "en"
        kinds, style = (KINDS_EN, STYLE_EN) if english else (KINDS, STYLE)
        for slug, (label, description) in spec["areas"].items():
            for kind, template in kinds.items():
                n = {"indirect": 20, "direct": 8, "negated": 8, "needs_with_no": 8}[kind]
                jobs.append((f"finance.{menu}.{slug}.{kind}", template.format(
                    n=n, business=spec["business"], label=label, description=description),
                    rounds, style))
        human_slug, human_label = spec["human"]
        jobs.append((f"finance.{menu}.{human_slug}.direct", HUMAN_DIRECT[spec["lang"]].format(
            n=8, business=spec["business"], label=human_label), rounds, style))
        jobs.append((f"finance.{menu}.open", (OPEN_EN if english else OPEN).format(
            n=15, business=spec["business"]), rounds, style))
        if english:
            # The Spanish menus reuse the Spanish pools (pool.*); English needs its own.
            for name, template in POOLS_EN.items():
                jobs.append((f"finance.{menu}.pool.{name}", template.format(n=25),
                             rounds * 3, style))
    return jobs


def ask(url, model, prompt, temperature, style=STYLE):
    body = json.dumps({
        "model": model, "stream": False, "think": False, "format": "json",
        "keep_alive": "30m",
        "messages": [{"role": "system", "content": style},
                     {"role": "user", "content": prompt}],
        "options": {"temperature": temperature, "num_predict": 2500},
    }).encode()
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        content = json.loads(response.read())["message"]["content"]
    try:
        payload = json.loads(content)
        phrases = payload.get("frases") or payload.get("phrases") or []
    except (json.JSONDecodeError, AttributeError):
        return []
    clean = []
    for phrase in phrases:
        if isinstance(phrase, str):
            text = re.sub(r"\s+", " ", phrase).strip().strip('"«»')
            if 3 <= len(text) <= 240:
                clean.append(text)
    return clean


def cached(name, url, model, prompt, rounds, temperature, style=STYLE):
    path = RAW / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["phrases"]
    seen, phrases = set(), []
    for _ in range(rounds):
        for phrase in ask(url, model, prompt, temperature, style):
            key = phrase.lower()
            if key not in seen:
                seen.add(key)
                phrases.append(phrase)
    path.write_text(json.dumps(
        {"name": name, "model": model, "prompt": prompt, "phrases": phrases},
        ensure_ascii=False, indent=1), encoding="utf-8")
    return phrases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:11434/api/chat")
    parser.add_argument("--model", default="qwen3.6:35b-a3b-q8_0")
    parser.add_argument("--only", default=None, help="one domain, to try the prompts")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--set", default="es_phone", choices=["es_phone", "finance"],
                        help="es_phone: the trades of the first benchmark (the default, as "
                             "committed); finance: the bank and credit-union menus")
    args = parser.parse_args()

    RAW.mkdir(exist_ok=True)
    started = time.time()

    jobs = []
    if args.set == "finance":
        jobs = finance_jobs(args.rounds) + finance_v2_jobs(args.rounds)
    for key, domain in (domains.DOMAINS.items() if args.set == "es_phone" else ()):
        if args.only and key != args.only:
            continue
        for label, description in domain["departments"].items():
            for kind, template in KINDS.items():
                n = {"indirect": 20, "direct": 8, "negated": 8, "needs_with_no": 8}[kind]
                jobs.append((f"{key}.{label}.{kind}", template.format(
                    n=n, business=domain["business"], label=label,
                    description=description), args.rounds, STYLE))
        jobs.append((f"{key}.open", OPEN.format(n=15, business=domain["business"]), args.rounds,
                     STYLE))

    if not args.only and args.set == "es_phone":
        for name, template in POOLS.items():
            jobs.append((f"pool.{name}", template.format(n=25), args.rounds * 3, STYLE))

    total = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(cached, name, args.url, args.model, prompt, rounds, args.temperature,
                        style): name
            for name, prompt, rounds, style in jobs}
        for done, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            total += len(future.result())
            if done % 10 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} requests, {total} phrases, "
                      f"{time.time() - started:.0f} s", flush=True)

    print(f"{total} phrases in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
