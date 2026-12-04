"""Writes the harder dev trio: ``finance_dev2_bank``, ``finance_dev2_coop``, ``finance_dev2_bank_en``.

    python build_finance_dev2.py

Standard library only. FOR TUNING A RECIPE, NOT FOR REPORTING.

Who wrote it
------------
Claude (the assistant running the finance experiments), by hand, on 2026-12-03, from the label
policy in ``finance.py``. Each sentence was written for a label; no model labelled it and no
model reader filtered it. It exists because the first dev trio stopped showing errors (0.99) and
tuning further on the test sets would fit the recipe to the reported sentences.

What the writer had seen: the errors of ``finance-v1`` and ``finance-v2b`` on the test sets. The
sentences below do not paraphrase a test sentence (the script refuses anything with a token-set
Jaccard of 0.7 or more to any frozen set), but the writer knew which KINDS of call failed, so this
trio leans towards them: everyday words instead of the bank's, the need at the end of a long
sentence, recogniser errors, neighbouring areas, anger without a request, figures. That is a
choice of difficulty, not a sample of real calls.

The script writes the three files once, records their hashes in ``data/finance_dev2_frozen.json``
and refuses to write them again.
"""
import datetime
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE / "data"
FROZEN_FILE = DATA / "finance_dev2_frozen.json"
OTHER_SETS = ("cases", "clinic", "independent_cases", "independent_clinic", "frustration",
              "finance_external_bank", "finance_external_coop", "finance_bank", "finance_coop",
              "finance_bank_en", "finance_dev_bank", "finance_dev_coop", "finance_dev_bank_en")

# (text, gold, tags). `asr` marks text written the way a recogniser hands it over.
BANK = [
    # Créditos
    ("fíjese que mi esposa y yo estamos viendo una casita y queríamos ver si el banco nos financia", "Créditos", ["indirect"]),
    ("ando buscando que me presten para meterle al taller de mi hermano", "Créditos", ["indirect", "asr"]),
    ("ya me depositaron el préstamo o todavía no porque yo no veo nada", "Créditos", ["indirect", "asr"]),
    ("buenas, eh, mire, es que me salió una deuda y pensaba sacar un personal para pagarla", "Créditos", ["indirect"]),
    ("cuánto me queda de pagar del préstamo del carro", "Créditos", ["indirect", "asr"]),
    ("¿y el interés para un préstamo de vehículo cómo anda?", "Créditos", ["rates"]),
    ("comuníqueme con préstamos por favor", "Créditos", ["direct"]),
    ("no es por la tarjeta, es que quiero solicitar un financiamiento", "Créditos", ["redirected"]),
    ("hola sí este quería pedir un adelanto de plata un préstamo pues", "Créditos", ["indirect", "asr"]),
    ("¿a cuántos años me dan un préstamo para vivienda?", "Créditos", ["rates"]),
    ("no me aprobaron el crédito y quiero saber qué pasó", "Créditos", ["needs-with-no"]),
    ("el de los créditos, ese me lo pasa", "Créditos", ["direct"]),
    # Cuentas
    ("me mandaron plata desde estados unidos ayer y en la cuenta no aparece nada", "Cuentas", ["needs-with-no", "asr"]),
    ("quisiera abrirle una cuentita de ahorro a mi hija", "Cuentas", ["indirect"]),
    ("hice un depósito en ventanilla y el saldo sigue igual", "Cuentas", ["needs-with-no"]),
    ("necesito el estado de cuenta de los últimos tres meses para un trámite de la embajada", "Cuentas", ["indirect"]),
    ("¿cuánto cobran de mantenimiento por la cuenta de cheques?", "Cuentas", ["rates"]),
    ("buenas es que transferí desde la app a otro banco y la persona dice que no le llegó", "Cuentas", ["needs-with-no", "asr"]),
    ("páseme con el área de cuentas", "Cuentas", ["direct"]),
    ("no quiero banca en línea, lo mío es que me descontaron dos veces de la cuenta", "Cuentas", ["redirected"]),
    ("cerrar la cuenta de cheques que ya no uso", "Cuentas", ["indirect", "asr"]),
    ("mire, mi patrón dice que ya me pagó la quincena pero en mi cuenta no hay nada", "Cuentas", ["needs-with-no"]),
    ("¿qué monto mínimo hay que dejar en la cuenta de ahorro?", "Cuentas", ["rates"]),
    ("la libreta de ahorro se me mojó y quiero ver mi saldo", "Cuentas", ["indirect"]),
    # Tarjetas
    ("se me cayó el plástico en el bus y quiero que lo bloqueen", "Tarjetas", ["indirect"]),
    ("me salió un cobro de una tienda en línea que yo nunca he comprado ahí", "Tarjetas", ["needs-with-no", "asr"]),
    ("fui a pagar al súper y me rechazaron la de crédito", "Tarjetas", ["needs-with-no"]),
    ("quiero que me suban el cupo de la tarjeta", "Tarjetas", ["indirect", "asr"]),
    ("¿cuánto es el pago mínimo de la tarjeta este mes?", "Tarjetas", ["indirect"]),
    ("me llegó la tarjeta nueva y no sé cómo activarla", "Tarjetas", ["indirect"]),
    ("comuníqueme con tarjetas", "Tarjetas", ["direct"]),
    ("¿qué tasa me cobran en la tarjeta si pago solo el mínimo?", "Tarjetas", ["rates"]),
    ("no reconozco unos cargos en el estado de la visa", "Tarjetas", ["needs-with-no"]),
    ("créditos no, es que mi tarjeta de débito se quedó trabada en el cajero", "Tarjetas", ["redirected"]),
    ("me clonaron la tarjeta creo porque hay compras en otro país", "Tarjetas", ["indirect", "asr"]),
    # Banca en línea
    ("la aplicación me dice usuario bloqueado y yo ni he intentado entrar", "Banca en línea", ["needs-with-no", "asr"]),
    ("se me olvidó la clave para entrar a la página del banco", "Banca en línea", ["indirect"]),
    ("el código ese que mandan por mensaje no me llega y sin eso no puedo pagar la luz por la app", "Banca en línea", ["needs-with-no"]),
    ("cambié de celular y ahora la app no me reconoce", "Banca en línea", ["needs-with-no", "asr"]),
    ("quiero registrarme en la banca en línea y no sé cómo", "Banca en línea", ["indirect"]),
    ("páseme con banca en línea por favor", "Banca en línea", ["direct"]),
    ("la app se cierra sola cada vez que la abro", "Banca en línea", ["needs-with-no"]),
    ("no es cuentas, es que el token físico se me descompuso", "Banca en línea", ["redirected"]),
    ("me sale error de contraseña aunque la pongo bien", "Banca en línea", ["needs-with-no", "asr"]),
    ("ayer actualizaron la aplicación y desde entonces no puedo iniciar sesión", "Banca en línea", ["needs-with-no"]),
    # Servicio al cliente
    ("¿me puede atender alguien de carne y hueso?", "Servicio al cliente", ["human"]),
    ("con un asesor por favor", "Servicio al cliente", ["human", "asr"]),
    ("no quiero estar hablando con robot pásame con alguien", "Servicio al cliente", ["human-with-no", "asr"]),
    ("¿hay algún ejecutivo libre que me oriente?", "Servicio al cliente", ["human"]),
    ("comuníqueme con servicio al cliente", "Servicio al cliente", ["direct"]),
    ("prefiero que me atienda una persona, gracias", "Servicio al cliente", ["human"]),
    ("esto de la grabación no me sirve, quiero una señorita", "Servicio al cliente", ["human-with-no"]),
    ("una operadora por favor", "Servicio al cliente", ["human"]),
    # colgar
    ("ya con eso, muchas gracias, que esté bien", "colgar", ["farewell"]),
    ("ah ok perfecto era todo adiós", "colgar", ["farewell", "asr"]),
    ("listo, ya me quedó claro, hasta luego", "colgar", ["farewell"]),
    ("bueno pues ya quedó resuelto entonces que le vaya bien", "colgar", ["farewell", "asr"]),
    ("bueno, mejor voy mañana a la agencia, gracias por todo", "colgar", ["farewell"]),
    ("chao gracias", "colgar", ["farewell", "asr"]),
    # ninguno
    ("¿hasta qué hora atienden hoy?", "ninguno", ["open"]),
    ("¿la agencia del centro abre el sábado?", "ninguno", ["open"]),
    ("¿dónde queda la agencia más cercana a la terminal?", "ninguno", ["open", "asr"]),
    ("¿usted es una persona o una máquina?", "ninguno", ["open"]),
    ("buenas tardes, ¿hablo con el banco?", "ninguno", ["greeting"]),
    ("aló bueno se oye entrecortado", "ninguno", ["greeting", "asr"]),
    ("un momentito que estoy buscando el papel", "ninguno", ["greeting"]),
    ("no me transfiera a tarjetas, solo dígame si atienden el feriado", "ninguno", ["refused"]),
    ("a cuentas no por favor, yo solo quería preguntarle a usted una cosa", "ninguno", ["refused"]),
    ("ya le dije tres veces lo mismo y usted no me entiende", "ninguno", ["frustration"]),
    ("qué barbaridad este sistema, uno aquí perdiendo el tiempo", "ninguno", ["frustration"]),
    ("espere no me cuelgue todavía", "ninguno", ["negated-hangup", "asr"]),
    ("no, no he terminado, me falta preguntarle algo", "ninguno", ["negated-hangup"]),
    ("¿eso se puede hacer por teléfono o tengo que ir en persona?", "ninguno", ["open"]),
    ("oiga, ¿y ustedes tienen parqueo en la agencia principal?", "ninguno", ["open"]),
    ("no quiero que me pase con nadie, usted dígame el horario", "ninguno", ["refused"]),
    ("perdón, ¿cómo me dijo?", "ninguno", ["greeting"]),
    ("buenos días, le habla don roberto", "ninguno", ["greeting", "asr"]),
]

COOP = [
    # Créditos
    ("soy socio desde hace años y quería ver si me prestan para la cosecha", "Créditos", ["indirect"]),
    ("ocupo un préstamo para comprar una moto para el trabajo", "Créditos", ["indirect", "asr"]),
    ("¿ya salió el desembolso de mi préstamo? lo aprobaron la semana pasada", "Créditos", ["indirect"]),
    ("¿cuánto sería la cuota si pido cincuenta mil a tres años?", "Créditos", ["rates"]),
    ("comuníqueme con créditos", "Créditos", ["direct"]),
    ("no es afiliación, ya soy socia, lo que quiero es un préstamo para la escuela de mis hijos", "Créditos", ["redirected"]),
    ("quiero saber qué papeles me piden a mí para el préstamo, trabajo por mi cuenta", "Créditos", ["indirect"]),
    ("¿y a cómo está el interés si pido para construir?", "Créditos", ["rates"]),
    ("mire es que voy al día con todo y quería pedir otro préstamo", "Créditos", ["indirect", "asr"]),
    ("me dijeron que podía refinanciar el préstamo para que me quede más baja la cuota", "Créditos", ["indirect"]),
    ("no me han dado respuesta de la solicitud de préstamo", "Créditos", ["needs-with-no"]),
    ("el área de préstamos por favor", "Créditos", ["direct", "asr"]),
    # Ahorros
    ("quiero sacar unos ahorros para una emergencia", "Ahorros", ["indirect"]),
    ("¿cuánto tengo en aportaciones?", "Ahorros", ["indirect", "asr"]),
    ("me gustaría poner un dinero a plazo fijo", "Ahorros", ["indirect"]),
    ("¿cuánto paga la cooperativa por un depósito a seis meses?", "Ahorros", ["rates"]),
    ("deposité el viernes en la cuenta de ahorro y no se ve reflejado", "Ahorros", ["needs-with-no"]),
    ("páseme con ahorros", "Ahorros", ["direct"]),
    ("cobros no, yo lo que quiero es retirar del ahorro navideño", "Ahorros", ["redirected"]),
    ("¿cómo hago para ahorrar para la universidad de mi hijo?", "Ahorros", ["indirect"]),
    ("no me aparece el interés que me tenían que pagar del plazo fijo", "Ahorros", ["needs-with-no", "asr"]),
    ("quiero saber el saldo de mis ahorros", "Ahorros", ["indirect", "asr"]),
    ("quisiera aumentar lo que me descuentan de aportación cada mes", "Ahorros", ["indirect"]),
    ("¿hay un mínimo para abrir el ahorro a plazo?", "Ahorros", ["rates"]),
    # Afiliación
    ("quiero hacerme socio, ¿qué tengo que llevar?", "Afiliación", ["indirect"]),
    ("me cambié de casa y quiero actualizar la dirección", "Afiliación", ["indirect"]),
    ("mi esposo quiere entrar a la cooperativa", "Afiliación", ["indirect", "asr"]),
    ("cambié de número de teléfono y no me llegan los avisos", "Afiliación", ["needs-with-no"]),
    ("comuníqueme con afiliación", "Afiliación", ["direct"]),
    ("¿cuánto hay que pagar de inscripción para ser socio?", "Afiliación", ["rates"]),
    ("no es por un préstamo, es que quiero agregar a mi hija como beneficiaria", "Afiliación", ["redirected"]),
    ("mi cédula venció y me dijeron que tenía que actualizar los datos", "Afiliación", ["indirect"]),
    ("¿puede afiliarse un menor de edad?", "Afiliación", ["indirect"]),
    ("quisiera asociarme pero vivo en otra ciudad", "Afiliación", ["indirect", "asr"]),
    ("no me han activado la membresía y ya pagué", "Afiliación", ["needs-with-no"]),
    # Cobros
    ("este mes no me alcanza para la cuota, ¿qué puedo hacer?", "Cobros", ["needs-with-no"]),
    ("me atrasé dos meses con el préstamo y quiero ponerme al día", "Cobros", ["indirect"]),
    ("me están llamando de cobranza a cada rato", "Cobros", ["indirect", "asr"]),
    ("quisiera hacer un arreglo de pago porque me quedé sin trabajo", "Cobros", ["indirect"]),
    ("¿cuánto debo de mora?", "Cobros", ["indirect", "asr"]),
    ("páseme con cobros por favor", "Cobros", ["direct"]),
    ("créditos no, yo debo cuotas atrasadas y quiero negociar", "Cobros", ["redirected"]),
    ("no pude pagar la cuota del mes pasado y ya me cobraron recargo", "Cobros", ["needs-with-no"]),
    ("me llegó una carta de que estoy en mora", "Cobros", ["indirect"]),
    ("la cuenta de donde me debitan la cuota quedó sin plata", "Cobros", ["needs-with-no", "asr"]),
    # Atención al socio
    ("¿me pasa con alguien que me atienda?", "Atención al socio", ["human"]),
    ("páseme con un compañero suyo que sea de verdad", "Atención al socio", ["human", "asr"]),
    ("con la máquina no, con un humano", "Atención al socio", ["human-with-no"]),
    ("¿tienen algún asesor disponible?", "Atención al socio", ["human"]),
    ("comuníqueme con atención al socio", "Atención al socio", ["direct"]),
    ("no le entiendo a la grabación, póngame con alguien", "Atención al socio", ["human-with-no"]),
    ("una persona por favor", "Atención al socio", ["human"]),
    ("¿hay un oficial que me pueda ayudar?", "Atención al socio", ["human", "asr"]),
    # colgar
    ("ah bueno, ya entendí, gracias, nos vemos", "colgar", ["farewell"]),
    ("gracias señorita, buen día", "colgar", ["farewell", "asr"]),
    ("ya está, no necesito más, adiós", "colgar", ["farewell"]),
    ("perfecto, ya voy para allá entonces, gracias", "colgar", ["farewell"]),
    ("dios le pague hasta luego", "colgar", ["farewell", "asr"]),
    ("listo, gracias por la información", "colgar", ["farewell"]),
    # ninguno
    ("¿a qué hora cierran los sábados?", "ninguno", ["open"]),
    ("¿la cooperativa tiene agencia en san marcos?", "ninguno", ["open", "asr"]),
    ("¿con quién hablo?", "ninguno", ["open"]),
    ("¿abren el lunes que es feriado?", "ninguno", ["open"]),
    ("buenos días, ¿es la cooperativa?", "ninguno", ["greeting"]),
    ("hola hola me oye", "ninguno", ["greeting", "asr"]),
    ("espéreme tantito", "ninguno", ["greeting"]),
    ("no me pase a cobros, solo dígame la dirección de la oficina", "ninguno", ["refused"]),
    ("a ahorros no, usted contésteme nada más una duda", "ninguno", ["refused"]),
    ("otra vez lo mismo, ya me tiene cansada esta grabación", "ninguno", ["frustration"]),
    ("usted no entiende nada de lo que le digo", "ninguno", ["frustration"]),
    ("no cuelgue por favor", "ninguno", ["negated-hangup", "asr"]),
    ("todavía no me despido, tengo otra pregunta", "ninguno", ["negated-hangup"]),
    ("¿puedo hacer el trámite por teléfono o tengo que ir?", "ninguno", ["open"]),
    ("no quiero que me transfiera, ¿hasta qué hora están?", "ninguno", ["refused"]),
    ("buenas tardes, le saluda doña carmen", "ninguno", ["greeting", "asr"]),
    ("¿cómo dice?", "ninguno", ["greeting"]),
    ("¿la oficina de la colonia sigue en el mismo lugar?", "ninguno", ["open"]),
    ("ay no, ya llevo rato y nada", "ninguno", ["frustration", "asr"]),
    ("¿usted me está escuchando?", "ninguno", ["greeting"]),
]

BANK_EN = [
    # Loans
    ("my wife and i are looking at a house and wanted to see if you guys finance that", "Loans", ["indirect", "asr"]),
    ("I need some money to fix my roof, can I borrow from the bank?", "Loans", ["indirect"]),
    ("did my loan get disbursed yet, it was approved monday", "Loans", ["indirect", "asr"]),
    ("what's the rate on a used car loan right now?", "Loans", ["rates"]),
    ("put me through to loans", "Loans", ["direct"]),
    ("not cards, I want to apply for a personal loan", "Loans", ["redirected"]),
    ("how much do I still owe on the car loan", "Loans", ["indirect", "asr"]),
    ("they never told me if my loan application went through", "Loans", ["needs-with-no"]),
    # Accounts
    ("my paycheck should have landed yesterday and the account shows nothing", "Accounts", ["needs-with-no"]),
    ("i want to open a savings account for my kid", "Accounts", ["indirect", "asr"]),
    ("I need three months of statements for a visa thing", "Accounts", ["indirect"]),
    ("what's the monthly fee on the checking account?", "Accounts", ["rates"]),
    ("connect me with accounts please", "Accounts", ["direct"]),
    ("sent money to my mom through the app and she says it never showed up", "Accounts", ["needs-with-no", "asr"]),
    ("not online banking, I got charged twice on my checking", "Accounts", ["redirected"]),
    ("I made a deposit at the teller and the balance didn't change", "Accounts", ["needs-with-no"]),
    ("i'd like to close an old checking account", "Accounts", ["indirect", "asr"]),
    # Cards
    ("I dropped my card somewhere downtown and want it frozen", "Cards", ["indirect"]),
    ("there's a charge from some online store I've never used", "Cards", ["needs-with-no", "asr"]),
    ("my credit card got declined at the gas station", "Cards", ["needs-with-no"]),
    ("can you raise the limit on my card", "Cards", ["indirect", "asr"]),
    ("what's the minimum payment on my card this month?", "Cards", ["indirect"]),
    ("transfer me to cards", "Cards", ["direct"]),
    ("what interest do I pay if I carry a balance on the card?", "Cards", ["rates"]),
    ("the atm ate my debit card", "Cards", ["indirect", "asr"]),
    ("not loans, my new card came and I can't activate it", "Cards", ["redirected"]),
    # Online banking
    ("the app says my user is locked and I didn't even try to log in", "Online banking", ["needs-with-no"]),
    ("forgot my password for the website", "Online banking", ["indirect", "asr"]),
    ("the text code never comes so I can't pay anything in the app", "Online banking", ["needs-with-no"]),
    ("got a new phone and now the app doesn't recognize me", "Online banking", ["needs-with-no", "asr"]),
    ("online banking department, please", "Online banking", ["direct"]),
    ("the app keeps crashing when I open it", "Online banking", ["needs-with-no"]),
    ("not accounts, my security token device stopped working", "Online banking", ["redirected"]),
    ("how do I sign up for online banking", "Online banking", ["indirect", "asr"]),
    ("since the update I can't log in at all", "Online banking", ["needs-with-no"]),
    # Customer service
    ("can I talk to an actual person?", "Customer service", ["human"]),
    ("a representative please", "Customer service", ["human", "asr"]),
    ("I don't want a robot, get me someone", "Customer service", ["human-with-no"]),
    ("is there an advisor available?", "Customer service", ["human"]),
    ("customer service please", "Customer service", ["direct", "asr"]),
    ("this recording isn't helping, I need a human", "Customer service", ["human-with-no"]),
    # colgar
    ("that's all, thanks, have a good one", "colgar", ["farewell"]),
    ("ok perfect bye", "colgar", ["farewell", "asr"]),
    ("got it, thank you, goodbye", "colgar", ["farewell"]),
    ("no I'm all set, thanks", "colgar", ["farewell"]),
    ("alright I'll just go to the branch tomorrow, thanks", "colgar", ["farewell"]),
    # ninguno
    ("what time do you close today?", "ninguno", ["open"]),
    ("is the downtown branch open on saturday", "ninguno", ["open", "asr"]),
    ("where's the nearest branch to the airport?", "ninguno", ["open"]),
    ("am I talking to a real person?", "ninguno", ["open"]),
    ("hi, is this the bank?", "ninguno", ["greeting"]),
    ("hello hello can you hear me", "ninguno", ["greeting", "asr"]),
    ("hang on a sec, let me find the paper", "ninguno", ["greeting"]),
    ("don't send me to cards, just tell me if you're open on the holiday", "ninguno", ["refused"]),
    ("I've said the same thing three times and you still don't get it", "ninguno", ["frustration"]),
    ("this system is a joke, I'm wasting my whole morning", "ninguno", ["frustration", "asr"]),
    ("wait don't hang up yet", "ninguno", ["negated-hangup", "asr"]),
    ("can I do that over the phone or do I have to come in?", "ninguno", ["open"]),
    ("sorry, what did you say?", "ninguno", ["greeting"]),
    ("I don't want to be transferred, you just answer me", "ninguno", ["refused"]),
]

SETS = {"finance_dev2_bank": ("bank", "eb", BANK), "finance_dev2_coop": ("coop", "ec", COOP),
        "finance_dev2_bank_en": ("bank_en", "ee", BANK_EN)}


def normalize(text):
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9ñ ]+", " ", text).split()


def too_close(tokens, references):
    mine = set(tokens)
    return any(len(mine & theirs) / len(mine | theirs) >= 0.7 for theirs in references)


def main():
    import finance
    outputs = {name: DATA / f"{name}.jsonl" for name in SETS}
    if FROZEN_FILE.exists() or any(path.exists() for path in outputs.values()):
        print("the dev2 trio is already written and frozen; nothing to do")
        return
    references = []
    for name in OTHER_SETS:
        for line in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
            if line:
                references.append(set(normalize(json.loads(line)["text"])))
    problems = []
    for name, (menu, _, rows) in SETS.items():
        labels = set(finance.labels(menu))
        for text, gold, _ in rows:
            if gold not in labels:
                problems.append(f"{name}: {gold!r} is not a label of {menu}")
            tokens = normalize(text)
            if too_close(tokens, references):
                problems.append(f"{name}: too close to a frozen sentence: {text}")
            references.append(set(tokens))
    if problems:
        sys.exit("\n".join(problems))
    frozen = {"written_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "writer": "Claude, by hand, from the label policy in finance.py", "files": {}}
    for name, (menu, prefix, rows) in SETS.items():
        lines = [json.dumps({"id": f"{prefix}-{i:03d}", "text": text, "gold": gold, "tags": tags},
                            ensure_ascii=False) + "\n" for i, (text, gold, tags) in enumerate(rows, 1)]
        outputs[name].write_text("".join(lines), encoding="utf-8")
        frozen["files"][f"data/{outputs[name].name}"] = hashlib.sha256(
            outputs[name].read_bytes()).hexdigest()[:16]
        counts = {}
        for _, gold, _ in rows:
            counts[gold] = counts.get(gold, 0) + 1
        print(f"{outputs[name].name}: {len(rows)} cases {counts}")
    FROZEN_FILE.write_text(json.dumps(frozen, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
