"""The trades and destinations the training data is drawn from.

Inside one trade no two destinations can claim the same sentence: a menu where "a charge I
do not recognise on my card" fits both `tarjetas` and `reclamos` teaches noise, because
the label would depend on which of the two the generator happened to be asked for.

None of them is the telephone company or the clinic of the frozen tests, and none of their
destinations shares a label with a test destination: what the fine-tuned model is asked to
do on the tests is read a menu it has never seen.
"""

DOMAINS = {
    "banco": {
        "business": "un banco",
        "departments": {
            "tarjetas": "tarjetas de crédito y débito: bloqueos, robos, límites, reposiciones",
            "prestamos": "préstamos y créditos: solicitarlos, requisitos, cuotas",
            "cuentas": "cuentas de ahorro y de cheques: abrirlas, saldos, transferencias",
            "remesas": "enviar o cobrar dinero que viene del extranjero",
        },
    },
    "colegio": {
        "business": "un colegio",
        "departments": {
            "admisiones": "matrícula e inscripción de alumnos nuevos",
            "tesoreria": "pago de mensualidades y colegiaturas",
            "registro": "constancias, certificados y notas",
            "direccion": "asuntos de disciplina y hablar con la directora",
        },
    },
    "hotel": {
        "business": "un hotel",
        "departments": {
            "reservaciones": "reservar, cambiar o cancelar una habitación",
            "restaurante": "comida, servicio a la habitación y horarios del comedor",
            "mantenimiento": "algo dañado en la habitación: aire, ducha, televisor",
            "eventos": "salones para bodas, fiestas y reuniones de empresa",
        },
    },
    "concesionaria": {
        "business": "una concesionaria de carros",
        "departments": {
            "repuestos": "piezas y repuestos para el carro",
            "taller": "reparación y mantenimiento del carro",
            "vehiculos": "comprar un carro nuevo o usado",
            "alquiler": "alquilar un carro por días o semanas",
        },
    },
    "aseguradora": {
        "business": "una aseguradora",
        "departments": {
            "siniestros": "reportar un accidente, un robo o un daño cubierto por el seguro",
            "polizas": "contratar, renovar o modificar un seguro",
            "cobranza": "pago de primas y cuotas atrasadas del seguro",
        },
    },
    "paqueteria": {
        "business": "una empresa de envíos",
        "departments": {
            "rastreo": "saber dónde está un paquete",
            "recoleccion": "programar que pasen a recoger un envío",
            "aduanas": "trámites e impuestos de paquetes que vienen del extranjero",
            "casilleros": "abrir un casillero para recibir compras hechas por internet",
        },
    },
    "municipalidad": {
        "business": "una municipalidad",
        "departments": {
            "impuestos": "bienes inmuebles, solvencia municipal e impuestos de negocio",
            "permisos": "permisos de construcción y de operación",
            "catastro": "medidas, escrituras y registro de terrenos",
            "aseo": "tren de aseo, basura y alumbrado público",
        },
    },
    "inmobiliaria": {
        "business": "una inmobiliaria",
        "departments": {
            "alquileres": "alquilar una casa, un apartamento o un local",
            "compraventa": "comprar o vender una propiedad",
            "avaluos": "saber cuánto vale una propiedad",
            "condominios": "cuotas y reparaciones de áreas comunes de un condominio",
        },
    },
    "gimnasio": {
        "business": "un gimnasio",
        "departments": {
            "membresias": "inscribirse, renovar o congelar la membresía",
            "clases": "inscribirse a clases de grupo: zumba, yoga, spinning",
            "entrenadores": "contratar un entrenador personal",
        },
    },
    "universidad": {
        "business": "una universidad",
        "departments": {
            "becas": "solicitar o renovar una beca",
            "matricula": "inscribir clases y pagar el período",
            "biblioteca": "préstamo de libros y multas de la biblioteca",
            "posgrados": "maestrías y doctorados",
        },
    },
    "restaurante": {
        "business": "un restaurante",
        "departments": {
            "reservas": "apartar una mesa",
            "domicilio": "pedir comida para llevar o a domicilio",
            "banquetes": "comida para eventos y fiestas",
        },
    },
    "agencia": {
        "business": "una agencia de viajes",
        "departments": {
            "boletos": "comprar boletos de avión",
            "excursiones": "paquetes turísticos y tours",
            "visas": "trámite de visas y pasaportes",
            "cambios": "cambiar o cancelar un viaje ya comprado",
        },
    },
    "tienda": {
        "business": "una tienda de electrodomésticos",
        "departments": {
            "garantias": "un producto comprado que salió dañado y está en garantía",
            "entregas": "cuándo llega a la casa lo que se compró",
            "credito": "el crédito de la tienda: solicitarlo, cuotas, saldo",
            "instalaciones": "que lleguen a instalar lo comprado: aire acondicionado, lavadora",
        },
    },
}

# The three answers every menu has, each under several names: the model has to read what
# the option SAYS, not recognise a word it saw in training.
HUMAN = [
    ("agente", "pide hablar con una persona, sin decir con qué área"),
    ("asesor", "quiere que lo atienda una persona"),
    ("persona", "no quiere hablar con la máquina, pide un humano"),
    ("atencion", "pide que lo comuniquen con alguien, con quien sea"),
    ("secretaria", "pide hablar con alguien de la oficina, sin área específica"),
]
HANG_UP = [
    ("terminar", "se despide o dice que ya no necesita nada más"),
    ("despedida", "quien llama se está despidiendo"),
    ("finalizar", "ya no queda nada pendiente y quiere terminar la llamada"),
    ("cortar", "dice adiós o que eso era todo"),
]
KEEP_TALKING = [
    ("seguir", "saluda, pregunta algo, o pide que NO lo transfieran ni le cuelguen"),
    ("conversar", "cualquier otra cosa: el agente sigue hablando con quien llama"),
    ("continuar", "no pide pasar la llamada ni terminarla"),
    ("otra_cosa", "una pregunta, un saludo o una frase a medias"),
    ("nada", "no hay que transferir ni colgar"),
]

INSTRUCTIONS = [
    "¿Qué debe hacer el agente con esta llamada?",
    "¿A dónde hay que pasar esta llamada?",
    "¿Qué pide la persona que llama?",
    "Decida qué hacer con la llamada.",
    "¿Cuál es la acción correcta para lo que dijo quien llama?",
    "¿Qué necesita quien llama?",
]

TEST_LABELS = {
    "ventas", "soporte", "facturacion", "operadora", "colgar", "ninguno",
    "citas", "laboratorio", "farmacia", "emergencias", "recepcion",
}

for _domain in DOMAINS.values():
    assert not TEST_LABELS & set(_domain["departments"]), _domain
assert not TEST_LABELS & {label for label, _ in HUMAN + HANG_UP + KEEP_TALKING}


# --- Finance menus ----------------------------------------------------------------------------
# Unlike DOMAINS, these ARE the menus of the finance test sets (finance.py): a bank or a credit
# union configures the same handful of areas once, and every call is read against them, so
# training on the menu is the point. Training on the test SENTENCES is not: build_train.py
# drops anything with token-set Jaccard >= 0.7 to any of them. They live apart from DOMAINS so
# the guard above, and the test that every DOMAINS label is unseen, keep meaning what they say.
#
# `areas` maps a file-name slug to (the label exactly as finance.py spells it, the brief the
# teacher writes from). The brief restates the boundaries the label policy draws, so the teacher
# is not asked for a sentence the policy sends somewhere else. The human area is not in `areas`:
# its sentences come from the pools, plus a `direct` request that names it.
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import finance  # noqa: E402

FINANCE = {
    "bank": {
        "business": "un banco",
        "lang": "es",
        "human": ("servicio_al_cliente", "Servicio al cliente"),
        "areas": {
            "creditos": ("Créditos", "préstamos personales, de vivienda o de vehículo: pedir uno, "
                         "los requisitos para su caso, el desembolso, el saldo o la cuota del "
                         "préstamo; NO pagos atrasados"),
            "cuentas": ("Cuentas", "cuentas de ahorro y de cheques: abrir una, el saldo, el "
                        "estado de cuenta, un depósito o una transferencia que no aparece, "
                        "aunque la haya mandado por la app"),
            "tarjetas": ("Tarjetas", "tarjetas de crédito y débito: activarla, el límite, "
                         "pagarla, un cargo en la tarjeta, se perdió o se la robaron, bloquearla"),
            "banca_en_linea": ("Banca en línea", "la app o la banca en línea: el usuario, la "
                               "contraseña, el token, no puede entrar o la app falla; NO dinero "
                               "que no llegó"),
        },
    },
    "coop": {
        "business": "una cooperativa de ahorro y crédito",
        "lang": "es",
        "human": ("atencion_al_socio", "Atención al socio"),
        "areas": {
            "creditos": ("Créditos", "préstamos para socios: pedir uno, los requisitos para su "
                         "caso, el desembolso, la cuota del mes; NO pagos atrasados ni mora"),
            "ahorros": ("Ahorros", "ahorros, depósitos a plazo y aportaciones: depositar, saber "
                        "el saldo o retirar"),
            "afiliacion": ("Afiliación", "hacerse socio de la cooperativa, los requisitos para "
                           "afiliarse, actualizar los datos de socio"),
            "cobros": ("Cobros", "pagos atrasados, mora, un arreglo de pago de un préstamo, una "
                       "llamada de cobro"),
        },
    },
    "bank_en": {
        "business": "a bank",
        "lang": "en",
        "human": ("customer_service", "Customer service"),
        "areas": {
            "loans": ("Loans", "personal, home or car loans: applying, the requirements for "
                      "their case, disbursement, the loan balance or installment; NOT late "
                      "payments"),
            "accounts": ("Accounts", "savings and checking accounts: opening one, the balance, "
                         "a statement, a deposit or a transfer that does not show up, even if "
                         "sent from the app"),
            "cards": ("Cards", "credit and debit cards: activating, the limit, paying it, a "
                      "charge on the card, lost or stolen, blocking it"),
            "online_banking": ("Online banking", "the app or online banking: user name, "
                               "password, token, cannot log in or the app fails; NOT money that "
                               "did not arrive"),
        },
    },
}

for _menu, _spec in FINANCE.items():
    _labels = [label for label, _ in _spec["areas"].values()] + [_spec["human"][1]]
    assert sorted(_labels + ["colgar", "ninguno"]) == sorted(finance.MENUS[_menu]), _menu
