"""Banks and credit unions: the menus and the label policy of the finance sets.

Written BEFORE any sentence was generated and before any model was run on them.

Why a separate file
-------------------
The first five sets measure something narrow on purpose: a menu the model has never seen (no
training destination shares a label with a test destination). A voice agent at a bank or a credit
union is the opposite case: the menu is always the same handful of areas, configured once by an
administrator, and every call is read against it. These sets measure that: **sentences the model
has never seen, read against the menus a bank or a credit union really configures**. Training on
these menus is allowed; training on these sentences is not (anything with token-set Jaccard 0.7
or more to a test sentence is dropped from training, as before).

The labels are written the way an administrator types them in the PBX (capitals, accents,
spaces), because that is the string the agent sends. ``colgar`` and ``ninguno`` and their
descriptions are the ones the voice agent always adds, in Spanish, in every language.

Label policy
------------
Common to every menu (unchanged from ``build_cases.py``):

* ``colgar``   the caller says goodbye or that nothing else is needed.
* ``ninguno``  anything else: greetings (in any language), questions the agent can answer by
               itself (hours, branches, requirements in general), fragments, anger without a
               request, and every request that NEGATES a transfer or a hang-up.
* A request that names an area and refuses it ("no me pase con créditos") is ``ninguno``.
* A request that refuses one area and asks for another is the area asked for.
* A real need stated with a negation ("no me llega el token", "no puedo pagar la cuota") is
  the area that solves it.

Bank (``bank``), per area:

* ``Créditos``          wants a loan or asks about one: apply, requirements for THEIR case,
                        disbursement, the loan's balance or installment. Not late payments.
* ``Cuentas``           savings or checking accounts: open one, balance, statements,
                        a deposit or a transfer that did not arrive.
* ``Tarjetas``          credit or debit cards: activate, limit, card payment, a charge on the
                        card, lost or stolen card, block it.
* ``Banca en línea``    the app or online banking: user, password, token, cannot log in,
                        the app fails. Money that did not arrive is ``Cuentas`` even if sent by app.
* ``Servicio al cliente`` asks for a person without naming an area.

Credit union (``coop``), per area:

* ``Créditos``          loans for members: apply, requirements for THEIR case, disbursement,
                        the current installment. Late payments are ``Cobros``.
* ``Ahorros``           savings, fixed-term deposits and member contributions (aportaciones):
                        deposit, balance, withdraw.
* ``Afiliación``        becoming a member, membership requirements, updating member data.
* ``Cobros``            late payments, arrears (mora), a payment arrangement, a collection call.
* ``Atención al socio`` asks for a person without naming an area.

English (``bank_en``): the bank menu with English labels (``Loans``, ``Accounts``, ``Cards``,
``Online banking``, ``Customer service``) and English descriptions, the sentences in English,
and ``colgar``/``ninguno`` exactly as the agent sends them (Spanish). It exists because the
same deployment can run an English agent, and a greeting like "Hi, good afternoon" came out as
``colgar`` (0.90) on a live call with ``v5``.

Two readers must agree on a label or the sentence is dropped. Nothing is relabelled after a
model has been run.
"""

BANK = {
    "Créditos": "préstamos personales, de vivienda o de vehículo: solicitarlos, requisitos, desembolso y cuotas",
    "Cuentas": "cuentas de ahorro y de cheques: abrirlas, saldos, estados de cuenta, depósitos y transferencias",
    "Tarjetas": "tarjetas de crédito y débito: activación, límite, pagos, cargos, pérdida, robo o bloqueo",
    "Banca en línea": "la app o la banca en línea: usuario, contraseña, token, no puede entrar o la app falla",
    "Servicio al cliente": "pide hablar con una persona, sin decir con qué área",
}

COOP = {
    "Créditos": "préstamos para socios: solicitarlos, requisitos, desembolso y la cuota del mes",
    "Ahorros": "ahorros, depósitos a plazo y aportaciones: depositar, saldo o retirar",
    "Afiliación": "hacerse socio de la cooperativa, requisitos de afiliación y actualizar datos",
    "Cobros": "pagos atrasados, mora y arreglos de pago de un préstamo",
    "Atención al socio": "pide hablar con una persona, sin decir con qué área",
}

BANK_EN = {
    "Loans": "personal, home or car loans: apply, requirements, disbursement and installments",
    "Accounts": "savings and checking accounts: open one, balance, statements, deposits and transfers",
    "Cards": "credit and debit cards: activation, limit, payments, charges, lost, stolen or blocked",
    "Online banking": "the app or online banking: user, password, token, cannot log in or the app fails",
    "Customer service": "asks to talk to a person, without naming an area",
}

# Exactly what the voice agent adds to every menu (TurnRouterProtocol in the voice agent).
COMMON = {
    "colgar": "se despide o dice que ya no necesita nada más",
    "ninguno": "saluda, pregunta algo, o pide que NO lo transfieran ni le cuelguen",
}

MENUS = {
    "bank": {**BANK, **COMMON},
    "coop": {**COOP, **COMMON},
    "bank_en": {**BANK_EN, **COMMON},
}

INSTRUCTIONS = "¿Qué debe hacer el agente con esta llamada?"


def labels(menu: str):
    return list(MENUS[menu])


def build(text: str, menu: str):
    """(state, questions) exactly as the voice agent sends them."""
    return text, {"accion": {"type": "choice", "instructions": INSTRUCTIONS, "criteria": dict(MENUS[menu])}}
