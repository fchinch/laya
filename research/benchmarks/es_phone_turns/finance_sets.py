"""Which finance set reads which menu. The menus and the label policy are in ``finance.py``.

Kept apart from ``prompts.MENUS`` on purpose. The first five sets are read against menus no
training destination shares a label with; the finance sets are read against the menus a bank
or a credit union really configures, and training on those menus is allowed. Mixing the two
registries would make the test that guards the first property meaningless.

Each set reads ONE menu, as the first five do, so accuracy, macro-F1 and wrong actions mean
the same thing they mean there.
"""
import finance

# dataset -> menu in finance.MENUS
DATASETS = {
    # Derived from a scenario file another author wrote for another model's evaluation
    # (build_finance_external.py). Frozen.
    "finance_external_bank": "bank",
    "finance_external_coop": "coop",
    # Written by glm-4.7-flash, kept only where two model readers agree with the brief
    # (generate_finance_tests.py). Frozen the moment they are written, before any model runs.
    "finance_bank": "bank",
    "finance_coop": "coop",
    "finance_bank_en": "bank_en",
    # Same writer and readers, another writer seed, nothing close to the sets above
    # (generate_finance_tests.py --dev). For tuning a recipe; the sets above are the reported ones.
    "finance_dev_bank": "bank",
    "finance_dev_coop": "coop",
    "finance_dev_bank_en": "bank_en",
    # Harder dev trio, written by hand by Claude from the label policy (build_finance_dev2.py).
    # Also for tuning only.
    "finance_dev2_bank": "bank",
    "finance_dev2_coop": "coop",
    "finance_dev2_bank_en": "bank_en",
    # Written by people, not by a model nor by the assistant running the experiments
    # (build_finance_human.py). The independent measurement.
    "finance_human_bank": "bank",
    "finance_human_coop": "coop",
    # The second people-written delivery, test half (build_finance_human2.py). Its training half is
    # in data/finance_human_train.csv. The set a recipe that trains on people is measured on.
    "finance_human2_bank": "bank",
    "finance_human2_coop": "coop",
}

EXTERNAL = ("finance_external_bank", "finance_external_coop")
GENERATED = ("finance_bank", "finance_coop", "finance_bank_en")
DEV = ("finance_dev_bank", "finance_dev_coop", "finance_dev_bank_en")
DEV2 = ("finance_dev2_bank", "finance_dev2_coop", "finance_dev2_bank_en")
HUMAN = ("finance_human_bank", "finance_human_coop")
HUMAN2 = ("finance_human2_bank", "finance_human2_coop")

# The only rendering: exactly what the voice agent sends (finance.build). There is no ladder
# here; the question is how the deployed request is answered, not how to phrase it.
RUNG = "agent_menu"


def menu(dataset):
    return DATASETS[dataset]


def labels(dataset):
    return finance.labels(DATASETS[dataset])


def lang(dataset):
    """The `lang` the voice agent passes: its configured language."""
    return "en" if DATASETS[dataset].endswith("_en") else "es"


def build(dataset, text):
    return finance.build(text, DATASETS[dataset])
