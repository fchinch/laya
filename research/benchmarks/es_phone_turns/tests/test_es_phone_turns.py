"""Weight-free checks: no model, no network. Run directly or through unittest.

    python -m unittest discover -s research/benchmarks/es_phone_turns/tests -v
"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "train"))

import audit  # noqa: E402
import build_train  # noqa: E402
import domains  # noqa: E402
import finance  # noqa: E402
import finance_sets  # noqa: E402
import generate_finance_tests  # noqa: E402
import metrics  # noqa: E402
import prompts  # noqa: E402


def record(gold, predicted, confidence, tags=("direct",)):
    return {"id": "x", "text": "t", "gold": gold, "predicted": predicted,
            "confidence": confidence, "tags": list(tags), "latency_ms": 1.0}


class Metrics(unittest.TestCase):
    def test_answering_keep_talking_by_mistake_is_not_a_wrong_action(self):
        # It costs a slower turn, not a call sent to the wrong place.
        records = [record("ventas", "ninguno", 0.9)]
        self.assertEqual(metrics.wrong_actions(records), [])

    def test_acting_when_it_should_not_is_a_wrong_action(self):
        records = [record("ninguno", "ventas", 0.9), record("ventas", "soporte", 0.9),
                   record("ventas", "ventas", 0.9)]
        self.assertEqual(len(metrics.wrong_actions(records)), 2)

    def test_the_gate_only_lets_actions_through(self):
        records = [record("ninguno", "ninguno", 0.99), record("ventas", "ventas", 0.95),
                   record("ninguno", "soporte", 0.97), record("colgar", "colgar", 0.4)]
        row = metrics.fast_path(records, thresholds=(0.9,))[0]
        self.assertEqual(row["fast"], 2)
        self.assertEqual(row["wrong"], 1)
        self.assertAlmostEqual(row["precision"], 0.5)
        # Two turns truly were actions; one of them went through the gate.
        self.assertAlmostEqual(row["action_recall"], 0.5)

    def test_borderline_cases_stay_out_of_the_headline(self):
        records = [record("ventas", "ventas", 0.9),
                   record("ninguno", "ventas", 0.9, tags=("borderline",))]
        summary = metrics.summarize(records, ["ventas", "ninguno"])
        self.assertEqual(summary["n"], 1)
        self.assertEqual(summary["accuracy"], 1.0)
        self.assertEqual(len(summary["borderline"]), 1)


class Prompts(unittest.TestCase):
    def test_every_rung_asks_the_same_question_with_the_same_options(self):
        for dataset in prompts.MENUS:
            expected = prompts.labels(dataset)
            for rung in prompts.RUNGS:
                _, questions = prompts.build(rung, "hola", dataset)
                self.assertEqual(list(questions["accion"]["criteria"]), expected)

    def test_every_case_has_a_label_of_its_menu(self):
        for dataset in prompts.MENUS:
            labels = set(prompts.labels(dataset))
            path = HERE / "data" / f"{dataset}.jsonl"
            for line in path.read_text(encoding="utf-8").splitlines():
                self.assertIn(json.loads(line)["gold"], labels)


class Training(unittest.TestCase):
    def test_no_training_destination_is_a_test_destination(self):
        tested = {label for dataset in prompts.MENUS for label in prompts.labels(dataset)}
        trained = {label for domain in domains.DOMAINS.values()
                   for label in domain["departments"]}
        trained |= {label for label, _ in
                    domains.HUMAN + domains.HANG_UP + domains.KEEP_TALKING}
        self.assertEqual(tested & trained, set())

    def test_a_test_sentence_with_one_word_changed_is_refused(self):
        references = [set(build_train.normalize(
            "No me pase con ventas, solo quiero saber el horario."))]
        near = build_train.normalize("No me pase con tarjetas, solo quiero saber el horario.")
        far = build_train.normalize("Se me perdió la tarjeta y necesito bloquearla ya.")
        self.assertTrue(build_train.too_close(near, references))
        self.assertFalse(build_train.too_close(far, references))

    def test_a_case_always_offers_its_own_answer(self):
        import random
        rng = random.Random(1)
        for kind, department, must in (
                ("department", "tarjetas", ("tarjetas",)), ("human", None, ()),
                ("hang_up", None, ()), ("keep", None, ("tarjetas",))):
            for _ in range(200):
                item = build_train.case(rng, "hola", "banco", kind, department, must, 0.94)
                question = item["questions"]["accion"]
                gold = item["gold"]["accion"]
                self.assertIn(gold["label"], question["criteria"])
                self.assertEqual(list(gold["probabilities"]), list(question["criteria"]))
                self.assertAlmostEqual(sum(gold["probabilities"].values()), 1.0)
                for name in must:
                    self.assertIn(name, question["criteria"])

    def test_the_committed_training_set_holds_no_test_sentence(self):
        path = HERE / "train" / "train.jsonl"
        if not path.exists():
            self.skipTest("train.jsonl has not been built")
        references = []
        for dataset in prompts.MENUS:
            for line in (HERE / "data" / f"{dataset}.jsonl").read_text("utf-8").splitlines():
                references.append(set(build_train.normalize(json.loads(line)["text"])))
        tested = {label for dataset in prompts.MENUS for label in prompts.labels(dataset)}
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            # The recogniser-style rewrite can add a filler or repeat a word; the sentence
            # underneath was checked before that, so the bar here is the exact sentence.
            self.assertNotIn(set(build_train.normalize(row["state"])), references)
            self.assertEqual(set(row["questions"]["accion"]["criteria"]) & tested, set())


def finance_rows(dataset):
    path = HERE / "data" / f"{dataset}.jsonl"
    if not path.exists():
        return None
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


class Finance(unittest.TestCase):
    def test_the_finance_sets_stay_out_of_the_unseen_menu_registry(self):
        # prompts.MENUS is what the "no training destination is a test destination" test reads.
        self.assertEqual(set(finance_sets.DATASETS) & set(prompts.MENUS), set())

    def test_the_request_is_the_one_the_agent_sends(self):
        for dataset in finance_sets.DATASETS:
            state, questions = finance_sets.build(dataset, "hola")
            self.assertEqual(state, "hola")
            question = questions["accion"]
            self.assertEqual(question["instructions"], finance.INSTRUCTIONS)
            self.assertEqual(list(question["criteria"]), finance_sets.labels(dataset))
            self.assertEqual(list(question["criteria"])[-2:], ["colgar", "ninguno"])

    def test_keep_talking_and_hang_up_are_the_strings_the_first_sets_use(self):
        # Stated as a test because it is a caveat: a checkpoint trained on the finance menus
        # has seen `colgar` and `ninguno`, with these descriptions, in training.
        for label in ("colgar", "ninguno"):
            self.assertEqual(finance.COMMON[label], prompts.CRITERIA_ES[label])

    def test_every_finance_case_has_a_label_of_its_menu(self):
        for dataset in finance_sets.DATASETS:
            rows = finance_rows(dataset)
            if rows is None:
                continue
            labels = set(finance_sets.labels(dataset))
            ids = [row["id"] for row in rows]
            self.assertEqual(len(set(ids)), len(ids))
            for row in rows:
                self.assertIn(row["gold"], labels, (dataset, row["id"]))

    def test_the_external_sets_are_the_scenarios_mapped_without_a_rewrite(self):
        mapping = {"speak": "ninguno", "end": "colgar"}
        total = 0
        for dataset in finance_sets.EXTERNAL:
            rows = finance_rows(dataset)
            total += len(rows)
            for row in rows:
                source = row["source_gold"]
                self.assertNotIn("|", source)
                expected = mapping.get(source, source.removeprefix("transfer:"))
                self.assertEqual(row["gold"], expected, row["id"])
        self.assertEqual(total, 57)  # 63 scenarios, six with more than one right action

    def test_every_brief_aims_at_a_label_of_its_menu(self):
        for menu in ("bank", "coop", "bank_en"):
            briefs = generate_finance_tests.briefs(menu)
            self.assertEqual(len({name for name, *_ in briefs}), len(briefs))
            for _, kind, gold, prompt, cap in briefs:
                self.assertIn(gold, finance.labels(menu))
                self.assertGreater(cap, 0)
                self.assertNotIn("{", prompt)
        self.assertIn("Label policy", generate_finance_tests.READER_SYSTEM)

    def test_the_default_build_does_not_read_the_finance_sets(self):
        # Reading them would change which es-phone sentences are dropped, and the default
        # train.jsonl has to stay the one `v5` was trained on.
        names = {path.stem for path in build_train.TESTS}
        self.assertEqual(names & set(finance_sets.DATASETS), set())
        self.assertEqual({path.stem for path in build_train.FINANCE_TESTS},
                         set(finance_sets.DATASETS))

    def test_people_written_training_never_copies_a_test_sentence(self):
        # build_human is the one path that puts people's sentences into training: each is checked
        # against the frozen sets like a generated one, and carries its writer's label.
        import csv, tempfile
        from pathlib import Path
        test_line = "Se me bloqueó la tarjeta en el cajero y no me la devolvió"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "people.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, ["sheet", "n", "frase", "accion"])
                writer.writeheader()
                writer.writerow({"sheet": "banco", "n": "1", "frase": test_line + ".", "accion": "Tarjetas"})
                writer.writerow({"sheet": "coop", "n": "2", "frase": "Quiero hacerme socio, qué necesito?",
                                 "accion": "Afiliación"})
            cases, dropped = build_train.build_human([set(build_train.normalize(test_line))], [path])
        self.assertEqual(dropped["close_to_test"], 1)
        self.assertEqual(len(cases), build_train.HUMAN_COPIES)
        self.assertTrue(all(c["gold"]["accion"]["label"] == "Afiliación" for c in cases))
        self.assertTrue(all(c["meta"]["source"] == "people" for c in cases))

    def _fake_finance(self, extra=()):
        original = build_train.load

        def fake(name):
            if name.startswith("pool."):
                return original(name)
            phrases = [f"{name.replace('.', ' ')} caso {i} no me funciona" for i in range(6)]
            return phrases + list(extra)
        build_train.load = fake
        try:
            return build_train.build_finance(self.references)
        finally:
            build_train.load = original

    def setUp(self):
        self.references = []
        for dataset in finance_sets.EXTERNAL:
            for row in finance_rows(dataset):
                self.references.append(set(build_train.normalize(row["text"])))

    def test_a_finance_training_case_reads_the_menu_the_agent_sends(self):
        cases, _ = self._fake_finance()
        self.assertTrue(cases)
        menus = {f"finance.{menu}": set(finance.MENUS[menu]) for menu in finance.MENUS}
        for item in cases:
            question = item["questions"]["accion"]
            gold = item["gold"]["accion"]
            self.assertEqual(set(question["criteria"]), menus[item["meta"]["domain"]])
            self.assertEqual(question["instructions"], finance.INSTRUCTIONS)
            self.assertIn(gold["label"], question["criteria"])
            self.assertAlmostEqual(sum(gold["probabilities"].values()), 1.0)
        self.assertEqual({item["meta"]["domain"] for item in cases}, set(menus))

    def test_a_finance_test_sentence_never_reaches_training(self):
        test_sentence = finance_rows("finance_external_bank")[0]["text"]
        cases, dropped = self._fake_finance(extra=[test_sentence])
        self.assertGreater(dropped["close_to_test"], 0)
        target = set(build_train.normalize(test_sentence))
        for item in cases:
            self.assertNotEqual(set(build_train.normalize(item["state"])), target)

    def test_the_finance_training_set_holds_no_test_sentence(self):
        # The newest finance build. train_finance.jsonl (finance-v1) predates the dev trio and
        # shares one sentence with it; the README says so next to the dev numbers.
        path = HERE / "train" / "train_finance_v2.jsonl"
        if not path.exists():
            path = HERE / "train" / "train_finance.jsonl"
        if not path.exists():
            self.skipTest("no finance training set has been built")
        references = set()
        for dataset in list(prompts.MENUS) + list(finance_sets.DATASETS):
            for row in finance_rows(dataset) or []:
                references.add(frozenset(build_train.normalize(row["text"])))
        unseen = {label for dataset in prompts.MENUS for label in prompts.labels(dataset)}
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            self.assertNotIn(frozenset(build_train.normalize(row["state"])), references)
            criteria = set(row["questions"]["accion"]["criteria"])
            if row["meta"]["domain"].startswith("finance."):
                # The finance menus carry `colgar` and `ninguno`, as the agent sends them.
                self.assertLessEqual(criteria & unseen, {"colgar", "ninguno"})
            else:
                self.assertEqual(criteria & unseen, set())


class Audit(unittest.TestCase):
    """The audit has to be able to fail. Each test breaks a copy of the archive one way."""

    def setUp(self):
        self.reports = sorted((HERE / "results").glob("*.json"))
        if not self.reports:
            self.skipTest("no results to audit")
        self.dir = Path(tempfile.mkdtemp())
        shutil.copy(self.reports[0], self.dir / self.reports[0].name)
        self.path = self.dir / self.reports[0].name

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def break_with(self, change):
        report = json.loads(self.path.read_text(encoding="utf-8"))
        change(report)
        self.path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
        return audit.audit(self.dir)[1]

    def test_the_untouched_archive_passes(self):
        self.assertEqual(audit.audit(self.dir)[1], [])

    def test_a_better_accuracy_than_the_records_give_is_caught(self):
        def change(report):
            report["summary"]["accuracy"] = 0.99
        self.assertTrue(self.break_with(change))

    def test_a_flipped_decision_is_caught(self):
        def change(report):
            first = report["records"][0]
            first["predicted"] = first["gold"] if first["predicted"] != first["gold"] else "colgar"
        self.assertTrue(self.break_with(change))

    def test_a_rewritten_gold_is_caught(self):
        # The cheapest way to look better: turn a miss into a hit by editing the answer key.
        def change(report):
            missed = [r for r in report["records"] if r["predicted"] != r["gold"]]
            target = missed[0] if missed else report["records"][0]
            target["gold"] = target["predicted"] if missed else "colgar"
        self.assertTrue(self.break_with(change))

    def test_a_dropped_case_is_caught(self):
        def change(report):
            report["records"].pop()
        self.assertTrue(self.break_with(change))

    def test_results_for_a_set_that_is_not_frozen_are_refused(self):
        # A finance set before generate_finance_tests.py froze it, or a set nobody froze.
        def change(report):
            current = report["meta"].get("dataset")
            report["meta"]["dataset"] = "finance_coop" if current == "finance_bank" else "finance_bank"
        self.assertTrue(self.break_with(change))

    def test_a_hidden_wrong_action_is_caught(self):
        def change(report):
            report["summary"]["wrong_actions"] = 0
            report["summary"]["fast_path"] = []
        self.assertTrue(self.break_with(change))


if __name__ == "__main__":
    unittest.main()
