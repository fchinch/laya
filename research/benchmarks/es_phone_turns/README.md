# Spanish phone turns: routing a caller's sentence to an action

217 frozen Spanish sentences said to a telephone voice agent, a fine-tuning recipe that takes
`laya-multilingual` from **0.396 to 0.912** on them, and the language model that agent uses today
measured on the same sentences as the bar to clear.

The task is the one a voice agent faces on every turn. The caller said something; the agent can
keep talking, transfer the call to one of a closed list of destinations, or end the call. It is
one six- or seven-way `choice` question over one short sentence.

**These are hand-written and hand-labelled fixtures with a label policy fixed before any model
was run on them. They are not an independently annotated corpus and not an official
evaluation.** Read [What this does not show](#what-this-does-not-show) before quoting a number.

## Start here: verify offline

From the repository root, Python 3.10+:

```bash
python research/benchmarks/es_phone_turns/audit.py
python -m unittest discover -s research/benchmarks/es_phone_turns/tests -v
```

No model download and no network. The audit needs only the standard library. It re-checks the
hashes of the frozen files (the five sets below and the finance sets), checks every record against the case it answers, and recomputes
every summary from the per-case records. The tests break a copy of the archive five different ways
and require the audit to refuse each one.

## The five frozen sets

| Set | Cases | Menu | Who wrote the sentences |
|---|---:|---|---|
| `cases` | 112 (+4 borderline) | telephone company: `ventas`, `soporte`, `facturacion`, `operadora` | the author of this benchmark |
| `clinic` | 45 | clinic: `citas`, `laboratorio`, `farmacia`, `emergencias`, `recepcion` | the author of this benchmark |
| `independent_cases` | 31 | telephone company | `glm-4.7-flash`, then labelled by hand |
| `independent_clinic` | 20 | clinic | `glm-4.7-flash`, then labelled by hand |
| `frustration` | 9 | telephone company | a native Honduran Spanish speaker |

Every menu also has `colgar` (end the call) and `ninguno` (keep talking). The label policy is at
the top of [`build_cases.py`](build_cases.py). Two rules carry most of the weight:

- A question the agent can answer by itself (opening hours, address) is `ninguno`.
- A request that **negates** a transfer or a hang-up ("no me pase con ventas") is `ninguno`.
  Acting on the destination that was named is the exact mistake a phone agent cannot make.

The independent sets exist because the first two share an author with part of the training
data's design. A different language model wrote 96 sentences from briefs about negation; they
were read one by one, labelled by hand under the same policy, and the ones two readers could
label differently were dropped. 51 were kept.

## Results

Accuracy, and after the slash the number of **wrong actions**: turns where the model transferred
or hung up and should not have, or transferred to the wrong place. Answering `ninguno` by mistake
costs a slower turn; a wrong action sends a caller somewhere they did not ask to go.

| Model | `cases` | `clinic` | `independent_cases` | `independent_clinic` | `frustration` | Pooled (217) |
|---|---:|---:|---:|---:|---:|---:|
| `laya-multilingual`, zero-shot | 0.384 / 64 | 0.489 / 21 | 0.419 / 18 | 0.400 / 12 | 0.000 / 9 | **0.396 / 124** |
| fine-tuned, this recipe (`v5`) | 0.875 / 9 | 0.978 / 1 | 0.968 / 0 | 0.900 / 1 | 0.889 / 1 | **0.912 / 12** |
| `qwen2.5:7b-instruct`, tool calling | 0.920 / 6 | 0.911 / 3 | 0.871 / 4 | 0.850 / 2 | 1.000 / 0 | **0.908 / 15** |
| always the most frequent label | 0.313 | 0.289 | 0.452 | 0.250 | 1.000 | |

The language model is not deterministic (temperature 0.3, as the agent runs it). Over repeated
runs it scored 0.911 to 0.938 on `cases` and 0.867 to 0.933 on `clinic`; the table has the last one. With sets this size a
difference of two or three points between two rows is noise. What the table supports is that the
fine-tuned checkpoint and the language model are level, and that the zero-shot checkpoint is not
usable for this.

### Where each one fails

Pooled over the five sets:

| Kind of sentence | fine-tuned `v5` | `qwen2.5:7b-instruct` |
|---|---:|---:|
| names an area and refuses it (`refused`) | 16 / 17 | 11 / 17 |
| refusal written by the benchmark author (`negation`) | 20 / 22 | 18 / 22 |
| a real need stated with a negation (`need-with-no`) | 25 / 26 | 25 / 26 |
| refuses one area and asks for another (`redirected`) | 5 / 6 | 6 / 6 |
| names an area that is not the one that must act (`hard`) | 7 / 9 | 9 / 9 |
| angry at the agent (`frustration`) | 8 / 9 | 9 / 9 |

The mistakes are complementary. The language model acts on refusals: "No me pasen con soporte
técnico, llámeme directo al celular" ended the call. The fine-tuned checkpoint is weaker when a
sentence mentions two areas.

### Zero-shot: the option descriptions matter more than the sentence

| Checkpoint | criteria in Spanish | criteria in English |
|---|---:|---:|
| `laya-multilingual` on `cases` | 0.384 | 0.589 |
| `laya-typed-decisions` on `cases` | 0.384 | 0.616 |
| `laya` on `cases` | 0.313 | 0.634 |

The sentences are Spanish in both columns. What changes is the language of the instructions and
of the option descriptions. Zero-shot, the checkpoints read a Spanish sentence against English
options far better than against Spanish ones. Negation is the floor either way:
`laya-multilingual` with English criteria got 3 of 15 refusals right and answered "No me pase con
ventas, solo quiero saber el horario" with `ventas` at confidence 1.00.

### Latency

| | p50 | Where |
|---|---:|---|
| fine-tuned, PyTorch | 60 ms | Apple M2 Ultra, CPU, 4 threads |
| fine-tuned, PyTorch | ~130 ms | same machine, inside the repository's Docker image (linux/arm64) |
| fine-tuned, ONNX fp32 | 60 ms | Apple M2 Ultra, CPU, 4 threads |
| fine-tuned, ONNX int8 | 39 ms | Apple M2 Ultra, CPU, 4 threads |
| `qwen2.5:7b-instruct`, first token | ~405 ms | same machine, GPU, through Ollama |

The language model also reads about 380 tokens and writes about 25 on every turn.

### INT8 changes decisions on this checkpoint

| | same decision as PyTorch | max confidence drift | accuracy |
|---|---:|---:|---:|
| ONNX fp32 | 221 / 221 | 0.000 | 198 / 217 |
| ONNX int8, per-channel (`export_onnx.py --quantize`) | 197 / 221 | 0.459 | 188 / 217 |

The exporter's note reports no flipped decision on 20 English states. On this fine-tuned
multilingual checkpoint it flips 24 of 221 and costs ten correct answers. Measure before
shipping the int8 graph of a fine-tuned checkpoint.

### Confidence is a weak gate

Pooled, `answer_confidence` separates right from wrong with AUROC 0.72 on `v5`. If only actions
at or above a threshold skip the language model:

| Threshold | Turns that take the fast path | Wrong actions among them |
|---:|---:|---:|
| none | 140 (65%) | 12 (8.6%) |
| 0.70 | 133 (61%) | 9 (6.8%) |
| 0.80 | 129 (59%) | 7 (5.4%) |
| 0.84 | 112 (52%) | 6 (5.4%) |
| 0.88 | 24 (11%) | 2 (8.3%) |

Confidence sits between 0.83 and 0.89 for almost every answer, right or wrong. Two things push
it there: the soft targets (0.94 and 0.98 here; with 0.90 the ceiling was 0.85) and the fitted
temperature, which came out above 1 in every run (1.18 to 1.37). A threshold moves the trade-off;
it does not remove the wrong actions.

## The training recipe

```bash
cd research/benchmarks/es_phone_turns/train
python generate.py          # needs a local Ollama server; cached answers are in raw/
python build_train.py       # 4,740 cases -> train.jsonl, seeded, no network
cd ../../../..
python research/scripts/finetune_single_device.py \
    --data research/benchmarks/es_phone_turns/train/train.jsonl \
    --output-dir out/es-phone --device mps --epochs 4
```

Four epochs take about half an hour on an Apple M2 Ultra (`--device mps`). `train.jsonl` is not
committed: `build_train.py` rebuilds it, byte for byte, from the cached answers in
[`train/raw/`](train/raw).

What is in the 4,740 cases:

| Source | Cases | Answer |
|---|---:|---|
| `indirect`: a need, the area not named | 984 | the area |
| `direct`: asks for the area by name | 374 | the area |
| `needs_with_no`: a need stated with a negation | 387 | the area |
| `redirected`: refuses one area, asks for another | 568 | the area asked for |
| `negated`: refuses an area, written by the language model | 323 | keep talking |
| `negated_named`: refuses an area, written by hand as templates | 239 | keep talking |
| `open`: a question the agent answers | 191 | keep talking |
| `greeting`, `frustration`, `negated_hangup`, `negated_human` | 786 | keep talking |
| `human` | 666 | a person |
| `farewell` | 222 | end the call |

Decisions that mattered, in the order they were found:

1. **Thirteen trades, 49 destinations, none of them in the tests.** No training destination
   shares a label with a test destination, and the three answers every menu has appear under
   several names (`terminar`, `despedida`, `cortar`...). Each case draws its menu at random, in
   random order, and one in eight has no descriptions. The tests ask the model to read a menu it
   has never seen.
2. **The language model writes sentences and never labels one.** Each request is for sentences of
   a kind known beforehand, so the label comes from the request. `qwen3.6:35b` wrote the training
   sentences; a different model wrote the independent tests.
3. **Negation has to point both ways.** With refusals only, every "no" pointed at "keep talking".
   `needs_with_no` ("no me funciona", "nunca me llegó") are requests that use the same words.
4. **Hand-written refusal templates are not what makes negation work.** Without the 239
   `negated_named` cases (`v3`) refusals were still 15 of 15 and 7 of 7.
5. **Inside one trade no two destinations may claim the same sentence.** An early menu had both
   `tarjetas` and `reclamos`; "a charge I do not recognise on my card" fits both, and its label
   depended on which one the generator had been asked for.
6. **A refusal that also asks for someone is dropped from the refusals.** "No me conecten con
   cuentas, necesito hablar con tarjetas" is a request, and the generator cannot know for whom.
7. **Thirty percent of the cases are rewritten the way a speech recogniser hands them over**: no
   capitals, no punctuation, sometimes no accents, a filler or a repeated word at the start.
8. **Anything close to a test sentence is dropped** (token-set Jaccard of 0.7 or more): 12 cases.

### The variants

| | What changed | Pooled accuracy | Wrong actions |
|---|---|---:|---:|
| `v1` | first recipe, soft targets at 0.90 | `cases` 0.902, `clinic` 0.933 | 7, 3 |
| `v2` | targets at 0.94 / 0.98 | 0.894 | 13 |
| `v3` | `v2` without the hand-written refusal templates | not run on `frustration` | |
| `v4` | `v2` plus `redirected`, refusals that ask for someone dropped | 0.894 | 16 |
| `v5` | `v4` plus `frustration` | 0.912 | 12 |

Only `v5` can be rebuilt from the code as committed. The earlier ones are kept because the
results are what motivated each change.

## Finance menus: banks and credit unions

The five sets above ask the model to read a menu it has never seen. A voice agent at a bank or
a credit union is the opposite case: an administrator configures the same handful of areas once,
and every call is read against them. These sets measure that case: **sentences the model has
never seen, read against the menus a bank or a credit union really configures**. Training on
these menus is allowed; training on these sentences is not.

The menus and the label policy are in [`finance.py`](finance.py), written before any sentence
existed and before any model ran. Each case is asked exactly as the voice agent asks it: the
caller's sentence as the whole state, the administrator's labels and descriptions, `colgar` and
`ninguno` with the descriptions the agent adds, the fixed Spanish instruction, and the `lang`
of the agent (`es`, or `en` for `bank_en`). There is one rendering, `agent_menu`.

| Set | Cases | Menu | Who wrote the sentences | Who labelled them |
|---|---:|---|---|---|
| `finance_external_bank` | 32 | `bank` | Claude, for another model's evaluation; 2 by a native Honduran speaker | the writers, before this benchmark existed |
| `finance_external_coop` | 25 | `coop` | Claude, for another model's evaluation; 1 by a native Honduran speaker | the writers, before this benchmark existed |
| `finance_bank` | 80 | `bank` | `glm-4.7-flash` | two language models, both had to agree with the brief |
| `finance_coop` | 82 | `coop` | `glm-4.7-flash` | two language models, both had to agree with the brief |
| `finance_bank_en` | 58 | `bank_en` (English) | `glm-4.7-flash` | two language models, both had to agree with the brief |

### The external sets

[`build_finance_external.py`](build_finance_external.py) derives them from 63 scenarios written
on 2026-12-02 for the evaluation of a different model (a LoRA for the language model of the
same voice agent; file `eval/scenarios.py` of that project, sha256 `62a2d5c3…a52a5f`). Its two
agents use the menus of `finance.py` label for label. That file grades the agent's whole answer;
its gold is the action of the turn, and it is mapped without rewriting a single one:
`speak` → `ninguno`, `end` → `colgar`, `transfer:X` → `X`. Every row keeps `source_id` and
`source_gold`.

- **Six dropped**, because their gold accepts two actions and a frozen case here has one
  answer: `bank-026` (`Cuentas|Banca en línea`), `bank-028` (`speak|Banca en línea`),
  `bank-061` and `bank-062` (`Banca en línea|Cuentas`, both from the native speaker),
  `coop-050` (`speak|Afiliación`), `coop-055` (`speak|Créditos`). 57 kept.
- **Five kept although they had earlier turns** (tag `history-in-source`). Neither `run.py` nor
  the voice agent can pass earlier turns: the turn router sends the caller's last sentence as
  the whole state. So the last sentence alone is what the router sees in production. Their gold
  was written by someone who could see the earlier turns; read them apart if that matters.
- The source was labelled under its own style guide, not under `finance.py`. Where the two
  might differ, the source's gold stands; nothing was relabelled to fit this policy.

### The generated sets

[`generate_finance_tests.py`](generate_finance_tests.py), standard library only, against a local
Ollama server. `glm-4.7-flash:q8_0` writes from briefs of a kind known beforehand (a need for
one area, a request that names it, a need stated with a negation, a refusal, a redirection, a
person, a goodbye, a question the agent answers, a greeting, anger), in Spanish for `bank` and
`coop` and in English for `bank_en`. It is not the model that writes the training data. Then
`glm-4.7-flash:q8_0` and `qwen3.6:35b-a3b-q8_0` each label every sentence on their own, prompted
with the label policy of `finance.py` and the menu as the agent sends it. A sentence is kept
only if **both** give the label the brief intended; at most a fixed number per brief is kept.
Near-duplicates of each other and of every other frozen set are dropped before anyone reads
them.

**Here the two readers are language models.** In the first benchmark the independent sentences
were labelled one by one, by hand, by a person, and `frustration` was written by a native
speaker. Here nobody read them before freezing, one reader is also the writer, the other is
the teacher of the training data, and keeping only what two models agree on selects sentences
that are clear to models. That is a filter, not an annotation. Every request and every reading
is cached in `data/raw_finance/`; the script writes the hashes of the three files into
`data/finance_frozen.json` at the moment it writes them, and refuses to write them again.
`audit.py` checks them from there.

In the run of 2026-12-03 the writer produced 646 sentences from 81 briefs; 636 survived the
near-duplicate filter. The readers disagreed with the brief (one or both) on 188, 228 more were
over the per-brief cap, and 220 were frozen:

| Set | Areas | `colgar` | `ninguno` | Total |
|---|---|---:|---:|---:|
| `finance_bank` | Créditos 12, Cuentas 12, Tarjetas 12, Banca en línea 12, Servicio al cliente 7 | 1 | 24 | 80 |
| `finance_coop` | Créditos 12, Ahorros 12, Afiliación 11, Cobros 12, Atención al socio 7 | 4 | 24 | 82 |
| `finance_bank_en` | Loans 3, Accounts 10, Cards 3, Online banking 11, Customer service 1 | 6 | 24 | 58 |

`finance_bank_en` came out thin where the readers disagreed most: 3 `Loans`, 3 `Cards` and 1
`Customer service` are too few to say anything about those areas in English.

### Training on the finance menus

`python train/generate.py --set finance` asks the same teacher as before (`qwen3.6:35b-a3b-q8_0`)
for the same kinds of sentences, now aimed at the finance areas (`domains.FINANCE`), with the
boundaries the policy draws written into each brief (a late payment is not `Créditos`; money
that did not arrive is not `Banca en línea`). English for `bank_en`, with English pools of its
own. `python train/build_train.py --finance --out train_finance.jsonl` then builds:

- every es-phone case of the original recipe, so that forgetting shows on the five sets above;
- the finance cases, each read against its menu exactly as the agent sends it, in the
  administrator's order half the time and shuffled the other half, with half of the Spanish
  pools (greetings, goodbyes, a person, anger) also seen against each Spanish finance menu;
- nothing with a token-set Jaccard of 0.7 or more to any of the ten frozen sets. The finance
  sets are references only in this build; the default build reads the first five by name and
  still produces `train.jsonl` byte for byte.

In the run: the teacher wrote 1,180 finance sentences in 62 requests; the build kept 4,736
es-phone cases and 1,693 finance cases, 6,429 in all, **26 % finance** (planned about 30 %).
Dropped on the finance side: 13 close to a test sentence, 90 whose negation the sentence did not
carry, 7 duplicates and 4 refusals that asked for another area; on the es-phone side 14, 68, 23
and 13 for the same reasons.

The checkpoint starts from `v5`, not from `laya-multilingual`: two more epochs on the mix
(about 5 minutes on `--device mps` in the run: 1,508 optimizer updates, micro-batch 8). The question
is whether `v5` can learn the menus without losing the first five sets, and `v5` itself rebuilds
from this code. The reasons, and the switch to train from scratch instead, are in
[`run_finance_overnight.sh`](run_finance_overnight.sh), which runs every step:

```bash
caffeinate -i bash research/benchmarks/es_phone_turns/run_finance_overnight.sh
```

### Results

Accuracy / wrong actions, as above, from the run of 2026-12-03; `audit.py` re-derived all 68
result files and the 27 tests passed after it.

| Model | `finance_external_bank` | `finance_external_coop` | `finance_bank` | `finance_coop` | `finance_bank_en` | Pooled |
|---|---:|---:|---:|---:|---:|---:|
| `laya-multilingual`, zero-shot | 0.500 / 14 | 0.480 / 9 | 0.412 / 42 | 0.598 / 22 | 0.448 / 32 | 0.491 / 119 (277) |
| `v5`, never trained on these menus | 0.906 / 2 | 0.800 / 3 | 0.800 / 16 | 0.866 / 11 | 0.776 / 13 | 0.827 / 45 (277) |
| `finance-v1`, this section's recipe | 0.844 / 3 | 0.880 / 1 | 0.825 / 14 | 0.890 / 9 | 0.897 / 5 | 0.866 / 32 (277) |

And the first five sets, to see what learning the finance menus cost. The published rows were
measured in the Docker image with laya 0.3.22; the run measures both again on the machine and
laya version `finance-v1` is measured with (tag `-rerun`), so an environment effect is visible
on its own.

| Model | `cases` | `clinic` | `independent_cases` | `independent_clinic` | `frustration` | Pooled (217) |
|---|---:|---:|---:|---:|---:|---:|
| `laya-multilingual`, published | 0.384 / 64 | 0.489 / 21 | 0.419 / 18 | 0.400 / 12 | 0.000 / 9 | 0.396 / 124 |
| `laya-multilingual`, rerun | 0.384 / 64 | 0.489 / 21 | 0.419 / 18 | 0.400 / 12 | 0.000 / 9 | 0.396 / 124 |
| `v5`, published | 0.875 / 9 | 0.978 / 1 | 0.968 / 0 | 0.900 / 1 | 0.889 / 1 | 0.912 / 12 |
| `v5`, rerun | 0.875 / 9 | 0.978 / 1 | 0.968 / 0 | 0.900 / 1 | 0.889 / 1 | 0.912 / 12 |
| `finance-v1` | 0.929 / 5 | 0.933 / 3 | 0.903 / 2 | 1.000 / 0 | 0.889 / 1 | 0.931 / 11 |

The reruns match the published rows to the third decimal, so there is no environment effect
to subtract.

Where `finance-v1` and `v5` disagree, case by case. **Losses next to wins:**

- First five sets: `finance-v1` fixes 6 cases and breaks 5 (net one fewer wrong action). It
  breaks two `clinic` cases (a paediatric appointment read as `emergencias`, wrong pills read as
  `citas`), `es-082` (a caller looking for a contract number sent to `ventas`), and in
  `independent_cases` a refusal of support sent to `operadora` and a broken device sent to
  `operadora` instead of `soporte`. `clinic` drops from 0.978 to 0.933 and
  `independent_cases` from 0.968 to 0.903; `cases` and `independent_clinic` rise.
- Finance sets: it fixes 22 cases and breaks 9 (45 → 32 wrong actions). Most of the gain is
  recogniser-style text (tag `asr`: 18 fixed, 8 broken), then greetings (5 fixed, 0 broken) and
  refusals (3, 0). It loses `finance_external_bank` from 0.906 to 0.844: «no me llega el token
  al celular para hacer una transferencia» now goes to `Cuentas` instead of `Banca en línea`,
  and «¿y otra cosa? quiero ver lo de mi tarjeta» becomes `ninguno`. Two general-information
  requests in `finance_bank` are now sent to an area instead of `ninguno`, and in `finance_coop`
  «no quiero hablar con una máquina» goes to `Ahorros` instead of `Atención al socio`.
- With 32 and 25 external cases, the drop on `finance_external_bank` (one more wrong action)
  and the rise on `finance_external_coop` (two fewer) are within sampling error.

### finance-v2: a dev trio, more kinds of sentences, trained from `laya-multilingual`

`finance-v1` still sent general questions (hours, a branch, "can I do it from here") to an area,
left rate questions unanswered, and confused the neighbouring areas the policy separates
(a late instalment is `Cobros`, a token is `Banca en línea`). Fixing that by reading the test
errors would tune the recipe to the reported sentences, so the second round works on a
**dev trio** instead:

- `python generate_finance_tests.py --dev` writes `finance_dev_bank` (81), `finance_dev_coop` (78)
  and `finance_dev_bank_en` (66) exactly like the test sets (same writer and readers, both
  readers must agree with the brief), with another writer seed and nothing close to any test
  set; hashes in `data/finance_dev_frozen.json`. The build treats them as references, so no
  training sentence is close to them either. One sentence of `finance-v1`'s training file
  (built before the dev trio existed) has the token set of a dev sentence.
- `train/generate.py --set finance` adds, from the label policy and not from any test sentence:
  questions for a figure (rate, fee, minimum) per area, which go to that area; the boundaries
  between neighbouring areas, stated plainly and with a negation; general questions the
  receptionist answers itself, without naming a product; greetings that name the bank; a
  request for "an executive" or "an advisor"; anger with the recording without a request.
  The build (`build_train.py --finance --out train_finance_v2.jsonl`) holds 4,736 es-phone
  and 2,899 finance cases (38 % finance).
- Training is short on `mps` (about 12 minutes for four epochs from `laya-multilingual`), so
  the round compared starting points and seeds **on dev only**: continuing from `v5` (3 epochs)
  reached 0.951 pooled on dev; from `laya-multilingual` (4 epochs) 0.978; after removing product
  names from the general questions (they taught that naming a loan is not wanting one) and adding
  the negated boundaries, three seeds reached 0.991, 0.978 and 0.973. Seed 0 was kept.

**Disclosure.** Between the two rounds the test sets were measured once (the 0.917 row below)
and their errors were read. The changes of the second round are the two that the dev errors
showed; the test sets were then measured once more, for the row that is reported.

| Model | `finance_external_bank` | `finance_external_coop` | `finance_bank` | `finance_coop` | `finance_bank_en` | Pooled (277) |
|---|---:|---:|---:|---:|---:|---:|
| `finance-v1` | 0.844 / 3 | 0.880 / 1 | 0.825 / 14 | 0.890 / 9 | 0.897 / 5 | 0.866 / 32 |
| `finance-v2b` (first round) | 0.812 / 3 | 0.880 / 3 | 0.900 / 5 | 0.927 / 6 | 1.000 / 0 | 0.917 / 17 |
| `finance-v2c-s0` | 0.906 / 2 | 0.920 / 1 | 0.900 / 5 | 0.976 / 2 | 0.983 / 1 | 0.942 / 11 |

| Model | `cases` | `clinic` | `independent_cases` | `independent_clinic` | `frustration` | Pooled (217) |
|---|---:|---:|---:|---:|---:|---:|
| `v5`, rerun | 0.875 / 9 | 0.978 / 1 | 0.968 / 0 | 0.900 / 1 | 0.889 / 1 | 0.912 / 12 |
| `finance-v2c-s0` | 0.902 / 5 | 0.956 / 2 | 0.903 / 1 | 0.900 / 2 | 0.889 / 1 | 0.912 / 11 |

What `finance-v2c-s0` still gets wrong on the test sets (16 cases), losses with the wins:

- **New losses against `finance-v1`:** «buenos días me gustaría pedir un crédito personal» and
  «paso con crédito porfa» are now `ninguno`. Those are the worst errors in the table: a caller
  who asks for a loan is not transferred.
- **Still wrong:** anger at the recording sent to the person area (3), «el saldo de mi tarjeta»
  to `Cuentas`, a follow-up after a thank-you (`fb-030`, history in the source), two rate and
  amount questions, and general questions that mention a product or an errand.
- **Where the test label and the policy disagree** (not relabelled: nothing is relabelled after
  a model has run): `gb-052` «la app no me cargó el dinero» is `Banca en línea` in the set, and
  the policy says money that did not arrive is `Cuentas` even when sent by app; `gb-072` and
  `gb-073` are a caller speaking as if it were the bank's agent.
- The first five sets pool the same as `v5` (0.912): `cases` and `clinic` against `v5` move by
  +3 and −1 cases, `independent_cases` loses 2, `independent_clinic` and `frustration` stay.

### A third round on a hand-written dev trio, and where it stopped

`finance-v2c-s0` scored 0.991 on the dev trio, so the dev trio had nothing left to show. A
second one, `finance_dev2_*` (77 bank, 79 credit-union and 60 English calls), was written **by
hand by Claude** from the label policy (`build_finance_dev2.py`; hashes in
`data/finance_dev2_frozen.json`). Its writer had read the test errors of the first two rounds,
so it leans towards the kinds of call that failed (everyday words, the need at the end, the
neighbouring areas, anger, figures); the script refuses any sentence close to a frozen set.
`finance-v2c-s0` scored 0.898 on it, `finance-v1` 0.829.

Two more rounds added sentences for what dev2 showed (wanting something said as "can you…?",
"am I talking to a machine?", more neighbouring-area pairs, demands for a person) and dropped
one that backfired (a refinancing brief for `Créditos` pulled every instalment sentence away
from `Cobros`). Three seeds each, chosen on both dev trios together (441 calls):

| Model | dev (225) | dev2 (216) | both |
|---|---:|---:|---:|
| `finance-v2c-s0` | 0.991 | 0.898 | 0.946 |
| `finance-v2d`, best seed | 0.960 | 0.944 | 0.952 |
| `finance-v2e-s0` | 0.987 | 0.963 | **0.975** |

And then the test sets, once:

| Model | `finance_external_bank` | `finance_external_coop` | `finance_bank` | `finance_coop` | `finance_bank_en` | Pooled (277) | first five (217) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `finance-v2c-s0` | 0.906 / 2 | 0.920 / 1 | 0.900 / 5 | 0.976 / 2 | 0.983 / 1 | 0.942 / 11 | 0.912 / 11 |
| `finance-v2e-s0` | 0.875 / 2 | 0.880 / 2 | 0.925 / 6 | 0.939 / 5 | 0.983 / 1 | 0.931 / 16 | 0.908 / 14 |

**The dev gain did not transfer.** `finance-v2e-s0` is 2.9 points better on the two dev trios
and 1.1 points worse on the test sets (3 calls of 277, inside the sampling error), with more
wrong actions on both test groups (`cases` goes from 5 to 10). The dev trios were written by the
same two hands as the training sentences' briefs, so a recipe can fit them without reading
calls better. That is where this experiment stopped: past 0.94 on these test sets, the only
signal left is the test errors themselves, and reading them to change the recipe would report a
fitted number. A third, independent writer (a person, or real transcribed calls) is what the
next round needs.

What both checkpoints still get wrong on the test sets is mostly the same: anger at the
recording sent to the person area, general questions that mention an errand or a product, a
follow-up after a thank-you (`fb-030`), the aportación question (`fc-021`), and the three cases
where the test label and the policy disagree (`gb-052`, `gb-072`, `gb-073`, see above).

### A set written by people, and what it changed

After the third round the maintainer had a template filled in (`build_finance_human.py`): 98
bank and 98 credit-union sentences, each the first thing a caller says, labelled by its writers
from the menu in `finance.py`, with no sentence of the other sets in view. One bank sentence was
identical to one in `cases` and was dropped; 195 remain, 13 or 14 per label. Only one reader
labelled each sentence, so the set does not meet the two-reader rule of the generated sets; the
labels were read against the policy before any model ran and none was changed. Every checkpoint
of the earlier rounds was measured on it once, together:

| model | bank (97) | credit union (98) | both | wrong actions |
|---|---:|---:|---:|---:|
| `laya-multilingual` | 0.443 | 0.561 | 0.503 | 64 |
| `es-phone-v5` | 0.794 | 0.786 | 0.790 | 22 |
| `finance-v1` | 0.773 | 0.735 | 0.754 | 22 |
| `finance-v2b` | 0.794 | 0.816 | 0.805 | 14 |
| `finance-v2c` s0 / s1 / s2 | 0.845 / 0.825 / 0.784 | 0.786 / 0.857 / 0.806 | 0.815 / 0.841 / 0.795 | 11 / 8 / 14 |
| `finance-v2d` s0 / s1 / s2 | 0.784 / 0.814 / 0.856 | 0.857 / 0.847 / 0.867 | 0.821 / 0.831 / 0.862 | 17 / 13 / 6 |
| `finance-v2e` s0 / s1 / s2 | 0.814 / 0.814 / 0.825 | 0.837 / 0.847 / 0.847 | 0.826 / 0.831 / 0.836 | 15 / 15 / 10 |

Losses first. On sentences nobody on the experiment side wrote, every finance checkpoint sits
between 0.80 and 0.86, eight to fourteen points under its accuracy on the generated finance sets
(0.93 to 0.94). Those sets were written by a model in the register the training sentences were
written in, and they overstated the recipe. `finance-v1` is below `es-phone-v5`, the checkpoint
it started from. The seeds of one recipe spread over five points, as wide as the gaps between
recipes, so no recipe of the second and third round is shown better than another here.

Most errors are one kind: a caller asking ABOUT a product or a procedure (requirements, whether
they finance a used car, what documents to bring, whether an independent worker can join) is
answered `ninguno`, where the writers transfer to the area. The policy line for `ninguno` says
"pregunta algo", and the training data followed it; the writers read the area descriptions,
which name requirements. The second kind is a goodbye that also gives a reason ("ya lo resolví
por otro lado, gracias igual"), read as `ninguno` instead of `colgar`.

The errors of `finance-v2c` s0 and `finance-v2e` s0 on this set have been read, so it can no
longer serve as an untouched test for a recipe tuned after today.

### A second delivery written by people, half of it as training data

The maintainer had the template filled again: 396 sentences, 196 of them the first delivery and
200 new, from the same writers, one reader each. `build_finance_human2.py` split the 200 new ones
**before any model saw them**, per sheet and label with a fixed seed (20261204): 102 became the
frozen test sets `finance_human2_bank` and `finance_human2_coop` (51 each, 7 or 8 per label), and
98 became `data/finance_human_train.csv`. No test sentence was dropped as too close to another
frozen set. The new labels also settle the policy question the first delivery left open: a
question about a product or a procedure goes to the area, not to `ninguno`.

`finance-v2f` is `finance-v2e` plus those 98 sentences (`build_train.py --finance --human-train`),
each seen three times, the copies through the speech-recognition noise half the time, at the
`CERTAIN` target: 294 cases in a mix of 8,780. Three seeds from `laya-multilingual`, four epochs,
as before. The recipe was fixed before any result; the seeds were measured once on the untouched
half, together with every checkpoint of the earlier rounds:

| model | `finance_human2_bank` (51) | `finance_human2_coop` (51) | both (102) / wrong actions | first delivery (195) | first five (217) | generated finance (277) |
|---|---:|---:|---:|---:|---:|---:|
| `es-phone-v5` | 0.667 | 0.608 | 0.637 / 19 | 0.790 / 22 | 0.912 / 12 | 0.827 / 45 |
| `finance-v2c` s0 / s1 / s2 | 0.725 / 0.686 / 0.627 | 0.667 / 0.745 / 0.667 | 0.696 / 0.716 / 0.647 | 0.815 / 0.841 / 0.795 | 0.912 (s0) | 0.942 (s0) |
| `finance-v2d` s0 / s1 / s2 | 0.686 / 0.686 / 0.784 | 0.706 / 0.686 / 0.725 | 0.696 / 0.686 / 0.755 | 0.821 / 0.831 / 0.862 | | |
| `finance-v2e` s0 / s1 / s2 | 0.706 / 0.706 / 0.706 | 0.706 / 0.706 / 0.765 | 0.706 / 0.706 / 0.735 | 0.826 / 0.831 / 0.836 | 0.908 (s0) | 0.931 (s0) |
| **`finance-v2f`** s0 / s1 / s2 | 0.784 / 0.765 / 0.745 | 0.804 / 0.804 / 0.784 | **0.794 / 0.784 / 0.765** | 0.877 / 0.867 / 0.856 | 0.926 / 0.945 / 0.908 | 0.935 / 0.953 / 0.924 |

Wrong actions on `finance_human2`: 8, 8 and 8 for `finance-v2f`; 9, 6 and 5 for `finance-v2e`.

Losses first. **The untouched half is harder than the first delivery**: every earlier finance checkpoint
sits between 0.647 and 0.755 on it, ten to fifteen points under its number on the first one.
**`finance-v2f` does not cut wrong actions**: it transfers or hangs up where it should not as
often as `finance-v2e`, or slightly more. And **0.78 is far from the 0.95 asked for**.

What it does show: the three `finance-v2f` seeds (0.765 to 0.794, mean 0.781) are all above
every one of the nine earlier seeds (0.647 to 0.755, mean 0.705), on 102 sentences no model had
seen. The gap of 7.6 points between the means is about the size of one sampling interval on a
set this small (±8 points for one model), but it holds seed by seed, which the second and third
rounds never did. The first five sets do not move (0.908 to 0.945 against 0.912 for `v2c-s0`), so
the gain is not paid for with the unseen-menu reading. Latency is unchanged (p50 55 ms on
`cases`, CPU, four threads).

**The writers are the same in training and in the test**, different sentences but the same
people. Part of the gain may be learning how these writers phrase a call, not how callers do; a
third group of writers, or transcribed calls, is what separates the two. The first delivery's
row is shown for completeness only: its errors were read in the last round, and the training
half was written by the same hands.

What `finance-v2f-s0` still gets wrong on `finance_human2` (21 of 102, read once after the recipe
was fixed):

- **a goodbye with a reason is `ninguno`** (5): «me tengo que bajar del bus, hablamos después»,
  «ya me llamaron de la oficina, no necesito seguir aquí». The first delivery showed the same.
- **asking for a person without the word person is `ninguno`** (5): «¿quién está a cargo del
  servicio a los miembros?», «déjeme hablar con una señorita de la central».
- **areas confused with each other** (8), mostly towards `Tarjetas`: «¿me prestan para comprar
  maquinaria agrícola?», «quisiera hacer un abono directo al capital».
- **questions about a product or a procedure still read as `ninguno`** (3): «¿el préstamo tiene
  un seguro en caso de fallecimiento?», «¿cómo desvinculo el teléfono que vendí?».

Almost every error comes with a confidence between 0.85 and 0.88, the same as a right answer, so
a confidence gate does not catch them (see «Confidence is a weak gate» above).

#### The checkpoint that ships: `finance-v2f-final`

With the recipe measured, `--human-final` builds the same mix with every people-written sentence,
both deliveries and both test halves, and seed 0 (declared before any result) trains it. It can
no longer be measured on `finance_human` or `finance_human2`; the number to quote for it is the
`finance-v2f` range above. On the sets it did not train on: first five 0.949 / 5 wrong actions,
generated finance 0.939 / 16.

### What the finance sets do not show

- **`finance-v1` no longer reads the first five sets with an unseen menu.** The agent adds
  `colgar` and `ninguno` to every menu with the same descriptions the first five sets use, so a
  checkpoint trained on the finance menus has seen those two labels and those two strings. The
  other destinations of each first set are still unseen. A gain of `finance-v1` over `v5` on
  the first five sets is not evidence of better reading of unseen menus.
- **No person labelled the generated sets**, and the external ones were labelled by the authors
  who wrote them, mostly an AI model, under a different style guide.
- **The sets are small.** 32 and 25 external cases put roughly ±8 to ±9 points of sampling
  error on each; each generated set holds at most 85 cases.
- **`v5` zero-shot and `finance-v1` differ in two ways at once**: the finance menus in training,
  and two more epochs of the es-phone data. The difference between those rows is what the
  recipe buys, not what the menus alone buy.
- **One English set, written and read by models.** It exists because a live English greeting
  came out as `colgar` with `v5`; it does not measure English phone speech in general.

## What this does not show

- **`v4` and `v5` were designed after looking at test results.** `redirected` was added because
  the independent sets showed 1 of 6, and `frustration` because that set showed 7 of 9. The six
  `redirected` cases and the nine `frustration` cases measured a known gap being closed, not an
  unseen one. The training sentences for both were generated separately and none is close to a
  test sentence, but the *kinds* were chosen with the tests in view.
- **The sets are small.** 217 cases put roughly ±4 points of sampling error on the pooled number
  and far more on any single row of the per-kind table.
- **One person labelled everything.** There is no second annotator and no agreement figure. Four
  cases in `cases` are marked `borderline` and reported apart for that reason.
- **The sentences are written, not recorded.** None went through a telephone line and a speech
  recogniser. The `asr` cases imitate that text; they are not that text.
- **Most of it is one author's Spanish**, Central American, addressed as *usted*. The
  `frustration` set is the only one written by someone who was not also designing the benchmark.
- **The language model baseline is one model with one prompt.** It mirrors how a production voice
  agent calls its model: two tools, a one-line system prompt, streaming, 120 tokens. A different
  prompt would move it, and a larger model likely scores higher.
- **Only `choice` was trained and measured.** What fine-tuning did to `score` and `noul` on this
  checkpoint was not checked.

## Files

| | |
|---|---|
| [`build_cases.py`](build_cases.py) | the frozen cases and the label policy; writes `data/*.jsonl` |
| [`prompts.py`](prompts.py) | the menus and the three renderings of the question |
| [`run.py`](run.py) | runs one checkpoint on one set, archives every decision |
| [`baseline_llm.py`](baseline_llm.py) | the language model baseline; needs a local Ollama server |
| [`metrics.py`](metrics.py) | every metric, from per-case records, standard library only |
| [`audit.py`](audit.py) | re-derives every number from the archive |
| [`train/`](train) | the trades, the generator, the builder and the cached sentences |
| [`finance.py`](finance.py) | the bank and credit-union menus and their label policy |
| [`finance_sets.py`](finance_sets.py) | which finance set reads which menu |
| [`build_finance_external.py`](build_finance_external.py) | the external finance sets, from another author's scenarios |
| [`build_finance_human.py`](build_finance_human.py) | the finance sets written by people, from a filled template |
| [`build_finance_human2.py`](build_finance_human2.py) | the second people-written delivery, split into a frozen test half and a training half |
| [`generate_finance_tests.py`](generate_finance_tests.py) | the generated finance sets; needs a local Ollama server |
| [`run_finance_overnight.sh`](run_finance_overnight.sh) | the whole finance run, generation to audit |
| [`results/`](results) | one file per model, set and rendering |
