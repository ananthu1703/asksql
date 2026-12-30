# AskSQL

Ask a question about a database in plain English and get the SQL and the answer back. The SQL is written by a small open model (Qwen2.5-Coder 1.5B) that I fine-tuned with LoRA on the Spider dataset, on a 16 GB MacBook Pro (M2) using Apple MLX. Everything runs offline, and the demo runs the queries on Postgres as a read-only user.

## Highlights

- LoRA fine-tune of Qwen2.5-Coder-1.5B-Instruct on Spider with MLX on an M2 MacBook Pro (16 GB). 10.5M trainable parameters, 0.68% of the model.
- Execution accuracy on Spider dev (1034 questions on databases never seen in training) went from 66.1% for the base model (same prompt) to 68.4% after fine-tuning, and to 71.4% after a round of self-training on the model's own verified answers. A paired test against the fine-tuned model gives 79 questions fixed, 48 broken, z = 2.75.
- Every number comes from running the SQL and comparing the rows with the reference answer, not from comparing query text.
- The model writes SQLite. For Postgres, sqlglot translates the query and a small layer fixes the cases where the two databases disagree (double-quoted strings, LIKE case sensitivity, mixed-case names).
- Demo queries run as a read-only Postgres role with a 5 second timeout and a 200 row limit.
- The demo has a "Compare models" switch that sends the same question to the base, fine-tuned and self-trained models side by side. It keeps one base model in memory and swaps in each stage's LoRA weights (42 MB each), with zeroed weights for the base model.

## Results

Spider dev, execution accuracy:

| Model | Prompt | Accuracy |
|---|---|---|
| Qwen2.5-Coder-1.5B-Instruct (base) | schema only | 65.0% |
| Base | schema + 3 example values per text column | 66.1% |
| Fine-tuned, run 1 (step 750) | schema only | **68.5%** |
| Fine-tuned, run 2 (step 1000) | schema + 3 example values | 68.4% |
| Self-trained (step 1350) | schema + 3 example values | **71.4%** |

By query type:

| Type | Base | Fine-tuned (run 2) | Self-trained |
|---|---|---|---|
| Joins | 49.5% | 53.2% | 59.3% |
| GROUP BY | 57.0% | 60.3% | 68.6% |
| Nested queries and set operations | 50.3% | 56.0% | 53.5% |
| Simple | 85.0% | 83.5% | 83.8% |
| Queries that fail to run | 144 | 98 | 68 |

All three use the same prompt (schema + 3 example values).

Postgres, on the three demo databases (257 dev questions), the scores are 42.8% for the base model, 42.0% for run 2 and 45.5% for the self-trained model. With so few questions none of these differences is significant (z = 1.0 against the base model). These databases are also harder than average, and about 20 of the misses are cases where Spider's reference answer depends on SQLite behaviour (see below).

A 3-shot prompt scored 61.6%, lower than no examples at all. Two of its three examples came from dev databases, so even that number is slightly optimistic.

## Self-training

After the first fine-tune I used the database as a judge to make more training data:

1. The fine-tuned model answered each of the 7,790 training questions 4 times with sampling on (temperature 0.8).
2. Every answer was run on its database. 75% returned the same rows as the reference query.
3. For each question I kept up to 2 correct answers written differently from the reference, then trained a fresh LoRA from the base model on the original examples plus these, with the same settings.

Matching rows is not proof that a query is right. In a first spot check about 1 in 4 of the "correct" variants were right by coincidence, for example a query that searched for the wrong thing and returned nothing, matching a reference that also returned nothing. Several Spider databases have empty tables, so this is common. I dropped every variant whose reference result was empty or only zeros and NULLs. That removed 2,266 of 5,208 variants, and a second spot check found about 1 in 20 still wrong. The final set had 7,790 original examples and 2,942 new ones.

The self-trained model also picked up a habit from its own data. It now prefers `WHERE x = (SELECT max(x) ...)` to `ORDER BY x DESC LIMIT 1`, and on "Which 5 countries have the largest population?" it returns only the top one. Nested queries and set operations got slightly worse (56.0% to 53.5%).

The self-training run had 1,350 steps against 1,000 for run 2, because the data was bigger. A control run on the original data for 1,350 steps is pending, to separate the effect of the new data from the extra steps.

## What I learned

- My first training run used a learning rate of 1e-4. The loss went from 0.7 to 8.4 within 125 steps, so I stopped it and restarted at 2e-5 with warmup and cosine decay. That run was stable.
- The checkpoint at step 750 scored better than the final one at step 1000, even though the loss was close. Testing every saved checkpoint was worth it.
- Prompt layout matters to a fine-tuned model. On the 257 Postgres questions, the same model got 107 right when the schema looked like its training data and 86 to 90 right when I wrote the schema in a Postgres style. For the second run I trained on the exact layout the demo uses.
- Scoring code needs checking too. My first Postgres scorer capped results at 200 rows and treated the number 2015 and the text '2015' as different. Together that marked 11 correct answers as wrong.
- Spider has data problems. In the cars database missing horsepower is stored as the text 'null', so in SQLite `Horsepower > 150` counts those rows as well. Postgres stores real numbers and gives the right count, which then disagrees with the reference answer.

## How it works

```
question + schema ──► fine-tuned model ──► SQLite query ──► sqlglot ──► Postgres query ──► rows
                       (MLX, on device)                     + fixes      read-only role
```

The schema in the prompt is read from the Postgres catalog and written as CREATE TABLE statements, with three of the most common values next to each text column. This lets the model see that the data says 'Republic' and not 'republic'.

## Run it

You need macOS on Apple silicon, [uv](https://docs.astral.sh/uv/) and Docker.

```bash
uv sync
./scripts/download_spider.sh                      # Spider 1.0, about 1.7 GB unpacked
uv run python scripts/prepare_data.py --examples 3
uv run mlx_lm.lora -c configs/lora-ex3.yaml       # about 4.5 hours on an M2 with 16 GB
uv run mlx_lm.fuse --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --adapter-path adapters/r16-ex3 --save-path models/asksql-1.5b-ex3

# Self-training (optional, about 3.5 h sampling + 6.5 h training)
uv run python scripts/sample_train.py --adapter adapters/r16-ex3 --k 4
uv run python scripts/build_selftrain.py
uv run mlx_lm.lora -c configs/lora-selftrain.yaml
uv run mlx_lm.fuse --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --adapter-path adapters/selftrain --save-path models/asksql-1.5b-selftrain

docker compose up -d                              # Postgres on 127.0.0.1:5544
uv run python scripts/load_postgres.py
uv run uvicorn asksql.app:app --port 8020         # open http://127.0.0.1:8020
```

Evaluate:

```bash
uv run python scripts/evaluate.py --name base                                    # base model, Spider dev
uv run python scripts/evaluate.py --name tuned --adapter adapters/r16-ex3 --examples 3
ASKSQL_MODEL=models/asksql-1.5b-selftrain uv run python scripts/evaluate_postgres.py
```

## Project layout

| Path | What it does |
|---|---|
| `asksql/prompt.py` | The one prompt format used for training, evaluation and the demo |
| `asksql/schema.py` | Turns a database into schema text for the prompt |
| `asksql/execution.py` | Runs queries safely and compares results (execution accuracy) |
| `asksql/pg.py` | Postgres schema, SQLite to Postgres translation, read-only execution |
| `asksql/app.py`, `asksql/static/` | Demo server and page |
| `scripts/prepare_data.py` | Builds the training files from Spider |
| `scripts/evaluate.py`, `scripts/evaluate_postgres.py` | Scoring on SQLite and on Postgres |
| `scripts/sample_train.py`, `scripts/build_selftrain.py` | Self-training: sample answers, keep the verified ones |
| `scripts/check_demo.py` | Asks the running demo every example question and checks the answers |
| `scripts/show_selftrain.py` | Prints one training question with the model's sampled answers, and the self-training totals |
| `configs/` | LoRA training settings |

## Limitations

- About 3 questions in 10 on Spider dev are still wrong. The most common mistakes are picking a column from the wrong table and missing a join.
- The model only knows SQLite. Postgres support is a translation step, and some valid SQLite queries are rejected by Postgres, for example selecting a column that isn't in GROUP BY.
- The demo uses three Spider databases. It has not been tested on large real-world schemas.

## Credits

Spider dataset by Yu et al. (2018), [CC BY-SA 4.0](https://yale-lily.github.io/spider). Base model [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) (Apache 2.0).
