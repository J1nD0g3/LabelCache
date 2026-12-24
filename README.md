# LabelCache

Artifact for *Share Only What They May Read: Policy-Aware Prefix Caching for LLM-Powered SQL* ([PDF](paper/main.pdf)).

LLM-powered SQL sends one prompt per row to a serving engine, and prefix caching reuses KV blocks across prompts that
share a prefix. A cache hit shortens time to first token, so it tells a user what others' prompts contain. LabelCache
labels every prompt span with the roles that may read it and keys the cache by those labels, so a request hits a block
only if its role may read everything the block depends on. It has three parts:

| Part | What it does | Code |
| --- | --- | --- |
| C1 | labels from access policies | `src/pacache/policy/` |
| C2 | label-aware prompt layout | `src/pacache/layout/` |
| C3 | reader-keyed prefix cache | `patches/vllm/` |

## Contents

```
src/pacache/      the Python package
  policy/         C1: policy table, query rewriting, label propagation, fuzzers
  layout/         C2: prompt layout
  sim/            block-level prefix cache simulator
  attack/         timing, SQL, and memory-channel attacks
  client/         vLLM client, query executor, measurements
  workload/       tables, policies, and trace generators
  analysis/       results -> numbers and figure data in the paper
patches/vllm/     C3: patch for vLLM v0.33.0, with its own README
configs/          one YAML file per run
scripts/          vLLM server launch, simulator reruns
tests/            unit tests
results/          config, environment, and summary of every run
figures/          data files behind the figures
paper/            LaTeX source, figures, and PDF
EXPERIMENTS.md    every experiment: paper section, command, config, server
```

## Requirements

| Step | Needs |
| --- | --- |
| Check the results | Python 3.11+, any machine |
| Rerun the simulator | the datasets, CPU only |
| Rerun on vLLM | NVIDIA GPU with 24 GB |

We ran on RTX 3090 GPUs (one server per GPU) with Python 3.12, vLLM 0.33.0, PyTorch 2.14.0, and CUDA 13.0. Each run's
`env.json` records its versions.

## Getting started (no GPU)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
pytest
python -m pacache.analysis.paper_numbers --check
```

`pytest` runs the unit tests of C1, C2, and the simulator. Three tests need the model's tokenizer or the datasets and
are skipped without them.

`--check` recomputes the numbers in the paper from `results/` and compares them with `paper/numbers.tex`, the macros
`paper/main.tex` prints. Expected output:

```
                          all macros   in main.tex
match                            681           171
mismatch                           0             0
needs raw logs                    82            26
total                            763           197
```

The 26 numbers it cannot recompute come from per-request logs that are too large to include (see [Limits](#limits)).
Most are the P2 timing statistics.

The C1 fuzzers build their own random tables and policies, so they also run right away. A short one:

```bash
python -m pacache.policy.fuzz --config configs/quick_c1_fuzz.yaml
```

It should print `"c1_violating_cases": 0` and `"columns_only_violating_cases": 32`: C1's labels fail no case, while
labels from column grants alone fail 32 of 60. This took 37 s on one laptop core. Cases are seeded, so they match the
first 60 of the full run in `results/e10_c1_fuzz/`.

## Claims and evidence

| Claim | Paper | Experiments |
| --- | --- | --- |
| Hits leak without a defense | Fig. 2 | E08, E28 |
| LabelCache stops hit attacks | Fig. 2 | E08, E11, E16 |
| C1's labels are sound on our tests | Design, C1 | E09, E10, E27, E33 |
| Denied lookups look like misses | Leakage, P2 | E12, E34, E37 |
| Reuse is close to no defense's | Reuse, Fig. 2 | S4, S6, S2 |
| Scheduled queries recover reuse | Fig. 3 | E21 |
| Latency under multi-tenant load | Fig. 4 | E19, E39 |
| Jitter hides one guess, not a whole-prompt hit | Related Work | E08, E28, A1 |
| Copies close the memory channels | Memory Channels | E38, E40, E42, E49 |

[EXPERIMENTS.md](EXPERIMENTS.md) gives the command, config, and server settings for each.

## Rerunning the experiments

**Data.** Hospital uses Synthea; Movies and Products use the CSV files of Liu et al. (UCB-ADRS). HR is generated.

```bash
# Hospital -> data/synthea/output/csv
java -jar synthea-with-dependencies.jar -p 1000 -s 42 --exporter.csv.export=true --exporter.fhir.export=false
# Movies and Products -> data/liu/movies.csv, data/liu/products.csv
```

**Simulator and fuzzers (CPU).** `bash scripts/run_sims.sh [processes]` reruns all of them.

**vLLM (GPU).** Install the GPU dependencies, start a server, and check it:

```bash
pip install -e ".[gpu]"
bash scripts/serve.sh <gpu> <port>                    # stock vLLM
python -m pacache.client.smoke --url http://localhost:<port> --gpu <gpu>
```

For C3, apply the patch as described in [patches/vllm/README.md](patches/vllm/README.md), then:

```bash
VLLM_SRC=<patched clone> bash scripts/serve.sh <gpu> <port>
python -m pacache.client.c3_check --url http://localhost:<port> --gpu <gpu>
```

Each run writes `results/<experiment>/<run id>/` and a per-request log in `results_raw/`. `--check` reads the
newest runs, so after a rerun it compares your numbers with ours; `git clean -fd results` restores the original state.

**Paper.** `make -C paper` builds the PDF from the committed numbers and figures. After rerunning the experiments,
`python -m pacache.analysis.paper_data` and `make -C paper numbers` update the figure data and the numbers. If you
reran E08, E28, and A1, run `python -m pacache.analysis.jitter_analysis` before `make -C paper numbers`; it needs
their raw logs.

## Limits

- **Raw logs.** `results/` holds each run's config, environment, and summary, but not the per-request logs. Numbers
  computed from those logs need a rerun; `--check` lists them.
- **Figures.** `paper/figs/` has the figure scripts and their output. Redrawing needs `archfig`, a drawing toolkit that
  is not included.
- **Patch versions.** Some runs used an earlier version of the patch, without copies or without their release before
  allocation. The paper says which (Setup); EXPERIMENTS.md marks them.
- **Timing.** Absolute times depend on the GPU and driver. The comparisons between policies are what should hold.
- **Run ids.** A run id is a time and a commit of our development repository, which is not public.

## Use of AI tools

We used Claude Code (Anthropic) as an assistant to implement the system, run the experiments, write the analysis
scripts, and draft the paper. The authors set the research direction and reviewed every result and claim.
