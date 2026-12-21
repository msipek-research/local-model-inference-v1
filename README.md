# Replication package

This package holds the code needed to reproduce the experiments in the paper. It generates PlantUML activity diagrams from natural-language process descriptions with small local language models. It covers the baseline, the full pipeline and its three ablations.

## Requirements

- Python 3.10 or later (tested with 3.14).
- [Ollama](https://ollama.com), running locally, with these models pulled:
  - generation: `lfm3:1.7b`, `granite4.1:3b`, `ministral-3:3b`
  - label-similarity scoring: `embeddinggemma-2:270M`
- Optional: Java and a PlantUML JAR, to check that every generated diagram compiles.

```sh
pip install -r requirements.txt
ollama pull granite4.1:3b   # and the other models above
```

## Dataset

The samples come from [PAGED](https://github.com/SCUNLP/PAGED) (Du et al., ACL 2024), which is licensed under Apache 2.0. The 200 evaluation samples are included in `datasets/paged_eval/`, ready to run, together with PAGED's `LICENSE` and a `NOTICE` describing the changes. They are redistributed under the same license.

`prepare_paged.py` rebuilds both datasets from a PAGED checkout:

```sh
python prepare_paged.py <PAGED>/dataset/procedural_graph_extraction
```

It writes two datasets, each a folder of samples. Every sample is a pair of files that share a name:

```
datasets/<name>/
  manifest.json  PAGED records selected for this dataset
  <id>.txt       process description (pipeline input)
  <id>.graphml   reference graph (used for scoring)
```

- `paged_eval`: the 200 evaluation samples reported in the paper, taken from PAGED's train split. They are the PAGED records behind the LADEX evaluation set, matched by description text.
- `paged_dev`: 50 samples drawn from PAGED's dev split with seed 2026, excluding descriptions in `paged_eval` and records with more than one start node. They were used during development only and are not included; the script builds them.

The selected record IDs are fixed in each `manifest.json`, so the script rebuilds exactly the same samples.

The script also converts each PAGED record into the reference graph:
- Start, end and activity steps keep their type.
- XOR and OR gateways become decision or merge nodes; AND gateways become fork or join nodes.
- A gateway with several incoming and several outgoing flows is split into a merge (or join) followed by a decision (or fork).
- Flow conditions become edge guards.

## Running

```sh
python main.py --dataset paged_eval --model granite4.1:3b \
    --pipeline baseline ours ours-no-node-refinement ours-no-edge-refinement ours-no-reasoning
```

| Pipeline | Description |
|---|---|
| `baseline` | Single prompt that asks for a PlantUML diagram directly |
| `ours` | Full pipeline: node extraction, edge extraction, each with validation and refinement |
| `ours-no-node-refinement` | Ablation: extracted nodes are used without validation or refinement |
| `ours-no-edge-refinement` | Ablation: extracted edges are used without validation or refinement |
| `ours-no-reasoning` | Ablation: extraction and correction prompts without the reasoning field |

Pipelines run in the order given, on each sample in turn. The last one listed is the comparison reference in the console output.

Other options (`python main.py --help` lists them all):

- `--ollama-endpoint`: Ollama API URL (default `http://localhost:11434/api`)
- `--plantuml-jar`: PlantUML JAR for the compile check (or set `PLANTUML_JAR`)
- `--similarity exact|embedding`: label similarity used for scoring (default `embedding`)
- `--embedding-model`: Ollama model for embedding similarity
- `--limit N`: run only the first N samples, in filename order
- `--debug`: write per-sample logs and debugger snapshots to `logs/`

## Output

- `output/<dataset>/<pipeline>/<id>.puml`: the generated diagrams.
- `output/runs/<run id>/result.json`: one file per pipeline run. It holds the run metadata (model, pipeline, hashes of the pipeline and scorer sources) and one row per sample with its status, scores, run time and refinement counts.
- `output/runs/<run id>/artifacts/<id>/`: copies of each sample's input, reference and generated diagram.

The scores per sample are node and edge precision, recall and F1, and the behavioural semantic correctness and completeness.

## Results

`results/` holds the results of the 15 runs reported in the paper: three models, each with the baseline, the full pipeline and three ablations, on the 200 `paged_eval` samples.

- `results/runs.csv`: one row per run with its configuration (pipeline, model, similarity, embedding model, thresholds, refinement limit).
- `results/run-results.csv`: one row per run and sample (3,000 rows). The paper's tables and figures are computed from this file. It holds:
  - the reference node and edge counts;
  - the scores;
  - run time, refinement counts and PlantUML status;
  - the sample's status: `complete`, `partial` (a fallback repair was needed), `parse_error`, `compile_error` or `failed`;
  - the error message of failed runs and PlantUML compile errors;
  - `rescored from`, explained below.
- `results/diagrams/<run id>/<id>.puml`: the generated diagrams.

17 ablation samples have no diagram, because the run raised an error (16 without node refinement, 1 without reasoning). The paper scores them as 0.

31 baseline samples have `rescored from` set to `parse_error`. The parser originally rejected their diagrams, although PlantUML accepts them. They were rescored with the corrected parser included in this package.

Per-sample logs and debugger traces are not included.

## Layout

| Folder | Contents |
|---|---|
| `pipeline/` | Baseline, pipeline and ablations; deterministic repairs; prompt templates (`pipeline/prompts/`) |
| `evidence/` | JSON output schemas, parsing and validation of extracted nodes and edges |
| `puml/` | PlantUML activity parser and renderer, graph ↔ PlantUML conversion |
| `scoring/` | Structural and behavioural metrics, label similarity |
| `main.py`, `runner.py`, `run_console.py`, `run_results.py` | Command line, run loop, console display, result files |
| `prepare_paged.py`, `datasets/` | Dataset preparation from PAGED and the sample manifests |
| `results/` | Results of the runs reported in the paper |

## Notes

- The run metadata records a Git revision only when the package sits in a Git repository; otherwise it is empty.
- Unused code was removed from this copy, so the pipeline hash that new runs record in `result.json` differs from that of the paper's runs. The behaviour is unchanged.
- Model outputs can vary between Ollama versions and model builds, so scores may differ slightly from those reported.

## License

The code is licensed under the Apache License, Version 2.0 (see `LICENSE`). The samples in `datasets/paged_eval/` are derived from PAGED and are redistributed under the same license. Their attribution and a description of the changes are in `datasets/paged_eval/NOTICE`.
