import os
from argparse import ArgumentParser
from pathlib import Path

from pipeline.pipeline import (
    Baseline, OurPipeline, PipelineConfig, WithoutEdgeRefinement, WithoutNodeRefinement, WithoutReasoning,
)
from runner import DEFAULT_EMBEDDING_MODEL, Runner
from run_results import revision


def prepare_logs(project_dir: Path) -> Path:
    """Prepare the project log folder for a new evaluation run."""
    log_dir = project_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    if log_dir.resolve() != log_dir:
        raise ValueError(f"Expected a local log directory: {log_dir}")
    previous_logs = (*log_dir.glob("sample-*.log"), *log_dir.glob("sample-*-debug.json"))
    for previous in previous_logs:
        if previous.is_file() or previous.is_symlink():
            previous.unlink()
    return log_dir


def main() -> None:
    """Parse evaluation options and run the selected pipelines in order."""
    parser = ArgumentParser()
    pipelines = {
        "baseline": Baseline,
        "ours": OurPipeline,
        "ours-no-node-refinement": WithoutNodeRefinement,
        "ours-no-edge-refinement": WithoutEdgeRefinement,
        "ours-no-reasoning": WithoutReasoning,
    }
    parser.add_argument(
        "--pipeline", choices=pipelines, nargs="+", action="extend",
        help="Pipelines in execution order. The last is the comparison reference (default: baseline)",
    )
    parser.add_argument(
        "--ollama-endpoint",
        default=PipelineConfig.ollama_endpoint,
        help="Ollama API endpoint (default: %(default)s)",
    )
    parser.add_argument(
        "--plantuml-jar", default=os.environ.get("PLANTUML_JAR"),
        help="PlantUML JAR used to check each generated diagram (default: PLANTUML_JAR environment variable)",
    )
    parser.add_argument(
        "--similarity", choices=("exact", "embedding"), default="embedding",
        help="Label similarity for scoring (default: %(default)s)",
    )
    parser.add_argument(
        "--embedding-model", default=DEFAULT_EMBEDDING_MODEL,
        help="Ollama model for embedding similarity (default: %(default)s)",
    )
    parser.add_argument("--dataset", default="dev", help="Dataset folder name (default: %(default)s)")
    parser.add_argument("--model", default=PipelineConfig.model, help="Ollama generation model (default: %(default)s)")
    parser.add_argument("--limit", type=int, help="Run at most N samples, in filename order")
    parser.add_argument("--debug", action="store_true", help="Save per-sample logs and debugger snapshots")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")
    selected = args.pipeline or ["baseline"]
    if len(set(selected)) != len(selected):
        parser.error("--pipeline must list distinct pipelines")
    plantuml_jar = Path(args.plantuml_jar).expanduser().resolve() if args.plantuml_jar else None
    if plantuml_jar is not None and not plantuml_jar.is_file():
        parser.error(f"PlantUML JAR does not exist: {plantuml_jar}")

    project_dir = Path(__file__).resolve().parent
    datasets_dir = project_dir / "datasets"
    dataset_dir = (datasets_dir / args.dataset).resolve()
    if dataset_dir.parent != datasets_dir or not dataset_dir.is_dir():
        parser.error("--dataset must name a folder directly under datasets")
    config = PipelineConfig(ollama_endpoint=args.ollama_endpoint, model=args.model)
    log_dir = prepare_logs(project_dir) if args.debug else None
    git_revision = revision(project_dir)
    output_dir = project_dir / config.output_dir
    first_runner, *comparison_runners = [
        Runner(
            pipelines[name](config),
            dataset_dir,
            ollama_endpoint=config.ollama_endpoint,
            plantuml_jar=plantuml_jar,
            embedding_model=args.embedding_model,
            similarity=args.similarity,
            limit=args.limit,
            log_dir=log_dir,
            debug_dir=log_dir,
            output_dir=output_dir / args.dataset / name,
            results_dir=output_dir / "runs",
            pipeline_name=name,
            git_revision=git_revision,
        )
        for name in selected
    ]
    first_runner.run(*comparison_runners)


if __name__ == "__main__":
    main()
