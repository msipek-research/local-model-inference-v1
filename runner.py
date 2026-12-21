import logging
import os
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from http.client import IncompleteRead
from pathlib import Path
from time import perf_counter, sleep
from urllib.error import HTTPError, URLError

import networkx as nx
from rich.console import Console, Group
from rich.live import Live
from rich.text import Text

from pipeline.debugging import DebugTrace
from pipeline.pipeline import BasePipeline
from puml.activity_parser import ActivityUmlParser
from puml.puml_to_diagraph import puml_to_digraph
from run_console import add_sample_row, print_comparison, print_summary, sample_table
from run_results import METRICS, RunResults
from scoring import embedding_label_similarity, exact_label_similarity, score_edges, score_nodes
from scoring.behavior import semantic_scores


DEFAULT_EMBEDDING_MODEL = "embeddinggemma-2:270M"
EMBEDDING_THRESHOLD = 0.8
_MEASUREMENT_FIELDS = (
    "reference_nodes", "reference_edges", "pipeline_ms", "node_refinements", "edge_refinements",
)
_OLLAMA_RETRY_DELAY = 2
_OLLAMA_SAMPLE_ATTEMPTS = 2
_MILLISECONDS_PER_SECOND = 1000
_PLANTUML_TIMEOUT_SECONDS = 60
_PLANTUML_JAR_ENV = "PLANTUML_JAR"


class Runner:
    def __init__(
        self,
        pipeline: BasePipeline,
        dataset_dir: str | Path,
        *,
        ollama_endpoint: str | None = None,
        plantuml_jar: str | Path | None = None,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        similarity: str = "embedding",
        limit: int | None = None,
        log_dir: Path | None = None,
        output_dir: Path | None = None,
        debug_dir: Path | None = None,
        results_dir: Path | None = None,
        pipeline_name: str | None = None,
        git_revision: str | None = None,
    ) -> None:
        """Configure generation, scoring, and optional output locations."""
        if limit is not None and limit < 1:
            raise ValueError("Sample limit must be a positive integer")
        self.pipeline = pipeline
        self.dataset_dir = Path(dataset_dir)
        configured_jar = plantuml_jar if plantuml_jar is not None else os.environ.get(_PLANTUML_JAR_ENV)
        self.plantuml_jar = Path(configured_jar).expanduser() if configured_jar else None
        if self.plantuml_jar is not None and not self.plantuml_jar.is_file():
            raise ValueError(f"PlantUML JAR does not exist: {self.plantuml_jar}")
        self.limit = limit
        self.log_dir = log_dir
        self.output_dir = output_dir
        self.debug_dir = debug_dir
        self.results_dir = results_dir
        self.pipeline_name = pipeline_name or type(pipeline).__name__
        self.git_revision = git_revision
        self.similarity_mode = similarity
        self.ollama_endpoint = (
            pipeline.config.ollama_endpoint if ollama_endpoint is None else ollama_endpoint
        )
        self.embedding_model = embedding_model
        if similarity == "exact":
            self.similarity = exact_label_similarity
            self.threshold = 1.0
            self.semantic_threshold = 1.0
        elif similarity == "embedding":
            self.similarity = embedding_label_similarity(
                self.ollama_endpoint, self.embedding_model, logger=self.pipeline.logger
            )
            self.threshold = EMBEDDING_THRESHOLD
            self.semantic_threshold = 0.0
        else:
            raise ValueError(f"Unknown similarity metric: {similarity}")

    @contextmanager
    def _sample_context(self, sample: Path, on_stage: Callable[[str], None]) -> Iterator[dict]:
        logger = self.pipeline.logger
        handler = None
        filename = f"sample-{sample.stem}-{type(self.pipeline).__name__}"
        if self.log_dir is not None:
            handler = logging.FileHandler(self.log_dir / f"{filename}.log", mode="w", encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            logger.addHandler(handler)
        previous = self.pipeline.on_stage
        previous_trace = self.pipeline.debug_trace
        if self.debug_dir is not None:
            self.pipeline.debug_trace = DebugTrace()
        self.pipeline.on_stage = on_stage
        failure = {}
        try:
            yield failure
        except Exception as error:
            failure["error"] = f"{type(error).__name__}: {error}"
            logger.exception("Sample %s failed", sample.name)
            on_stage("Failed")
        finally:
            self.pipeline.on_stage = previous
            trace = self.pipeline.debug_trace
            self.pipeline.debug_trace = previous_trace
            if self.debug_dir is not None and trace is not None:
                try:
                    trace.write(self.debug_dir / f"{filename}-debug.json")
                except OSError:
                    logger.exception("Could not save debug telemetry for %s", sample.name)
            if handler is not None:
                logger.removeHandler(handler)
                handler.close()

    def _score_sample(self, sample, description, reference, parser, console, row):
        elapsed_ms = 0.0
        refinements = dict.fromkeys(("nodes", "edges"), 0)
        try:
            for attempt in range(1, _OLLAMA_SAMPLE_ATTEMPTS + 1):
                try:
                    started_at = perf_counter()
                    try:
                        generated = self.pipeline.process_attempt(description)
                    finally:
                        elapsed_ms += (perf_counter() - started_at) * _MILLISECONDS_PER_SECOND
                        for stage in refinements:
                            refinements[stage] += self.pipeline.refinement_counts[stage]
                    diagram, sample_label, scores = self._score_diagram(sample, generated, reference, parser)
                    break
                except HTTPError:
                    raise
                except (URLError, TimeoutError, ConnectionError, IncompleteRead) as error:
                    if attempt == _OLLAMA_SAMPLE_ATTEMPTS:
                        console.print(f"{sample.name} ({self.pipeline_name}): Ollama connection retry failed ({error}).",
                                      markup=False, style="red")
                        raise
                    message = (f"{sample.name}: Ollama connection error ({error}) in {self.pipeline_name}. "
                               f"Retrying the whole sample in {_OLLAMA_RETRY_DELAY}s.")
                    self.pipeline.logger.warning("%s", message)
                    console.print(message, markup=False, style="yellow")
                    self.pipeline.report_stage("Waiting to retry Ollama")
                    if self.pipeline.debug_trace is not None:
                        self.pipeline.debug_trace = DebugTrace()
                        self.pipeline.debug_trace.text = description
                    sleep(_OLLAMA_RETRY_DELAY)
        finally:
            row.update(pipeline_ms=elapsed_ms, node_refinements=refinements["nodes"],
                       edge_refinements=refinements["edges"])
        puml_path = None
        if generated is not None and self.output_dir is not None:
            puml_path = self.output_dir / sample.with_suffix(".puml").name
            puml_path.write_text(generated, encoding="utf-8")
        status = "parse_error" if diagram is None else "partial" if self.pipeline.partial_result else "complete"
        row["plantuml_status"] = "not_configured"
        if generated is not None and self.plantuml_jar is not None:
            compile_error = self._compile_plantuml(generated, sample, puml_path)
            row["plantuml_status"] = "failed" if compile_error else "passed"
            if compile_error:
                row["plantuml_error"] = compile_error
                sample_label.append("\n[PlantUML compile error]", style="bold red")
                scores = (0.0,) * len(METRICS)
                status = "compile_error"
        return sample_label, scores, status, generated

    def _compile_plantuml(self, generated: str, sample: Path, puml_path: Path | None) -> str | None:
        """Render with the configured PlantUML JAR, discarding the temporary image."""
        self.pipeline.report_stage("Compiling PlantUML with configured JAR")
        with tempfile.TemporaryDirectory() as temporary_directory:
            source = puml_path or Path(temporary_directory) / sample.with_suffix(".puml").name
            if puml_path is None:
                source.write_text(generated, encoding="utf-8")
            try:
                result = subprocess.run(
                    ["java", "-jar", str(self.plantuml_jar), "-o", temporary_directory, str(source)],
                    capture_output=True, text=True, timeout=_PLANTUML_TIMEOUT_SECONDS, check=False,
                )
            except subprocess.TimeoutExpired as error:
                details = error.stderr or error.stdout or ""
                message = f"PlantUML compilation timed out after {_PLANTUML_TIMEOUT_SECONDS}s: {details}"
                self.pipeline.logger.warning("%s", message)
                return message
            except OSError as error:
                message = f"Could not run PlantUML JAR {self.plantuml_jar}: {error}"
                self.pipeline.logger.warning("%s", message)
                return message

        details = "\n".join(part for part in (result.stdout.strip(), result.stderr.strip()) if part)
        if result.returncode:
            message = f"PlantUML exited with status {result.returncode}" + (f":\n{details}" if details else "")
            self.pipeline.logger.warning("PlantUML compilation failed\n%s", message)
            return message
        self.pipeline.logger.info("PlantUML compilation succeeded (%s)", self.plantuml_jar)
        return None

    def _score_diagram(self, sample, generated, reference, parser):
        self.pipeline.logger.info("Final PlantUML diagram\n%s", generated)
        self.pipeline.report_stage("Parsing PlantUML")
        trace = self.pipeline.debug_trace
        sample_label = Text(sample.name)
        if self.pipeline.partial_result:
            sample_label.append("\n[partial]", style="bold yellow")
        try:
            diagram = parser.parse(generated)
            self.pipeline.report_stage("Scoring graph")
            predicted = puml_to_digraph(diagram)
        except ValueError as error:
            if trace is not None and not trace.steps:
                trace.graph(nx.DiGraph(), generated)
            self.pipeline.logger.warning("PlantUML parse error: %s", error)
            sample_label.append("\n[parse error]", style="bold red")
            return None, sample_label, (0.0,) * len(METRICS)
        if trace is not None and not trace.steps:
            trace.graph(predicted, generated)
        nodes = score_nodes(predicted, reference, self.similarity, self.threshold)
        edges = score_edges(predicted, reference, self.similarity, self.threshold)
        semantic = semantic_scores(predicted, reference, self.similarity, self.semantic_threshold)
        return generated, sample_label, (
            nodes.precision, nodes.recall, nodes.f1, edges.precision, edges.recall, edges.f1, *semantic,
        )

    def run(self, *comparisons: "Runner") -> None:
        """Evaluate each sample with every selected pipeline in order."""
        runners = (self, *comparisons)
        sample_selection = self.dataset_dir.resolve(), self.limit
        if any((runner.dataset_dir.resolve(), runner.limit) != sample_selection for runner in comparisons):
            raise ValueError("Compared runners must use the same dataset and sample limit")
        samples = sorted(
            path for path in self.dataset_dir.iterdir()
            if path.suffix == ".txt" and path.is_file()
        )
        console = Console()
        console.print(f"Found {len(samples)} samples in {self.dataset_dir}", markup=False)
        if self.limit is not None and self.limit < len(samples):
            samples = samples[:self.limit]
            console.print(f"Running the first {len(samples)} samples in filename order")

        table = sample_table(runners[-1].pipeline_name if comparisons else None)
        parser = ActivityUmlParser()
        histories = [[] for _ in runners]
        with ExitStack() as stack:
            exports = [runner._start_run(samples, console, stack) for runner in runners]
            live = stack.enter_context(Live(table, console=console, auto_refresh=False))
            for index, sample in enumerate(samples, 1):
                sample_results = []
                for runner, export, history in zip(runners, exports, histories, strict=True):
                    name = runner.pipeline_name if comparisons else type(runner.pipeline).__name__
                    status = f"[{index}/{len(samples)}] {sample.name} ({name})"

                    def show_stage(stage: str) -> None:
                        live.update(Group(Text(f"{status}  {stage}", style="bold"), table), refresh=True)

                    label, row = runner._run_sample(sample, show_stage, parser, console, export)
                    history.append(row)
                    sample_results.append((name, label, row))

                _, _, reference_row = sample_results[-1]
                for position, (name, label, row) in enumerate(sample_results, 1):
                    is_reference = position == len(sample_results)
                    add_sample_row(
                        table, label, row,
                        pipeline_name=name if comparisons else None,
                        reference={} if is_reference else reference_row,
                        end_section=bool(comparisons) and is_reference and index < len(samples),
                    )
                live.update(table, refresh=True)
        if comparisons:
            print_comparison(console, [runner.pipeline_name for runner in runners], histories)
        else:
            print_summary(console, histories[0])

    def _start_run(self, samples, console, stack):
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        if self.debug_dir is not None:
            self.debug_dir.mkdir(parents=True, exist_ok=True)
        if self.results_dir is not None:
            results = RunResults(self.results_dir, {
                "dataset": self.dataset_dir.name, "pipeline": self.pipeline_name,
                "model": self.pipeline.config.model, "git_revision": self.git_revision,
                "max_repair_attempts": self.pipeline.config.max_repair_attempts,
                "plantuml_jar": str(self.plantuml_jar) if self.plantuml_jar else None,
                "similarity": self.similarity_mode,
                "embedding_model": self.embedding_model if self.similarity_mode == "embedding" else None,
                "primary_threshold": self.threshold, "semantic_threshold": self.semantic_threshold,
                "limit": self.limit,
            }, samples)
            console.print(f"Run ID: {results.metadata['run_id']} ({self.pipeline_name})", markup=False)
            return stack.enter_context(results)
        return None

    def _run_sample(self, sample, show_stage, parser, console, results):
        row = {"status": "failed"}
        label = Text(f"{sample.name}\n[failed]", style="bold red")
        generated = None
        if results is not None:
            results.update(sample.stem, status="running")
        with self._sample_context(sample, show_stage) as failure:
            self.pipeline.report_stage("Loading sample")
            description = sample.read_text(encoding="utf-8")
            trace = self.pipeline.debug_trace
            if trace is not None:
                trace.text = description
            reference = nx.read_graphml(sample.with_suffix(".graphml"))
            row.update(reference_nodes=len(reference), reference_edges=reference.number_of_edges())
            label, scores, status, generated = self._score_sample(
                sample, description, reference, parser, console, row
            )
            row.update(status=status, **dict(zip(METRICS, scores, strict=True)))
            self.pipeline.report_stage("Finished")
        if results is not None:
            filename = f"sample-{sample.stem}-{type(self.pipeline).__name__}"
            artifacts = results.archive(sample.stem, {
                "input": sample, "reference": sample.with_suffix(".graphml"),
                "log": self.log_dir / f"{filename}.log" if self.log_dir else None,
                "trace": self.debug_dir / f"{filename}-debug.json" if self.debug_dir else None,
            }, diagram=generated)
            export_row = dict.fromkeys(_MEASUREMENT_FIELDS)
            export_row.update(row)
            results.update(sample.stem, **export_row, **failure, **artifacts)
        return label, row
