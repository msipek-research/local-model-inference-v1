"""Persist one independently inspectable snapshot per evaluation run."""

import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import sleep
from uuid import uuid4


_SNAPSHOT_REPLACE_ATTEMPTS = 5
_SNAPSHOT_RETRY_DELAY_SECONDS = 0.02
METRICS = (
    "node_precision", "node_recall", "node_f1", "edge_precision", "edge_recall", "edge_f1",
    "semantic_correctness", "semantic_completeness",
)


def _now():
    return datetime.now(timezone.utc).isoformat()


def revision(project_dir: Path) -> str | None:
    """Read the repository revision if Git is available."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=project_dir, text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _fingerprint(paths):
    digest = sha256()
    try:
        for path in paths:
            data = path.read_text(encoding="utf-8").encode("utf-8")
            digest.update(len(data).to_bytes(8, "big"))
            digest.update(data)
    except (OSError, UnicodeError):
        return None
    return digest.hexdigest()


class RunResults:
    """Keep the per-sample rows, metadata, and artifacts for one run."""

    def __init__(self, directory, metadata, samples):
        run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
        self.folder = directory / run_id
        self.folder.mkdir(parents=True)
        self.rows = {
            sample.stem: {
                "sample_id": sample.stem, "status": "pending",
                "input_hash": _fingerprint((sample, sample.with_suffix(".graphml"))),
            }
            for sample in samples
        }
        source = Path(__file__).resolve().parent
        self.metadata = {
            **metadata, "run_id": run_id, "started_at": _now(), "status": "running",
            "scorer_hash": _fingerprint(sorted((source / "scoring").glob("*.py")) + [
                source / "puml" / "activity_parser.py", source / "puml" / "puml_to_diagraph.py",
            ]),
            "pipeline_hash": _fingerprint(sorted((source / "pipeline").rglob("*.py"))
                                          + sorted((source / "pipeline" / "prompts").glob("*.txt"))),
        }

    def _save(self):
        path = self.folder / "result.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps({"run": self.metadata, "samples": list(self.rows.values())}, ensure_ascii=False),
            encoding="utf-8",
        )
        for attempt in range(1, _SNAPSHOT_REPLACE_ATTEMPTS + 1):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt == _SNAPSHOT_REPLACE_ATTEMPTS:
                    raise
                sleep(_SNAPSHOT_RETRY_DELAY_SECONDS)

    def __enter__(self):
        self._save()
        return self

    def __exit__(self, error_type, error, traceback):
        self.metadata.update(status="finished" if error_type is None else "interrupted", finished_at=_now())
        self._save()

    def update(self, sample_id, **values):
        """Merge changes into one sample row and publish the updated snapshot."""
        self.rows[sample_id].update(values)
        self._save()

    def archive(self, sample_id, sources, *, diagram=None):
        """Save available artifacts and return paths relative to the run's artifact directory."""
        artifacts = {}
        root = self.folder / "artifacts"
        folder = root / sample_id
        if diagram is not None:
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{sample_id}.puml"
            path.write_text(diagram, encoding="utf-8")
            artifacts["diagram_path"] = path.relative_to(root).as_posix()
        for role, source in sources.items():
            if source is not None and source.is_file():
                folder.mkdir(parents=True, exist_ok=True)
                target = folder / source.name
                shutil.copyfile(source, target)
                artifacts[f"{role}_path"] = target.relative_to(root).as_posix()
        return artifacts
