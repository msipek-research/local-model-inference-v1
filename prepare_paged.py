"""Build the runner's PAGED datasets from the original split JSON files."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import networkx as nx


DATASETS = Path(__file__).resolve().parent / "datasets"
DEV_SEED = 2026
DEV_SIZE = 50
EVAL_SIZE = 200
STEP_TYPES = {"StartNode": "start", "EndNode": "stop", "Activity": "action"}
GATEWAY_TYPES = {"XOR": ("merge", "decision"), "OR": ("merge", "decision"), "AND": ("join", "fork")}


def description_key(text):
    return " ".join(text.replace("<SEP>", " ").split())


def reference_graph(record):
    """Project PAGED steps and SequenceFlow onto the scoring graph schema."""
    graph = nx.DiGraph()
    steps = {node["resourceId"]: node for node in record["step_nodes"]}
    if len(steps) != len(record["step_nodes"]):
        raise ValueError(f"Duplicate step ID in PAGED record {record['file_index']}")
    graph.add_nodes_from(sorted(steps))
    guards = defaultdict(set)
    for flow in record["SequenceFlow"]:
        source, target = flow["src"], flow["tgt"]
        if source not in steps or target not in steps:
            raise ValueError(f"Unknown SequenceFlow endpoint in PAGED record {record['file_index']}")
        label = " ".join(flow["condition"].split())
        guards[source, target].add(label)
    graph.add_edges_from(sorted(guards))

    kinds = {}
    split_nodes = {}
    for node_id in graph:
        step = steps[node_id]
        source_type = step["type"]
        if source_type in STEP_TYPES:
            kinds[node_id] = STEP_TYPES[source_type]
            continue
        join, fork = GATEWAY_TYPES[source_type]
        incoming, outgoing = graph.in_degree(node_id), graph.out_degree(node_id)
        if incoming > 1 and outgoing > 1:
            split_nodes[node_id] = f"{node_id}:split"
            kinds[node_id] = join
            kinds[split_nodes[node_id]] = fork
        else:
            kinds[node_id] = join if incoming > 1 and outgoing <= 1 else fork

    converted = nx.DiGraph()
    for node_id in graph:
        step = steps[node_id]
        converted.add_node(node_id, type=kinds[node_id], paged_type=step["type"])
        labeled_id = split_nodes.get(node_id, node_id)
        if labeled_id != node_id:
            converted.add_node(labeled_id, type=kinds[labeled_id], paged_type=step["type"])
            converted.add_edge(node_id, labeled_id)
        if kinds[labeled_id] in {"action", "decision"}:
            label = " ".join(step["NodeText"].split()).removesuffix(";;").rstrip()
            if label:
                converted.nodes[labeled_id]["label"] = label
    for (source, target), labels in sorted(guards.items()):
        label = " | ".join(sorted(labels - {""}))
        attrs = {"label": label} if label else {}
        converted.add_edge(split_nodes.get(source, source), target, **attrs)
    return converted


def ladex_sample(train, descriptions):
    """Resolve LADEX stems by description and increasing PAGED train order."""
    by_description = defaultdict(list)
    for index, record in enumerate(train):
        by_description[description_key(record["paragraph"])].append(index)
    files = sorted(descriptions.glob("*_PD.txt"), key=lambda path: int(path.stem.removesuffix("_PD")))
    if len(files) != EVAL_SIZE:
        raise ValueError(f"Expected {EVAL_SIZE} LADEX descriptions, got {len(files)}")
    candidates = [
        by_description[description_key(path.read_text(encoding="utf-8-sig"))] for path in files
    ]

    # A unique ordered alignment has the same earliest and latest possible matches.
    earliest = []
    previous = -1
    for path, matches in zip(files, candidates, strict=True):
        position = next((index for index in matches if index > previous), None)
        if position is None:
            raise ValueError(f"No order-preserving PAGED match for {path.name}")
        earliest.append(position)
        previous = position
    following = len(train)
    for path, matches, position in zip(reversed(files), reversed(candidates), reversed(earliest), strict=True):
        latest = next(index for index in reversed(matches) if index < following)
        if latest != position:
            raise ValueError(f"Ambiguous PAGED match for {path.name}")
        following = latest

    return {
        path.stem.removesuffix("_PD"): train[index]["file_index"]
        for path, index in zip(files, earliest, strict=True)
    }


def dev_sample(dev, eval_descriptions):
    candidates = sorted(
        record["file_index"]
        for record in dev
        if description_key(record["paragraph"]) not in eval_descriptions
        and sum(step["type"] == "StartNode" for step in record["step_nodes"]) <= 1
    )
    return {str(index): index for index in sorted(random.Random(DEV_SEED).sample(candidates, DEV_SIZE))}


def prepare(paged_dir, output, ladex_descriptions=None, *, refresh_dev=False):
    splits = {
        split: json.loads((paged_dir / f"{split}.json").read_text(encoding="utf-8-sig"))
        for split in ("train", "dev")
    }
    by_id = {split: {record["file_index"]: record for record in records} for split, records in splits.items()}
    manifests = {}
    if ladex_descriptions is not None:
        manifests["paged_eval"] = {"split": "train", "samples": ladex_sample(splits["train"], ladex_descriptions)}
    for name in ("paged_eval", "paged_dev"):
        manifest_path = DATASETS / name / "manifest.json"
        if manifest_path.is_file():
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            if name in manifests and saved != manifests[name]:
                raise ValueError(f"Source selection disagrees with {manifest_path}")
            manifests[name] = saved
        elif name == "paged_eval" and name not in manifests:
            raise ValueError("Provide --ladex-descriptions to build the missing evaluation manifest")

    evaluation = manifests["paged_eval"]
    eval_ids = set(evaluation["samples"].values())
    if evaluation["split"] != "train" or len(eval_ids) != len(evaluation["samples"]) or len(eval_ids) != EVAL_SIZE:
        raise ValueError(f"Expected {EVAL_SIZE} distinct train records in the evaluation manifest")
    eval_descriptions = {description_key(by_id["train"][index]["paragraph"]) for index in eval_ids}
    expected_dev = {
        "split": "dev", "seed": DEV_SEED, "samples": dev_sample(splits["dev"], eval_descriptions),
    }
    if not refresh_dev and manifests.setdefault("paged_dev", expected_dev) != expected_dev:
        raise ValueError("Seeded selection from this PAGED checkout disagrees with the frozen DEV manifest")
    manifests["paged_dev"] = expected_dev
    if eval_ids.intersection(expected_dev["samples"].values()):
        raise ValueError("Evaluation and development manifests contain overlapping PAGED IDs")

    for name, manifest in manifests.items():
        folder = output / name
        folder.mkdir(parents=True, exist_ok=True)
        manifest_path = folder / "manifest.json"
        previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        for stem, index in manifest["samples"].items():
            if not stem.isdecimal():
                raise ValueError(f"Invalid sample stem: {stem!r}")
            record = by_id[manifest["split"]][index]
            description = record["paragraph"].replace(" <SEP> ", "\n\n").replace("<SEP>", "\n\n")
            (folder / f"{stem}.txt").write_text(description.rstrip() + "\n", encoding="utf-8", newline="\n")
            nx.write_graphml(reference_graph(record), folder / f"{stem}.graphml")
        for stem in previous.get("samples", {}).keys() - manifest["samples"].keys():
            if stem.isdecimal():
                for suffix in (".txt", ".graphml"):
                    (folder / f"{stem}{suffix}").unlink(missing_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"Wrote {len(manifest['samples'])} samples to {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paged_dir", type=Path, help="PAGED dataset/procedural_graph_extraction directory")
    parser.add_argument("--ladex-descriptions", type=Path, help="Audit selection against LADEX Process_Description files")
    parser.add_argument("--output", type=Path, default=DATASETS, help="Directory for generated datasets")
    parser.add_argument("--refresh-dev", action="store_true", help="Replace the frozen DEV draw after an eligibility change")
    args = parser.parse_args()
    prepare(args.paged_dir, args.output, args.ladex_descriptions, refresh_dev=args.refresh_dev)
