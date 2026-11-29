"""运行 D 分库与 C 证据选择的四组文档级对照。"""

import argparse
import copy
import os
from pathlib import Path

from mode_eci.data import Corpus
from mode_eci.evaluation import bootstrap
from mode_eci.io import claim_run, code_fingerprint, load_config, read_json, read_jsonl, write_json
from mode_eci.pipeline import Experiment

VARIANTS = {
    "baseline": ("connective", "window"),
    "routing": ("repeated_mention", "window"),
    "context": ("connective", "evidence"),
    "both": ("repeated_mention", "evidence"),
}
FUSIONS = (("D", "D", None), ("C", "C", None), ("equal", "equal", None), ("G3", "learned", "G3"))


def summarize(report):
    overall = report["overall"]
    long_distance = report.get("distance_4", {})
    return {
        "pairs": overall["n"],
        "existence_f1": overall["existence"]["f1"],
        "existence_ap": overall["existence_average_precision"],
        "direction_f1": overall.get("direction", {}).get("f1"),
        "distance_4_pairs": long_distance.get("n", 0),
        "distance_4_existence_recall": long_distance.get("existence", {}).get("recall"),
        "distance_4_direction_recall": long_distance.get("direction", {}).get("recall"),
        "c_context": report["input_diagnostics"].get("c_context"),
    }


def run_variant(config, fold, split):
    experiment = Experiment(config, fold)
    if split == "dev":
        experiment.generate_oof()
        experiment.train_experts("final")
        experiment.train_gate("G3")
    metrics, predictions = {}, {}
    for name, fusion, objective in FUSIONS:
        directory, report = experiment.predict(split, fusion, objective)
        path = directory / "predictions.jsonl"
        metrics[name] = {**summarize(report), "predictions": str(path)}
        # Bootstrap 只需要已对齐的预测标签与任务定义。
        predictions[name] = [{key: row[key] for key in ("pair_id", "label", "status", "task", "label_names")}
                             for row in read_jsonl(path)]
    return metrics, predictions


def compare(base, fold, split, output):
    if not set(("D1", "D2", "D3", "D4", "C")) <= set(base["branches"]):
        raise ValueError("Comparison requires D1–D4 and C")
    output = Path(output)
    if split == "test" and not (output / "dev.json").is_file():
        raise ValueError("Complete the matched development comparison before test evaluation")
    task = base.get("task", "direction")
    identity = claim_run(output, {"config": base, "fold": str(fold), "code": code_fingerprint()})
    if split == "test" and read_json(output / "dev.json")["fingerprint"] != identity["fingerprint"]:
        raise ValueError("Development results belong to a different comparison")
    pairs = Corpus(base["data_dir"]).split(fold, split)
    metrics, predictions = {}, {}
    for name, (partition, context) in VARIANTS.items():
        config = copy.deepcopy(base)
        config["experiment_id"] += f"_d_c_{name}"
        config["rules"]["partition"] = partition
        config["input"]["c_context"] = context
        results, predictions[name] = run_variant(config, fold, split)
        metrics[name] = {"experiment_id": config["experiment_id"], "partition": partition, "c_context": context,
                         "results": results}

    tasks = ("existence", "direction") if task == "direction" else ("existence",)
    contrasts = [("baseline", name) for name in VARIANTS if name != "baseline"]
    contrasts += [("routing", "both"), ("context", "both")]
    comparisons = {}
    for first, second in contrasts:
        fusions = {}
        for name, _, _ in FUSIONS:
            scores = {}
            for metric in tasks:
                result = bootstrap(pairs, predictions[first][name], predictions[second][name], seed=base["seed"], metric=metric)
                before, after = [metrics[arm]["results"][name][f"{metric}_f1"] for arm in (first, second)]
                result["f1_delta"] = after - before if before is not None and after is not None else None
                scores[metric] = result
            fusions[name] = scores
        comparisons[f"{second}_vs_{first}"] = fusions
    report = {"fingerprint": identity["fingerprint"], "task": task, "test_only": base["test_only"],
              "seed": base["seed"], "fold": str(fold), "split": split, "variants": metrics, "paired_bootstrap": comparisons}
    path = output / f"{split}.json"
    write_json(path, report)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--fold", default="0")
    parser.add_argument("--stage", choices=("development", "test"), default="development")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    split = "dev" if args.stage == "development" else "test"
    print(compare(config, args.fold, split, args.output))


if __name__ == "__main__":
    main()
