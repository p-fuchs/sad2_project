"""
Batch evaluation script for comparing BNFinder2 results against ground truth networks.

This script:
1. Iterates over all experiments in bnf_results/
2. Loads corresponding ground truth networks from networks/
3. Computes SHD and KL divergence for each (dataset, scoring_function) pair
4. Outputs a summary table
"""

from pathlib import Path
from typing import Dict, List

import pandas as pd

from project.evaluation import BNFResult, NetworkEvaluator
from project.generator import GeneratedBooleanNetwork


def evaluate_single_result(network_path: str, bnf_result_path: str) -> Dict[str, float]:
    """
    Evaluate a single BNFinder result against ground truth.

    Args:
        network_path: Path to ground truth network JSON
        bnf_result_path: Path to BNFinder result Python file

    Returns:
        Dictionary with evaluation metrics
    """
    with open(network_path, "r") as f:
        ground_truth = GeneratedBooleanNetwork.model_validate_json(f.read())

    inferred = BNFResult.from_file(bnf_result_path)

    evaluator = NetworkEvaluator(ground_truth, inferred)
    return evaluator.evaluate()


def parse_result_filename(filename: str) -> Dict[str, str]:
    """
    Parse BNFinder result filename to extract metadata.

    Example: "dataset_0_synchronous_baseline_balanced_BDE.py"
    Returns: {"dataset_id": "0", "mode": "synchronous", "experiment": "baseline_balanced",
            "scoring": "BDE"}
    """
    parts = filename.replace(".py", "").split("_")
    return {
        "dataset_id": parts[1],
        "mode": parts[2],
        "experiment": "_".join(parts[3:5]),
        "scoring": parts[5],
    }


def main():
    """Run evaluation on all experiments."""
    bnf_results_dir = Path("bnf_results")
    networks_dir = Path("networks")

    if not bnf_results_dir.exists():
        print(f"Error: {bnf_results_dir} directory not found")
        return

    results: List[Dict] = []

    for experiment_dir in sorted(bnf_results_dir.iterdir()):
        if not experiment_dir.is_dir():
            continue

        # Extract network ID from directory name (e.g., "network_10_experiment" -> 10)
        dir_name = experiment_dir.name
        if not dir_name.startswith("network_") or not dir_name.endswith("_experiment"):
            continue

        network_id = dir_name.replace("network_", "").replace("_experiment", "")
        network_path = networks_dir / f"random_{network_id}.json"

        if not network_path.exists():
            print(f"Warning: Ground truth network not found: {network_path}")
            continue

        print(f"\nEvaluating {dir_name}...")

        for result_file in sorted(experiment_dir.glob("*.py")):
            metadata = parse_result_filename(result_file.name)

            try:
                metrics = evaluate_single_result(str(network_path), str(result_file))

                result_entry = {
                    "network_id": network_id,
                    "dataset_id": metadata["dataset_id"],
                    "mode": metadata["mode"],
                    "experiment": metadata["experiment"],
                    "scoring_function": metadata["scoring"],
                    "shd": metrics["structural_hamming_distance"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                    "kl_divergence": metrics["kl_divergence"],
                }

                results.append(result_entry)
                print(
                    f"  {result_file.name}: SHD={metrics['structural_hamming_distance']}, "
                    f"P={metrics['precision']:.3f}, R={metrics['recall']:.3f}, "
                    f"F1={metrics['f1']:.3f}, KL={metrics['kl_divergence']:.4f}"
                )

            except Exception as e:
                print(f"  Error evaluating {result_file.name}: {e}")
                continue

    if results:
        print("\n" + "=" * 100)
        print("EVALUATION SUMMARY")
        print("=" * 100)
        print(
            f"{'Network':<8} {'Dataset':<8} {'Mode':<12} {'Experiment':<20} "
            f"{'Scoring':<8} {'SHD':<6} {'Prec':<6} {'Rec':<6} {'F1':<6} {'KL Div':<10}"
        )
        print("-" * 100)

        for r in results:
            print(
                f"{r['network_id']:<8} {r['dataset_id']:<8} {r['mode']:<12} "
                f"{r['experiment']:<20} "
                f"{r['scoring_function']:<8} {r['shd']:<6} "
                f"{r['precision']:<6.3f} {r['recall']:<6.3f} {r['f1']:<6.3f} "
                f"{r['kl_divergence']:<10.4f}"
            )

        csv_path = "results/evaluation_results.csv"
        df = pd.DataFrame(results)
        df.to_csv(csv_path, index=False, float_format="%.6f")

        print("\n" + "=" * 100)
        print(f"Results saved to: {csv_path}")
        print(f"Total evaluations: {len(results)}")

        print(f"\nAverage SHD: {df['shd'].mean():.2f}")
        print(
            f"Average Precision/Recall/F1: "
            f"{df['precision'].mean():.3f}/{df['recall'].mean():.3f}/{df['f1'].mean():.3f}"
        )
        print(f"Average KL Divergence: {df['kl_divergence'].mean():.4f}")

        print("\nStatistics by Scoring Function:")
        grouped = df.groupby("scoring_function")[
            ["shd", "precision", "recall", "f1", "kl_divergence"]
        ].agg(["mean", "count"])

        for scoring in sorted(grouped.index):
            stats = grouped.loc[scoring]
            print(
                f"  {scoring}: SHD={stats['shd']['mean']:.2f}, "
                f"P/R/F1={stats['precision']['mean']:.3f}/"
                f"{stats['recall']['mean']:.3f}/{stats['f1']['mean']:.3f}, "
                f"KL={stats['kl_divergence']['mean']:.4f} "
                f"(n={int(stats['shd']['count'])})"
            )

    else:
        print("\nNo results found to evaluate.")


if __name__ == "__main__":
    main()
