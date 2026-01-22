"""
Systematic experimental dataset generation for Boolean networks.

This script implements a "Baseline + Controlled Variation" strategy to investigate
how data characteristics influence BNFinder2's reconstruction accuracy.

Experiments:
- Baseline: Balanced dataset for each network size and update mode
- Experiment A: Impact of sampling frequency (freq 1, 3, 5)
- Experiment B: Impact of network dynamics (transient-heavy vs attractor-heavy)
- Experiment C: Impact of data quantity (small vs large)
"""

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# Increase recursion limit for large networks (size 16 has 65536 states)
sys.setrecursionlimit(100000)

from project.dataset import Dataset, DatasetConfig, DatasetGenerator
from project.generator import GeneratedBooleanNetwork
from project.network import BooleanNetwork

# Type aliases for clarity
ExperimentType = Literal["baseline", "frequency", "dynamics", "quantity"]
DatasetTuple = tuple[str, int, Dataset]  # (exp_name, config_idx, dataset)


def estimate_avg_trajectory_length(
    generator: DatasetGenerator,
    config: DatasetConfig,
    pilot_trajectories: int = 5,
) -> float:
    """
    Estimate average trajectory length by running a small pilot dataset.

    This is used to calculate how many trajectories are needed to achieve
    a target total number of states.
    """
    pilot_config = config.model_copy(
        update={
            "num_trajectories": pilot_trajectories,
            "random_seed": (config.random_seed or 42)
            + 1000,  # Different seed for pilot
        }
    )
    pilot_dataset = generator.generate(pilot_config)
    stats = pilot_dataset.get_statistics()
    return stats["avg_trajectory_length"]


@dataclass
class NetworkSizeParams:
    """Parameters scaled for network size complexity."""

    max_steps: int
    min_steps: int
    num_trajectories_baseline: int
    num_trajectories_small: int
    num_trajectories_large: int


def get_size_params(network_size: int) -> NetworkSizeParams:
    """
    Get appropriate parameters based on network size.

    Larger networks have exponentially more states (2^n) and typically longer
    transient phases, requiring more steps and trajectories.
    """
    if network_size <= 7:  # Small: 32-128 states
        return NetworkSizeParams(
            max_steps=50,
            min_steps=5,
            num_trajectories_baseline=20,
            num_trajectories_small=5,
            num_trajectories_large=50,
        )
    elif network_size <= 12:  # Medium: 256-4096 states
        return NetworkSizeParams(
            max_steps=100,
            min_steps=10,
            num_trajectories_baseline=20,
            num_trajectories_small=5,
            num_trajectories_large=50,
        )
    else:  # Large: 8192-65536 states
        return NetworkSizeParams(
            max_steps=200,
            min_steps=20,
            num_trajectories_baseline=20,
            num_trajectories_small=5,
            num_trajectories_large=50,
        )


def create_baseline_config(
    params: NetworkSizeParams,
    mode: Literal["synchronous", "asynchronous"],
    seed: int = 42,
    *,
    min_steps_override: int | None = None,
    max_steps_override: int | None = None,
) -> DatasetConfig:
    """
    Create baseline configuration: balanced ratio, full resolution, moderate size.
    Serves as the control group for comparisons.
    """
    return DatasetConfig(
        num_trajectories=params.num_trajectories_baseline,
        max_steps=max_steps_override or params.max_steps,
        min_steps=min_steps_override or params.min_steps,
        mode=mode,
        sampling_frequency=1,
        target_attractor_ratio=0.5,
        initial_state_policy="transient",
        random_seed=seed,
    )


def create_frequency_configs(
    params: NetworkSizeParams,
    mode: Literal["synchronous", "asynchronous"],
    seed: int = 42,
    *,
    min_steps_override: int | None = None,
) -> list[DatasetConfig]:
    """
    Experiment A: Impact of sampling frequency.

    Lower resolution (skipping steps) may make inference harder as temporal
    dependencies become less clear. Uses same trajectory parameters as baseline.

    Returns configs for freq=1 (baseline), freq=3, and freq=5.
    """
    frequencies = [3, 5]
    configs = []

    for freq in frequencies:
        # Scale max_steps and min_steps by frequency to maintain similar
        # POST-SAMPLING trajectory lengths across all frequencies
        effective_max_steps = params.max_steps * freq
        base_min = min_steps_override or params.min_steps
        effective_min_steps = base_min * freq

        configs.append(
            DatasetConfig(
                num_trajectories=params.num_trajectories_baseline,
                max_steps=effective_max_steps,
                min_steps=effective_min_steps,
                mode=mode,
                sampling_frequency=freq,
                target_attractor_ratio=0.5,
                initial_state_policy="transient",
                random_seed=seed,
            )
        )

    return configs


def create_dynamics_configs(
    params: NetworkSizeParams,
    mode: Literal["synchronous", "asynchronous"],
    seed: int = 42,
    *,
    min_steps_override_transient: int | None = None,
    min_steps_override_attractor: int | None = None,
    generator: DatasetGenerator | None = None,
    target_total_states: int | None = None,
) -> list[DatasetConfig]:
    """
    Experiment B: Impact of network dynamics (transient vs attractor content).

    Hypothesis: Transients contain more causal information about state transitions
    than attractors (which are essentially repetitive loops).

    If generator and target_total_states are provided, uses a two-pass approach
    to adjust num_trajectories so that total states matches the target (baseline).

    Returns:
    - Transient-Heavy: Low attractor ratio (~20%), stop early to capture transients
    - Attractor-Heavy: High attractor ratio (~80%), run longer to accumulate attractor data
    """
    transient_config = DatasetConfig(
        num_trajectories=params.num_trajectories_baseline,
        max_steps=params.max_steps,
        min_steps=min_steps_override_transient or params.min_steps,
        mode=mode,
        sampling_frequency=1,
        target_attractor_ratio=0.2,
        initial_state_policy="transient",
        random_seed=seed,
    )
    attractor_config = DatasetConfig(
        num_trajectories=params.num_trajectories_baseline,
        max_steps=params.max_steps * 2,
        min_steps=min_steps_override_attractor or params.min_steps,
        mode=mode,
        sampling_frequency=1,
        target_attractor_ratio=0.8,
        initial_state_policy="transient",
        random_seed=seed,
    )

    # Two-pass approach: estimate avg trajectory length, then adjust num_trajectories
    # to match baseline total states for fair comparison across experiments
    if generator is not None and target_total_states is not None:
        transient_avg_len = estimate_avg_trajectory_length(generator, transient_config)
        attractor_avg_len = estimate_avg_trajectory_length(generator, attractor_config)

        transient_num_traj = max(1, round(target_total_states / transient_avg_len))
        attractor_num_traj = max(1, round(target_total_states / attractor_avg_len))

        transient_config = transient_config.model_copy(
            update={"num_trajectories": transient_num_traj}
        )
        attractor_config = attractor_config.model_copy(
            update={"num_trajectories": attractor_num_traj}
        )

    return [transient_config, attractor_config]


def create_quantity_configs(
    params: NetworkSizeParams,
    mode: Literal["synchronous", "asynchronous"],
    seed: int = 42,
    *,
    min_steps_override_small: int | None = None,
    min_steps_override_large: int | None = None,
    max_steps_override_small: int | None = None,
    max_steps_override_large: int | None = None,
) -> list[DatasetConfig]:
    """
    Experiment C: Impact of data quantity.

    Hypothesis: More data yields better accuracy, but with diminishing returns.

    Returns:
    - Data-Poor: Few short trajectories
    - Data-Rich: Many longer trajectories
    """
    return [
        DatasetConfig(
            num_trajectories=params.num_trajectories_small,
            max_steps=max_steps_override_small or params.max_steps // 2,
            min_steps=min_steps_override_small or max(1, params.min_steps // 2),
            mode=mode,
            sampling_frequency=1,
            target_attractor_ratio=0.5,
            initial_state_policy="transient",
            random_seed=seed,
        ),
        DatasetConfig(
            num_trajectories=params.num_trajectories_large,
            max_steps=max_steps_override_large or params.max_steps * 2,
            min_steps=min_steps_override_large or params.min_steps,
            mode=mode,
            sampling_frequency=1,
            target_attractor_ratio=0.5,
            initial_state_policy="transient",
            random_seed=seed,
        ),
    ]


@dataclass
class SyncModeOverrides:
    """Synchronous mode parameter overrides."""

    min_baseline: int
    min_small: int
    min_transient: int


def get_sync_mode_overrides() -> SyncModeOverrides:
    """
    Get synchronous mode min_steps overrides.

    Synchronous networks have short transients, requiring lower min_steps
    to prevent ratio overshoot when stopping at target_attractor_ratio.
    """
    return SyncModeOverrides(
        min_baseline=3,
        min_small=3,
        min_transient=2,
    )


def get_all_experiment_configs(
    network_size: int,
    mode: Literal["synchronous", "asynchronous"],
    seed: int = 42,
    *,
    generator: DatasetGenerator | None = None,
    baseline_total_states: int | None = None,
) -> dict[str, list[DatasetConfig]]:
    """
    Get all experiment configurations for a given network size and mode.

    If generator and baseline_total_states are provided, the dynamics experiments
    will have their trajectory counts adjusted to match the baseline total states.

    Returns a dict mapping experiment names to their configs for easy tracking.
    """
    params = get_size_params(network_size)
    sync_overrides = get_sync_mode_overrides() if mode == "synchronous" else None

    return {
        "baseline": [
            create_baseline_config(
                params,
                mode,
                seed,
                min_steps_override=(
                    sync_overrides.min_baseline if sync_overrides else None
                ),
            )
        ],
        "frequency": create_frequency_configs(
            params,
            mode,
            seed,
            min_steps_override=sync_overrides.min_baseline if sync_overrides else None,
        ),
        "dynamics": create_dynamics_configs(
            params,
            mode,
            seed,
            min_steps_override_transient=(
                sync_overrides.min_transient if sync_overrides else None
            ),
            min_steps_override_attractor=(
                sync_overrides.min_baseline if sync_overrides else None
            ),
            generator=generator,
            target_total_states=baseline_total_states,
        ),
        "quantity": create_quantity_configs(
            params,
            mode,
            seed,
            min_steps_override_small=(
                sync_overrides.min_small if sync_overrides else None
            ),
            min_steps_override_large=(
                sync_overrides.min_baseline if sync_overrides else None
            ),
            max_steps_override_small=params.max_steps if not sync_overrides else None,
        ),
    }


def load_and_analyze_network(
    network_id: int,
) -> tuple[GeneratedBooleanNetwork, BooleanNetwork]:
    """Load network from JSON and print analysis."""
    network_path = f"networks/random_{network_id}.json"

    if not os.path.exists(network_path):
        raise FileNotFoundError(
            f"Network file not found: {network_path}\n"
            "Please run: python -m project.generator"
        )

    print(f"\n{'=' * 60}")
    print(f"Loading network from {network_path}...")

    with open(network_path, "r") as f:
        gen_network = GeneratedBooleanNetwork.model_validate_json(f.read())

    network = gen_network.to_boolean_network()

    total_states = 2**network.size
    sync_attractor_states = network.get_synchronous_attractor_states()
    async_attractor_states = network.get_asynchronous_attractor_states()
    sync_transient_count = total_states - len(sync_attractor_states)
    async_transient_count = total_states - len(async_attractor_states)

    print(
        f"Network size: {network.size} nodes ({total_states} total states), "
        f"sync all-attractor: {network.is_attractor_only('synchronous')}, "
        f"async all-attractor: {network.is_attractor_only('asynchronous')}"
    )
    print(
        f"  Sync: {sync_transient_count} transient states, "
        f"{len(sync_attractor_states)} attractor states"
    )
    print(
        f"  Async: {async_transient_count} transient states, "
        f"{len(async_attractor_states)} attractor states"
    )

    return gen_network, network


def _prepare_output_directory(output_dir: str) -> None:
    """Prepare output directory by removing existing and creating fresh."""
    output_dir_path = Path(output_dir)
    if output_dir_path.exists() and output_dir_path.is_dir():
        shutil.rmtree(output_dir_path)
    output_dir_path.mkdir(parents=True)


def _generate_all_datasets(
    network_id: int,
    network: BooleanNetwork,
    generator: DatasetGenerator,
    modes: list[Literal["synchronous", "asynchronous"]],
    output_dir: str,
) -> list[DatasetTuple]:
    """Generate all experimental datasets for the given network and modes."""
    all_datasets: list[DatasetTuple] = []
    dataset_idx = 0

    for mode in modes:
        print(f"\nGenerating {mode} datasets...")

        baseline_experiments = get_all_experiment_configs(network.size, mode)
        baseline_config = baseline_experiments["baseline"][0]
        baseline_dataset = generator.generate(baseline_config)
        baseline_stats = baseline_dataset.get_statistics()
        baseline_total_states = baseline_stats["total_states"]

        experiments = get_all_experiment_configs(
            network.size,
            mode,
            generator=generator,
            baseline_total_states=baseline_total_states,
        )

        for exp_name, configs in experiments.items():
            for config_idx, config in enumerate(configs):
                try:
                    dataset = (
                        baseline_dataset
                        if exp_name == "baseline" and config_idx == 0
                        else generator.generate(config)
                    )

                    suffix = _get_config_suffix(exp_name, config_idx, config)
                    filename = f"dataset_{dataset_idx}_{mode}_{exp_name}_{suffix}.txt"
                    filepath = os.path.join(output_dir, filename)

                    dataset.to_bnfinder2_format(filepath)

                    config_path = filepath.replace(".txt", "_config.json")
                    with open(config_path, "w") as f:
                        f.write(config.model_dump_json(indent=2))

                    all_datasets.append((exp_name, config_idx, dataset))
                    dataset_idx += 1

                except ValueError as e:
                    print(f"  Skipping {exp_name}[{config_idx}] ({mode}): {e}")
                    continue

    return all_datasets


def print_dataset_statistics(all_datasets: list[DatasetTuple]) -> None:
    """Print statistics for all generated datasets."""
    print(f"\n{'=' * 60}")
    print("Dataset Statistics")
    print(f"{'=' * 60}")

    for exp_name, config_idx, dataset in all_datasets:
        stats = dataset.get_statistics()
        suffix = _get_config_suffix(exp_name, config_idx, dataset.config)
        print(f"\n{exp_name}_{suffix} ({dataset.config.mode}):")
        print(f"  Trajectories: {stats['num_trajectories']}")
        print(f"  Total states: {stats['total_states']}")
        print(
            f"  Transient/Attractor: {stats['transient_states']}/{stats['attractor_states']}"
        )
        print(f"  Attractor ratio: {stats['attractor_ratio']:.2%}")
        print(f"  Avg trajectory length: {stats['avg_trajectory_length']:.1f}")


def process_network(
    network_id: int,
    modes: list[Literal["synchronous", "asynchronous"]] | None = None,
) -> None:
    """Process a single network with all experimental configurations."""
    try:
        gen_network, network = load_and_analyze_network(network_id)
    except FileNotFoundError as e:
        print(str(e))
        return

    generator = DatasetGenerator(network)
    modes = modes or ["synchronous", "asynchronous"]

    output_dir = f"datasets/network_{network_id}_experiment"
    _prepare_output_directory(output_dir)

    all_datasets = _generate_all_datasets(
        network_id=network_id,
        network=network,
        generator=generator,
        modes=modes,
        output_dir=output_dir,
    )

    print_dataset_statistics(all_datasets)

    print(f"\n{'=' * 60}")
    print(f"Generated {len(all_datasets)} datasets for network {network_id}")
    print(f"Output directory: {output_dir}")


def _get_config_suffix(exp_name: str, config_idx: int, config: DatasetConfig) -> str:
    """Generate a descriptive suffix for the config."""
    if exp_name == "baseline":
        return "balanced"
    elif exp_name == "frequency":
        return f"freq{config.sampling_frequency}"
    elif exp_name == "dynamics":
        return "transient" if config_idx == 0 else "attractor"
    elif exp_name == "quantity":
        return "small" if config_idx == 0 else "large"
    return f"v{config_idx}"


def main():
    """
    Generate experimental datasets for networks 5-16.

    For comprehensive analysis, run all experiments on medium networks (10).
    For scaling analysis, run baseline + quantity on small (5) and large (16).
    """
    # Full analysis on representative networks
    for network_id in [5, 10, 16]:
        process_network(network_id, modes=["synchronous", "asynchronous"])


if __name__ == "__main__":
    main()
