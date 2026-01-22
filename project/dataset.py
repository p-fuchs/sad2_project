import os
import random
from typing import List, Literal, Optional, Set

from pydantic import BaseModel, Field

from project.network import BooleanNetwork, StateVector
from project.trajectory import Trajectory, TrajectorySimulator


class DatasetConfig(BaseModel):
    """Configuration for dataset generation."""

    num_trajectories: int = Field(
        gt=0, description="Number of trajectories to generate"
    )
    max_steps: int = Field(gt=0, description="Maximum steps per trajectory")
    min_steps: int = Field(
        default=1,
        gt=0,
        description="Minimum steps per trajectory before stopping on ratio",
    )
    mode: Literal["synchronous", "asynchronous"] = "synchronous"

    sampling_frequency: int = Field(
        default=1, gt=0, description="Sample every Nth state"
    )

    target_attractor_ratio: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Target ratio of attractor states (0-1). None = no preference",
    )

    random_initial_states: bool = Field(
        default=True,
        description="If True, use random initial states. If False, must provide initial_states",
    )
    initial_state_policy: Literal["any", "transient", "attractor"] = Field(
        default="any",
        description="Policy for sampling initial states when random_initial_states is True.",
    )
    initial_states: Optional[List[StateVector]] = None

    random_seed: Optional[int] = None


class Dataset(BaseModel):
    """Container for multiple trajectories forming a dataset."""

    trajectories: List[Trajectory]
    network_size: int
    config: DatasetConfig

    def get_statistics(self) -> dict:
        """Calculate dataset statistics."""
        total_states = sum(len(traj.states) for traj in self.trajectories)
        total_transient = sum(traj.transient_length for traj in self.trajectories)
        total_attractor = total_states - total_transient

        return {
            "num_trajectories": len(self.trajectories),
            "total_states": total_states,
            "transient_states": total_transient,
            "attractor_states": total_attractor,
            "attractor_ratio": (
                total_attractor / total_states if total_states > 0 else 0
            ),
            "avg_trajectory_length": (
                total_states / len(self.trajectories) if self.trajectories else 0
            ),
        }

    def to_bnfinder2_format(
        self,
        filepath: str,
    ) -> None:
        """
        Export dataset to BNFinder2 format.

        Args:
            filepath: Output file path
        """

        config = ""

        for i in range(self.network_size):
            config += f"#discrete V{i} 0 1\n"

        experiments_config = "experiments"
        nodes_observed_values: list[list[int]] = [[] for _ in range(self.network_size)]

        for trajectory_idx, trajectory in enumerate(self.trajectories):
            for step_idx, trajectory_step in enumerate(trajectory.states):
                experiments_config += f" T{trajectory_idx}:{step_idx}"

                for state_idx, state_value in enumerate(trajectory_step):
                    nodes_observed_values[state_idx].append(int(state_value))

        trajectories = ""
        for node_idx, node_values in enumerate(nodes_observed_values):
            trajectories += f"V{node_idx}"
            for value in node_values:
                trajectories += f" {value}"

            trajectories += "\n"

        file_content = f"{config}\n{experiments_config}\n{trajectories}"
        with open(filepath, "w") as f:
            f.write(file_content)

    def sample(self, frequency: int) -> "Dataset":
        """Create a new dataset by sampling all trajectories."""
        sampled_trajectories = [traj.sample(frequency) for traj in self.trajectories]
        return Dataset(
            trajectories=sampled_trajectories,
            network_size=self.network_size,
            config=self.config,
        )


class DatasetGenerator:
    """Generate datasets from Boolean networks."""

    def __init__(self, network: BooleanNetwork):
        self.network = network
        self.simulator = TrajectorySimulator(network)

    def generate(self, config: DatasetConfig) -> Dataset:
        """
        Generate a dataset according to configuration.
        """
        if config.random_seed is not None:
            random.seed(config.random_seed)

        if config.max_steps < config.min_steps:
            raise ValueError("max_steps must be >= min_steps")

        if config.mode == "synchronous":
            attractor_states = self.network.get_synchronous_attractor_states()
        else:
            attractor_states = self.network.get_asynchronous_attractor_states()

        candidates: Optional[List[StateVector]] = None
        if config.initial_state_policy != "any":
            if config.initial_state_policy == "transient":
                candidates = [
                    state
                    for state in self.network.get_all_possible_states()
                    if state not in attractor_states
                ]
            else:  # "attractor"
                candidates = list(attractor_states)

            if not candidates:
                raise ValueError(
                    f"No initial state candidates for policy "
                    f"'{config.initial_state_policy}' in mode '{config.mode}'. "
                    "Adjust network or policy."
                )

        if config.random_initial_states:
            initial_states = [
                (
                    random.choice(candidates)
                    if candidates is not None
                    else self.simulator.generate_random_state()
                )
                for _ in range(config.num_trajectories)
            ]
        else:
            if (
                config.initial_states is None
                or len(config.initial_states) < config.num_trajectories
            ):
                raise ValueError("Not enough initial states provided")
            initial_states = config.initial_states[: config.num_trajectories]

        trajectories = [
            self._simulate_trajectory(initial_state, config, attractor_states)
            for initial_state in initial_states
        ]

        dataset = Dataset(
            trajectories=trajectories,
            network_size=self.network.size,
            config=config,
        )

        if config.sampling_frequency > 1:
            dataset = dataset.sample(config.sampling_frequency)

        return dataset

    def _simulate_trajectory(
        self,
        initial_state: StateVector,
        config: DatasetConfig,
        attractor_states: Set[StateVector],
    ) -> Trajectory:
        """Simulate a single trajectory for the configured mode."""
        target_ratio = config.target_attractor_ratio or 0.0
        max_steps = config.max_steps
        min_steps = config.min_steps

        if config.mode == "synchronous":
            return self.simulator.simulate_synchronous(
                initial_state=initial_state,
                target_attractor_ratio=target_ratio,
                max_steps=max_steps,
                min_steps=min_steps,
                known_attractor_states=attractor_states,
            )

        return self.simulator.simulate_asynchronous(
            initial_state=initial_state,
            target_attractor_ratio=target_ratio,
            max_steps=max_steps,
            min_steps=min_steps,
            known_attractor_states=attractor_states,
        )

    def generate_multiple_datasets(
        self, configs: List[DatasetConfig], output_dir: str
    ) -> List[Dataset]:
        """
        Generate multiple datasets and save them.

        Useful for experiments with different parameters.
        """
        datasets = []
        for idx, config in enumerate(configs):
            dataset = self.generate(config)

            filename = f"dataset_{idx}_{config.mode}_t{config.num_trajectories}_l{config.max_steps}.txt"
            filepath = os.path.join(output_dir, filename)
            dataset.to_bnfinder2_format(filepath)
            config_path = filepath.replace(".txt", "_config.json")
            with open(config_path, "w") as f:
                f.write(config.model_dump_json(indent=2))

            datasets.append(dataset)

        return datasets
