from project.dataset import Dataset, DatasetConfig, DatasetGenerator
from project.network import BooleanNetwork, BooleanNode, UpdateFn
from project.trajectory import Trajectory


def _make_true_network() -> BooleanNetwork:
    """Create a single-node network that converges to TRUE."""
    nodes = [
        BooleanNode(
            index=0,
            parent_indices=[],
            update_fn=UpdateFn(lambda p: True, "TRUE"),
            name="x1",
        ),
    ]
    return BooleanNetwork(nodes)


def test_dataset_generation():
    """Test basic dataset generation."""
    network = _make_true_network()
    generator = DatasetGenerator(network)

    config = DatasetConfig(
        num_trajectories=5,
        max_steps=10,
        mode="synchronous",
        random_seed=42,
    )

    dataset = generator.generate(config)

    assert len(dataset.trajectories) == 5
    assert dataset.network_size == 1
    assert all(traj.mode == "synchronous" for traj in dataset.trajectories)


def test_dataset_statistics():
    """Test dataset statistics calculation."""
    traj1 = Trajectory(
        states=[(False,), (False,), (True,), (True,)],
        mode="synchronous",
        transient_length=2,
    )
    traj2 = Trajectory(
        states=[(False,), (True,), (True,)],
        mode="synchronous",
        transient_length=1,
    )

    config = DatasetConfig(num_trajectories=2, max_steps=10, mode="synchronous")
    dataset = Dataset(trajectories=[traj1, traj2], network_size=1, config=config)

    stats = dataset.get_statistics()

    assert stats["num_trajectories"] == 2
    assert stats["total_states"] == 7
    assert stats["transient_states"] == 3
    assert stats["attractor_states"] == 4
    assert abs(stats["attractor_ratio"] - 4 / 7) < 0.01


if __name__ == "__main__":
    test_dataset_generation()
    test_dataset_statistics()
    print("All dataset tests passed!")
