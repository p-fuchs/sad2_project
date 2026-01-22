from project.network import BooleanNetwork, BooleanNode, UpdateFn
from project.trajectory import Trajectory, TrajectorySimulator


def _make_true_network(size: int = 1) -> BooleanNetwork:
    """Create a network where all nodes converge to TRUE."""
    nodes = [
        BooleanNode(
            index=i,
            parent_indices=[],
            update_fn=UpdateFn(lambda p: True, "TRUE"),
            name=f"x{i + 1}",
        )
        for i in range(size)
    ]
    return BooleanNetwork(nodes)


def test_synchronous_trajectory():
    """Test synchronous trajectory simulation."""
    network = _make_true_network()
    simulator = TrajectorySimulator(network)

    traj = simulator.simulate_synchronous(
        initial_state=(False,),
        target_attractor_ratio=0.0,
        max_steps=5,
        min_steps=1,
        known_attractor_states=network.get_synchronous_attractor_states(),
    )

    assert traj.states[0] == (False,)
    assert traj.states[1] == (True,)
    assert traj.mode == "synchronous"


def test_asynchronous_single_node_update():
    """Test that async mode updates at most one node per step."""
    network = _make_true_network(size=2)
    simulator = TrajectorySimulator(network)

    traj = simulator.simulate_asynchronous(
        initial_state=(False, False),
        target_attractor_ratio=0.0,
        max_steps=10,
        min_steps=1,
        known_attractor_states=network.get_asynchronous_attractor_states(),
    )

    for i in range(len(traj.states) - 1):
        diff = sum(a != b for a, b in zip(traj.states[i], traj.states[i + 1]))
        assert diff <= 1, f"States differ at {diff} positions"


def test_trajectory_sampling():
    """Test trajectory sampling at different frequencies."""
    states = [(False,), (True,), (True,), (False,), (True,), (True,)]
    traj = Trajectory(states=states, mode="synchronous", transient_length=2)

    sampled = traj.sample(frequency=2)

    assert sampled.states == [states[0], states[2], states[4]]


def test_sampling_attractor_alignment():
    """Test that attractor index uses ceiling division when sampling."""
    # Transient: indices 0-4, Attractor: indices 5-9
    states = [(False,)] * 5 + [(True,)] * 5
    traj = Trajectory(states=states, mode="synchronous", transient_length=5)

    # Sample every 3rd: indices [0, 3, 6, 9] -> [(F), (F), (T), (T)]
    sampled = traj.sample(frequency=3)

    assert len(sampled.states) == 4
    assert sampled.transient_length == 2  # ceil(5/3) = 2
    assert sampled.get_transient_states() == [(False,), (False,)]
    assert sampled.get_attractor_states() == [(True,), (True,)]


if __name__ == "__main__":
    test_synchronous_trajectory()
    test_asynchronous_single_node_update()
    test_trajectory_sampling()
    test_sampling_attractor_alignment()
    print("All trajectory tests passed!")
