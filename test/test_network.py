from project.network import BooleanNetwork, BooleanNode, UpdateFn


def test_asynchronous_attractors_example1():
    nodes = [
        BooleanNode(
            index=0,
            parent_indices=[1, 2, 3],  # x2, x3, x4
            update_fn=UpdateFn(
                boolean_function=lambda p: (p[0] and not p[1]) or p[2],
                formula_repr="(x2 AND NOT x3) OR x4",
            ),
            name="x1",
        ),
        BooleanNode(
            index=1,
            parent_indices=[0, 4],  # x1, x5
            update_fn=UpdateFn(
                boolean_function=lambda p: p[0] != p[1],
                formula_repr="x1 XOR x5",  # XOR
            ),
            name="x2",
        ),
        BooleanNode(
            index=2,
            parent_indices=[1, 5, 3],  # x2, x6, x4
            update_fn=UpdateFn(
                boolean_function=lambda p: (p[0] or p[1]) and not p[2],
                formula_repr="(x2 OR x6) AND NOT x4",
            ),
            name="x3",
        ),
        BooleanNode(
            index=3,
            parent_indices=[2, 0],  # x3, x1
            update_fn=UpdateFn(
                boolean_function=lambda p: p[0] != p[1],
                formula_repr="x3 XOR x1",  # XOR
            ),
            name="x4",
        ),
        BooleanNode(
            index=4,
            parent_indices=[3, 5, 1],  # x4, x6, x2
            update_fn=UpdateFn(
                boolean_function=lambda p: (p[0] and p[1]) or not p[2],
                formula_repr="(x4 AND x6) OR NOT x2",
            ),
            name="x5",
        ),
        BooleanNode(
            index=5,
            parent_indices=[4, 2],  # x5, x3
            update_fn=UpdateFn(
                boolean_function=lambda p: p[0] and not p[1],
                formula_repr="x5 AND NOT x3",
            ),
            name="x6",
        ),
    ]

    network = BooleanNetwork(nodes)


def test_asynchronous_attractors_example2():
    nodes = [
        BooleanNode(
            index=0,
            parent_indices=[1],  # x2
            update_fn=UpdateFn(boolean_function=lambda p: p[0], formula_repr="x2"),
            name="x1",
        ),
        BooleanNode(
            index=1,
            parent_indices=[1],  # x2
            update_fn=UpdateFn(
                boolean_function=lambda p: not p[0], formula_repr="NOT x2"
            ),
            name="x2",
        ),
        BooleanNode(
            index=2,
            parent_indices=[1, 2],  # x2, x3
            update_fn=UpdateFn(
                boolean_function=lambda p: (not p[0]) or p[1],
                formula_repr="NOT x2 OR x3",
            ),
            name="x3",
        ),
    ]

    network = BooleanNetwork(nodes)

    # This network has 1 terminal SCC (attractor).
    # States {000, 010, 100, 110} are transient and eventually reach the attractor.
    assert len(network.all_asynchronous_attractors) == 1

    attractor = network.all_asynchronous_attractors[0]
    attractor_states = set(network.state_to_string(s) for s in attractor)
    assert attractor_states == {"111", "011", "001", "101"}
    assert len(set(attractor)) == len(attractor)


if __name__ == "__main__":
    test_asynchronous_attractors_example1()
    test_asynchronous_attractors_example2()
    print("All tests passed!")
