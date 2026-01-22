import itertools
import os
import random
import sys
from typing import Callable, List, Tuple

from pydantic import BaseModel

from project.network import BooleanNetwork, BooleanNode, UpdateFn


class BooleanFunctionPoint(BaseModel):
    input: Tuple[bool, ...]
    output: bool


class GeneratedBooleanNode(BaseModel):
    index: int
    parent_indices: List[int]
    boolean_function: List[BooleanFunctionPoint]

    @property
    def boolean_function_callable(self) -> Callable[[List[bool]], bool]:
        boolean_function_dict = {
            point.input: point.output for point in self.boolean_function
        }
        if len(boolean_function_dict) != 2 ** len(self.parent_indices):
            raise ValueError(
                f"Boolean function must have exactly 2**{len(self.parent_indices)} points"
            )

        def boolean_function_callable(parent_values: List[bool]) -> bool:
            return boolean_function_dict[tuple(parent_values)]

        return boolean_function_callable


class GeneratedBooleanNetwork(BaseModel):
    nodes: List[GeneratedBooleanNode]

    def to_boolean_network(self) -> BooleanNetwork:
        nodes = [
            BooleanNode(
                index=node.index,
                parent_indices=node.parent_indices,
                update_fn=UpdateFn(
                    boolean_function=node.boolean_function_callable, formula_repr=None
                ),
            )
            for node in self.nodes
        ]
        return BooleanNetwork(nodes=nodes)


class BooleanNetworkRandomGenerator:
    def __init__(
        self,
        maximal_parent_count: int = 3,
    ) -> None:
        self.maximal_parent_count = maximal_parent_count

    def generate_network(self, size: int) -> GeneratedBooleanNetwork:
        nodes = []

        for node_idx in range(size):
            parent_indices = random.sample(
                range(size), random.randint(0, min(size, self.maximal_parent_count))
            )
            boolean_function = []
            for input in itertools.product([True, False], repeat=len(parent_indices)):
                boolean_function.append(
                    BooleanFunctionPoint(
                        input=input, output=random.choice([True, False])
                    )
                )
            nodes.append(
                GeneratedBooleanNode(
                    index=node_idx,
                    parent_indices=parent_indices,
                    boolean_function=boolean_function,
                )
            )

        return GeneratedBooleanNetwork(nodes=nodes)


def sample_networks():
    """Samples networks with sizes 5 to 16 and saves them to ../networks/random{size}.json"""
    current_file_path = os.path.dirname(os.path.abspath(__file__))
    networks_path = os.path.join(current_file_path, "../networks")
    os.makedirs(networks_path, exist_ok=True)
    generator = BooleanNetworkRandomGenerator()
    for size in range(5, 17):
        network = generator.generate_network(size=size)
        with open(os.path.join(networks_path, f"random_{size}.json"), "w") as f:
            f.write(network.model_dump_json(indent=2))


def sample_interesting_networks(
    min_sync_attractors: int = 2,
    min_async_attractors: int = 2,
    min_attractor_cycle_len: int = 2,
    max_attempts: int = 100,
    seed: int | None = None,
):
    """
    Generate networks with interesting attractor structures.

    Criteria for "interesting":
    - Multiple attractors (sync or async), OR
    - At least one attractor cycle longer than 1 (not just fixed points)

    For larger networks (13+), criteria are relaxed since computation is expensive.
    """
    # Increase recursion limit for large networks (size 16 has 65536 states)
    sys.setrecursionlimit(100000)

    if seed is not None:
        random.seed(seed)

    current_file_path = os.path.dirname(os.path.abspath(__file__))
    networks_path = os.path.join(current_file_path, "../networks")
    os.makedirs(networks_path, exist_ok=True)
    generator = BooleanNetworkRandomGenerator()

    for size in [5, 10, 16]:
        print(f"\nGenerating network of size {size}...")

        effective_min_sync = min_sync_attractors
        effective_min_async = min_async_attractors
        effective_min_cycle = min_attractor_cycle_len
        effective_max_attempts = max_attempts

        best_network = None
        best_score = -1

        for attempt in range(effective_max_attempts):
            gen_network = generator.generate_network(size=size)
            network = gen_network.to_boolean_network()

            sync_attractors = network.all_synchronous_attractors
            async_attractors = network.all_asynchronous_attractors

            num_sync = len(sync_attractors)
            num_async = len(async_attractors)
            max_sync_cycle = max((len(a) for a in sync_attractors), default=0)
            max_async_cycle = max((len(a) for a in async_attractors), default=0)

            score = num_sync + num_async + max_sync_cycle + max_async_cycle

            if score > best_score:
                best_score = score
                best_network = gen_network

            meets_criteria = (
                (num_sync >= effective_min_sync or num_async >= effective_min_async)
                or max_sync_cycle >= effective_min_cycle
                or max_async_cycle >= effective_min_cycle
            )

            if meets_criteria:
                print(
                    f"  Found after {attempt + 1} attempts: "
                    f"sync={num_sync} attractors (max cycle {max_sync_cycle}), "
                    f"async={num_async} attractors (max cycle {max_async_cycle})"
                )
                break
        else:
            assert best_network is not None, "Loop must run at least once"
            network = best_network.to_boolean_network()
            sync_attractors = network.all_synchronous_attractors
            async_attractors = network.all_asynchronous_attractors
            print(
                f"  Best after {effective_max_attempts} attempts: "
                f"sync={len(sync_attractors)} attractors, "
                f"async={len(async_attractors)} attractors"
            )
            gen_network = best_network

        with open(os.path.join(networks_path, f"random_{size}.json"), "w") as f:
            f.write(gen_network.model_dump_json(indent=2))

    print("\nDone generating networks!")


if __name__ == "__main__":
    sample_interesting_networks(seed=42)
