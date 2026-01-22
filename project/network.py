import itertools
from functools import cached_property
from typing import Callable, Generator, Iterable, List, Literal, Set, Tuple

from project.utils import int_to_state, maximum_number_of_states, state_to_int

StateVector = Tuple[bool, ...]


class UpdateFn:
    def __init__(
        self, boolean_function: Callable[[List[bool]], bool], formula_repr: str | None
    ) -> None:
        self.boolean_function = boolean_function
        self.formula_repr = formula_repr

    def __call__(self, parent_values: List[bool]) -> bool:
        return self.boolean_function(parent_values)


class BooleanNode:
    """
    Metadata and logic for a single node in the network.
    """

    def __init__(
        self,
        index: int,
        parent_indices: List[int],
        update_fn: UpdateFn,
        name: str | None = None,
    ):
        self.index = index
        self.parent_indices = parent_indices
        self.update_fn = update_fn
        self.name = name or f"x{index}"

    def compute_next(self, full_network_state: StateVector) -> bool:
        """Computes the next value based on a provided global state."""
        parent_values = [full_network_state[i] for i in self.parent_indices]
        return self.update_fn(parent_values)


class BooleanNetwork:
    """
    A framework for defining and simulating Boolean networks.
    The network is responsible for state transitions and structure validation.
    """

    def __init__(self, nodes: List[BooleanNode]):
        self.nodes = sorted(nodes, key=lambda n: n.index)
        self._validate_structure()

    def _validate_structure(self) -> None:
        """Checks for indexing consistency and missing dependencies."""
        indices = [n.index for n in self.nodes]
        if indices != list(range(len(self.nodes))):
            raise ValueError(
                f"Node indices must be contiguous from 0 to N-1. Found: {indices}"
            )

        parent_indices = set()
        for node in self.nodes:
            parent_indices.update(node.parent_indices)

        if missing_indices := parent_indices - set(indices):
            raise ValueError(
                f"There are parent indices that are not in the node indices: {missing_indices}"
            )

    @property
    def size(self) -> int:
        return len(self.nodes)

    def string_to_state(self, state_str: str) -> StateVector:
        """Converts '1011' to (True, False, True, True)."""
        if len(state_str) != self.size:
            raise ValueError(
                f"String length {len(state_str)} must match network size {self.size}"
            )
        return tuple(bit == "1" for bit in state_str)

    def state_to_string(self, state: StateVector) -> str:
        """Converts (True, False) to '10'."""
        return "".join("1" if val else "0" for val in state)

    def get_all_possible_states(self) -> Iterable[StateVector]:
        """Generates all 2^N possible states for the network."""
        return itertools.product([False, True], repeat=self.size)

    def step_synchronous(self, current_state: StateVector) -> StateVector:
        """Calculates the next state where all nodes update simultaneously."""
        return tuple(node.compute_next(current_state) for node in self.nodes)

    def step_asynchronous(
        self, current_state: StateVector
    ) -> Generator[StateVector, None, None]:
        synchronous_step = self.step_synchronous(current_state)

        for state_idx in range(len(current_state)):
            new_state = list(current_state)
            new_state[state_idx] = synchronous_step[state_idx]
            yield tuple(new_state)

    def _find_synchronous_attractor(
        self, initial_state: StateVector
    ) -> Tuple[StateVector, ...]:
        """
        Follows synchronous steps until a cycle is detected.
        Returns the attractor as a tuple of states in the cycle.
        """
        history: List[StateVector] = []
        state_to_idx = {}

        current = initial_state
        while current not in state_to_idx:
            state_to_idx[current] = len(history)
            history.append(current)
            current = self.step_synchronous(current)

        start_of_cycle = state_to_idx[current]
        return tuple(history[start_of_cycle:])

    @cached_property
    def all_synchronous_attractors(self) -> List[Tuple[StateVector, ...]]:
        """
        Finds all unique synchronous attractors in the network.
        Uses a set to track explored states for efficiency.
        """
        all_attractors = []
        seen_states: Set[StateVector] = set()

        for start_state in self.get_all_possible_states():
            if start_state in seen_states:
                continue

            path = []
            curr = start_state
            current_seen_states: Set[StateVector] = set()
            while curr not in seen_states:
                seen_states.add(curr)
                current_seen_states.add(curr)
                path.append(curr)
                curr = self.step_synchronous(curr)

            if curr not in current_seen_states:
                # Already found this attractor in a previous iteration
                continue

            attractor = self._find_synchronous_attractor(start_state)
            if attractor not in all_attractors:
                all_attractors.append(attractor)

        return all_attractors

    @cached_property
    def all_asynchronous_attractors(self) -> List[Tuple[StateVector, ...]]:
        """
        Finds all unique asynchronous attractors (terminal SCCs) in the network.
        """
        all_sccs: List[Tuple[StateVector, ...]] = []
        number_of_states = maximum_number_of_states(self.size)

        nodes_stack: List[int] = []
        on_stack = [False] * number_of_states
        low_link = [-1] * number_of_states
        dfs_index = [-1] * number_of_states
        scc_id = [-1] * number_of_states  # Track which SCC each state belongs to
        dfs_current_index = 0

        def strong_connect(current_state: StateVector) -> None:
            nonlocal dfs_current_index

            current_state_int = state_to_int(current_state)
            if dfs_index[current_state_int] != -1:
                return

            dfs_index[current_state_int] = dfs_current_index
            low_link[current_state_int] = dfs_current_index
            dfs_current_index += 1

            nodes_stack.append(current_state_int)
            on_stack[current_state_int] = True

            for neighbor_state in self.step_asynchronous(current_state):
                neighbor_state_int = state_to_int(neighbor_state)
                if dfs_index[neighbor_state_int] == -1:
                    strong_connect(neighbor_state)
                    low_link[current_state_int] = min(
                        low_link[current_state_int], low_link[neighbor_state_int]
                    )
                elif on_stack[neighbor_state_int]:
                    low_link[current_state_int] = min(
                        low_link[current_state_int], dfs_index[neighbor_state_int]
                    )

            if low_link[current_state_int] == dfs_index[current_state_int]:
                scc = []
                while True:
                    stack_node = nodes_stack.pop()
                    on_stack[stack_node] = False
                    scc_id[stack_node] = len(all_sccs)
                    scc.append(int_to_state(stack_node, self.size))
                    if stack_node == current_state_int:
                        break
                all_sccs.append(tuple(scc))

        for start_state in self.get_all_possible_states():
            strong_connect(start_state)

        # Now filter for terminal SCCs (attractors)
        is_terminal = [True] * len(all_sccs)

        for state in self.get_all_possible_states():
            state_int = state_to_int(state)
            current_scc = scc_id[state_int]
            for neighbor in self.step_asynchronous(state):
                neighbor_int = state_to_int(neighbor)
                if scc_id[neighbor_int] != current_scc:
                    is_terminal[current_scc] = False
                    break

        return [scc for i, scc in enumerate(all_sccs) if is_terminal[i]]

    def get_synchronous_attractor_states(self) -> Set[StateVector]:
        """Get all states that are part of synchronous attractors as a flat set."""
        return set(
            state
            for attractor in self.all_synchronous_attractors
            for state in attractor
        )

    def get_asynchronous_attractor_states(self) -> Set[StateVector]:
        """Get all states that are part of asynchronous attractors as a flat set."""
        return set(
            state
            for attractor in self.all_asynchronous_attractors
            for state in attractor
        )

    def is_attractor_only(self, mode: Literal["synchronous", "asynchronous"]) -> bool:
        """Return True if every state belongs to an attractor for the given mode."""
        if mode == "synchronous":
            attractor_states = self.get_synchronous_attractor_states()
        else:
            attractor_states = self.get_asynchronous_attractor_states()

        return len(attractor_states) == 2**self.size
