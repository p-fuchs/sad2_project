import math
import random
from typing import Callable, List, Literal, Optional, Set

from pydantic import BaseModel

from project.network import BooleanNetwork, StateVector


class Trajectory(BaseModel):
    """Represents a single trajectory through the state space."""

    states: List[StateVector]
    mode: Literal["synchronous", "asynchronous"]
    transient_length: int

    def get_transient_states(self) -> List[StateVector]:
        """Returns only transient states."""
        return self.states[: self.transient_length]

    def get_attractor_states(self) -> List[StateVector]:
        """Returns only attractor states."""
        return self.states[self.transient_length :]

    def sample(self, frequency: int) -> "Trajectory":
        """
        Sample trajectory at given frequency (every Nth state).
        """
        if frequency <= 0:
            raise ValueError("Frequency must be positive")

        sampled_states = self.states[::frequency]

        new_transient_length = math.ceil(self.transient_length / frequency)
        new_transient_length = min(new_transient_length, len(sampled_states))

        return Trajectory(
            states=sampled_states,
            mode=self.mode,
            transient_length=new_transient_length,
        )


class TrajectorySimulator:
    """Simulates trajectories for Boolean networks."""

    def __init__(self, network: BooleanNetwork):
        self.network = network

    def _simulate(
        self,
        initial_state: StateVector,
        max_steps: int,
        min_steps: int,
        target_attractor_ratio: float,
        known_attractor_states: Set[StateVector],
        mode: Literal["synchronous", "asynchronous"],
        next_state_fn: Callable[[StateVector], StateVector],
    ) -> Trajectory:
        states: List[StateVector] = [initial_state]

        # If the initial state is already in a known attractor, the transient is empty.
        transient_length: Optional[int] = (
            0 if initial_state in known_attractor_states else None
        )

        current = initial_state
        for step_idx in range(max_steps - 1):
            next_state = next_state_fn(current)

            if transient_length is None and next_state in known_attractor_states:
                transient_length = len(states)

            states.append(next_state)
            current = next_state

            if transient_length is not None and target_attractor_ratio > 0:
                attractor_len = len(states) - transient_length
                if (
                    len(states) >= min_steps
                    and attractor_len / len(states) >= target_attractor_ratio
                ):
                    break

        # If we never entered a known attractor, treat everything as transient.
        if transient_length is None:
            transient_length = len(states)

        return Trajectory(states=states, mode=mode, transient_length=transient_length)

    def simulate_synchronous(
        self,
        initial_state: StateVector,
        target_attractor_ratio: float,
        max_steps: int,
        min_steps: int,
        known_attractor_states: Set[StateVector],
    ) -> Trajectory:
        return self._simulate(
            initial_state=initial_state,
            max_steps=max_steps,
            min_steps=min_steps,
            target_attractor_ratio=target_attractor_ratio,
            known_attractor_states=known_attractor_states,
            mode="synchronous",
            next_state_fn=self.network.step_synchronous,
        )

    def simulate_asynchronous(
        self,
        initial_state: StateVector,
        target_attractor_ratio: float,
        max_steps: int,
        min_steps: int,
        known_attractor_states: Set[StateVector],
    ) -> Trajectory:
        def async_next(current: StateVector) -> StateVector:
            sync_next = self.network.step_synchronous(current)
            update_idx = random.randint(0, self.network.size - 1)
            next_list = list(current)
            next_list[update_idx] = sync_next[update_idx]
            return tuple(next_list)

        return self._simulate(
            initial_state=initial_state,
            max_steps=max_steps,
            min_steps=min_steps,
            target_attractor_ratio=target_attractor_ratio,
            known_attractor_states=known_attractor_states,
            mode="asynchronous",
            next_state_fn=async_next,
        )

    def generate_random_state(self, seed: Optional[int] = None) -> StateVector:
        """Generate a random initial state."""
        if seed is not None:
            random.seed(seed)
        return tuple(random.choice([True, False]) for _ in range(self.network.size))
