from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from project.network import StateVector


def state_to_int(state: "StateVector") -> int:
    """
    Converts a state vector to an integer.
    """

    number = 0
    for bit in state:
        number = number * 2 + (1 if bit else 0)

    return number


def int_to_state(number: int, size: int) -> "StateVector":
    """
    Converts an integer to a state vector.
    """

    return tuple(bool(int(bit)) for bit in bin(number)[2:].zfill(size))


def maximum_number_of_states(size: int) -> int:
    """
    Returns the maximum number of states for a given size.
    """

    return 2**size
