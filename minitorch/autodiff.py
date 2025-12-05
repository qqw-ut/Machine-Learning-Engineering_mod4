from dataclasses import dataclass
from typing import Any, Iterable, Tuple

from typing_extensions import Protocol

# ## Task 1.1
# Central Difference calculation


# *vals in definition：collect parameter and turn into turple.
def central_difference(f: Any, *vals: Any, arg: int = 0, epsilon: float = 1e-6) -> Any:
    r"""Computes an approximation to the derivative of `f` with respect to one arg.

    Uses the central difference formula: f'(x) ≈ (f(x + ε) - f(x - ε)) / (2ε)

    See :doc:`derivative` or https://en.wikipedia.org/wiki/Finite_difference for more details.

    Args:
        f : arbitrary function from n-scalar args to one value
        *vals : n-float values $x_0 \ldots x_{n-1}$
        arg : the number $i$ of the arg to compute the derivative
        epsilon : a small constant for finite difference approximation

    Returns:
        An approximation of $f'_i(x_0, \ldots, x_{n-1})$

    """
    # TODO: Implement for Task 1.1.
    vals_list = list(vals)

    # f(x+epsilon)
    vals_list[arg] += epsilon
    f_plus = f(*vals_list)
    # *list/tuple means unpacking
    #  *vals means pass the list element to f one by one,if vals=[3.000001, 2]，then f(*vals) means f(3.000001, 2)

    # f(x+epsilon)
    vals_list[arg] -= 2 * epsilon
    f_minus = f(*vals_list)

    vals_list[arg] += epsilon

    return (f_plus - f_minus) / (2 * epsilon)


variable_count = 1


class Variable(Protocol):
    def accumulate_derivative(self, x: Any) -> None:
        """Accumulate the derivative for this variable."""
        pass

    @property
    def unique_id(self) -> int:
        """Return a unique ID for the variable."""
        pass

    def is_leaf(self) -> bool:
        """Return True if this variable is a leaf node."""
        pass

    def is_constant(self) -> bool:
        """Return True if this variable is constant."""
        pass

    @property
    def parents(self) -> Iterable["Variable"]:
        """Return the parent variables that this variable depends on."""
        pass

    def chain_rule(self, d_output: Any) -> Iterable[Tuple["Variable", Any]]:
        """Return the list of (parent, derivative) pairs for backpropagation."""
        pass


def topological_sort(variable: Variable) -> Iterable[Variable]:
    """Computes the topological order of the computation graph.

    Args:
        variable: The right-most variable

    Returns:
        Non-constant Variables in topological order starting from the right.

    Hints:
        - Use depth-first search (DFS) to visit nodes
        - Track visited nodes to avoid cycles (use node.unique_id)
        - Return nodes in reverse order (dependencies first)

    """
    # TODO: Implement for Task 1.4.
    order = []
    seen = set()

    def dfs(v: Variable) -> None:
        if v.is_constant() or v.unique_id in seen:
            return
        if not v.is_leaf():
            for p in v.parents:
                if not p.is_constant():
                    dfs(p)
        seen.add(v.unique_id)  # mark it has been visited
        order.append(v)  # so dependencies first

    dfs(variable)
    return list(reversed(order))


def backpropagate(variable: Variable, deriv: Any) -> None:
    """Runs backpropagation on the computation graph in order to
    compute derivatives for the leave nodes.

    Args:
        variable: The right-most variable
        deriv  : Its derivative that we want to propagate backward to the leaves.

    No return. Should write to its results to the derivative values of each leaf through `accumulate_derivative`.

    Hints:
        - First get all nodes in topological order using topological_sort()
        - Create a dictionary to store derivatives for each node (keyed by unique_id)
        - Initialize the starting node's derivative to the input deriv
        - Process nodes in the topological order (which is already correct for backprop)
        - For leaf nodes: call node.accumulate_derivative(derivative)
        - For non-leaf nodes: call node.chain_rule(derivative) to get parent derivatives
        - Sum derivatives when the same parent appears multiple times

    """
    # TODO: Implement for Task 1.4.
    nodes = topological_sort(variable)
    derivatives = {}
    derivatives[variable.unique_id] = deriv
    # (output → leaf)
    for node in nodes:
        d_output = derivatives[node.unique_id]
        if node.is_leaf():
            node.accumulate_derivative(d_output)
        else:
            for parent, parent_grad in node.chain_rule(d_output):
                if parent.is_constant():
                    continue
                derivatives.setdefault(parent.unique_id, 0.0)
                derivatives[parent.unique_id] += parent_grad


@dataclass
class Context:
    """Context class is used by `Function` to store information during the forward pass."""

    no_grad: bool = False
    saved_values: Tuple[Any, ...] = ()

    def save_for_backward(self, *values: Any) -> None:
        """Store the given `values` if they need to be used during backpropagation."""
        if self.no_grad:
            return
        self.saved_values = values

    @property
    def saved_tensors(self) -> Tuple[Any, ...]:
        """Return the tensors that were saved during the forward pass for use in backward."""
        return self.saved_values
