"""Hard pseudo-labels that satisfy the proportion constraint, via minimum-cost maximum-flow."""
import numpy as np
from ortools.graph.python import min_cost_flow

COST_SCALE = 10000  # OR-Tools requires integer costs


def assign_bag(probs, counts):
    """Return the most probable label assignment of a bag under the given class counts.

    probs: (bag_size, num_classes); counts: (num_classes,), summing to bag_size.
    """
    size = len(probs)
    classes = np.flatnonzero(counts)  # classes with zero capacity carry no flow
    costs = (-np.log(np.maximum(probs[:, classes], 1e-12)) * COST_SCALE).astype(np.int64)

    source, sink = 0, size + len(classes) + 1
    instances = np.arange(1, size + 1)
    labels = np.arange(size + 1, sink)
    tails = np.concatenate([np.full(size, source), np.repeat(instances, len(classes)), labels])
    heads = np.concatenate([instances, np.tile(labels, size), np.full(len(classes), sink)])
    capacities = np.concatenate([np.ones(size + size * len(classes), dtype=np.int64), counts[classes]])
    unit_costs = np.concatenate([np.zeros(size, dtype=np.int64), costs.ravel(), np.zeros(len(classes), dtype=np.int64)])

    solver = min_cost_flow.SimpleMinCostFlow()
    arcs = solver.add_arcs_with_capacity_and_unit_cost(tails, heads, capacities, unit_costs)
    solver.set_node_supply(source, size)
    solver.set_node_supply(sink, -size)
    if solver.solve() != solver.OPTIMAL:
        raise RuntimeError("no optimal assignment was found")
    flows = solver.flows(arcs[size:size + size * len(classes)]).reshape(size, len(classes))
    return classes[flows.argmax(axis=1)]


def assign(probs, proportions):
    """probs: (num_bags, bag_size, num_classes); proportions: (num_bags, num_classes)."""
    size = probs.shape[1]
    counts = np.rint(proportions * size).astype(np.int64)
    if (counts.sum(axis=1) != size).any():
        raise ValueError("the class counts do not sum to the bag size")
    return np.stack([assign_bag(p, c) for p, c in zip(probs, counts)])
