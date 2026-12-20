"""Arbitrary parcel destinations using the existing OEL search algorithms."""

from math import inf, isclose

from src.planning.search import Limits, PlanOptions, plan as search, replay
from src.world.model import Transition, load_official, position_tuple


class RoutingWorld:
    """Keep physical moves fixed while giving each request its own goal mask.

    Rebuilding World with different stops would move its automatically selected
    tunnel endpoints. Delegating to the original world preserves the city.
    Fragile handling is explicitly attached to a parcel destination, independent
    of the OEL's numbered delivery stops.
    """

    def __init__(self, world, start, goals, fragile_destination=None):
        self.world = world
        self.start = position_tuple(start)
        self.stops = tuple(dict.fromkeys(position_tuple(goal) for goal in goals))
        for cell in (self.start, *self.stops):
            if not world.open_cell(cell):
                raise ValueError(f"Cell {cell} must be inside the map and traversable")
        self.stop_bits = {cell: 1 << index for index, cell in enumerate(self.stops)}
        self.goal_mask = (1 << len(self.stops)) - 1
        self.fragile_bit = 0
        if fragile_destination is not None:
            destination = position_tuple(fragile_destination)
            if destination not in self.stop_bits:
                raise ValueError("The fragile destination must be a route goal")
            self.fragile_bit = self.stop_bits[destination]

    def __getattr__(self, name):
        return getattr(self.world, name)

    def successors(self, state, *, first_stop=None, avoid=(), occupied=()):
        position, delivered = state
        first_bit = 0 if first_stop is None else 1 << (first_stop - 1)
        moves = self.world.resolve_moves(position, occupied) if occupied else self.moves[position]
        for action, landing, entered, base_cost in moves:
            if any(self.board[row][col] in avoid for row, col in entered):
                continue
            surcharge = 0
            if self.fragile_bit and not delivered & self.fragile_bit:
                row, col = landing
                if self.board[row][col] in (2, 3):
                    surcharge = self.settings.fragile_surcharge
            bit = self.stop_bits.get(landing, 0)
            if first_bit and not delivered & first_bit and bit != first_bit:
                bit = 0
            yield Transition(action, (landing, delivered | bit), base_cost + surcharge, entered)


class Router:
    """A router for one immutable city snapshot. New edits require a new router."""

    def __init__(self, world=None):
        self.world = load_official()[0] if world is None else world

    def plan(self, start, goals, *, algorithm="astar", fragile_destination=None,
             options=PlanOptions(), limits=Limits()):
        request = RoutingWorld(self.world, start, goals, fragile_destination)
        initial = (request.start, request.stop_bits.get(request.start, 0))
        result = search(request, algorithm, start=initial, options=options,
                        limits=limits, measure_memory=False)
        if result.status == "solved":
            steps, final, total = replay(request, initial,
                                         [step.action for step in result.route], options)
            if steps != result.route or final[1] != request.goal_mask or not isclose(total, result.cost, rel_tol=1e-12):
                raise RuntimeError("The returned route failed independent action replay")
        return result

    def cost(self, a, b, **kwargs):
        """Return directed optimal cost, or infinity when no route exists.

        Resource limits and invalid requests raise instead of silently declaring
        a feasible leg unreachable. Each call runs on the current city snapshot.
        """
        algorithm = kwargs.pop("algorithm", "astar")
        if algorithm not in ("astar", "ucs"):
            raise ValueError("Travel costs require A* or UCS")
        result = self.plan(a, [b], algorithm=algorithm, **kwargs)
        if result.status == "solved":
            return result.cost
        if result.status == "unreachable":
            return inf
        raise ValueError(f"Travel cost unavailable ({result.status}): {result.message}")


def plan(start, goals, **kwargs):
    """Return the OEL SearchResult, including route, cost, metrics and status."""
    return Router().plan(start, goals, **kwargs)


def cost(a, b, **kwargs):
    return Router().cost(a, b, **kwargs)
