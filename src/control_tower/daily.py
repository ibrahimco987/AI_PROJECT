"""Fleet execution with paired random days, movement slips and disruptions."""

from dataclasses import replace
from collections import Counter
from random import Random
from time import perf_counter
from math import isfinite

from src.adversarial.game import DeliveryGame, GameState, WEIGHT_CANDIDATES, manhattan
from src.adversarial.search import search
from src.control_tower.fleet import FleetProblem, NoWindWorld, backtracking, generate_parcels
from src.control_tower.risk import RoadWorld
from src.control_tower.routing import Router, RoutingWorld
from src.world.model import CARDINAL


def day_context(seed):
    rng = Random(seed + 19000)
    return dict(weather=int(rng.random() < .3), rush_hour=int(rng.random() < .4),
                driver_fatigue=int(rng.random() < .25), public_event=int(rng.random() < .2),
                congestion=int(rng.random() < .55))


def closure_segments(world):
    """Four deterministic one-cell road segments, excluding protected bottlenecks."""
    game = DeliveryGame(world)
    roads = sorted(cell for cell in world.component if world.board[cell[0]][cell[1]] == 0
                   and cell not in game.protected and cell not in (world.endpoints or ()))
    return [roads[index * len(roads) // 4] for index in range(4)]


def execute_leg(physical, planning, origin, goal, *, seed, context, fragile=False,
                extra_rival_moves=0, turn_limit=100):
    if origin == goal:
        return dict(reached=True, position=goal, base_cost=0., elapsed=0., interceptions=0,
                    replans=0, path=[origin], rival_path=[], slips=0)
    physical = NoWindWorld(physical) if fragile else physical
    planning = NoWindWorld(planning) if fragile else planning
    request = RoutingWorld(physical, origin, [goal])
    game = DeliveryGame(request)
    rng = Random(seed)
    position, elapsed, base_cost = origin, 0., 0.
    try:
        rival = game.spawn(origin)
    except ValueError:
        rival = None
    interceptions = replans = slips = 0
    path, rivals, route = [origin], [], []
    visits = Counter()
    for turn in range(turn_limit):
        if position == goal:
            break
        if not route:
            proposed = Router(planning).plan(position, [goal])
            replans += 1
            if proposed.status != 'solved':
                break
            route = list(proposed.route)
        intended = route[0].action
        state = (position, 0)
        visits[state] += 1
        legal = {s.action: s for s in request.successors(state, occupied=() if rival is None else (rival,))}
        if intended not in legal:
            interceptions += 1
        action = intended
        if rival is not None and manhattan(position, rival) <= 4 and (turn % 8 == 0 or intended not in legal):
            decision = search(GameState(position, rival, 0, True, turn_limit-turn), 3,
                              *game.encounter(position, WEIGHT_CANDIDATES['cost'], player_visits=visits),
                              deadline=perf_counter()+2, root_preference=(intended,))
            if decision.status != 'solved':
                break
            action = decision.action
        if action != intended:
            route = []
        if action not in ('wait', 'teleport') and rng.random() < .2:
            names = [name for name, _ in CARDINAL]
            direction = 'east' if action == 'ride_wind' else action
            action = names[(names.index(direction) + rng.choice((-1, 1))) % 4]
            slips += 1
            route = []
        move = legal.get(action)
        if move is None:
            elapsed += 1
            base_cost += 1
            route = []
        else:
            position = move.state[0]
            cost = move.cost
            base_cost += cost
            exposed = position[1] >= len(physical.board[0]) // 2
            elapsed += cost * (1 + .8 * context['congestion'] * exposed)
            if context['driver_fatigue'] and rng.random() < .35:
                elapsed += 4
            path.append(position)
            if route:
                route.pop(0)
        if rival is not None:
            for rival_move in range(1 + extra_rival_moves):
                if position == goal:
                    break
                if manhattan(position, rival) <= 4 and turn % 8 == 0 and rival_move == 0:
                    root = GameState(position, rival, int(position == goal), False, turn_limit-turn)
                    decision = search(root, 5, *game.encounter(position), deadline=perf_counter()+2)
                    if decision.status != 'solved':
                        break
                    rival = dict(game.rival_steps(rival, position)).get(decision.action, rival)
                else:
                    _, rival = game.guard(rival, position, goal)
                rivals.append(rival)
    return dict(reached=position == goal, position=position, base_cost=base_cost,
                elapsed=elapsed, interceptions=interceptions, replans=replans,
                path=path, rival_path=rivals, slips=slips)


def schedule_remaining(world, settings, parcels, now, slot_units, unavailable=()):
    eligible = [replace(p, earliest=max(now, p.earliest)) for p in parcels if p.latest >= now]
    problem = FleetProblem(world, settings, eligible, slot_units=slot_units)
    for identifier, domain in problem.domains.items():
        problem.domains[identifier] = tuple(value for value in domain if value[1] not in unavailable)
    result = backtracking(problem, seconds=4)
    if result['status'] != 'solved':
        # Preserve feasible work when all-parcel scheduling exceeds the budget.
        partial = {}
        for identifier in sorted(problem.domains, key=lambda key: len(problem.domains[key])):
            for value in problem.domains[identifier]:
                trial = {**partial, identifier: value}
                if not problem.conflicts(trial):
                    partial = trial
                    break
        result['assignments'] = partial
        result['status'] = 'partial'
    return problem, result


def simulate_day(world, settings, model, *, seed=0, configuration='C2', disruptions=True,
                 slot_units=600):
    if configuration not in ('C0', 'C1', 'C2') or type(seed) is not int:
        raise ValueError('Expected configuration C0, C1 or C2 and an integer seed')
    context = day_context(seed)
    parcels = generate_parcels(world, settings, settings['parcels_per_day'], seed)
    by_id = {p.identifier: p for p in parcels}
    pending = set(by_id)
    delivered, expired, logs, routes, events = [], [], [], [], []
    closures, outages, swarm = set(), set(), 0
    available = [0.] * settings['fleet_size']
    base_cost = interceptions = replans = slips = 0
    plan_assignments = {}
    schedule_version = 0
    segments = closure_segments(world)
    for slot in range(settings['horizon_slots']):
        changed = slot == 0
        for event in settings['disruptions'] if disruptions else ():
            if event['slot'] == slot:
                changed = True
                if event['type'] == 'road_closure':
                    closures.add(segments[event['target']])
                elif event['type'] == 'depot_outage':
                    outages.update(range(slot, slot + event['target']))
                elif event['type'] == 'rival_swarm':
                    swarm = event['target']
                events.append({**event, 'reschedule_triggered': configuration != 'C0'})
        physical = RoadWorld(world, blocked=closures)
        planning = RoadWorld(world, blocked=closures, model=model if configuration == 'C2' else None,
                             evidence=context, risk_lambda=settings['risk_lambda'])
        if changed:
            schedule_version += 1
            if configuration == 'C0':
                plan_assignments = {p.identifier: (p.identifier % settings['fleet_size'], p.earliest)
                                    for p in parcels if p.identifier in pending}
                problem = FleetProblem(physical, settings, parcels, slot_units=slot_units)
                status = 'fifo_baseline'
            else:
                problem, result = schedule_remaining(planning, settings,
                    [by_id[i] for i in sorted(pending)], slot, slot_units, outages)
                plan_assignments = result['assignments']
                status = result['status']
            logs.append(dict(slot=slot, version=schedule_version, status=status,
                             assignments={str(i): value for i, value in plan_assignments.items()}))
        for identifier in sorted(tuple(pending)):
            if by_id[identifier].latest < slot:
                expired.append(identifier)
                pending.remove(identifier)
        assigned = {i: value for i, value in plan_assignments.items() if i in pending and value[1] == slot}
        if slot in outages:
            continue
        active = sorted({vehicle for vehicle, _ in assigned.values()})[:settings['charging_bays']]
        for trip in problem.trips(assigned):
            vehicle = trip['vehicle']
            if vehicle not in active or not isfinite(available[vehicle]):
                continue
            cargo = [by_id[i] for i in trip['parcels']]
            if any(p.kind not in settings['vehicle_capabilities'][vehicle] for p in cargo):
                continue
            clock = max(slot * slot_units, available[vehicle])
            position = world.start
            for parcel in cargo:
                record = execute_leg(physical, planning, position, parcel.destination,
                    seed=f'{seed}-{parcel.identifier}', context=context,
                    fragile=any(p.kind == 'fragile' for p in cargo[cargo.index(parcel):]),
                    extra_rival_moves=swarm)
                clock += record['elapsed']
                base_cost += record['base_cost']
                interceptions += record['interceptions']
                replans += record['replans']
                slips += record['slips']
                position = record['position']
                routes.append(dict(slot=slot, vehicle=vehicle, parcel=parcel.identifier, **record))
                if record['reached']:
                    delivered.append(dict(parcel=parcel.identifier, arrival=clock,
                        on_time=parcel.earliest * slot_units <= clock <= (parcel.latest+1) * slot_units))
                    pending.remove(parcel.identifier)
                else:
                    break
            home = execute_leg(physical, planning, position, world.start,
                seed=f'{seed}-return-{slot}-{vehicle}-{trip["parcels"][0]}', context=context,
                extra_rival_moves=swarm)
            base_cost += home['base_cost']
            interceptions += home['interceptions']
            replans += home['replans']
            slips += home['slips']
            clock += home['elapsed']
            routes.append(dict(slot=slot, vehicle=vehicle, parcel=None, **home))
            # A stranded return cannot magically move the vehicle to the depot.
            available[vehicle] = clock if home['reached'] else float('inf')
    return dict(seed=seed, configuration=configuration, context=context, slot_units=slot_units,
                demand=len(parcels), parcels=[p.__dict__ for p in parcels],
                delivered=delivered, undelivered=sorted(set(by_id)-{r['parcel'] for r in delivered}),
                on_time_rate=sum(r['on_time'] for r in delivered)/len(parcels),
                total_route_cost=base_cost, rival_interceptions=interceptions,
                replans=replans, slips=slips, schedule_history=logs,
                events=events, closures=sorted(closures), routes=routes)
