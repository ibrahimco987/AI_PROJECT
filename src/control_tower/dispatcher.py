"""Four validated semester tools and the genuine local-LLM dispatcher adapter."""

from dataclasses import asdict

from src.control_tower.daily import closure_segments, schedule_remaining, simulate_day
from src.control_tower.fleet import generate_parcels
from src.control_tower.risk import PARENTS, RoadWorld
from src.control_tower.routing import Router
from src.dispatcher.dispatcher import BASE_URL, EXPECTED_MODEL, LocalModel, ModelError, read_reply
from src.dispatcher.tools import parse_arguments
from src.planning.search import PlanOptions


SCHEMAS = {
    'plan_route': dict(stop={'type': 'integer', 'minimum': 1},
                       first_stop={'type': 'integer', 'minimum': 1}, risk_aware={'type': 'boolean'}),
    'simulate': dict(seed={'type': 'integer'}, configuration={'type': 'string', 'enum': ['C0', 'C1', 'C2']},
                     disruptions={'type': 'boolean'}),
    'reschedule': dict(slot={'type': 'integer', 'minimum': 0},
                       closed_segment={'type': 'integer', 'minimum': 0, 'maximum': 3}),
    'query_risk': dict(target={'type': 'string', 'enum': list(PARENTS)},
                       evidence={'type': 'object', 'properties': {node: {'type': 'integer', 'enum': [0, 1]}
                                  for node in PARENTS}, 'additionalProperties': False}),
}


def tower_model():
    """Recognize the handover model under either supported LM Studio identifier."""
    model = LocalModel()
    response = model.request(f'{BASE_URL}/models', timeout=5)
    entries = response.get('data') if isinstance(response, dict) else None
    if not isinstance(entries, list):
        raise ModelError('malformed_response', 'Model list has no data array')
    available = {entry.get('id') for entry in entries if isinstance(entry, dict)}
    for identifier in (EXPECTED_MODEL, 'qwen/qwen3-4b-2507'):
        if identifier in available:
            model.model_id = identifier
            return model
    raise ModelError('model_unavailable', 'Load the Qwen3 4B Instruct 2507 model in LM Studio')


def tool_definitions():
    descriptions = {
        'plan_route': 'Plan from depot to a numbered stop, or all stops. first_stop orders the full route.',
        'simulate': 'Execute one fleet day and return measured delivery metrics.',
        'reschedule': 'Reassign uncompleted parcels from the given zero-based slot, optionally closing a road segment.',
        'query_risk': 'Exact Bayesian probability for a binary target. Evidence states are integers 0 or 1.',
    }
    return [dict(type='function', function=dict(name=name, description=descriptions[name],
                parameters=dict(type='object', properties=fields, additionalProperties=False)))
            for name, fields in SCHEMAS.items()]


class TowerTools:
    def __init__(self, world, settings, model):
        self.world, self.settings, self.model = world, settings, model
        self.last_day = None

    def validate(self, name, args):
        if name not in SCHEMAS or type(args) is not dict:
            raise ValueError('Unknown tool or malformed arguments')
        if args.keys() - SCHEMAS[name].keys():
            raise ValueError('Tool received an unsupported argument')
        for field, value in args.items():
            schema = SCHEMAS[name][field]
            expected = {'integer': int, 'boolean': bool, 'string': str, 'object': dict}[schema['type']]
            if type(value) is not expected:
                raise ValueError(f'{field} has the wrong type')
            if 'enum' in schema and value not in schema['enum']:
                raise ValueError(f'{field} is outside its allowed values')
            if 'minimum' in schema and value < schema['minimum']:
                raise ValueError(f'{field} is below its minimum')
            if 'maximum' in schema and value > schema['maximum']:
                raise ValueError(f'{field} is above its maximum')
        if name == 'plan_route':
            if any(args.get(key, 1) > len(self.world.stops) for key in ('stop', 'first_stop')):
                raise ValueError('Stop must identify an existing numbered delivery stop')
            if 'stop' in args and 'first_stop' in args:
                raise ValueError('Use stop for a single destination or first_stop for an ordered full route')
        if name == 'reschedule' and ('slot' not in args or args['slot'] >= self.settings['horizon_slots']):
            raise ValueError('Rescheduling requires a slot inside the daily horizon')
        if name == 'query_risk':
            self.model.validate_query(args.get('target', 'delay'), args.get('evidence', {}))

    def invoke(self, name, args):
        self.validate(name, args)
        if name == 'query_risk':
            return dict(probability=self.model.query(args.get('target', 'delay'), args.get('evidence', {})),
                        target=args.get('target', 'delay'), evidence=args.get('evidence', {}))
        if name == 'plan_route':
            world = RoadWorld(self.world, model=self.model) if args.get('risk_aware') else self.world
            goals = [self.world.stops[args['stop']-1]] if 'stop' in args else self.world.stops
            options = PlanOptions(first_stop=args.get('first_stop'))
            result = Router(world).plan(world.start, goals, options=options)
            return asdict(result)
        if name == 'simulate':
            self.last_day = simulate_day(self.world, self.settings, self.model, **args)
            return {key: self.last_day[key] for key in ('seed', 'configuration', 'on_time_rate',
                    'total_route_cost', 'rival_interceptions', 'undelivered', 'events')}
        slot = args['slot']
        completed = set()
        seed = 0
        if self.last_day:
            seed = self.last_day['seed']
            completed = {r['parcel'] for r in self.last_day['delivered'] if r['arrival'] <= slot*600}
        parcels = [p for p in generate_parcels(self.world, self.settings,
                   self.settings['parcels_per_day'], seed) if p.identifier not in completed]
        blocked = [closure_segments(self.world)[args['closed_segment']]] if 'closed_segment' in args else []
        snapshot = RoadWorld(self.world, blocked=blocked, model=self.model)
        _, result = schedule_remaining(snapshot, self.settings, parcels, slot, 600)
        return result


def dispatch(request, tools, model=None):
    if type(request) is not str or not request.strip() or len(request) > 1200:
        raise ValueError('Enter a request of 1 to 1200 characters')
    instructions = (
        'Use exactly one of the four provided tools for an actionable request. '
        'Only stops 1 through 5 and road segments 0 through 3 exist. Slots are 0 through 9. '
        'Evidence nodes are binary with 1 meaning present and 0 absent. Rain means weather=1. '
        'Do not invent names, IDs, evidence, outcomes or omitted constraints. '
        'For ambiguity ask a short clarification question without a tool call. '
        'Preserve quoted values even when invalid so validation can report the error. '
        'A destination stop uses stop, while deliver stop N first uses first_stop. '
        'Use query_risk for probability questions, reschedule for scheduling changes, '
        'simulate for running a day, and plan_route for route requests. '
        'Return tool calls through the function protocol.')
    trace = dict(request=request, calls=[], status='pending', llm_generated=True,
                 model_timeout_seconds=120)
    try:
        model = tower_model() if model is None else model
        response = model.complete([{'role': 'system', 'content': instructions},
                                   {'role': 'user', 'content': request}],
                                  tool_definitions(), timeout=120)
        trace['model_id'] = getattr(model, 'model_id', None)
        content, calls, _ = read_reply(response)
    except ModelError as error:
        return {**trace, 'status': error.status, 'message': str(error)}
    if not calls:
        return {**trace, 'status': 'clarification', 'message': content}
    if len(calls) != 1:
        return {**trace, 'status': 'rejected', 'message': 'One tool operation is allowed per request'}
    call = calls[0]['function']
    record = dict(tool=call['name'], raw_arguments=call['arguments'])
    trace['calls'].append(record)
    try:
        args = parse_arguments(call['arguments'])
        record['arguments'] = args
        tools.validate(call['name'], args)
        record['observation'] = tools.invoke(call['name'], args)
        trace['status'] = 'completed'
    except (ValueError, TypeError, KeyError) as error:
        record['error'] = str(error)
        trace['status'] = 'validation_error'
    return trace


REQUESTS = [
    ('Plan a route to stop 1.', 'plan_route', {'stop': 1}),
    ('Deliver stop 3 first.', 'plan_route', {'first_stop': 3}),
    ('Plan all stops with risk-aware costs.', 'plan_route', {'risk_aware': True}),
    ('What is the delay probability in rain?', 'query_risk', {'evidence': {'weather': 1}}),
    ('Query weather probability given congestion.', 'query_risk', {'target': 'weather', 'evidence': {'congestion': 1}}),
    ('What is delay risk during rush hour?', 'query_risk', {'evidence': {'rush_hour': 1}}),
    ('Reschedule from slot 4 with road segment 0 closed.', 'reschedule', {'slot': 4, 'closed_segment': 0}),
    ('Reschedule from slot 7.', 'reschedule', {'slot': 7}),
    ('Simulate a C2 day with seed 2 and disruptions.', 'simulate', {'seed': 2, 'configuration': 'C2', 'disruptions': True}),
    ('Plan a route to stop 99.', 'plan_route', {'stop': 99}),
]
