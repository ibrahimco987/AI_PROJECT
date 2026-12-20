"""Semester dashboard. Launch with python -m streamlit run tower_app.py."""

import json

from matplotlib.figure import Figure
import numpy as np
import streamlit as st

from src.control_tower.daily import simulate_day
from src.control_tower.dispatcher import REQUESTS, TowerTools, dispatch
from src.control_tower.fleet import FleetProblem, backtracking, generate_parcels, min_conflicts
from src.control_tower.risk import PARENTS, RiskModel, RoadWorld
from src.evaluation.stamping import output_label
from src.ui.world_view import map_figure
from src.world.model import ROOT, load_official


@st.cache_resource
def load_data(modified):
    world, _ = load_official()
    settings = json.loads((ROOT/'config/project.json').read_text())['project_extension']
    model = RiskModel.load(ROOT/'experiments/output/semester/risk.json')
    return world, settings, model


def main():
    st.set_page_config(page_title='Smart City Delivery Control Tower', page_icon='🚚', layout='wide')
    st.title('Smart City Delivery Control Tower')
    try:
        stamp = output_label(False)
        st.caption(stamp)
        source = ROOT/'experiments/output/semester/risk.json'
        world, settings, model = load_data(source.stat().st_mtime_ns)
    except (OSError, ValueError) as error:
        st.error(f'Project data could not be loaded. Run python run_project.py. {error}')
        return
    with st.sidebar:
        st.header('Day settings')
        seed = int(st.number_input('Day seed', min_value=0, max_value=100000, value=0))
        configuration = st.selectbox('Configuration', ['C0', 'C1', 'C2'], index=2)
        disruptions = st.toggle('Enable generated disruptions', value=True)
        st.caption('C0 planner · C1 fleet schedule · C2 schedule and risk')
        st.caption('City eb47ac61 · 5 vehicles · capacity 5 · 2 depot bays')
        st.caption('Execution uses 600 travel-time units per slot.')
        st.caption('Original OEL dashboard · python -m streamlit run app.py')
    tabs = st.tabs(['Fleet day', 'Schedule solver', 'Delivery risk', 'AI dispatcher', 'Experiments'])
    with tabs[0]:
        left, right = st.columns([1, 1])
        if left.button('Run delivery day', type='primary'):
            with st.spinner('Scheduling and executing the fleet…'):
                st.session_state['day'] = simulate_day(world, settings, model, seed=seed,
                    configuration=configuration, disruptions=disruptions)
        if right.button('Load recorded day'):
            source = ROOT/f'experiments/output/semester/day_{seed}_{configuration}.json'
            if not disruptions:
                source = ROOT/'experiments/output/semester/normal_day.json' if seed == 0 and configuration == 'C2' else ROOT/'missing_normal_day.json'
            if source.exists():
                st.session_state['day'] = json.loads(source.read_text())
            else:
                st.warning('That seed has no recorded day. Run it using the button above.')
        day = st.session_state.get('day')
        if day:
            st.caption(f"Recorded result · seed {day['seed']} · {day['configuration']}")
            columns = st.columns(4)
            for column, label, value in zip(columns,
                    ['On-time deliveries', 'Route cost', 'Rival interceptions', 'Replans'],
                    [f"{day['on_time_rate']:.1%}", f"{day['total_route_cost']:.1f}",
                     day['rival_interceptions'], day['replans']]):
                column.metric(label, value)
            records = day['routes']
            if records:
                index = st.slider('Executed leg', 0, len(records)-1, 0)
                route = records[index]
                path = route['path']
                segments = [(a, b, abs(a[0]-b[0])+abs(a[1]-b[1]) > 2) for a, b in zip(path, path[1:])]
                st.pyplot(map_figure(world, stamp, player=path[-1],
                    rival=route['rival_path'][-1] if route['rival_path'] else None,
                    segments=segments, trail_label='Actual movement', interference=day['closures']))
                st.caption(f"Slot {route['slot']} · vehicle {route['vehicle']+1} · parcel {route['parcel']}")
            st.subheader('Disruptions and schedule changes')
            st.dataframe(day['events'], width='stretch')
            version = st.selectbox('Schedule version', range(len(day['schedule_history'])))
            history = day['schedule_history'][version]
            st.caption(f"Slot {history['slot']} · {history['status']}")
            st.dataframe([dict(parcel=i, vehicle=v+1, slot=s) for i, (v, s) in history['assignments'].items()])
            st.download_button('Download stamped day', json.dumps({**day, 'stamp': stamp}, indent=2),
                               'delivery_day.json', 'application/json')
        else:
            st.pyplot(map_figure(world, stamp))
    with tabs[1]:
        workload = st.selectbox('Workload', ['Daily · 54 parcels', 'Stress · 139 parcels'])
        algorithm = st.selectbox('CSP method', ['MRV and forward checking', 'Min-conflicts'])
        duration = st.selectbox('Travel-time units per slot', [300, 600], index=1)
        if st.button('Solve fleet schedule'):
            count = settings['parcels_per_day'] if workload.startswith('Daily') else settings['stress_test_parcels']
            with st.spinner('Solving the parcel assignments…'):
                problem = FleetProblem(world, settings, generate_parcels(world, settings, count, seed), slot_units=duration)
                result = (backtracking if algorithm.startswith('MRV') else min_conflicts)(problem, seconds=15)
            st.session_state['fleet_result'] = dict(stamp=stamp, **result,
                verified=problem.validate(result['assignments']), trips=problem.trips(result['assignments']))
        if 'fleet_result' in st.session_state:
            result = st.session_state['fleet_result']
            st.write(f"Status {result['status']} · {result['assignments_tried']} assignments tried")
            if not result['verified']:
                st.warning('This run has no complete verified schedule. Displayed trips are partial.')
            st.dataframe(result['trips'], width='stretch')
    with tabs[2]:
        st.graphviz_chart('digraph { weather -> congestion; rush_hour -> congestion; public_event -> congestion; '
                          'weather -> delay; congestion -> delay; driver_fatigue -> delay; }')
        st.caption('Binary states · 0 absent · 1 present · tables estimated from 2,400 synthetic delivery simulations')
        target = st.selectbox('Query node', list(PARENTS), index=5)
        nodes = st.multiselect('Observed nodes', [node for node in PARENTS if node != target])
        evidence = {node: st.selectbox(node, [0, 1], key='risk_'+node) for node in nodes}
        probability = model.query(target, evidence)
        st.metric(f'P({target}=1 | evidence)', f'{probability:.3f}')
        st.caption(f'Exact inference engine · {model.inference_backend}')
        if model.backend_error:
            st.warning('pgmpy could not load its numerical dependency. This session uses exact enumeration of all 64 states.')
        for node, rows in model.tables.items():
            with st.expander(f'Probability table · {node}'):
                st.dataframe(rows, width='stretch')
        risk_world = RoadWorld(world, model=model, evidence={k:v for k,v in evidence.items() if k != 'delay'})
        values = np.full(world.grid.shape, np.nan)
        for cell in world.component:
            values[cell] = risk_world.probability(cell)
        figure = Figure(figsize=(7, 5))
        ax = figure.subplots()
        heat = ax.imshow(values, vmin=0, vmax=1, cmap='YlOrRd')
        figure.colorbar(heat, ax=ax, label='P(delay)')
        ax.set(xlabel='Column', ylabel='Row', title='Spatial delay risk')
        figure.text(.5, .01, stamp, ha='center', fontsize=6)
        figure.tight_layout(rect=(0,.04,1,1))
        st.pyplot(figure)
    with tabs[3]:
        st.caption('Uses the existing LM Studio server at 127.0.0.1:1234 with qwen3-4b-instruct-2507.')
        request = st.text_area('Delivery request', value=REQUESTS[1][0])
        if st.button('Send to dispatcher'):
            tools = TowerTools(world, settings, model)
            tools.last_day = st.session_state.get('day')
            with st.spinner('Waiting for a validated tool call…'):
                result = dispatch(request, tools)
            st.session_state['dispatch_result'] = dict(stamp=stamp, **result)
            if tools.last_day:
                st.session_state['day'] = tools.last_day
        if 'dispatch_result' in st.session_state:
            st.json(st.session_state['dispatch_result'])
    with tabs[4]:
        for name in ('comparison', 'rival', 'fleet', 'fleet_600', 'dispatcher'):
            source = ROOT/f'experiments/output/semester/{name}.json'
            if source.exists():
                result = json.loads(source.read_text())
                with st.expander(name.replace('_', ' ').title()):
                    st.json(result.get('summary', {k:v for k,v in result.items() if k not in ('games','tuning')}))
        report = ROOT/'output/pdf/semester_project_report.pdf'
        if report.exists():
            st.download_button('Download project report', report.read_bytes(), report.name, 'application/pdf')


if __name__ == '__main__':
    main()
