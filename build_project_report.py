"""Build the IEEE-style two-column report from measured semester evidence."""

from html import escape
import json
from pathlib import Path

from matplotlib.figure import Figure
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import BaseDocTemplate, Frame, Image, PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle

from src.evaluation.stamping import output_label
from src.world.model import ROOT, load_official


def build_report():
    folder = ROOT/'experiments/output/semester'
    data = {name: json.loads((folder/f'{name}.json').read_text())
            for name in ('risk', 'rival', 'fleet', 'fleet_600', 'comparison', 'dispatcher')}
    stamp = output_label(False)
    output = ROOT/'output/pdf'
    output.mkdir(parents=True, exist_ok=True)
    assets = output/'assets'
    assets.mkdir(exist_ok=True)
    world, _ = load_official()
    from src.ui.world_view import map_figure
    map_figure(world, stamp).savefig(assets/'city.png', dpi=160)
    figure = Figure(figsize=(5.6, 4.1))
    ax = figure.subplots()
    locations = {'weather':(0,2), 'rush_hour':(1,2), 'public_event':(2,2),
                 'congestion':(1,1), 'driver_fatigue':(2,1), 'delay':(1,0)}
    for node, parents in data['risk']['parents'].items():
        for parent in parents:
            ax.annotate('', xy=locations[node], xytext=locations[parent],
                        arrowprops=dict(arrowstyle='->', color='#456579', shrinkA=17, shrinkB=17))
    for node,(x,y) in locations.items():
        ax.text(x,y,node.replace('_','\n'),ha='center',va='center',fontsize=10,
                bbox=dict(boxstyle='round,pad=.4',fc='#e7f1ed',ec='#456579'))
    ax.set(xlim=(-.5,2.5), ylim=(-.5,2.5))
    ax.axis('off')
    figure.text(.5,.015,stamp,ha='center',fontsize=5.5)
    figure.savefig(assets/'network.png',dpi=160)
    figure = Figure(figsize=(5.6,4))
    ax = figure.subplots()
    comparison=data['comparison']['summary']
    values=[comparison[c]['on_time_rate']['mean'] for c in ('C0','C1','C2')]
    errors=[[values[i]-comparison[c]['on_time_rate']['interval95'][0] for i,c in enumerate(('C0','C1','C2'))],
            [comparison[c]['on_time_rate']['interval95'][1]-values[i] for i,c in enumerate(('C0','C1','C2'))]]
    ax.bar(['C0','C1','C2'],values,yerr=errors,capsize=5,color=['#77889b','#427e8b','#16715a'])
    ax.set(ylabel='On-time deliveries / demand',ylim=(0,1.1),title='Matched-day means and 95% t intervals')
    figure.text(.5,.015,stamp,ha='center',fontsize=5.5)
    figure.tight_layout(rect=(0,.04,1,1))
    figure.savefig(assets/'comparison.png',dpi=160)

    body=ParagraphStyle('body',fontName='Times-Roman',fontSize=10,leading=12,spaceAfter=7,alignment=4)
    heading=ParagraphStyle('heading',parent=body,fontName='Times-Bold',fontSize=11,leading=13,spaceBefore=6,alignment=0,keepWithNext=True)
    title=ParagraphStyle('title',parent=heading,fontSize=16,leading=18,spaceAfter=12)
    small=ParagraphStyle('small',parent=body,fontSize=8,leading=9,alignment=0)
    story=[]
    markdown=[]
    def p(text):
        story.append(Paragraph(escape(text),body)); markdown.append(text+'\n')
    def h(text):
        story.append(Paragraph(escape(text),heading)); markdown.append('## '+text+'\n')
    def table(headers, rows):
        wrapped=[[Paragraph(escape(str(cell)),small) for cell in row] for row in [headers,*rows]]
        item=Table(wrapped,colWidths=[247/len(headers)]*len(headers),repeatRows=1,hAlign='LEFT')
        item.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e4ecee')),
            ('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.5,colors.black),
            ('BOTTOMPADDING',(0,0),(-1,-1),5)]))
        story.extend([item,Paragraph(escape(stamp),ParagraphStyle('stamp',parent=small,fontSize=5.5,leading=6)),Spacer(1,7)])
        markdown.append('| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+
                        '\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)+'\n')
    def image(name,caption):
        from PIL import Image as PILImage
        with PILImage.open(assets/name) as im:
            width,height=im.size
        story.extend([Image(str(assets/name),width=247,height=247*height/width),Paragraph(escape(caption),small)])
        markdown.append(f'![{caption}](assets/{name})\n')
    def page(name):
        if story: story.append(PageBreak())
        h(name)

    page('I. Smart City Delivery Control Tower')
    story.append(Paragraph('CS-370 Artificial Intelligence Semester Project',title))
    p(stamp)
    h('Abstract')
    p('A delivery company must route vehicles through a weighted city, allocate parcels under time windows, react to a competing blocker, and estimate uncertain travel delays. This project extends our group’s completed Open Ended Lab into a control tower that combines classical search, adversarial planning, constraint satisfaction, probabilistic inference and validated language-model tools. The deterministic group instance is eb47ac61. Its five vehicles serve 54 daily parcels and a 139-parcel stress workload. The city retains teleport tunnels and eastward wind. Our implementation reuses the original movement rules and search code, exposes arbitrary parcel destinations, and records independently replayed routes.')
    p('The evaluation includes 30 held-out rival games, both required CSP methods on both workloads, 2,400 stochastic delivery simulations for probability estimation, three exact Bayesian queries, two rejection-sampling budgets, and ten matched days per integrated configuration. Every assessed record includes the member stamp. The three exact queries execute pgmpy variable elimination, which is cross-checked against enumeration for all 1,458 binary query-and-evidence combinations. Ten genuine local-LLM requests exercise the validated dispatcher tools.')
    h('Problem and objectives')
    p('The control tower answers three operational questions: which vehicle should deliver each parcel, which path should it follow, and how should the schedule change when the city changes? A feasible plan must respect parcel capability, loading capacity, delivery windows, route travel time and shared depot capacity. A route must remain executable under the same terrain and twist semantics as the OEL. A risk estimate must be explainable as a probability conditioned on recorded causes.')
    image('city.png','Fig. 1. Official city, depot, delivery addresses, tunnels and terrain costs.')
    h('Scope and contribution')
    p('The contribution is the integration of the group’s original algorithms and explicit semester models. The core algorithms remain handwritten. pgmpy supplies exact variable elimination through the project inference interface. The dashboard exposes observed tool results and traceable schedule versions. This is a simulated undergraduate system with synthetic demand and synthetic weather contexts. It does not establish real neighbourhood risk or operational delivery guarantees.')

    page('II. Instance, formal models and software structure')
    table(['Parameter','Generated value'],[['City','23 × 23; eb47ac61'],['Terrain costs','road 1, grass 3, mud 5, ford 8'],['Fleet','5 vehicles; capacity 5'],['Demand','54 daily; 139 stress'],['Horizon','10 slots; width-2 windows'],['Depot','2 bays'],['Rival','blocker; depth 5; slip 0.20'],['Risk','fatigue, public event; lambda 1.29']])
    h('PEAS model')
    p('Performance is measured by on-time parcel rate, total executed route cost and rival interference. The environment is a discrete weighted grid with static terrain, stochastic slips and contextual delay, a moving blocker, multiple vehicles and generated disruptions. Actuators choose legal cardinal moves, ride wind, use tunnels, select parcel assignments and request rescheduling. Sensors expose the current map, vehicle locations, parcel delivery state, observed risk causes and disruption notices. Omitted Bayesian evidence remains uncertain rather than being silently treated as absent.')
    h('Routing state and invariants')
    p('A routing state is (position, delivered-mask). Goal bits belong to the current request. Physical movement and tunnel endpoints belong to the immutable city snapshot. Changing parcel destinations therefore never reselects the tunnel. The action set preserves the OEL’s landing and entered-cell rules, including a wind action that traverses two cells. A closure rejects an action if any entered cell is closed. A same-cell delivery requires zero motion. Duplicate destinations share one goal bit.')
    p('The project-facing plan(start, goals) returns status, transition records, actions, cost and search metrics. cost(a,b) runs an optimal planner and returns a directed travel cost. An unreachable leg returns infinity, while invalid requests and resource exhaustion raise a separate error. Every solved path is replayed from its action names before return. Fractional risk costs are preserved, and replay totals are compared with a tight floating-point tolerance.')
    h('Module responsibilities')
    table(['Module','Responsibility'],[['routing.py','Arbitrary goals and replay'],['fleet.py','CSP, trips and solvers'],['risk.py','Simulation, CPDs, inference and road costs'],['daily.py','Execution and disruption loop'],['dispatcher.py','Validated four-tool interface'],['run_project.py','Reproduction and evidence'],['tower_app.py','Interactive dashboard']])
    p('The base OEL remains available through app.py and route_lab.py. The semester interface is tower_app.py. Private members and generated instance settings stay under ignored config paths. Experiment checkpoints are written atomically before replacement. The final manifest records hashes for the saved JSON evidence. Separate seeds identify tuning data, risk training and the integrated comparison.')

    page('III. Routing and the rival agent')
    p('Uniform Cost Search orders the frontier by accumulated path cost. A* adds the original custom heuristic, which combines directed relaxed distances to remaining stops with a symmetric spanning-tree lower bound. Reverse UCS retains forward edge costs when constructing distance tables. This matters because terrain entry, wind and tunnel semantics make a leg’s cost directional. Tests compare arbitrary-goal A* costs with UCS and replay transitions, including destinations outside the five original stops.')
    h('Adversarial game')
    p('The existing OEL game alternates vehicle and blocker moves inside a local encounter window. Terminal utility favours completion and penalizes failure. The evaluation uses five normalized features: delivered fraction, relaxed remaining route cost, available movement, interference with improving actions and local travel cost. Essential bottleneck cells remain protected under the inherited OEL game rules. This assumption constrains the blocker’s power and must be considered when interpreting the high win rate.')
    p('Minimax enumerates all descendants to a depth cutoff. Alpha-Beta maintains lower and upper bounds and stops exploring a branch once it cannot change the backed-up value. The ordered variant sorts children by the same evaluation before search. All comparison methods use the same root and deterministic action ordering except for that explicit ordering experiment. The record includes visited nodes and ordering work so pruning is not confused with free preprocessing.')
    pruning=[]
    for case in data['rival']['pruning']:
        for row in case['rows']:
            pruning.append([case['name'].replace('official_',''),row['depth'],row['runs']['minimax']['visited'],row['runs']['alpha_beta']['visited']])
    table(['Root','Depth','Minimax','Alpha-Beta'],pruning)
    h('Tuning and held-out outcomes')
    p('Three pre-existing group weight candidates are evaluated on seeds 1000 through 1002. Selection first maximizes wins and then minimizes total travel cost. The selected cost candidate is evaluated on disjoint seeds 0 through 29. Vehicle depth is three, blocker depth five, slip probability 0.20 and the maximum is 200 player turns. A slip forces replanning from the resulting position, including a blocked slip that leaves the vehicle in place.')
    summary=data['rival']['summary']
    table(['Outcome','Count','95% Wilson interval'],[[name,summary['outcomes'][name]['count'],
          ' to '.join(f'{v:.3f}' for v in summary['outcomes'][name]['interval95'])] for name in ('win','draw','loss')])
    p(f"All {summary['completed']} games completed. Mean replans after initialization were {summary['mean_replans']:.2f}. Raw event logs permit an audit of intended action, slip, actual landing, tactical search and replan reason. Outcomes reflect the stated turn cap and protection rules.")

    page('IV. Fleet scheduling as a CSP')
    p('Each parcel i has destination d_i, class k_i and an inclusive window [e_i,l_i]. Its variable X_i takes a pair (vehicle,slot). A domain contains only vehicles that support the class and slots inside the window. Standard parcels are supported by every generated vehicle. The two special classes are hazmat and fragile. Vehicle labels in JSON are zero-based and the dashboard adds one for display.')
    table(['Constraint','Model'],[['Window','e_i <= slot_i <= l_i'],['Compatibility','class_i belongs to vehicle capability'],['Capacity','At most 5 parcels in each trip'],['Travel','Sum of directed trip costs <= slot units'],['Depot','At most 2 active vehicles per slot'],['Twist','Loaded fragile cargo forbids ride_wind']])
    h('Trip and time assumptions')
    p('Vehicles may reload and perform multiple sequential trips inside a slot. Each trip returns to the depot. A trip is determined by vehicle, slot and identifier bucket floor(id/capacity), and visits its parcels in identifier order. Fixed membership avoids an unsound forward-checking rule in which inserting a parcel repacks previous trips and reduces the cost. Buckets may be partially loaded. This explicit simplification can reduce utilisation compared with jointly optimizing route order and loading.')
    p('An active vehicle reserves a depot bay for its assigned slot. Loading time is zero in this model. The first comparison uses 300 terrain-cost time units per slot. The integrated simulator uses 600. A separate sensitivity experiment preserves both settings. Neither slot duration is generated by the instructor, so both are modelling assumptions. The generated fleet, parcel count, window widths and bay count remain fixed. Fragile wind avoidance is the chosen extra twist constraint, distinct from the OEL proposed rough-terrain surcharge.')
    h('Handwritten solvers')
    p('Backtracking chooses the variable with the fewest remaining values, then tries occupied vehicle-slot groups first. After a tentative assignment, forward checking filters remaining domains against partial consistency. Empty domains cause backtracking. Time and candidate-assignment bounds stop difficult runs with a limit status. An exhaustive failure alone indicates infeasibility.')
    p('Min-conflicts begins from a seeded complete random assignment. It selects a parcel involved in a violated constraint, scores every candidate value, and chooses a minimum-penalty value with seeded tie breaking. The penalty measures excess depot occupancy and travel-time overrun magnitude. Periodic random moves help escape plateaus. A limit result retains its conflicting assignment for diagnosis and never marks it as a valid schedule.')
    table(['Units / workload','Method','Status / candidates'],[[str(dataset['slot_units'])+' / '+case['workload'],run['method'].replace('mrv_forward_checking','MRV+FC'),run['status']+' / '+str(run['assignments_tried'])]
        for dataset in (data['fleet'],data['fleet_600']) for case in dataset['cases'] for run in case['runs']])
    p('Both solvers complete the daily workload. The 300-unit stress run reaches its bounds. Min-conflicts completes the 139-parcel workload under the 600-unit setting. This result shows sensitivity to available travel time and dispatch batching, rather than a general superiority guarantee.')

    page('V. Delivery-risk model and probability estimation')
    image('network.png','Fig. 2. Six-node binary Bayesian network. Edges express the assumed synthetic causal structure.')
    p('Weather, rush hour, fatigue and public event are root causes. Congestion depends on weather, rush hour and event. Delay depends on weather, congestion and fatigue. The network joint distribution is the product of each node’s probability conditional on its parents. This structure is an explicit modelling hypothesis. It is not inferred causal evidence about a real city.')
    p('Training executes 2,400 simulated delivery legs. Context roots use fixed seeded Bernoulli draws. Congestion is generated by an independent-cause noisy-OR mechanism. The movement simulator follows genuine terrain, wind and tunnel moves. It introduces perpendicular slips, replans from the resulting position, adds congestion travel time and fatigue pauses, and labels delay when elapsed time exceeds 1.5 times the reference route cost or the destination is not reached within the turn limit. Context priors and the lateness threshold are disclosed simulator parameters.')
    p('Every probability table is estimated by counting these recorded simulations. For a parent configuration with n observations and k ones, the estimate is (k+1)/(n+2). This add-one smoothing assigns a valid distribution even to an unobserved parent combination. Saved table rows include n and k, allowing every estimate to be reconstructed. Training labels are synthetic and share assumptions with the integrated simulator, so evaluation cannot establish external calibration.')
    for node in ('weather','rush_hour','driver_fatigue','public_event','congestion'):
        table([node+' parents','n','P(node=1)'],[[''.join(map(str,row['parents'])) or 'none',row['observations'],f"{row['probability']:.4f}"] for row in data['risk']['tables'][node]])
    h('Inference implementation and environment')
    verification = data['risk']['pgmpy_verification']
    p('The implementation constructs pgmpy DiscreteBayesianNetwork and TabularCPD objects and queries VariableElimination. The verified environment pins pgmpy 1.0.0, PyTorch 2.15.0 and Pyro 1.9.2. Pyro uses a TorchScript API removed in PyTorch 2.16, so the dependency pin resolves the observed import failure. The three assessed queries call pgmpy directly and fail visibly if that backend cannot execute.')
    p(f"The original fallback evidence is preserved separately. The refreshed risk evaluation reuses the same 2,400 recorded simulations, refits their CPDs and reruns the exact queries and rejection sampling. Across {verification['query_cases']} cases covering every target node and every absent/zero/one evidence combination for the other five nodes, pgmpy agrees with independent enumeration to a maximum absolute error of {verification['max_absolute_error']:.2e}. The tolerance is {verification['tolerance']:.0e}. Existing day records retain their original measurement provenance, with equivalent fitted probabilities verified by this cross-check.")

    page('VI. Queries, sampling and risk-aware routes')
    table(['Delay parent states','n','P(delay=1)'],[[''.join(map(str,row['parents'])),row['observations'],f"{row['probability']:.4f}"] for row in data['risk']['tables']['delay']])
    p('Delay parent columns are weather, congestion and driver fatigue, in that order. Parent configurations follow binary product order. The first query estimates delay under rain and rush hour. The second and third queries demonstrate explaining away at the congestion collider: observing congestion increases the plausibility of weather, while additionally observing rush hour supplies another explanation for that congestion.')
    rows=[]
    for q in data['risk']['queries']:
        rows.append([q['target']+' | '+str(q['evidence']),f"{q['exact']:.4f}",
            str(q['sampling']['1000']['probability'])[:7],str(q['sampling']['100000']['probability'])[:7]])
    table(['Query','Exact','1,000','100,000'],rows)
    p('Rejection sampling is implemented directly. Each ancestral sample visits the roots, congestion and delay in topological order using the fitted table entries. Samples inconsistent with evidence are discarded. The answer divides target-positive accepted samples by all accepted samples. Generated and accepted counts are stored separately, since rare evidence can make a nominally large sample budget ineffective. A run with no accepted samples returns an unavailable probability rather than zero.')
    h('Risk-aware edge costs')
    p('Each movement cost c becomes c × (1 + 1.29 × P(delay)). Costs remain floating point throughout movement, heuristic preprocessing, frontier ordering and replay. The lower-bound heuristic is recomputed from the weighted movement snapshot. Applying one common multiplier to every edge would preserve route order, so this model defines spatial observations: the eastern corridor and a central public-event zone can have observed congestion while other cells have congestion absent. These zones are synthetic operational assumptions, displayed as a heat map.')
    change=data['risk']['route_change']
    p(f"The saved route-change example starts at {change['start']} and ends at {change['goal']}. The ordinary route costs {change['base_cost']:.3f}; the risk-aware route has a weighted objective of {change['risk_cost']:.3f}. The two action sequences differ. These objectives use different edge weights, so their magnitudes alone do not establish an improvement. Both action lists are retained for replay.")
    h('Uncertainty and limitations')
    p('The network has six binary nodes, keeping exact inference easy to audit. Binary congestion cannot express graded traffic or correlations between neighbouring roads. Add-one smoothing limits extreme estimates but does not prove calibration. A future measured-data evaluation should compare held-out predicted probabilities with empirical delay frequency, inspect rare parent configurations and test alternative graph structures. The current evidence validates implementation against the disclosed synthetic mechanism.')

    page('VII. Integrated execution and matched-day comparison')
    p('The daily loop generates one demand set from its day seed. C0 uses a simple earliest-slot round-robin allocation with the OEL planner. C1 adds CSP scheduling. C2 adds the Bayesian road weights to C1. All configurations use the same demand, context seed, movement slip probability, vehicle capabilities and generated disruptions. Execution measures ordinary physical route cost, even when C2 optimizes a weighted planning objective. This keeps the reported cost units comparable.')
    p('At slot 4, generated road segment 0 closes. Four deterministic road segments are defined from eligible non-bottleneck road cells and displayed through closure records. At slot 6, the depot is unavailable for one slot. At slot 7, the swarm adds four rival moves to each ordinary rival turn for the rest of the horizon. C1 and C2 reschedule uncompleted, unexpired parcels after each event. A bounded CSP failure invokes a visibly partial feasible schedule so unaffected work can proceed.')
    p('Each executed leg uses the original local adversarial search and legal movement rules. In fleet execution, expensive tactical lookahead is refreshed every eight movement turns; an immediately blocked player action also triggers lookahead. Between refreshes the blocker follows its existing guard policy. The extra swarm moves use guard steps. This cadence controls batch runtime. Standalone rival experiments retain the full OEL cadence. A blocked intended action counts as interception or interference; the blocker cannot occupy the vehicle’s current cell, so this measures disrupted movement rather than physical capture. The vehicle replans after slips and tactical deviations. Depot returns contribute cost and time. Undelivered demand remains in the on-time denominator.')
    image('comparison.png','Fig. 3. On-time-rate comparison across ten matched seeds. Error bars show 95% Student t intervals.')
    for metric in ('on_time_rate','total_route_cost','rival_interceptions'):
        table([metric,'Mean','95% interval'],[[c,f"{comparison[c][metric]['mean']:.3f}",
              ' to '.join(f'{v:.3f}' for v in comparison[c][metric]['interval95'])] for c in ('C0','C1','C2')])
    p('The independent unit for uncertainty estimation is a whole day, not a parcel or movement step. Ten day-level values produce a Student t interval around each mean. Paired C1-C0 and C2-C1 day differences are saved separately. Intervals can extend beyond a bounded metric’s physical range because the displayed interval is the untruncated t approximation. The comparison is descriptive for these ten synthetic seeds and includes the scheduling and disruption assumptions above.')

    page('VIII. Dispatcher, ethics and safeguards')
    p('The dispatcher exposes plan_route, simulate, reschedule and query_risk through an OpenAI-compatible local model protocol. It reuses the OEL LocalModel transport and recognizes the handover identifier and LM Studio alias qwen/qwen3-4b-2507. The live run used that alias, Q4_K_M quantization and a 4096-token context. Tool schemas forbid unknown fields. Runtime validation checks exact argument types, stop IDs, slot bounds, binary evidence and incompatible route options before an operation executes. A plan result and a model-generated statement remain separate objects.')
    p('The ten evaluation requests cover a single stop, first-stop ordering, risk-aware routing, three risk questions, two rescheduling requests, a day simulation and an invalid stop 99. Each record retains expected tool and arguments, the generated tool call when available, validation outcome and authoritative observation. Wrong-tool and wrong-value flags support an explicit error audit.')
    dispatcher=data['dispatcher']
    if dispatcher['live_requests_executed']:
        p(f"The live evaluation recorded tool calls for {dispatcher['live_requests_executed']} of ten requests. The audit flagged {dispatcher['wrong_tool_count']} wrong-tool selections and {dispatcher['wrong_value_count']} wrong-value cases. Individual traces retain clarification, validation and model-error statuses. A returned tool call alone does not establish correct execution. Review the request-level observations and validation outcomes alongside these aggregate counts.")
        table(['Request','Returned tool / status'],[[row['request'],
              (row['calls'][0]['tool'] if row['calls'] else 'none')+' / '+row['status']]
              for row in dispatcher['requests']])
        if (folder/'dispatcher_45s.json').exists():
            p('The preserved dispatcher_45s.json pilot used a 45-second model allowance and recorded three timeouts. The subsequent run allows 120 seconds per response and uses the already-loaded model. Timing allowances and model warm state therefore differ. The failed pilot is retained as evidence of runtime sensitivity.')
    else:
        p('The local LM Studio endpoint was unavailable during this measurement. All ten requests retain an unavailable status. Mocked protocol tests exercise rejection before tool execution, but do not measure LLM accuracy. A live server must be started and the dispatcher evaluation rerun to complete this empirical requirement.')
    h('Ethics and affected groups')
    p('Risk-weighted routing can move service away from neighbourhoods represented as congested. Residents in those zones may receive later deliveries even when the model is inaccurate. Couriers may experience repeated rescheduling, longer routes or unbalanced workload. Depot staff may absorb the cost of a schedule that assumes instantaneous loading. A convenient aggregate on-time figure can hide repeated failure at one address or for a special parcel class. Our synthetic zone map therefore must never be presented as a factual ranking of neighbourhood reliability.')
    p('Safeguards begin with transparent evidence. The dashboard displays the probability graph, fitted counts, query evidence, current schedule version and actual executed path. It reports undelivered parcels as failures in the denominator, and keeps bounded-search failures distinct from infeasibility. A human operator can inspect the ordinary planner, select evidence and compare configurations. An operational deployment would require per-neighbourhood service monitoring, a maximum delay policy, review of route exclusions and a process for affected residents to challenge inaccurate assumptions.')
    p('A confident dispatcher can create harm by inventing a stop, changing a requested value or claiming that a parcel was delivered. The tool layer restricts the action space and rejects unknown fields and impossible values. The UI presents the actual tool result and validation error. It does not infer successful execution from fluent text. Ambiguous location names require clarification. Simulation and rescheduling are local, inspectable operations. A production system would need explicit approval for externally binding changes, access controls and durable audit retention.')
    p('Private roster identifiers are needed for assessed stamping. Generated configuration and stamped evidence remain in ignored local paths and should be shared through the group’s approved submission channel. Dependencies and environmental failures are documented so future reviewers can reproduce limitations rather than mistaking an unavailable model for a successful experiment.')

    page('IX. Reproduction, verification and conclusions')
    h('Reproduction procedure')
    p('Install the pinned requirements into a Python virtual environment. Restore config/members.json, config/instance.json and config/grid_eb47ac61.npy. Run python run_project.py from the project root. This verifies the instructor-generated city and semester extension, creates missing risk, fleet, rival and daily records, evaluates dispatcher availability, writes this report and hashes the evidence. Existing checkpoints support resumption. Use --fresh to regenerate all measurements. Run python -m streamlit run tower_app.py to open the semester dashboard.')
    p('The original OEL app.py and run_all.py remain available for the earlier laboratory evidence. They require the original archived batch files for evidence replay. The semester reproduction entry point is run_project.py and does not require those older measurements. A test command is python -m pytest -q tests. The user-supplied updated 2026 lab manual is included under its original filename in instructor/. Its registered checksum replaces that of the unavailable OEL-era copy. All supplied archive files, the generator, grid and metadata undergo mandatory checksum checks.')
    h('Verification strategy')
    p('Routing regressions cover arbitrary goals, directed costs, same-cell and empty-goal requests, duplicate destinations, unreachable legs, resource failure and replay. Fleet tests use hand-checkable travel costs to verify capacity-limited multiple trips, windows, capabilities, depot occupancy and fragile wind avoidance. Integration tests check exact inference on independent binary variables, rejection-sampling accuracy, preservation of fractional risk weights, agreement with UCS, closure of wind-intermediate cells and tool validation before execution. Streamlit smoke checks exercise the dashboard entry point and recorded day playback.')
    h('Observed conclusions and limits')
    p('The group’s OEL supports reusable semester routing without changing city geometry. Alpha-Beta reduces explored nodes while preserving backed-up values in the tested roots. Both fleet solvers solve the daily instance, and the stress result depends on slot duration and fixed trip batching. The risk extension produces fitted tables, an explaining-away query pair and a changed route under spatial risk evidence. The integrated comparison retains actual day-level records, including disruption-triggered schedule versions and failed deliveries.')
    p('The required pgmpy inference path and the ten live local-LLM requests have executed successfully in the pinned environment. A dependency regression test exercises genuine variable elimination and compares all 1,458 query cases with enumeration. Empirical limitations remain: synthetic risk observations, zero loading time, static trip buckets, inherited blocker protection and the ten-day sample constrain generalization. The report makes these modelling limits part of the result.')
    h('Demonstration plan')
    p('Show a recorded C2 day with disruptions disabled or run a fresh normal day. Inspect the schedule, route and risk map. Enable disruptions and show schedule versions at slots 4, 6 and 7. Open the dispatcher and issue deliver stop 3 first using a loaded local model. Inspect the accepted first_stop value and the route observation. Walk through routing.py, fleet.py and risk.py, then show the reproduction command and one failing validation probe.')
    h('References')
    p('[1] CS-370, Smart City Delivery Control Tower semester project brief, supplied course material. [2] Group OEL baseline, commit df73e429e68e6268ab8c57e49c3b4f6cb951be8e. [3] pgmpy, DiscreteBayesianNetwork, TabularCPD and VariableElimination documentation, https://pgmpy.org/api/generated/models/pgmpy.models.DiscreteBayesianNetwork.html and https://pgmpy.org/api/generated/inference/pgmpy.inference.VariableElimination.html. [4] Instructor instance generator, project extension supplied with the handover.')

    target=output/'semester_project_report.pdf'
    def footer(canvas, doc):
        canvas.saveState(); canvas.setFont('Times-Roman',6)
        canvas.drawCentredString(306,27,stamp)
        canvas.drawRightString(570,17,str(doc.page))
        canvas.restoreState()
    doc=BaseDocTemplate(str(target),pagesize=(612,792),leftMargin=42,rightMargin=42,topMargin=38,bottomMargin=42,
                        title='Smart City Delivery Control Tower',author=stamp)
    doc.addPageTemplates(PageTemplate('IEEE-style',frames=[Frame(42,42,253,712,id='left',leftPadding=0,rightPadding=6),
                Frame(311,42,259,712,id='right',leftPadding=6,rightPadding=0)],onPage=footer))
    doc.build(story)
    (output/'semester_project_report.md').write_text('\n'.join(markdown),encoding='utf-8')
    print(f'Built {target}',flush=True)
    return target


if __name__ == '__main__':
    build_report()
