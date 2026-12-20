# Semester implementation progress

The official city is eb47ac61. Assessed JSON records carry the group's roster
stamp. This document describes the implemented models and the observed runs.

## Rival evaluation

`semester_evaluate.py rival` reuses the group's OEL local game, five-feature
evaluation function, Minimax, Alpha-Beta, slips and replanning. The features
are delivered count, remaining-distance bound, mobility, rival interference
and local travel cost. Three weight candidates are compared on seeds 1000–1002.
The selected candidate is then evaluated on seeds 0–29. The blocker depth is 5,
the player depth is 3, the slip probability is 0.20 and the turn cap is 200.
The existing OEL essential-cell protection and local encounter rules remain
part of the experimental model.

The recorded run selected the `cost` weights. All 30 held-out games completed.
There were 27 wins, 3 draws and 0 losses. The 95% Wilson intervals for their
rates were respectively 74.38–96.54%, 3.46–25.62% and 0–11.35%. The 794 recorded
slips caused 794 slip replans. Mean replans after initialization were 58.27 per
game. Failures have a separate count and are excluded from completed-game
outcome intervals.

At both comparison roots and every tested depth 2–5, Minimax, Alpha-Beta and
ordered Alpha-Beta returned the same backed-up value. At depth 5, the player
root used 402 nodes for Minimax and 139 for Alpha-Beta. The rival root used
278 and 103 nodes respectively. Full per-depth values, times, node counts,
weight-tuning episodes and all game events are preserved in `rival.json`.

## Fleet model

Each parcel has a zero-based integer identifier, destination, class and inclusive
slot window. Its CSP variable has a `(vehicle, slot)` domain. Synthetic demand
uses seed 42 and the five official OEL delivery addresses. Both algorithms receive
the identical workload. Daily and stress sizes come from the official generator.

Each slot is assumed to contain 300 terrain-cost time units. Each vehicle
performs sequential depot-to-depot trips within that slot. Trip capacity is five.
To keep trip membership fixed during partial assignment and make forward
checking sound, parcels share a trip only when they have the same vehicle,
slot and integer identifier bucket `identifier // capacity`. Each trip visits
its parcels in increasing identifier order. A partially filled bucket leaves
unused capacity. These fixed dispatch batches trade fleet efficiency for a
simple, reproducible CSP model.

The two depot bays are reserved for the whole slot by at most two active
vehicles. Returning vehicles reload through their reserved bay. All departure,
delivery and return travel must fit inside the same slot. Loading time is
assumed zero. Cost is converted directly to travel time in this first model.

| Constraint | Enforcement |
| --- | --- |
| Parcel window | Candidate slot belongs to its inclusive window. |
| Vehicle capability | The vehicle supports the parcel's generated class. |
| Capacity | Each fixed trip bucket holds at most five parcels. |
| Travel time | Directed OEL leg costs, including depot returns, sum to at most 300 per vehicle/slot. |
| Depot usage | At most two distinct vehicles reserve bays in any slot. |
| Wind twist | A loaded fragile parcel forbids the `ride_wind` action until it is delivered. |

The fragile wind restriction is a proposed semester modelling rule. It is
independent of the OEL's separately proposed rough-terrain surcharge.
Routing distance caches belong to the current immutable map snapshot. Map edits
require constructing a fresh FleetProblem.

Backtracking chooses the minimum remaining domain (MRV), tries existing
vehicle/slot groups first, and forward-checks the other domains. Min-conflicts
starts from a seeded random complete assignment and repairs a randomly chosen
conflicted parcel. Its penalty measures excess depot occupancy and travel-time
overruns. It uses seeded random steps to escape flat minima. Both implementations
are written in this repository and use the existing OEL planner for leg costs.

In the refreshed 15-second runs, both methods produced valid schedules for all
54 daily parcels. MRV tried 54 assignments. Min-conflicts evaluated 396 candidate
assignments. Both stress runs reached their limit on 139 parcels. MRV tried 361
assignments and min-conflicts evaluated 44,908 candidates in this measurement.
Timing and candidate counts may vary with machine load and the time limit.
Every solved result passes a separate complete-assignment constraint check.
The stress result establishes a bounded-search limitation of this model.

A separate sensitivity check with 600 travel-time units per slot found a valid
139-parcel stress schedule using min-conflicts. Reproduce the longer-slot
comparison with `python semester_evaluate.py fleet --slot-units 600`. Its
records are saved separately in `fleet_600.json`, preserving the 300-unit
baseline. Slot duration is a modelling assumption that affects feasible fleet
throughput. The official fleet size, capacities, parcel counts, windows and
bay counts are identical in both comparisons.

Reproduce these records with `python semester_evaluate.py all`. The output
files contain the actual runtimes, assignments, trip costs, verification flags,
settings and seeds. Each solver receives its own time budget, excluding common
distance preprocessing.

## Risk, integration and deliverables

The six-node network is fitted from 2,400 actual synthetic delivery executions.
All CPD counts, exact query results, handwritten rejection sampling at 1,000 and
100,000 samples and a changed-route example are saved in `risk.json`.
The requested pgmpy path has been verified after pinning PyTorch 2.15.0 and
Pyro 1.9.2 alongside pgmpy 1.0.0. PyTorch 2.16 had removed an API used by Pyro.
All three required queries now execute pgmpy VariableElimination directly.
All 1,458 binary query-and-evidence combinations are also checked against
independent enumeration with an absolute tolerance of 1e-12. The refreshed
evaluation reuses the original 2,400 simulations and preserves the earlier
fallback record as `risk_before_pgmpy.json`.

`daily.py` integrates schedules, physical movement, slips, the blocker, risk
costs, road closure, depot outage and swarm-triggered rescheduling. Its fleet
execution refreshes tactical search every eight movement turns and immediately
when a player intent is blocked. Between refreshes, the blocker uses the OEL
guard policy. Extra swarm moves use that guard policy. The separate 30-game
rival experiment retains the original full OEL cadence.

`run_project.py` compares C0, C1 and C2 across ten matched days, reports mean and
95% day-level t intervals, retains paired differences and creates the report.
`tower_app.py` exposes the fleet, schedules, routes, rival, probability tables,
risk queries and dispatcher. The four semester tools validate all arguments
before execution. Ten live-request records explicitly report server
unavailability when LM Studio is absent. Separate tool-contract records use
prescribed arguments and are explicitly labelled as independent of an LLM.

The generated two-column IEEE-style report and its editable Markdown source
are under `output/pdf/`. The demo and walkthrough are in `docs/DEMO.md`.
The source and measurements are complete within this host's available runtime.
The live LLM evaluation has now completed using the loaded
`qwen/qwen3-4b-2507` Q4_K_M model with a 4096-token context. All ten requests
returned the expected tool and requested values. Nine operations completed and
the invalid stop-99 request was rejected by validation. The model-response
allowance is 120 seconds. The earlier 45-second pilot, with three timeouts, is
preserved separately as `dispatcher_45s.json`. Both the live dispatcher and
the required pgmpy inference path have completed their verification.

The original OEL PDF matches its expected checksum. The user-supplied updated
2026 manual is restored under its original filename in `instructor/`. This is
a replacement version of the previously absent OEL-era manual, with a different
SHA-256 registered in the archive test and README. Missing archive files now
fail the check. Checksums for all supplied course documents, the generator,
official grid, metadata and AGENTS are enforced.
