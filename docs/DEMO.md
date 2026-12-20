# Demonstration and viva guide

Launch the semester interface from the project root with the existing environment.

```powershell
..\AI_OEL\.venv\Scripts\python.exe -m streamlit run tower_app.py
```

## Live demonstration, 5–7 minutes

1. Open Fleet day. Show the official map, five stops, tunnels and group stamp.
   Select C2 and seed 0, disable disruptions and run a delivery day. Show the
   on-time denominator, route cost and undelivered parcels. Scrub executed legs
   to show actual movement and the rival.
2. Enable disruptions and load the recorded seed-0 C2 day. Show the events at
   slots 4, 6 and 7. Select the schedule versions to show pending parcels being
   reassigned after the road closure, depot outage and rival swarm.
3. Open Schedule solver. Use the 54-parcel workload with MRV and forward
   checking. Show the verified schedule. Explain the difference between trip
   capacity and multiple trips per slot. Show the recorded 139-parcel results
   under Experiments and explain the 300/600 time-unit sensitivity.
4. Open Delivery risk. Show the six-node graph and simulation-fitted tables.
   Query weather with congestion observed. Add rush hour to show explaining
   away. Show the exact-engine label and spatial risk map.
5. With LM Studio serving the OEL model, open AI dispatcher and submit
   `Deliver stop 3 first.` Inspect the generated tool name, validated
   `first_stop=3`, and the actual route result. Try `Plan a route to stop 99.`
   to demonstrate validation. If the server is unavailable, show its genuine
   unavailable status and the prescribed tool-contract records. Describe the
   live-model evaluation as pending in that environment.

## Technical walkthrough, 3–5 minutes

- `src/control_tower/routing.py` changes request goals while retaining the
  physical city. Explain directed costs and independent action replay.
- `src/control_tower/fleet.py` defines parcel variables, domains, fixed trip
  batches, the six constraints, MRV forward checking and min-conflicts.
- `src/control_tower/risk.py` records stochastic movement, counts CPDs with
  smoothing, queries exact inference and performs handwritten rejection sampling.
- `src/control_tower/daily.py` applies disruptions, reschedules pending work,
  executes slips and rivals, and records delivery times and undelivered demand.
- `src/control_tower/dispatcher.py` checks arguments before invoking any tool.
- `run_project.py` reproduces evidence and builds the report. Show the JSON
  manifest and the report under `output/pdf/`.

## Questions to prepare

- Why can travel cost from a to b differ from travel cost from b to a?
- Why must tunnel endpoints stay fixed when parcel destinations change?
- Why does A* remain optimal with the chosen relaxed lower bound?
- Why can a limit result not establish that a CSP is infeasible?
- Why use fixed trip batches when pruning partial assignments?
- What does 600 time units per slot assume about throughput?
- How does observing rush hour explain away weather at the congestion collider?
- Why must risk vary across roads to change the route?
- Why is the day the unit of replication for the configuration confidence intervals?
- Which core algorithms are handwritten, and which library operations are allowed?
- Why are the pgmpy dependencies pinned, and how is library inference verified?

Every member should be able to explain the source and modify a generated
parameter during the viva. Re-run `python run_project.py --fresh` after changing
the model or experiment logic so old checkpoints cannot be mixed with new runs.
