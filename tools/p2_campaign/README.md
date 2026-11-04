# P2 three-UAV campaign

`scripts/run_three_uav_p2_campaign.py` is the only supported full-stack P2
runner. It tries at most three bounded official cold starts and retains one log
per attempt, launches the token-gated team stack, records physically separate
team/truth bags, measures a pre-flight storage forecast, and requires the fleet
health predicate to remain continuously true immediately before dispatch.

A full run is accepted only when the runner finds exactly one closed
`mission_summary.json` + `run_manifest.json` pair for each of uav0/uav1/uav2,
all three report `COMPLETE`, disarmed and landed, and all manifests agree on the
Git commit, official simulation run, and committed plan hash/generation. The
single-UAV analyzer is run on every vehicle before the separate bag-based P2
evaluator is allowed to run.

The evaluator process exit code is necessary but not sufficient for acceptance.
The runner also parses `offline_report/report.json` and requires the exact
report schema, the complete boolean check set, `passed=true`, the campaign
`run_id`, and both evidence SHA256 values to agree before it can set
`offline_acceptance_passed=true`. A `COMPLETE` progress sample carrying
`failure_latched=true` is always rejected as a failure, never accepted as a
terminal success. Every command-line duration must be finite.

The runner gives `/team/fleet/start` a 90-second killable client bound. This is
deliberately above the checked-in manager's 85-second forward-transaction
deadline plus its concurrent two-second fail-closed directive budget and
0.25-second join margin (`85 + 2 + 0.25 < 90`). The 85-second deadline does not
include that subsequent safety fan-out; the outer client budget does.

The checked-in launch remains fully disabled.  The runner supplies the exact
fleet, per-UAV control, watchdog, adapter, and offline-truth tokens.  It never
records `/gazebo/model_states` in the team bag.  If fresh three-aircraft ground
evidence cannot be recovered, the mission/watchdog launch and official
simulator are deliberately left running. Cleanup proof is a continuous
three-second window: MAVROS State age must stay at or below one second,
ExtendedState at or below two seconds, and after any fleet-start attempt every
adapter must freshly report `COMPLETE/ABORTED` with
`arm_transaction_pending=false`. A manager-confirmed grounded cancellation is
the only `WAIT_READY` exception and also requires
`arm_request_published=false`.

```bash
source /opt/ros/noetic/setup.bash
source devel/setup.bash
python3 scripts/run_three_uav_p2_campaign.py --dry-run
python3 scripts/run_three_uav_p2_campaign.py
```

For a shorter real-control integration check, use the explicit smoke mode:

```bash
python3 scripts/run_three_uav_p2_campaign.py \
  --smoke-return-after-sim-sec 60 \
  --pilot-wall-sec 10
```

The smoke still cold-starts the official environment, records both bags and a
hashed campaign manifest, dispatches the immutable plan, commands coordinated
return after the requested simulation duration in fleet `ACTIVE` (all three
vehicles released), and requires all three
aircraft to land before cleanup. Its manifest is permanently labeled
`campaign_mode=non_qualification_smoke` and `qualification_eligible=false`;
the top-level `passed` field and offline P2 acceptance remain false even when
the operational smoke succeeds. A successful smoke exits zero and reports
`smoke_operational_passed=true` plus
`status=SMOKE_COMPLETE_NON_QUALIFYING`.

Both modes are visible without launching ROS:

```bash
python3 scripts/run_three_uav_p2_campaign.py --dry-run
python3 scripts/run_three_uav_p2_campaign.py \
  --dry-run --smoke-return-after-sim-sec 60
```

The fixed plan is approximately 81.1 simulation minutes per vehicle, so the
wall-clock run may take several hours on this VM.  Headless execution is
available only through the explicit `--headless` option.

For a development run made with `--record-inference-images`, export review
frames only after `team.bag` has closed:

```bash
python3 tools/p2_campaign/extract_debug_frames.py \
  output/p2_campaigns/RUN_ID/team.bag \
  output/upper_host_handoff/RUN_ID
```

Every detection-bearing frame is retained, plus every tenth empty-prediction
frame by default. `review_metadata.jsonl` contains model predictions and image
hashes. These predictions are explicitly marked as requiring review and must
not be treated as training labels. The exporter never reads the physically
separate truth bag and is not part of the formal perception runtime.

An optional second, strictly offline step can project the isolated target truth
onto those exported images:

```bash
python3 tools/p2_campaign/build_offline_truth_proposals.py \
  output/p2_campaigns/RUN_ID/team.bag \
  output/p2_campaigns/RUN_ID/truth.bag \
  output/p2_campaigns/RUN_ID/run_manifest.json \
  output/upper_host_handoff/RUN_ID/review_metadata.jsonl \
  output/upper_host_handoff/RUN_ID \
  --authorization EVALUATE_BAG_ONLY
```

This command first applies the closed-evidence/hash checks used by the P2
evaluator. Its YOLO files remain proposals: pose-only evidence cannot determine
whether a building or another object visually occludes a projected target, so
all proposals carry an explicit manual-review requirement.
