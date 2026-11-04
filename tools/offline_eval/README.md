# Zhihang P2 offline evaluator

This directory is deliberately outside every production ROS package.  It is
the only team component allowed to consume simulation truth and it refuses to
run unless the exact token `EVALUATE_BAG_ONLY` is supplied.

The evaluator accepts immutable, closed team/truth bags plus the run manifest.
It writes a new report directory and never publishes ROS topics, vehicle
commands, or competition score messages.

```bash
python3 tools/offline_eval/evaluate_bags.py \
  --team-bag output/p2/run/team.bag \
  --truth-bag output/p2/run/truth.bag \
  --manifest output/p2/run/run_manifest.json \
  --config tools/offline_eval/config/p2_acceptance.yaml \
  --output output/p2/run/offline_report \
  --offline-truth-authorization EVALUATE_BAG_ONLY
```

The bag adapter evaluates target-level static and dynamic world metrics from
`TargetTrackArray`, audits all three `WorldObservationArray` streams for
`sync_valid` rate and pose-match P95, and compares them with a separate truth
bag.  `truth_sampler_node.py` is token-gated and is the only P2 executable that
subscribes `/gazebo/model_states`; this topic must never appear in the team bag
or in a production launch.  The pure metric functions also support 2-D
class-aware Hungarian matching and are covered without requiring a ROS master.
