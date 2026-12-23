# Humanoid Open-π1 engineering kit

Start with Guide.md. This package accompanies the engineering guide. It is an offline data, planning and evaluation aid. All examples are fabricated for tests. There is no model, robot SDK, weight file, physical command path or full training implementation. The training JSON is an implementation contract for your team. It cannot be passed directly to the upstream trainer.

## Run the checks

Use Python 3.10+ from this folder. No third-party dependencies or network access are required. Run the tests on the untouched synthetic fixtures. Keep project-specific configs and examples in new files.

```bash
python3 -m unittest discover -s tests -v
python3 tools/check.py configs/pilot.json examples/episodes.jsonl
python3 tools/estimate.py configs/capacity.json
python3 tools/compare.py examples/trials.jsonl
```

Expected example outputs include 30 complete windows, 14 relative arm channels, 12 absolute hand channels, 128 examples per global batch and 40 matched scenario pairs. The comparison illustrates why the observed difference can be positive while the paired confidence interval includes zero. These are synthetic results.

## Data export contract

1. Fill in a copy of templates/channel-map.json and review it against independent hardware evidence. The logical names are arbitrary indices in an internal schema. None are motor identifiers. Implement and verify the raw conversion separately. Update mapping_id in your pilot configuration.
2. Export one JSON object per episode per line from the derived, fully aligned pilot stream. The exemplar includes no pixels. The checker audits metadata and action arrays. It does not inspect image content, motor limits, collisions or encoder calibration.
3. Use episode, session and group as nonempty identifiers. Group must encode linked source recordings and related scene variants. Each session and group belongs to only one split out of train, val and test. Use a distinct calibration ID, mapping revision and prompt. Use channels as an ordered list or nested tree with string leaves in the exact canonical order. Units must be 14 rad entries followed by 12 normalized entries.
4. Provide frames in ascending order. t_us is integer microseconds on one session clock at the policy decision. times_us maps each required view and state to [capture_us,available_us]. Include state and accepted as finite 26-element arrays in canonical units. The accepted field is the accepted position target scheduled for the row's tick. The next 30 rows supply labels. This pilot requires full observations, with calibrated hand readings on [0,1]. If missing, extend for explicit masks before using. Do not invent measurements.
5. Set bc_ok to false for rows outside approved behavior-cloning intervals. All 31 rows must be valid for a full window. The checker does not cross episode boundaries. Count eligible windows by split for training budgets by running on the train partition alone. A 1,000 µs pilot grid tolerance applies to the resampled decision clock only.
6. Store original videos, hardware clocks and high-frequency telemetry separately. The illustrative skew and age settings are diagnostic filters. The checker cannot approve a physical deployment.

## Capacity and evaluation

- In configs/capacity.json use measured aggregate training samples per second, excluding explicit pause time. Include fractional pause overhead separately. gpus counts devices reserved, data_replicas counts independent replicas. The text pretraining scenario is separate from VLA training. Video storage uses decimal units and a uniform per-stream bitrate. Add a budget for other signals and independent backups.
- Copy templates/trial.json into one JSON line per assigned trial. Use policy values baseline and candidate, a unique scenario per matched reset pair, a group shared by dependent scenarios, and a stratum such as novel_object. A successful outcome needs goal=true, intervention=false and timeout=false. Failures and aborted trials must remain in the ledger. If equipment fails, follow your preregistered inclusion rule and disclose exclusions.
- compare.py reports individual Wilson intervals assuming independent scenarios and a paired scenario-weighted difference with 4,000 fixed-seed cluster bootstrap resamples over groups. With very few groups, results are descriptive only. The script cannot identify pairs omitted completely. Reconcile against the planned test manifest. Separate strata and multiple training seeds may require a dedicated statistical analysis.
- Record software, data, compute, timing, rules and decisions in templates/run-manifest.json, templates/session.md and templates/experiment.md. Do not store credentials in manifests.

## Suggested implementation order

Follow A03 in Guide.md. Start with the strict export and representation tests, add a LeRobot reader, create a disconnected simulator adapter and verify deterministic replay. Then implement D11 and the D01 controls. Later branches share an immutable sample manifest. The utility tools/make_demo.py refuses to overwrite example files. Use it only to regenerate the entire synthetic dataset in an empty copy with configs/ and examples/ directories.
