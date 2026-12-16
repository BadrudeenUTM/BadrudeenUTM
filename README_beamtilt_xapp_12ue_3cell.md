# Beam-Tilt xApp-like Controller for 12UE / 3Cell AI-RSG

This package converts your trained rApp result into an xApp-like online controller.

## Files

- `beamtilt_xapp_ai_rsg_controller_12ue_3cell.py` — main Python controller.
- `beamtilt_xapp_config_12ue_3cell.json` — config for your current VM/project paths.

## Copy to VM

Put both files in:

```bash
/home/ubuntu/Documents/Abdul/VIAVI_AI_RSG_Abdul_code/seeded_run
```

## Validate model loading without AI-RSG

```bash
cd /home/ubuntu/Documents/Abdul/VIAVI_AI_RSG_Abdul_code/seeded_run

python3.12 beamtilt_xapp_ai_rsg_controller_12ue_3cell.py \
  --config beamtilt_xapp_config_12ue_3cell.json \
  --mode dry_run \
  --max-steps 3
```

## Shadow mode

Reads AI-RSG telemetry and recommends tilts, but does not apply commands.

```bash
python3.12 beamtilt_xapp_ai_rsg_controller_12ue_3cell.py \
  --config beamtilt_xapp_config_12ue_3cell.json \
  --mode shadow \
  --max-steps 30
```

## Closed-loop mode

Applies tilt commands through AI-RSG.

```bash
python3.12 beamtilt_xapp_ai_rsg_controller_12ue_3cell.py \
  --config beamtilt_xapp_config_12ue_3cell.json \
  --mode closed_loop \
  --max-steps 100
```

## Output

Logs are saved to:

```bash
beamtilt_xapp_outputs_12ue_3cell/beamtilt_xapp_log.csv
```

## Policy behavior

- GSPO is the primary policy.
- GDPO is used as fairness fallback when worst-UE throughput falls below `fairness_floor_mbps`.
- The action is rate-limited by `max_tilt_delta_deg`.
- The tilt is clipped to `[tilt_min_deg, tilt_max_deg]`.

## Notes

This is an AI-RSG xApp-like controller. For a true O-RAN Near-RT RIC xApp, keep the controller/model logic and replace `AirsRsgAdapter` with an E2/KPM telemetry and E2/RC control adapter.
