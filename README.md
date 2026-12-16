# Agent Anomaly Detection

Anomaly detection for AI agent tool calls. Normal agent behaviour is modelled from allowed tools, working hours, data volume, delegation depth and scope. Anomalies are privilege widening, unusual tool use, large data export, deep delegation chains and out of hours activity.

This project connects AI agent identity governance with anomaly detection. It is a research prototype, not a production SOC product.

## Why this matters

AI agents act with delegated authority. When an agent calls tools, the security question is not only who authorised the agent, but whether its behaviour still matches that authority. This prototype scores each tool call and flags behaviour that drifts from the granted scope.

## Method

- Synthetic agent tool-call logs, 2,000 events, 165 anomalous (8.25%), generated with a fixed seed for reproducibility
- Features: tool name, hour, data volume in MB, delegation depth, scope widening flag
- Stratified 50/50 train and test split, so every score below is held out
- Detector v1: transparent scoring rule, threshold 5, no external dependencies
- Detector v2a: isolation forest implemented from scratch, 100 random isolation trees, subsample 256
- Detector v2b: 5-4-2-4-5 autoencoder trained by gradient descent on normal training events only
- ML thresholds are set at the 99th percentile of normal training scores, a 1% alert budget on normal traffic. Test labels never set the operating point.

## Results v2, held-out test set

Test set: 1,001 events, 83 anomalous. Full counts are in `results_v2.json`.

| Detector | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Rule v1 | 0.9326 | 1.0000 | 0.9651 |
| Isolation forest | 0.9022 | 1.0000 | 0.9486 |
| Autoencoder | 0.8737 | 1.0000 | 0.9326 |

The rule wins on this generator, which is expected. The synthetic anomalies were built from the same signals the rule encodes, so the rule has an unfair advantage. The useful result is that both learned detectors recover every held-out anomaly at a 1% normal alert budget without being given the rule. On real agent traces, where the anomaly definition is not known in advance, that gap should narrow or reverse. Testing that claim needs labelled traces from a live system, which is the next step.

Synthetic data is separable by design, so these scores prove pipeline correctness only, not real world detection quality.

## Run

```bash
python3 detect.py
python3 detect_v2.py
```

Both scripts use only the Python standard library and write their results to `results.json` and `results_v2.json`. A run of `detect_v2.py` takes about 9 seconds.

## Limitations

- Synthetic data, not live organisation traces
- Hand-built features, no sequence or foundation model embeddings yet
- No continual learning, so distribution shift is untested
- No claim of production readiness

## Next steps

- Evaluate on a public labelled dataset, then on agent traces with delegation context
- Add sequence features over tool-call windows
- Compare foundation model embeddings against these hand-built features under scarce labels
- Add drift adaptation and measure how fast each detector degrades

## Author

Darshangiri Goswami, Berlin. MSc Business Management and Cyber Security, GISMA.
GitHub: https://github.com/darshan2209
