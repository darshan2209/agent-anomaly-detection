# Agent Anomaly Detection

Anomaly detection for AI agent tool calls. Normal agent behaviour is modelled from allowed tools, working hours, data volume, delegation depth and scope. Anomalies are privilege widening, unusual tool use, large data export, deep delegation chains and out of hours activity.

This project connects AI agent identity governance with anomaly detection. It is a research prototype, not a production SOC product.

## Why this matters

AI agents act with delegated authority. When an agent calls tools, the security question is not only who authorised the agent, but whether its behaviour still matches that authority. This prototype scores each tool call and flags behaviour that drifts from the granted scope.

## Method

- Synthetic agent tool-call logs, 2,000 events, 8% anomalous, generated with a fixed seed for reproducibility
- Features: tool name, hour, data volume in MB, delegation depth, scope widening flag
- Detector v1: transparent scoring rule, threshold 5, no external dependencies
- Planned v2: Isolation Forest and PyTorch autoencoder comparison on the same features

## Results v1

See results.json. Synthetic data is separable by design, so perfect scores here prove pipeline correctness only, not real world detection quality. Real evaluation needs labelled agent traces from a live system, which is stated as a limitation.

## Run

python3 detect.py

## Limitations

- Synthetic data, not live organisation traces
- Rule based detector, ML comparison is next step
- No claim of production readiness

## Author

Darshangiri Goswami, Berlin. MSc Business Management and Cyber Security, GISMA.
GitHub: https://github.com/darshan2209

## Version 2

Version 2 compares three detectors on noisy synthetic data: rule based scorer, isolation style detector and autoencoder style detector, both implemented in pure Python with no external dependencies. Results are in results_v2.json. Rule F1 0.9706, isolation style F1 0.9846, autoencoder style F1 0.9846. Synthetic data caveat: these scores show pipeline comparison only, not real world performance.

Author links: ORCID https://orcid.org/0009-0003-3581-4303 , LinkedIn https://www.linkedin.com/in/darshangiri-goswami-033283213
