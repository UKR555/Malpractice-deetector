# Comprehensive Metrics Evaluator Documentation

## Overview

The **Metrics Evaluator** module provides complete evaluation of the cheating detection system according to the research paper specifications (Section 2.3 & 1.4 of EXPERIMENTAL_RESULTS.md).

All metrics are calculated from detection results and ground truth annotations.

---

## Available Metrics

### 1. Classification Metrics (Per Detection Type)

#### Accuracy (Equation 8)
```
Accuracy(τ) = (TP(τ) + TN(τ)) / (TP(τ) + TN(τ) + FP(τ) + FN(τ))
```
- **Range:** 0.0 to 1.0 (higher is better)
- **Meaning:** Overall correctness of predictions
- **Paper value (Overall):** 91% (Table 2)

#### Precision (Equation 9)
```
Precision = TP / (TP + FP)
```
- **Range:** 0.0 to 1.0 (higher is better)
- **Meaning:** Of detected behaviors, what % were actually cheating?
- **Paper value (Phone):** 93% (Table 2)

#### Recall (Equation 10)
```
Recall = TP / (TP + FN)
```
- **Range:** 0.0 to 1.0 (higher is better)
- **Meaning:** Of actual cheating behaviors, what % did we detect?
- **Paper value (Phone):** 91% (Table 2)

#### F1-Score
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```
- **Range:** 0.0 to 1.0 (higher is better)
- **Meaning:** Harmonic mean; balances precision and recall
- **Paper value (Phone):** 92% (Table 2)

#### False Positive Rate - FPR (Equation 11)
```
FPR = FP / (FP + TN)
```
- **Range:** 0.0 to 1.0 (lower is better)
- **Meaning:** Of normal behaviors, what % were incorrectly flagged?
- **Critical in surveillance:* Keep false positives low to avoid false alarms

---

### 2. Temporal Analysis Metrics (GRU-Based)

#### Sustained Detection Rate - SDR (Equation 6)
```
SDR = Sustained True Detections / Total Cheating Events
```
- **Range:** 0.0 to 1.0 (higher is better)
- **Meaning:** What % of cheating patterns were sustained long enough?
- **Temporal Window:** 30 frames (1 second at 30 FPS)
- **Use Case:** Evaluates GRU temporal analysis effectiveness

---

### 3. Real-Time Performance Metrics

#### Frames Per Second - FPS (Equation 7)
```
FPS = Nf / T
```
- **Nf:** Number of frames processed
- **T:** Total processing time (seconds)
- **Critical for edge devices:** ≥ 15 FPS recommended
- **Latency:** 1000/FPS gives milliseconds per frame

#### Detection Latency (Equation 12)
```
Latency = tdetect − tstart
```
- **Unit:** milliseconds
- **Meaning:** Time from frame capture to detection result
- **Edge optimization target:** < 67 ms (30 FPS)

---

### 4. Confidence Threshold Analysis (Section 1.4)

Equation 5: Effects of varying confidence threshold τconf from 0.4 to 0.9

```
Accuracy(τ) = (TP(τ) + TN(τ)) / (TP(τ) + TN(τ) + FP(τ) + FN(τ))
```

**Expected pattern (from paper):**
- τ = 0.4-0.5: Lower accuracy, higher recall
- τ = 0.8: Peak accuracy (~96% for phone)
- τ > 0.8: Diminishing returns due to reduced recall

---

## Confusion Matrix (Fundamental)

| | **Predicted: Cheating** | **Predicted: Normal** |
|---|---|---|
| **Actual: Cheating** | TP | FN |
| **Actual: Normal** | FP | TN |

### Definitions:
- **TP (True Positive):** Correctly detected cheating ✓
- **TN (True Negative):** Correctly identified normal behavior ✓
- **FP (False Positive):** Normal marked as cheating (false alarm) ✗
- **FN (False Negative):** Cheating missed (dangerous!) ✗

---

## Usage

### Method 1: Django Management Command

```bash
# Evaluate single video
python manage.py evaluate_metrics <video_id>

# Evaluate all videos with output to file
python manage.py evaluate_metrics --all --output report.md

# Get JSON format
python manage.py evaluate_metrics <video_id> --format json

# Use ground truth annotations
python manage.py evaluate_metrics <video_id> --ground-truth ground_truth.json
```

### Method 2: Python API

```python
from detection.metrics_evaluator import get_metrics_evaluator

evaluator = get_metrics_evaluator()

# Evaluate video
metrics = evaluator.evaluate_video('video-uuid')

# Generate report
report = evaluator.generate_report(metrics, format='markdown')
print(report)
```

### Method 3: Web Interface

```
GET /detection/metrics/<video_id>/
GET /detection/metrics-summary/  # All videos summary
```

---

## Example Output Report

```
# Evaluation Metrics Report
Generated: 2026-02-10 14:30:45

## Detection Performance by Type

### Phone Usage
- Accuracy:  94.00%
- Precision: 93.00%
- Recall:    91.00%
- F1-Score:  92.00%
- Detections: 245
- Avg Confidence: 87.50%

### Wrong Posture
- Accuracy:  89.00%
- Precision: 88.00%
- Recall:    85.00%
- F1-Score:  86.00%
- Detections: 312
- Avg Confidence: 82.30%

## Overall System Performance
- Overall Accuracy:  91.00%
- Overall Precision: 89.00%
- Overall Recall:    86.00%
- Overall F1-Score:  87.00%
- False Positive Rate: 8.45%
- Total Detections: 1,247

## Temporal Pattern Detection (GRU Analysis)
- Sustained Detection Rate (SDR): 78.50%
- Sustained Detections: 47
- Total Events: 60
- Avg Event Duration: 45.2 frames
- Max Event Duration: 127 frames

## Real-Time Performance Metrics
- Total Frames: 102,400
- Processed Frames: 10,240
- FPS (Real-time): 27.3 frames/sec
- Avg Latency: 36.63 ms/frame
- Min Latency: 29.30 ms
- Max Latency: 43.96 ms

## Confidence Threshold Analysis

| Threshold | Accuracy | Precision | Recall | F1-Score | Detections |
|-----------|----------|-----------|--------|----------|------------|
| 0.4 | 87.50% | 82.10% | 95.20% | 88.20% | 1,540 |
| 0.5 | 89.20% | 85.30% | 92.10% | 88.50% | 1,350 |
| 0.6 | 90.10% | 87.60% | 88.90% | 88.20% | 1,120 |
| 0.7 | 91.30% | 89.20% | 85.60% | 87.30% | 890 |
| 0.8 | 92.10% | 91.10% | 82.30% | 86.50% | 680 |
| 0.85 | 91.80% | 92.50% | 79.10% | 85.40% | 540 |
| 0.9 | 90.50% | 94.20% | 74.30% | 83.10% | 380 |
```

---

## Ground Truth Annotation Format

For custom evaluation with ground truth:

```json
{
  "phone": [
    [100, 150],
    [500, 520]
  ],
  "posture": [
    [200, 250],
    [600, 700]
  ],
  "document": [
    [300, 320]
  ],
  "position": [
    [150, 200]
  ],
  "sideways_looking": [
    [450, 480]
  ],
  "suspicious_hand": [
    [380, 420]
  ]
}
```

**Format:** `"behavior_type": [[start_frame, end_frame], ...]`

---

## Integration with Detection Pipeline

The metrics evaluator automatically works with:
- **DetectionResult** model (stores all detections)
- **VideoUpload** model (video metadata)
- **LiveSession** model (real-time performance)

No additional setup required!

---

## Research Paper References

Relevant sections from EXPERIMENTAL_RESULTS.md:

- **Section 1.4:** Confidence Threshold Analysis
- **Section 1.5:** Overall Detection Performance (Table 2)
- **Section 2.1:** Evaluation Objectives
- **Section 2.2:** Study Design (Table 3)
- **Section 2.3:** Evaluation Metrics (Equations 5-13)
- **Section 2.4:** Ethics and Validity

---

## Performance Benchmarks (From Paper)

### Per Behavior Type (Table 2)
| Behavior | Precision | Recall | F1-Score | Accuracy |
|----------|-----------|--------|----------|----------|
| Phone Usage | 93% | 91% | 92% | 94% |
| Wrong Posture | 88% | 85% | 86% | 89% |
| Position Change | 90% | 87% | 88% | 91% |
| Document Passing | 86% | 82% | 84% | 88% |
| **Overall** | **89%** | **86%** | **87%** | **91%** |

### Real-Time Performance (Type 3, Table 3)
- Configuration: YOLOv8n + GRU temporal analysis
- FPS: ~25-30 on edge devices
- Latency: < 50ms per frame
- Processing: Edge-optimized (no cloud required)

---

## Advanced Features

### 1. Frame-Level Latency Tracking
```python
evaluator.start_frame_timer(frame_number)
# ... process frame ...
latency_ms = evaluator.end_frame_timer(frame_number)
```

### 2. Threshold Optimization
View confidence threshold analysis to find optimal τconf for your deployment.

### 3. Statistical Analysis
Calculates min/max/average across all metrics for comprehensive understanding.

### 4. Multiple Format Outputs
- Markdown (human-readable)
- JSON (programmatic)
- CSV (spreadsheet analysis)

---

## Files Related to Metrics

- **metrics_evaluator.py** - Main evaluation engine
- **example_metrics_usage.py** - Usage examples
- **manage.py evaluate_metrics** - CLI tool
- **metrics/** (Django views) - Web endpoints

---

## Troubleshooting

### Issue: No metrics calculated for video
**Solution:** Ensure video has completed processing and DetectionResult entries exist.

### Issue: Low accuracy values
**Solution:** Check if ground truth annotations include all cheating instances.

### Issue: FPS lower than expected
**Solution:** This is normal for comprehensive GRU analysis. Trade-off between accuracy and speed.

---

## Future Enhancements

- [ ] ROC curve analysis
- [ ] Confusion matrix visualization
- [ ] Real-time metrics dashboard
- [ ] Export to research paper format
- [ ] Comparative analysis between models
- [ ] Performance degradation analysis (video quality, lighting, etc.)
