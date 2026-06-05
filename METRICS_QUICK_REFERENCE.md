# Quick Metrics Reference

## Metric to Implementation Mapping

### Research Paper Metrics vs Implementation

| Metric | Equation | Code Access | Type | Range |
|--------|----------|-------------|------|-------|
| **Accuracy** | Eq. 8 | `accuracy()` | Classification | 0.0-1.0 ↑ |
| **Precision** | Eq. 9 | `precision()` | Classification | 0.0-1.0 ↑ |
| **Recall** | Eq. 10 | `recall()` | Classification | 0.0-1.0 ↑ |
| **F1-Score** | - | `f1_score()` | Classification | 0.0-1.0 ↑ |
| **False Positive Rate** | Eq. 11 | `false_positive_rate()` | Classification | 0.0-1.0 ↓ |
| **Specificity** | - | `specificity()` | Classification | 0.0-1.0 ↑ |
| **False Negative Rate** | - | `false_negative_rate()` | Classification | 0.0-1.0 ↓ |
| **Sustained Detection Rate** | Eq. 6 | `calculate_sdr()` | Temporal | 0.0-1.0 ↑ |
| **FPS** | Eq. 7 | `calculate_fps()` | Performance | 0-∞ ↑ |
| **Latency** | Eq. 12 | `end_frame_timer()` | Performance | 0-∞ (ms) ↓ |

**Legend:** ↑ = Higher is better, ↓ = Lower is better

---

## Quick Access Patterns

### Get All Metrics for a Video

```bash
# CLI
python manage.py evaluate_metrics <video_uuid>

# API
GET /detection/api/metrics/video/<video_uuid>/

# Python
from detection.metrics_evaluator import get_metrics_evaluator
metrics = get_metrics_evaluator().evaluate_video('<video_uuid>')
```

### Get Specific Metric

```python
# Accuracy
accuracy = metrics['overall']['accuracy']

# Precision (Phone detection)
precision = metrics['phone']['confusion_matrix']['tp'] / (
    metrics['phone']['confusion_matrix']['tp'] + 
    metrics['phone']['confusion_matrix']['fp']
)

# False Positive Rate
fpr = metrics['overall']['false_positive_rate']

# Sustained Detection Rate
sdr = metrics['temporal']['sdr']

# FPS
fps = metrics['frame_metrics']['fps']

# Latency
latency = metrics['frame_metrics']['avg_latency_ms']
```

### Threshold Analysis

```python
# Get accuracy at each threshold
for result in metrics['threshold_analysis']:
    print(f"τ={result['threshold']}: Accuracy={result['accuracy']:.2%}")

# Paper says optimal at τ=0.8
```

---

## Confusion Matrix Definition

### What Each Term Means

```
                  PREDICTED
              Cheating  |  Normal
         ┌─────────────┼──────────────┐
ACTUAL   │     TP      |      FN      │
Cheating │  (Correct)  |  (Missed!)   │
         ├─────────────┼──────────────┤
         │     FP      |      TN      │
Normal   │  (Alert!)   |  (Correct)   │
         └─────────────┴──────────────┘
```

### Calculate from Metrics

```python
cm = metrics['overall']['confusion_matrix']
tp = cm['tp']      # True Positive - correctly detected cheating
tn = cm['tn']      # True Negative - correctly identified normal
fp = cm['fp']      # False Positive - false alarm
fn = cm['fn']      # False Negative - missed cheating (critical!)

# These calculate all other metrics
accuracy = (tp + tn) / (tp + tn + fp + fn)           # Eq. 8
precision = tp / (tp + fp)                            # Eq. 9
recall = tp / (tp + fn)                               # Eq. 10
fpr = fp / (fp + tn)                                  # Eq. 11
f1 = 2 * (precision * recall) / (precision + recall)
```

---

## Per-Behavior Metrics

### Phone Detection Example

```python
phone_metrics = metrics['phone'].get_summary()

print(f"Phone Detections:")
print(f"  Accuracy:  {phone_metrics['accuracy']:.1%}")
print(f"  Precision: {phone_metrics['precision']:.1%}")
print(f"  Recall:    {phone_metrics['recall']:.1%}")
print(f"  F1-Score:  {phone_metrics['f1_score']:.1%}")
print(f"  Count:     {phone_metrics['detection_count']}")
print(f"  Avg Confidence: {phone_metrics['avg_confidence']:.1%}")
```

### All Detection Types

```python
for detection_type in ['phone', 'posture', 'position', 'document',
                       'sideways_looking', 'suspicious_hand', 'note_passing']:
    if detection_type in metrics:
        m = metrics[detection_type].get_summary()
        print(f"{detection_type}: F1={m['f1_score']:.1%}, Count={m['detection_count']}")
```

---

## Performance Analysis

### Real-Time Suitability

```python
fps = metrics['frame_metrics']['fps']
if fps >= 15:
    print("✓ Suitable for real-time edge devices")
elif fps >= 10:
    print("⚠ Marginal for real-time; may need optimization")
else:
    print("✗ Too slow for real-time")
```

### Latency Breakdown

```python
latency_ms = metrics['frame_metrics']['avg_latency_ms']
print(f"Average latency: {latency_ms:.2f} ms/frame")
print(f"Max latency: {metrics['frame_metrics']['max_latency_ms']:.2f} ms")

# At 30 FPS, target is 33.33 ms per frame
if latency_ms < 33.33:
    print("✓ Can keep up with 30 FPS input")
```

---

## Temporal Analysis (GRU)

### Sustained Detection Rate

```python
temporal = metrics['temporal']

sdr = temporal['sdr']
print(f"Sustained Detection Rate: {sdr:.1%}")
print(f"  Detected: {temporal['sustained_detections']} events")
print(f"  Total:    {temporal['total_events']} events")
print(f"  Duration: {temporal['avg_event_duration_frames']:.0f} frames avg")

if sdr > 0.75:
    print("✓ GRU temporal detection working well")
else:
    print("⚠ GRU may need tuning")
```

---

## Threshold Optimization

### Find Optimal Threshold

```python
# From paper: optimal at τ=0.8
analysis = metrics['threshold_analysis']

# Sort by F1-score to find best
best = max(analysis, key=lambda x: x['f1_score'])
print(f"Best F1-Score: {best['f1_score']:.1%} at τ={best['threshold']}")

# Or for highest accuracy
best_acc = max(analysis, key=lambda x: x['accuracy'])
print(f"Best Accuracy: {best_acc['accuracy']:.1%} at τ={best_acc['threshold']}")

# View trade-off
print("\nAccuracy vs Recall trade-off:")
for row in analysis:
    print(f"τ={row['threshold']}: Acc={row['accuracy']:.1%}, "
          f"Rec={row['recall']:.1%}, F1={row['f1_score']:.1%}")
```

---

## Generate Reports

### Markdown Report

```python
evaluator = get_metrics_evaluator()
metrics = evaluator.evaluate_video('<video_uuid>')
report = evaluator.generate_report(metrics, format='markdown')

# Print to console
print(report)

# Save to file
with open('metrics_report.md', 'w') as f:
    f.write(report)
```

### JSON Report

```python
report_json = evaluator.generate_report(metrics, format='json')
```

### Save with Timestamp

```python
from datetime import datetime
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
filename = f'metrics_report_{timestamp}.md'

with open(filename, 'w') as f:
    f.write(report)
print(f"Saved to {filename}")
```

---

## Integration Examples

### Django View Integration

```python
from detection.metrics_evaluator import get_metrics_evaluator

def my_view(request, video_id):
    evaluator = get_metrics_evaluator()
    metrics = evaluator.evaluate_video(video_id)
    
    context = {
        'accuracy': f"{metrics['overall']['accuracy']:.1%}",
        'precision': f"{metrics['overall']['precision']:.1%}",
        'recall': f"{metrics['overall']['recall']:.1%}",
        'fps': f"{metrics['frame_metrics']['fps']:.1f}",
        'sdr': f"{metrics['temporal']['sdr']:.1%}",
    }
    return render(request, 'template.html', context)
```

### API Response

```python
return JsonResponse({
    'metrics': {
        'accuracy': metrics['overall']['accuracy'],
        'precision': metrics['overall']['precision'],
        'recall': metrics['overall']['recall'],
        'f1_score': metrics['overall']['f1_score'],
        'fps': metrics['frame_metrics']['fps'],
        'sdr': metrics['temporal']['sdr'],
        'detections': metrics['overall']['total_detections']
    }
})
```

### Dashboard Widget

```html
<div class="metrics-dashboard">
    <div class="metric">
        <span class="label">Accuracy</span>
        <span class="value">91%</span>
        <progress value="0.91" max="1"></progress>
    </div>
    <div class="metric">
        <span class="label">FPS</span>
        <span class="value">27.3</span>
    </div>
    <div class="metric">
        <span class="label">SDR (Temporal)</span>
        <span class="value">78.5%</span>
    </div>
</div>
```

---

## Paper Values Comparison

### Expected vs Actual

From EXPERIMENTAL_RESULTS.md Table 2 (optimal configuration):

```python
paper_results = {
    'phone': {'precision': 0.93, 'recall': 0.91, 'f1': 0.92, 'accuracy': 0.94},
    'posture': {'precision': 0.88, 'recall': 0.85, 'f1': 0.86, 'accuracy': 0.89},
    'position': {'precision': 0.90, 'recall': 0.87, 'f1': 0.88, 'accuracy': 0.91},
    'document': {'precision': 0.86, 'recall': 0.82, 'f1': 0.84, 'accuracy': 0.88},
    'overall': {'precision': 0.89, 'recall': 0.86, 'f1': 0.87, 'accuracy': 0.91}
}

# Compare your results
for behavior_type, paper_values in paper_results.items():
    actual = metrics[behavior_type] if behavior_type in metrics else metrics['overall']
    
    # Implementation calculates same metrics
    for metric in ['precision', 'recall', 'f1_score', 'accuracy']:
        paper = paper_values.get(metric.rstrip('_score'))
        actual_val = actual.get(metric, 0)
        
        print(f"{behavior_type} {metric}: "
              f"Paper={paper:.1%}, Actual={actual_val:.1%}, "
              f"Diff={abs(paper-actual_val):.1%}")
```

---

## Troubleshooting

### No Metrics Calculated

```python
# Check 1: Video has detections?
from detection.models import DetectionResult
count = DetectionResult.objects.filter(video_id=video_id).count()
if count == 0:
    print("Error: No detections found")

# Check 2: Video status
from detection.models import VideoUpload
video = VideoUpload.objects.get(id=video_id)
if video.status != 'completed':
    print(f"Error: Video status is {video.status}, not completed")

# Check 3: Get evaluator and try
evaluator = get_metrics_evaluator()
metrics = evaluator.evaluate_video(video_id)
if 'error' in metrics:
    print(f"Error: {metrics['error']}")
```

### Low Accuracy Values

1. Check ground truth annotations format
2. Verify detection confidence values are correct
3. Review confusion matrix components
4. Check if video quality/lighting is suboptimal

### FPS Lower Than Expected

1. System may be underpowered
2. Check CPU/GPU load
3. Try frame skipping in video_processor
4. Expected: 15-30 FPS for real-time

---

## Key Parameters

### Default Configuration

```python
# From detector.py settings
CONFIDENCE_THRESHOLD = 0.5      # For object detection
POSE_CONFIDENCE = 0.6           # For pose estimation
HAND_PROXIMITY_THRESHOLD = 80   # pixels
TEMPORAL_WINDOW_SIZE = 30       # frames (1 sec at 30fps)
MAX_FPS = 15                    # Edge device target

# From metrics_evaluator.py
TEMPORAL_WINDOW_FRAMES = 30     # For SDR calculation
```

### Tuning

```python
# For higher precision (fewer false positives)
CONFIDENCE_THRESHOLD = 0.7  # or higher

# For higher recall (catch more cheating)
CONFIDENCE_THRESHOLD = 0.4  # or lower

# Paper optimal: τ = 0.8
```

---

**For complete documentation, see [METRICS_DOCUMENTATION.md](METRICS_DOCUMENTATION.md)**

**For implementation details, see [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md)**
