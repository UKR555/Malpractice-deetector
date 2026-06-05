# Malpractice Detector: System Diagrams and Visualizations

---

## 1. SYSTEM ARCHITECTURE DIAGRAM

### 1.1 High-Level Pipeline

```
╔════════════════════════════════════════════════════════════════════════╗
║                      MALPRACTICE DETECTOR SYSTEM PIPELINE                     ║
╚════════════════════════════════════════════════════════════════════════╝

                         ┌──────────────────┐
                         │   Exam Video     │
                         │  (Raw Stream)    │
                         └────────┬─────────┘
                                  │
                                  ▼
                    ┌──────────────────────────┐
                    │  1. VIDEO PROCESSING     │
                    │  • Frame Extraction      │
                    │  • Normalization         │
                    │  • Resolution Handling   │
                    └──────────┬───────────────┘
                               │
                  ┌────────────┴────────────┐
                  │                         │
                  ▼                         ▼
    ┌──────────────────────┐    ┌──────────────────────┐
    │  2A. OBJECT DETECT.  │    │  2B. POSE ESTIMATE.  │
    │   (YOLOv8-Nano)      │    │  (YOLOv8n-Pose)      │
    │                      │    │                      │
    │ Input: RGB Frame     │    │ Input: RGB Frame     │
    │ (640×480×3)          │    │ (640×480×3)          │
    │                      │    │                      │
    │ Output:              │    │ Output:              │
    │ • Boxes (M)          │    │ • Boxes (P)          │
    │ • Classes (M)        │    │ • Keypoints (P×17)   │
    │ • Confidence (M)     │    │ • Confidence (P×17)  │
    │                      │    │                      │
    │ Detects:             │    │ Detects:             │
    │ - Phones (ID:67)     │    │ - Body Pose          │
    │ - Books (ID:73)      │    │ - Hand Position      │
    │                      │    │ - Head Orientation   │
    └──────────┬───────────┘    └──────────┬───────────┘
               │                           │
               └───────────┬───────────────┘
                           ▼
            ┌──────────────────────────────┐
            │  3. FEATURE EXTRACTION       │
            │                              │
            │ Single-Person Features:      │
            │ • Head angle                 │
            │ • Hand velocity              │
            │ • Position displacement      │
            │ • Keypoint confidences       │
            │                              │
            │ Multi-Person Features:       │
            │ • Hand proximity distances   │
            │ • Movement correlation       │
            └──────────┬───────────────────┘
                       │
        ┌──────────────┼──────────────┐
        │              │              │
        ▼              ▼              ▼
    ┌────────┐  ┌────────┐  ┌───────────────┐
    │BEHAVIOR│  │TEMPORAL│  │MULTI-PERSON   │
    │BUFFER  │  │ANALYSIS│  │CORRELATION    │
    │(30 F)  │  │(GRU)   │  │               │
    └────┬───┘  └───┬────┘  └───────┬───────┘
         │          │                │
         └──────────┴────┬───────────┘
                         ▼
            ┌─────────────────────────────┐
            │  4. BEHAVIOR CLASSIFICATION │
            │  (Linear Classifier)        │
            │                             │
            │ Output Scores:              │
            │ • Sideways Looking          │
            │ • Suspicious Hand Movement  │
            │ • Document Passing          │
            │ • General Suspicious        │
            └──────────┬──────────────────┘
                       │
                       ▼
            ┌─────────────────────────────┐
            │  5. DETECTION FUSION        │
            │  • Confidence Thresholding  │
            │  • Temporal Smoothing       │
            │  • Multi-Source Aggregation │
            └──────────┬──────────────────┘
                       │
         ┌─────────────┼─────────────┐
         │             │             │
         ▼             ▼             ▼
    ┌─────────┐  ┌──────────┐  ┌──────────────┐
    │ANNOTATED│  │DETECTION │  │ STATISTICS   │
    │ VIDEO   │  │  REPORT  │  │   SUMMARY    │
    └─────────┘  └──────────┘  └──────────────┘
```

---

## 2. OBJECT DETECTION FLOW

```
YOLOv8-NANO OBJECT DETECTION PIPELINE
═════════════════════════════════════════════════════════════════

Input Frame (BGR)
      │
      ▼
┌─────────────────────┐
│ Backbone Network    │  Efficient feature extraction
│ (CSPDarknet)        │
└──────────┬──────────┘
           │
      ┌────▼─────┐
      │ Neck      │  Multi-scale feature fusion
      │ (PAN)     │
      └──────┬────┘
             │
      ┌──────▼──────┐
      │   Head      │  Detection head
      │ (Detection) │
      └──────┬──────┘
             │
      ┌──────▼─────────────────────────┐
      │ Raw Predictions (M detections) │
      │ • Bbox: (x1, y1, x2, y2, conf) │
      │ • Class: [cls_prob_0...cls_79] │
      └──────┬──────────────────────────┘
             │
      ┌──────▼────────────────────┐
      │ Confidence Filtering      │
      │ conf ≥ τ_conf (0.5)       │
      │ cls ∈ {67, 73}            │
      └──────┬────────────────────┘
             │
      ┌──────▼────────────────────────┐
      │ NMS (Non-Maximum Suppression) │
      │ IoU threshold: 0.45            │
      └──────┬────────────────────────┘
             │
      ┌──────▼──────────────────────┐
      │ Output Detections           │
      │ {type, conf, bbox}          │
      └─────────────────────────────┘

COCO Class IDs:
- 0: person         - 67: cell phone
- 73: book          - 32: sports ball
- 64: potted plant  - etc...
```

---

## 3. POSE ESTIMATION FLOW

```
YOLOV8-POSE KEYPOINT DETECTION PIPELINE
═════════════════════════════════════════════════════════════════

Input Frame (BGR)
      │
      ▼
┌──────────────────────┐
│ Backbone Network     │  Shared feature extraction
│ (CSPDarknet)         │
└────────┬─────────────┘
         │
    ┌────▼─────┐
    │ Neck      │  Multi-scale feature fusion
    │ (PAN)     │
    └────┬──────┘
         │
   ┌─────┴──────────────────┐
   │                        │
   ▼                        ▼
┌──────────┐         ┌────────────┐
│ Detection│         │ Keypoint   │
│ Head     │         │ Head       │
│ (Boxes)  │         │ (17 KPs)   │
└────┬─────┘         └─────┬──────┘
     │                     │
     │      ┌──────────────┘
     │      │
     ▼      ▼
   ┌────────────────────────────┐
   │ Per-Person Keypoint        │
   │ Extraction (P persons)     │
   │                            │
   │ For each person k:         │
   │ • Extract bbox (x1,y1,x2,y2)
   │ • Extract 17 keypoints     │
   │   KP[0]: Nose              │
   │   KP[1]: Neck              │
   │   KP[5,6]: Shoulders       │
   │   KP[7,8]: Elbows          │
   │   KP[9,10]: Wrists         │
   │   KP[11,12]: Hips          │
   │   ... (17 total)           │
   │ • Extract confidence       │
   │   scores q[0..16]          │
   └────┬─────────────────────────┘
        │
        ▼
   ┌──────────────────────┐
   │ Confidence Filtering │
   │ q[i] ≥ τ_pose (0.6)  │
   └────┬─────────────────┘
        │
        ▼
   ┌──────────────────────────────┐
   │ Output Keypoints (P persons) │
   │ {keypoints, bbox, conf}      │
   └──────────────────────────────┘
```

---

## 4. TEMPORAL GRU ANALYSIS FLOW

```
GATED RECURRENT UNIT (GRU) TEMPORAL ANALYSIS
═════════════════════════════════════════════════════════════════

Frame Sequence: [f_i-29, f_i-28, ..., f_i-1, f_i]
                          │
                          ▼
         ┌─────────────────────────────┐
         │ FEATURE EXTRACTION PIPELINE │
         │ (For each frame)             │
         └──────────┬──────────────────┘
                    │
              ┌─────┴──────┬──────────┬─────────┐
              │            │          │         │
              ▼            ▼          ▼         ▼
         ┌────────┐ ┌─────────┐ ┌──────┐ ┌──────────┐
         │Head    │ │Hand     │ │Body  │ │Position  │
         │Angle   │ │Velocity │ │Pose  │ │Change    │
         │(1D)    │ │(2D)     │ │(6D)  │ │(2D)      │
         └────┬───┘ └────┬────┘ └──┬───┘ └────┬─────┘
              │          │         │          │
              └──────────┴────┬────┴──────────┘
                              │
                    ┌─────────▼──────────┐
                    │ Concatenate to     │
                    │ 12D Feature Vector │
                    │ f_i = [θ, ḋθ, ...]│
                    └─────────┬──────────┘
                              │
    ┌─────────────────────────▼──────────────────────────────┐
    │              TEMPORAL FEATURE BUFFER                   │
    │  Sliding window of 30 frames (~1 sec at 30 FPS)       │
    │                                                         │
    │  [f_i-29] → [f_i-28] → ... → [f_i-1] → [f_i]         │
    │                                                         │
    │  Input shape: (30, 12) = 30 timesteps × 12 features   │
    └────────────────────────┬────────────────────────────────┘
                             │
        ┌────────────────────▼──────────────────────┐
        │        GRU CELL PROCESSING                │
        │  Hidden State: h_t ∈ ℝ³²                 │
        │                                            │
        │  For t = 0 to 29:                         │
        │    z_t = σ(W_z·f_t + U_z·h_t-1 + b_z)   │ Update Gate
        │    r_t = σ(W_r·f_t + U_r·h_t-1 + b_r)   │ Reset Gate
        │    h̃_t = tanh(W_h·f_t + U_h·(r_t⊙h_t-1))│ Candidate
        │    h_t = (1-z_t)⊙h_t-1 + z_t⊙h̃_t       │ New State
        │                                            │
        │  Output: h_30 ∈ ℝ³² (final hidden state) │
        └────────────────┬──────────────────────────┘
                         │
        ┌────────────────▼─────────────────┐
        │  BEHAVIOR CLASSIFIER             │
        │  (Linear Layer + Sigmoid)        │
        │                                   │
        │  conf_sideways    = σ(W_1·h_30)  │
        │  conf_hand        = σ(W_2·h_30)  │
        │  conf_notes       = σ(W_3·h_30)  │
        │  conf_general     = σ(W_4·h_30)  │
        │                                   │
        │  Output: 4D confidence vector    │
        └────────────────┬─────────────────┘
                         │
        ┌────────────────▼──────────────────────┐
        │  THRESHOLDING (τ = 0.7)               │
        │                                        │
        │  For each behavior_i:                 │
        │    IF conf_i ≥ 0.7:                   │
        │      → Create detection pattern       │
        │      → Add to results list            │
        └────────────────┬──────────────────────┘
                         │
        ┌────────────────▼────────────────┐
        │  OUTPUT: BEHAVIOR PATTERNS      │
        │  {type, confidence, duration}   │
        └─────────────────────────────────┘
```

---

## 5. MULTI-PERSON CORRELATION ANALYSIS

```
DOCUMENT PASSING DETECTION (Multi-Person Analysis)
═════════════════════════════════════════════════════════════════

Input: Multiple detected persons with pose keypoints
       Person 1 keypoints    Person 2 keypoints
       Person 3 keypoints    Person 4 keypoints
              │                      │
              └──────────┬───────────┘
                         ▼
         ┌───────────────────────────┐
         │ WRIST EXTRACTION          │
         │ (Keypoint indices 9, 10)  │
         │                           │
         │ For each person:          │
         │ • Left wrist: KP[9]       │
         │ • Right wrist: KP[10]     │
         └────────┬──────────────────┘
                  │
        ┌─────────▼────────────┐
        │ PAIRWISE DISTANCE    │
        │ COMPUTATION          │
        │                      │
        │ For person i, j:     │
        │ d(i,j) = min(        │
        │  ||L_i - L_j||,      │
        │  ||L_i - R_j||,      │
        │  ||R_i - L_j||,      │
        │  ||R_i - R_j||       │
        │ )                    │
        └────────┬─────────────┘
                 │
        ┌────────▼──────────────┐
        │ PROXIMITY THRESHOLD   │
        │ τ_hand = 80 pixels    │
        │                       │
        │ IF d(i,j) < 80:       │
        │  ✓ Hands close        │
        └────────┬──────────────┘
                 │
        ┌────────▼────────────────────┐
        │ TEMPORAL CORRELATION CALC.  │
        │                             │
        │ corr(v_i, v_j) =           │
        │ Σ(v_i - v̄_i)(v_j - v̄_j)  │
        │ ─────────────────────       │
        │ √Σ(v_i-v̄_i)²√Σ(v_j-v̄_j)² │
        │                             │
        │ where v = hand velocity    │
        └────────┬────────────────────┘
                 │
        ┌────────▼────────────────────┐
        │ MULTI-FACTOR DECISION       │
        │                             │
        │ Document Passing IF:        │
        │ • d(i,j) < 100 pixels       │
        │ • corr(v_i, v_j) > 0.6     │
        │ • duration > 5 frames       │
        │ • confidence > 0.7          │
        └────────┬────────────────────┘
                 │
        ┌────────▼──────────────────────┐
        │ OUTPUT DETECTION              │
        │ {type: 'note_passing',        │
        │  confidence: score,           │
        │  persons: [i, j],             │
        │  distance: d(i,j)}            │
        └───────────────────────────────┘
```

---

## 6. FRAME-BY-FRAME DETECTION TIMELINE

```
DETECTION TIMELINE FOR VIDEO SEQUENCE
═══════════════════════════════════════════════════════════════

Time →  Frame 0    Frame 10   Frame 20   Frame 30   Frame 40
        │          │          │          │          │
        ├──────────┼──────────┼──────────┼──────────┤
        ▼          ▼          ▼          ▼          ▼
    ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐
    │Person 1│ │Person 1│ │Person 1│ │Person 1│ │Person 1│
    │Person 2│ │Person 2│ │Person 2│ │Person 2│ │Person 2│
    └────┬───┘ └────┬───┘ └────┬───┘ └────┬───┘ └────┬───┘
         │          │          │          │          │
    ┌────▼───────┐ ┌▼──────┐ ┌▼──────┐ ┌▼──────┐ ┌▼──────┐
    │Detections: │ │Det.:  │ │Det.:  │ │Det.:  │ │Det.:  │
    │ Phone (0.8)│ │Hand   │ │Posture│ │Phone+ │ │Notes  │
    │ Normal pos.│ │close  │ │dev.   │ │hand   │ │pass.  │
    │ OK posture │ │(0.6)  │ │(0.75) │ │(0.85) │ │(0.92) │
    └────┬───────┘ └───┬───┘ └───┬───┘ └───┬───┘ └───┬───┘
         │             │         │         │         │
         └─────────────┼─────────┼─────────┼─────────┘
                       │         │         │
                    Aggregation & Temporal Smoothing
                       │         │         │
                       ▼         ▼         ▼
                   CHEATING BEHAVIOR PROFILE
                   ═══════════════════════════════
                   Frame 20-40: Possible Note Passing
                   - Multiple hand proximity events
                   - Coordinated movement (corr: 0.78)
                   - High confidence (avg: 0.84)
                   → ALERT: High-risk behavior detected
```

---

## 7. DETECTION COLOR CODING SCHEME

```
BOUNDING BOX ANNOTATION COLORS
═══════════════════════════════════════════════════════════════

Color Code Legend (BGR Format):

┌─────────────────────────────────────────┐
│ 🔴 RED     (0, 0, 255)                 │
│    → Phone detected (HIGH PRIORITY)     │
│    → Immediate cheating indicator       │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│ 🟠 ORANGE  (0, 165, 255)                │
│    → Bad posture detected               │
│    → Moderate concern                   │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│ 🟣 MAGENTA (255, 0, 255)                │
│    → Position change (left seat)        │
│    → High alert                         │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│ 🟡 YELLOW  (0, 255, 255)                │
│    → Document passing                   │
│    → Multi-person coordination          │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│ 🔵 BLUE    (255, 165, 0)                │
│    → Sideways looking (temporal)        │
│    → Suspicious behavior                │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│ 🟣 PURPLE  (128, 0, 128)                │
│    → Suspicious hand movement           │
│    → GRU pattern detected               │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│ 🟢 GREEN   (0, 255, 0)                  │
│    → Normal behavior (no alert)         │
│    → Compliant student                  │
└─────────────────────────────────────────┘

EXAMPLE ANNOTATED FRAME:
┌─────────────────────────────────────────┐
│ Frame #245 | Time: 8.17s | FPS: 30     │
│                                         │
│  ┌──────────────────────────────────┐  │
│  │ Classroom View                   │  │
│  │                                  │  │
│  │    [PERSON 1]        [PERSON 2] │  │
│  │    🔴(Phone)          🟡(Hands) │  │
│  │   bbox:223,45        bbox:412,67│  │
│  │   conf:0.89          conf:0.76  │  │
│  │                                  │  │
│  │    [PERSON 3]        [PERSON 4] │  │
│  │    🟢(OK)            🟠(Posture)│  │
│  │   bbox:512,120       bbox:620,98│  │
│  │   conf:0.92          conf:0.68  │  │
│  │                                  │  │
│  └──────────────────────────────────┘  │
│                                         │
│ SUMMARY:                                │
│ Detections: 4 total                    │
│ Critical: 2 (Phone, Hand proximity)    │
│ Warning: 1 (Posture)                   │
│ Normal: 1                               │
└─────────────────────────────────────────┘
```

---

## 8. SYSTEM PERFORMANCE GRAPH

```
REAL-TIME PERFORMANCE METRICS
═══════════════════════════════════════════════════════════════

FPS vs CPU Usage:
30 ┤     ╭─╮
   │     │ │
25 ┤    ╭┤ │
   │    │ │ │
20 ┤  ╭─┤ │ │                    Target: 30 FPS
   │  │ │ │ │                    CPU Usage: 65%
15 ┤ ╭┤ │ │ │  ╭────────────
   │ │ │ │ │ ╭─┤
10 ┤─┤ │ │ │─┤ ├──────────
   │ │ │ │ │ │ │
 5 ┤─┴─┴─┴─┴─┴─┴──────────
   ├─────────────────────────
   0  i7  RPi  RPi+  ARM64  GPU
      CPU       GPU   Cortex  RTX

Legend:
━━━━ FPS (frames/sec)
- - CPU Usage (%)

Latency Per Component:
┌──────────────────────────────┐
│ YOLOv8-Nano    ████░░░ 8ms   │
│ YOLOv8-Pose    ██████░ 10ms  │
│ GRU Analyzer   ██░░░░░ 2ms   │
│ Total          ████████░ 20ms│
│ Budget         ████████░░ 33ms│
└──────────────────────────────┘

Memory Usage Over Time:
 400 ┤         ╭────────
     │        ╭┤
 300 ┤       ╭┤
     │      ╭┤
 200 ┤    ╭─┤
     │  ╭─┤ └────── (Stabilizes with cleanup)
 100 ┤──┤
     │__└─────────────────────
     └────────────────────────
     0    10   20   30   40   50  Time(sec)
```

---

## 9. DETECTION CONFIDENCE DISTRIBUTION

```
CONFIDENCE SCORE DISTRIBUTION
═══════════════════════════════════════════════════════════════

Detection Distribution (100-frame sample):

Phone Detection Confidence:
    Frequency
        │     ╭─╮
     10 ├──╭──┤ ├──╭──
        │  │  │ │  │  ╭─
      8 ├──┤  │ │  ├──┤ ╭─
        │  │  │ │  │  │ │
      6 ├──┤  ├─┤  │  │ ├─
        │  │  │ │  │  │ │  ╭─
      4 ├──┤  │ │  │  │ │  ├─
        │  │  │ │  │  │ │  │
      2 ├──┤  │ │  │  │ │  ├─╭─
        │  │  │ │  │  │ │  │ │
      0 └──┴──┴─┴──┴──┴─┴──┴─┴────
        0.2 0.4 0.6 0.8 0.9 1.0 (confidence)
                 │
                 └─ Threshold: 0.5

Statistics:
┌─────────────────────────────────┐
│ Mean Confidence:      0.78       │
│ Median:               0.81       │
│ Std Dev:              0.12       │
│ Min:                  0.52       │
│ Max:                  0.98       │
│ Above threshold:      87.5%      │
└─────────────────────────────────┘
```

---

## 10. DATA FLOW DIAGRAM (DETAILED)

```
COMPLETE DATA FLOW ARCHITECTURE
═══════════════════════════════════════════════════════════════

INPUT SOURCES
├── Video File (MP4, AVI)
├── Webcam Stream (Real-time)
└── Network Stream (RTSP)
           │
           ▼
    ┌──────────────┐
    │ Video Buffer │
    └──────┬───────┘
           │
    ┌──────▼────────────┐
    │ Django Views      │
    │ (detection/)      │
    └──────┬────────────┘
           │
    ┌──────▼──────────────┐
    │ VideoProcessor      │
    │ • Frame Extract     │
    │ • Get video props   │
    │ • Normalize         │
    └──────┬──────────────┘
           │
     ┌─────▼─────────────┬───────────┐
     │                   │           │
     ▼                   ▼           ▼
┌─────────────┐  ┌───────────────┐  ┌──────────────┐
│ YOLO-Nano   │  │ YOLO-Pose     │  │ GRU Analyzer │
│ Object Det  │  │ Pose Est.     │  │ Temporal     │
└──────┬──────┘  └────────┬──────┘  └──────┬───────┘
       │                  │                │
       └──────────┬───────┴────────────────┘
                  │
           ┌──────▼──────────────┐
           │ Feature Aggregator  │
           │ • Combine outputs   │
           │ • Fuse confidence   │
           │ • Temporal smooth   │
           └──────┬──────────────┘
                  │
           ┌──────▼──────────────┐
           │ Detection Records   │
           │ [{                  │
           │   type: str,        │
           │   confidence: float,│
           │   frame_number: int,│
           │   bbox: dict,       │
           │   ...               │
           │ }]                  │
           └──────┬──────────────┘
                  │
        ┌─────────┴──────────┬──────────┐
        │                    │          │
        ▼                    ▼          ▼
    ┌────────────┐  ┌──────────────┐  ┌──────────────┐
    │ Database   │  │ Annotation   │  │ Report       │
    │ Storage    │  │ Frame Render │  │ Generation  │
    │            │  │              │  │              │
    │ Models:    │  │ • Draw boxes │  │ • Statistics │
    │ • Result   │  │ • Color code │  │ • Timeline   │
    │ • Detection│  │ • Add labels │  │ • CSV export │
    │ • Session  │  │ • Timestamp  │  │ • PDF report │
    └────────────┘  └──────┬───────┘  └──────────────┘
                           │
                           ▼
                    ┌────────────────┐
                    │ Output Files   │
                    │ • Annotated MP4│
                    │ • JSON report  │
                    │ • Timestamps   │
                    └────────────────┘

DATABASE SCHEMA
═════════════════════════════════════════════════════════════════

ExamSession
├── id (PK)
├── name: str
├── date: datetime
├── video_file: FK→ExamVideo
└── instructor: FK→User

ExamVideo
├── id (PK)
├── file: FileField
├── duration: float
├── fps: int
├── resolution: str
└── exam_session: FK→ExamSession

DetectionResult
├── id (PK)
├── video_file: FK→ExamVideo
├── behavior_type: str
├── confidence: float
├── frame_number: int
├── timestamp: float
├── bbox_x, bbox_y, bbox_width, bbox_height: float
├── details: text
└── created_at: datetime

EmailSettings
├── id (PK)
├── user: FK→User
├── email_alerts: bool
├── threshold: float
└── alert_types: JSON
```

