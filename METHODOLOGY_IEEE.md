# Malpractice Detector: Classroom Cheating Detection System
## IEEE-Formatted Methodology Section

---

## III. METHODOLOGY

### A. System Architecture Overview

Malpractice Detector employs a hierarchical detection pipeline combining real-time object detection, multi-person pose estimation, and temporal behavior analysis. The system is designed for edge device deployment with offline processing capabilities and zero external data transmission. Figure 1 illustrates the overall system architecture.

```
┌─────────────────────────────────────────────────────────────────────┐
│                         VIDEO INPUT STREAM                          │
│                      (Classroom Examination)                        │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
                    ┌────────────────────┐
                    │  Video Processor   │
                    │ - Frame Extraction │
                    │ - FPS Normalization│
                    │ - Preprocessing    │
                    └────────────────────┘
                             │
                ┌────────────┴────────────┐
                ▼                         ▼
        ┌──────────────────┐     ┌──────────────────┐
        │  Object Detection│     │  Pose Estimation │
        │   (YOLOv8-Nano)  │     │ (YOLOv8n-Pose)   │
        │                  │     │                  │
        │ - Phone Detection│     │ - Keypoint Ext.  │
        │ - Document Det.  │     │ - Multi-Person   │
        │ - Confidence     │     │ - Hand/Head Pos. │
        │   Filtering      │     │                  │
        └────────┬─────────┘     └────────┬─────────┘
                 │                        │
                 └────────────┬───────────┘
                              ▼
                    ┌─────────────────────┐
                    │  Temporal Analysis  │
                    │  (GRU Analyzer)     │
                    │                     │
                    │ - Feature Buffer    │
                    │ - Behavior Pattern  │
                    │   Classification    │
                    │ - Multi-Person Cor- │
                    │   relation          │
                    └────────────┬────────┘
                                 │
                    ┌────────────┴──────────────┐
                    ▼                           ▼
            ┌──────────────────┐    ┌──────────────────┐
            │ Single-Person    │    │ Multi-Person     │
            │ Behaviors        │    │ Behaviors        │
            │                  │    │                  │
            │ • Phone Usage    │    │ • Document Pass. │
            │ • Posture Dev.   │    │ • Coordinated    │
            │ • Position Change│    │   Movement       │
            │ • Head Rotation  │    │                  │
            │ • Hand Movement  │    │                  │
            └────────┬─────────┘    └────────┬─────────┘
                     │                       │
                     └───────────┬───────────┘
                                 ▼
                    ┌─────────────────────┐
                    │  Detection Fusion   │
                    │  & Aggregation      │
                    │                     │
                    │ - Confidence        │
                    │   Thresholding      │
                    │ - Temporal Smoothing│
                    │ - Report Generation │
                    └────────────┬────────┘
                                 ▼
                    ┌─────────────────────┐
                    │  Output Generation  │
                    │                     │
                    │ • Annotated Frames  │
                    │ • Detection List    │
                    │ • Statistics Report │
                    │ • Video Output      │
                    └─────────────────────┘
```

**Figure 1: Malpractice Detector System Architecture**

### B. Video Processing Module

#### 1) Frame Extraction and Normalization
The video processing pipeline begins with raw video input from classroom recordings:

**Input:** Video file at arbitrary frame rate $f_p$ and resolution $(W \times H)$

**Frame Extraction:** Frames are extracted sequentially using OpenCV VideoCapture:
$$\text{Frame}_i = \text{get\_frame}(i), \quad i = 0, 1, \ldots, N_f - 1$$

where $N_f$ is the total number of frames.

**Frame Skipping (Optional):** For computational efficiency:
$$\text{Processed\_Frame}_j = \text{Frame}_{j(s+1)}, \quad s \in [0, \infty)$$

where $s$ is the skip parameter. Default $s = 0$ (process all frames).

**Preprocessing:** Frames are converted from BGR to RGB and normalized to the range $[0, 1]$.

### C. Object Detection Layer (YOLOv8-Nano)

#### 1) Model Architecture
YOLOv8-Nano is a lightweight object detector selected for the following characteristics:
- **Inference Time:** 5-10 ms per frame at 416×416 resolution
- **Model Size:** ~3.2 MB (suitable for edge deployment)
- **Accuracy-Speed Trade-off:** 37.3 mAP@50 on COCO dataset

#### 2) Detection Pipeline
For each frame $F_i$:

**Detection:** 
$$\hat{B}, \hat{C}, \hat{S} = \text{YOLOv8-Nano}(F_i)$$

where:
- $\hat{B} = \{(x_1, y_1, x_2, y_2)_j\}_{j=1}^{M}$ are bounding boxes (M detections)
- $\hat{C} = \{c_j\}_{j=1}^{M}$ are class indices
- $\hat{S} = \{s_j\}_{j=1}^{M}$ are confidence scores

**Confidence Filtering:**
$$\text{Valid Detection}_j = \begin{cases} 
\text{True} & \text{if } s_j \geq \tau_{\text{conf}} \land c_j \in \{67, 73\} \\
\text{False} & \text{otherwise}
\end{cases}$$

where:
- $\tau_{\text{conf}} = 0.5$ (confidence threshold)
- Class ID 67 = cell phone (COCO)
- Class ID 73 = book (COCO)

#### 3) Detectable Cheating Behaviors
- **Phone Usage** ($c_j = 67$): Mobile device visibility in exam environment
- **Unauthorized Documents** ($c_j = 73$): Books or reference materials beyond exam scope

### D. Pose Estimation Layer (YOLOv8-Pose)

#### 1) Multi-Person Keypoint Detection
YOLOv8-Pose detects 17 anatomical keypoints per person:

**Detection:**
$$\hat{P}, \hat{K}, \hat{Q} = \text{YOLOv8-Pose}(F_i)$$

where:
- $\hat{P} = \{(x_1, y_1, w_1, h_1)_k\}_{k=1}^{P}$ are person bounding boxes (P persons)
- $\hat{K} = \{\mathbf{kp}_{k,17 \times 2}\}_{k=1}^{P}$ are 17 keypoint coordinates per person
- $\hat{Q} = \{\mathbf{q}_{k,17}\}_{k=1}^{P}$ are keypoint confidence scores

#### 2) Upper-Body Feature Extraction
Given detected keypoints $\mathbf{kp}_k = [kp_{0}, kp_{1}, \ldots, kp_{16}]$, we extract upper-body features:

**Keypoint Index Mapping:**
- Index 0: Nose
- Index 5, 6: Left/Right Shoulders
- Index 7, 8: Left/Right Elbows  
- Index 9, 10: Left/Right Wrists
- Index 11, 12: Left/Right Hips

**Upper-Body Subset:**
$$\mathbf{UB}_k = [kp_0, kp_5, kp_6, kp_7, kp_8, kp_9, kp_{10}]$$

#### 3) Posture Analysis

**Head Orientation Angle:**
$$\theta_{\text{head}} = \arctan2(kp_{0,y} - kp_{1,y}, kp_{0,x} - kp_{1,x})$$

(assumes keypoint 1 = left eye, keypoint 2 = right eye)

**Sideways Looking Detection:**
$$\text{Sideways} = \begin{cases}
\text{True} & \text{if } |\theta_{\text{head}} - \theta_{\text{ref}}| > \tau_{\text{angle}} \\
\text{False} & \text{otherwise}
\end{cases}$$

where $\tau_{\text{angle}} = 30°$ and $\theta_{\text{ref}}$ is the frontal reference angle.

**Spine Angle (Posture Quality):**
$$\theta_{\text{spine}} = \arctan2(kp_{6,y} - kp_{0,y}, kp_{6,x} - kp_{0,x})$$

**Posture Deviation Detection:**
$$\text{Bad Posture} = \begin{cases}
\text{True} & \text{if } |\theta_{\text{spine}} - 90°| > \tau_{\text{posture}} \\
\text{False} & \text{otherwise}
\end{cases}$$

where $\tau_{\text{posture}} = 30°$ (deviation from vertical).

#### 4) Position Tracking

**Initial Position Storage (Frame 0):**
$$\mathbf{pos}_{k,0} = \left(\frac{x_{1,k} + x_{2,k}}{2}, \frac{y_{1,k} + y_{2,k}}{2}\right)$$

**Position Change Detection:**
$$\text{Left Seat} = \begin{cases}
\text{True} & \text{if } \|\mathbf{pos}_{k,i} - \mathbf{pos}_{k,0}\|_2 > \tau_{\text{pos}} \\
\text{False} & \text{otherwise}
\end{cases}$$

where $\tau_{\text{pos}} = 100$ pixels and $\|\cdot\|_2$ is Euclidean distance.

#### 5) Hand Proximity Analysis

**Wrist Coordinates:**
$$\text{Left Wrist}_k = kp_{9,k}, \quad \text{Right Wrist}_k = kp_{10,k}$$

**Inter-Person Hand Distance:**
$$d_{\text{hand}}(k_1, k_2) = \min(\|L_{k_1} - L_{k_2}\|_2, \|L_{k_1} - R_{k_2}\|_2, \|R_{k_1} - L_{k_2}\|_2, \|R_{k_1} - R_{k_2}\|_2)$$

**Document Passing Detection:**
$$\text{Hands Touching} = \begin{cases}
\text{True} & \text{if } d_{\text{hand}}(k_1, k_2) < \tau_{\text{hand}} \\
\text{False} & \text{otherwise}
\end{cases}$$

where $\tau_{\text{hand}} = 80$ pixels.

### E. Temporal Behavior Analysis (GRU Module)

#### 1) Feature Buffer Architecture

The temporal analysis module maintains a sliding window buffer for each person:

**Buffer Initialization:**
$$\text{Buffer}_k = \text{CircularQueue}(\text{window\_size}=30, \text{feature\_dim}=12)$$

**Feature Vector per Frame:**
$$\mathbf{f}_{k,i} = [\theta_{\text{head}}, \dot{\theta}_{\text{head}}, v_{hand,x}, v_{hand,y}, \dot{v}_{hand}, q_0, q_5, q_6, q_9, q_{10}, \Delta x_{\text{pos}}, \Delta y_{\text{pos}}]$$

where:
- $\theta_{\text{head}}$: Head rotation angle
- $\dot{\theta}_{\text{head}}$: Head rotation velocity
- $v_{hand,x}, v_{hand,y}$: Hand velocity components
- $\dot{v}_{hand}$: Hand acceleration magnitude
- $q_j$: Keypoint confidence scores
- $\Delta x_{\text{pos}}, \Delta y_{\text{pos}}$: Position displacement

**Buffer Update:**
$$\text{Buffer}_k.push(\mathbf{f}_{k,i})$$

#### 2) GRU Cell Implementation

**GRU Forward Pass:** For input $\mathbf{x}_t$ and previous hidden state $\mathbf{h}_{t-1}$:

**Update Gate:**
$$\mathbf{z}_t = \sigma(\mathbf{W}_z \mathbf{x}_t + \mathbf{U}_z \mathbf{h}_{t-1} + \mathbf{b}_z)$$

**Reset Gate:**
$$\mathbf{r}_t = \sigma(\mathbf{W}_r \mathbf{x}_t + \mathbf{U}_r \mathbf{h}_{t-1} + \mathbf{b}_r)$$

**Candidate Hidden State:**
$$\tilde{\mathbf{h}}_t = \tanh(\mathbf{W}_h \mathbf{x}_t + \mathbf{U}_h (\mathbf{r}_t \odot \mathbf{h}_{t-1}) + \mathbf{b}_h)$$

**New Hidden State:**
$$\mathbf{h}_t = (1 - \mathbf{z}_t) \odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t$$

where:
- $\sigma$: sigmoid activation function
- $\odot$: element-wise multiplication
- Dimensions: input $\mathbf{x}_t \in \mathbb{R}^{12}$, hidden state $\mathbf{h}_t \in \mathbb{R}^{32}$
- Xavier initialization: $\text{scale} = \sqrt{2.0/(12+32)} \approx 0.197$

#### 3) Sequence Processing

**Full Sequence Processing:**
$$\mathbf{H}_i = \text{GRU}([\mathbf{f}_{k,i-29}, \ldots, \mathbf{f}_{k,i}])$$

Output: $\mathbf{H}_i \in \mathbb{R}^{30 \times 32}$ (30 timesteps, 32 hidden units)

**Final Hidden State:**
$$\mathbf{h}_f = \mathbf{H}_i[-1]$$

#### 4) Behavior Classification

**Linear Classification Layer:**
$$\hat{\mathbf{y}} = \sigma(\mathbf{W}_{\text{class}} \mathbf{h}_f + \mathbf{b}_{\text{class}})$$

where $\mathbf{W}_{\text{class}} \in \mathbb{R}^{4 \times 32}$ classifies four behaviors:

1. **Sideways Looking** ($y_1$): Sustained head deviation
   $$\text{conf}_{\text{sideways}} = \sigma(\mathbf{w}_1 \cdot \mathbf{h}_f + b_1)$$

2. **Suspicious Hand Movement** ($y_2$): Rapid hand velocity patterns
   $$\text{conf}_{\text{hand}} = \sigma(\mathbf{w}_2 \cdot \mathbf{h}_f + b_2)$$

3. **Document Passing** ($y_3$): Coordinated multi-person movement
   $$\text{conf}_{\text{passing}} = \sigma(\mathbf{w}_3 \cdot \mathbf{h}_f + b_3)$$

4. **General Suspicious** ($y_4$): Ensemble behavior
   $$\text{conf}_{\text{general}} = \sigma(\mathbf{w}_4 \cdot \mathbf{h}_f + b_4)$$

**Detection Threshold:**
$$\text{Behavior Detected} = \begin{cases}
\text{True} & \text{if } \text{conf} \geq \tau_{\text{temporal}} \\
\text{False} & \text{otherwise}
\end{cases}$$

where $\tau_{\text{temporal}} = 0.7$ (temporal confidence threshold).

### F. Multi-Person Correlation Analysis

#### 1) Pairwise Distance Computation

For all pairs of detected persons $(k_1, k_2)$ where $k_1 < k_2$:

**Spatial Proximity:**
$$d_{k_1,k_2}(i) = \|\mathbf{pos}_{k_1,i} - \mathbf{pos}_{k_2,i}\|_2$$

**Temporal Correlation:**
$$\text{corr}_{k_1,k_2} = \frac{\sum_{i=1}^{N} (v_{k_1,i} - \bar{v}_{k_1})(v_{k_2,i} - \bar{v}_{k_2})}{\sqrt{\sum_{i=1}^{N}(v_{k_1,i} - \bar{v}_{k_1})^2} \sqrt{\sum_{i=1}^{N}(v_{k_2,i} - \bar{v}_{k_2})^2}}$$

where $v_{k,i}$ is the hand velocity of person $k$ at frame $i$.

#### 2) Note Passing Detection

**Coordinated Movement Pattern:**
$$\text{Note Passing} = \begin{cases}
\text{True} & \text{if } d_{k_1,k_2} < 100 \land \text{corr}_{k_1,k_2} > 0.6 \land \text{duration} > 5 \text{ frames} \\
\text{False} & \text{otherwise}
\end{cases}$$

### G. Detection Aggregation and Output

#### 1) Confidence Fusion

**Per-Frame Detection Set:**
$$\mathcal{D}_i = \{\text{det}_1, \text{det}_2, \ldots, \text{det}_M\}$$

where each detection contains: type, confidence, bounding box, frame number.

#### 2) Temporal Smoothing

**Moving Average Confidence:**
$$\bar{\text{conf}}_j = \frac{1}{w} \sum_{i=i_0}^{i_0+w-1} \text{conf}_{j,i}$$

where $w=5$ (smoothing window).

#### 3) Output Report Generation

**Detection Summary:**
$$\text{Report} = \{\text{frame\_id}, \text{behavior\_type}, \text{confidence}, \text{bbox}, \text{duration}\}$$

**Annotated Video Output:** Frames rendered with bounding boxes (color-coded per behavior type) at original frame rate.

### H. Privacy and Computational Efficiency

#### 1) Edge Device Optimization
- **No Cloud Processing:** All computations local to edge device
- **No Audio:** Video-only processing (ethical guarantee)
- **Model Sizes:** YOLOv8n (6.3 MB) + YOLOv8n-pose (7.7 MB) + GRU module (0.5 MB) = ~15 MB total

#### 2) Computational Complexity
- **YOLOv8-Nano:** $\mathcal{O}(HW \log(HW))$ ~ 5-10 ms/frame
- **GRU Processing:** $\mathcal{O}(T \times h \times d) = \mathcal{O}(30 \times 32 \times 12)$ ~ 1-2 ms/frame
- **Total Latency:** ~10-15 ms/frame (achieves 66+ FPS at 30 FPS video)

### I. System Parameters and Configuration

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Object Confidence Threshold | 0.5 | Balance between recall and precision |
| Pose Confidence Threshold | 0.6 | Keypoint detection reliability |
| Position Threshold | 100 px | Seat displacement sensitivity |
| Hand Proximity Threshold | 80 px | Contact detection precision |
| Posture Angle Threshold | 30° | Abnormal posture tolerance |
| Temporal Window | 30 frames | ~1 second context (30 FPS) |
| Sideways Look Threshold | 0.7 | GRU confidence level |
| Hand Movement Sensitivity | 0.6 | Velocity pattern threshold |
| GRU Hidden Size | 32 | Edge optimization |

---

## REFERENCES

[1] J. Redmon and A. Farhadi, "YOLO: You Only Look Once," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit.*, pp. 779-788, 2016.

[2] U. Ultralytics, "YOLOv8: A state-of-the-art real-time object detector," https://github.com/ultralytics/ultralytics, 2023.

[3] K. Cho, B. van Merriënboer, C. Gulcehre, D. Bahdanau, F. Bougares, H. Schwenk, and Y. Bengio, "Learning phrase representations using RNN encoder-decoder for statistical machine translation," in *Proc. Conf. Empirical Methods Natural Language Process.*, pp. 1724-1734, 2014.

[4] Y. LeCun, Y. Bengio, and G. Hinton, "Deep learning," *Nature*, vol. 521, no. 7553, pp. 436-444, 2015.

[5] T.-Y. Lin, M. Maire, S. Belongie, J. Hays, P. Perona, D. Ramanan, P. Dollár, and C. L. Zitnick, "Microsoft COCO: Common objects in context," in *Proc. Eur. Conf. Comput. Vis.*, pp. 740-755, 2014.
