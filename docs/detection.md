# Person Detection Pipeline

This document describes the **currently implemented person-detection code** in EPD. It documents the existing YOLO image detector and ByteTrack video tracker. It does not claim that activity recognition or VLM inference is implemented.

## 1. Current pipeline

```mermaid
flowchart TD
    A[CLI arguments: --source / --output] --> B[main.py]
    B --> C[Load settings and PersonDetector]
    C --> D{Input extension}
    D -->|Image| E[core/image_processor.py]
    D -->|Video| F[core/video_processor.py]
    E --> G[OpenCV imread]
    G --> H[PersonDetector.detect]
    H --> I[Ultralytics YOLO predict]
    I --> J[Person boxes + confidence]
    J --> K[utils/visualization.py]
    K --> L[Annotated image]
    F --> M[OpenCV VideoCapture]
    M --> N[Read frame]
    N --> O[PersonDetector.track]
    O --> P[YOLO track + ByteTrack]
    P --> Q[Person boxes + track IDs]
    Q --> K
    K --> R[Annotated video frame]
    R --> S{More frames?}
    S -->|Yes| N
    S -->|No| T[Release video resources]
```

## 2. Main entry point — `main.py`

The command-line entry point:

1. Reads the required `--source` and `--output` arguments.
2. Accepts optional `--weights` and `--device` arguments.
3. Checks that the input file exists and creates the output directory.
4. Instantiates `PersonDetector`.
5. Chooses the image or video pipeline based on the file extension.

Example:

```powershell
python main.py --source sample/work.png --output outputs/work_result.png
```

For video:

```powershell
python main.py --source sample/hall.mp4 --output outputs/hall_result.mp4
```

To select weights or an inference device:

```powershell
python main.py --source sample/work.png --output outputs/work_result.png --weights yolo11n.pt --device cpu
```

Use `--device 0` when the installed PyTorch/Ultralytics environment supports the first CUDA GPU.

## 3. Model wrapper — `models/person_detector.py`

`PersonDetector` loads the Ultralytics YOLO model once during initialization.

- `detect(frame)` calls `model.predict(...)` for a single image/frame.
- `track(frame, persist=True)` calls `model.track(...)` with the configured ByteTrack tracker. It is intended for sequential video frames so track identities can persist.

Both methods filter to COCO class ID `0`, which represents a person. They use the configured confidence and IoU thresholds and pass through the optional inference device.

## 4. Settings — `config/settings.py`

| Setting | Current value | Meaning |
|---|---:|---|
| `DEFAULT_WEIGHTS` | `yolo11n.pt` | Default YOLO model weights |
| `PERSON_CLASS_ID` | `0` | COCO person class |
| `DEFAULT_CONFIDENCE` | `0.35` | Minimum detection confidence |
| `DEFAULT_IOU` | `0.45` | IoU threshold used by prediction/tracking |
| `DEFAULT_TRACKER` | `bytetrack.yaml` | Ultralytics ByteTrack configuration |

The confidence threshold controls which detections are retained. The IoU threshold is used by the detector's prediction/tracking configuration; it is not an activity-confidence score.

## 5. Image pipeline — `core/image_processor.py`

For a still image, EPD:

1. Loads the image with OpenCV `cv2.imread`.
2. Raises an error if the image cannot be read.
3. Calls `detector.detect(frame)`.
4. Passes the detections to `annotate_result`.
5. Saves the annotated image with `cv2.imwrite`.
6. Returns the number of detected person boxes.

A still-image detection does not create a persistent identity across separate images.

## 6. Video pipeline — `core/video_processor.py`

For a video file, EPD:

1. Opens the video using `cv2.VideoCapture`.
2. Reads its FPS and frame dimensions.
3. Creates an output video writer.
4. Reads frames sequentially.
5. Calls `detector.track(frame, persist=True)` for each frame.
6. Draws the detections and track IDs and writes each annotated frame.
7. Releases the capture and writer, including when processing raises an error.

ByteTrack IDs are tracking identifiers within a video sequence. They are not verified real-world identities.

## 7. Visualization — `utils/visualization.py`

For each detected person, `annotate_result` draws a bounding box and a label containing:

- The track ID when available, otherwise the generic label `Person`.
- The work status, currently always `unknown`.
- The YOLO detection confidence.

The confidence shown is the detector's confidence that the box belongs to the person class. It is **not** confidence that the person is working.

## 8. Activity engine status — `core/activity_engine.py`

The current `ActivityEngine` is a placeholder, not an activity-recognition model. Its `predict` method returns:

- `activity: not_assessed`
- `work_status: unknown`
- `confidence: null`

This conservative behavior prevents EPD from treating a person detection, standing posture, or still image as proof of work or idleness. A test in `tests/test_activity_engine.py` checks this baseline behavior.

## 9. Dependencies

The current `requirements.txt` lists:

- `ultralytics` — YOLO detection and ByteTrack integration.
- `opencv-python` — image/video input, output, and annotation.
- `numpy` — numerical array dependency used in the computer-vision stack.

Install them in the project's virtual environment:

```powershell
pip install -r requirements.txt
```

Install a PyTorch build appropriate for the machine's CPU or CUDA setup as required by Ultralytics.

## 10. Current capabilities and limitations

| Capability | Implementation status |
|---|---|
| Person detection in a still image | Implemented |
| Person detection in video frames | Implemented |
| ByteTrack IDs across video frames | Implemented |
| Bounding-box and confidence annotation | Implemented |
| Activity recognition (e.g. operating a machine) | Not implemented |
| VLM-based image understanding | Design documented separately; not implemented |
| Working/Idle decision | Not implemented; status remains `unknown` |

**Important:** YOLO person detection answers “where is a person?” It does not answer “what is this person doing?”. Activity recognition requires a separate validated model and contextual evidence. A single image may describe a visible action, but usually cannot establish whether someone is truly working or idle.
