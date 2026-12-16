# Easy Person Detector (EPD)

A modular Python computer-vision project for detecting and tracking people in workplace images and videos.

## Current scope
- Detect people with Ultralytics YOLO (COCO person class).
- Track people across video frames with ByteTrack.
- Process still images and video files with OpenCV.
- Annotate detections with confidence and track IDs.
- Keep work-status as **unknown** until a dedicated, validated activity-recognition model and workplace-specific rules are added.

A person detector cannot determine whether someone is working. Standing still is not evidence of idleness, and a single image often lacks enough context. EPD will only make work-status estimates from observable, job-relevant actions and will preserve an unknown state when evidence is insufficient.

## Architecture
1. Input: image or video file.
2. Preprocessing: OpenCV frame/image loading.
3. Person detection: Ultralytics YOLO.
4. Tracking: ByteTrack for persistent video IDs.
5. Activity analysis (future): pose estimation and temporal action recognition.
6. Work-status engine: combine activity evidence and scene context.
7. Output: annotated image/video and later structured reports.

## Setup
Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run
Image:
```bash
python main.py --source samples/hall.jpg --output outputs/images/hall_result.jpg
```

Video:
```bash
python main.py --source samples/hall.mp4 --output outputs/videos/hall_result.mp4
```

Optional:
```bash
python main.py --source hall.mp4 --output result.mp4 --weights yolo11s.pt --device 0
```

The default weights are `yolo11n.pt`; Ultralytics downloads them on first run. Install a PyTorch build suitable for your CPU/CUDA environment.

## Roadmap
- [x] YOLO person detection baseline
- [x] ByteTrack video tracking baseline
- [x] Image and video processing pipelines
- [ ] Workplace zones and task context
- [ ] Pose/action recognition model
- [ ] Evaluated work-status classification
- [ ] GUI and reporting

Use appropriate notice, consent, access controls, and workplace privacy policies when processing people.
