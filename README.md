# Easy Person Detector (EPD)

A modular Python computer-vision project for detecting people and analyzing visible activities in workplace images.

## Current scope
- Detect people with Ultralytics YOLO (COCO person class).
- Track people across video frames with ByteTrack.
- Process still images and video files with OpenCV.
- Optionally analyze each detected person's crop with a local Ollama vision-language model.
- Annotate image detections with the observed activity and a conservative work-status estimate.

A person detector cannot determine whether someone is working. Standing still is not evidence of idleness, and a single image often lacks enough context. The still-image VLM mode therefore uses only `working` or `unknown`; it never infers `idle` from one frame. Treat VLM results as visual estimates that require validation in the target workplace.

## Architecture
1. Input: image or video file.
2. Preprocessing: OpenCV image/frame loading.
3. Person detection: Ultralytics YOLO.
4. Tracking: ByteTrack for persistent video IDs.
5. Optional image activity analysis: send each detected person's crop with nearby scene context to a local Ollama VLM.
6. Work-status estimate: preserve `unknown` when direct evidence is insufficient.
7. Output: annotated image/video.

## Setup
Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Install and start Ollama, then download a vision model:

```bash
ollama pull qwen3-vl:2b
ollama list
```

Ollama should be running locally at `http://localhost:11434`.

## Run
Person detection only:

```bash
python main.py --source sample/work.png --output outputs/work_detection.jpg
```

Person detection plus local VLM analysis (still images only in this first integration):

```bash
python main.py --source sample/work.png --output outputs/work_activity.jpg --analyze-activities
```

Choose another Ollama model:

```bash
python main.py --source sample/work.png --output outputs/work_activity.jpg --analyze-activities --vlm-model qwen3-vl:2b
```

Video detection/tracking remains available without the VLM flag:

```bash
python main.py --source sample/hall.mp4 --output outputs/hall_result.mp4
```

Optional YOLO settings:

```bash
python main.py --source sample/work.png --output outputs/result.jpg --weights yolo11s.pt --device 0
```

The default weights are `yolo11n.pt`; Ultralytics downloads them on first run. Install a PyTorch build suitable for your CPU/CUDA environment.

## Limitations
- The first VLM integration analyzes still images only; VLM video sampling and temporal work-status analysis are not implemented.
- Each person's crop includes a margin of nearby scene context, but overlapping people or occlusion can still cause errors.
- A VLM may omit a person or describe an action incorrectly. Compare its output with the original image and validate on representative workplace data.
- A still image cannot establish that a person is idle.

Use appropriate notice, consent, access controls, and workplace privacy policies when processing people.
