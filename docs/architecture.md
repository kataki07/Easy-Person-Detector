# EPD Architecture — YOLO + VLM

This document describes the **target architecture** for adding Vision-Language Model (VLM) analysis to Easy Person Detector. The VLM integration is a design proposal; it is **not implemented yet**.

## System diagram

```mermaid
flowchart TD
    A[Input: image / video / CCTV] --> B[OpenCV: decode and preprocess]
    B --> C[YOLO: detect people and relevant objects]
    C --> D[Person regions + scene context]
    D --> E[ByteTrack: persistent IDs for video]
    E --> F[Person crop + surrounding context]
    F --> G[VLM Adapter]
    G --> H[Structured activity description]
    H --> I[Activity normalizer / classifier]
    I --> J[Evidence and temporal aggregator]
    J --> K[Work Status Engine]
    K --> L[Annotated image / video]
    K --> M[JSON report]
    G --> G1[Local VLM]
    G --> G2[Cloud VLM API]
    J --> N[Unknown when evidence is insufficient]
```

## Component responsibilities

| Component | Responsibility |
|---|---|
| Input layer | Accept a still image, video file, or live camera stream. |
| OpenCV | Decode frames, resize/prepare images, and draw annotations. |
| YOLO detector | Detect people and optionally relevant objects such as tools or machines. |
| ByteTrack | Keep a stable track ID for each person across video frames. For a single still image, IDs are only local to that image. |
| Context builder | Prepare a crop of each person together with enough surrounding scene context. Avoid analyzing an isolated person crop when nearby tools or machines matter. |
| VLM adapter | Provide one interface for a local VLM or a cloud VLM API. |
| Activity normalizer | Convert the VLM's free-form description into a controlled activity label set. |
| Evidence / temporal aggregator | Combine repeated observations, confidence, and (for video) evidence across frames. |
| Work Status Engine | Apply explicit workplace rules to estimate Working, Idle, or Unknown. |
| Output layer | Produce annotated media and structured JSON results. |

## Example activity labels

The activity vocabulary should be configurable for the workplace. Initial examples:

- `operating_machine`
- `using_computer`
- `handling_material`
- `carrying_object`
- `walking`
- `sitting`
- `standing`
- `unknown`

These labels describe **visible actions or postures**. They do not automatically prove that a person is productive or idle.

## Suggested structured VLM response

The VLM adapter should request machine-readable output similar to:

```json
{
  "person_id": "person_1",
  "visible_activity": "operating_machine",
  "description": "The person appears to be interacting with the machine control panel.",
  "objects_involved": ["machine_control_panel"],
  "evidence": ["hand near control panel", "body oriented toward machine"],
  "confidence": 0.78,
  "needs_video_confirmation": true
}
```

The schema is illustrative. Validate model output before passing it to downstream components; never trust free-form model text as a final status decision.

## Work-status policy

- **Working**: only when configured, job-relevant evidence meets the workplace's validation rules.
- **Idle**: only when an explicit, validated rule supports this conclusion over an appropriate observation window.
- **Unknown**: when the image is ambiguous, the person is occluded, confidence is low, or a still image cannot establish the required behavior.

A single still image can support descriptions such as "sitting", "walking", or "hand near a control panel". It usually cannot establish whether someone is truly working or idle. Video and temporal evidence are preferred for work-status estimation.

## Deployment modes

The VLM adapter should hide provider-specific details behind one interface:

- **Local VLM**: inference on the user's machine; hardware and model-size constraints apply.
- **Cloud VLM API**: easier access to capable models, but images are sent to an external service and API credentials/privacy controls are required.
- **Hybrid**: configurable provider selection, with the same input/output schema.

## Suggested future module layout

```text
models/
  yolo_detector.py
  vlm_analyzer.py          # future
core/
  tracker.py
  context_builder.py       # future
  activity_classifier.py  # future
  evidence_aggregator.py   # future
  status_engine.py
config/
  settings.py
docs/
  architecture.md
```

## Implementation sequence

1. Keep the existing YOLO image-detection baseline working.
2. Define and validate the VLM request/response schema.
3. Implement a provider-neutral VLM adapter.
4. Build person crops with surrounding scene context.
5. Test visible-activity descriptions on labeled sample images.
6. Add temporal aggregation for video.
7. Add workplace-specific status rules and evaluate false positives/false negatives.

## Privacy and responsible use

Use appropriate notice, consent, access controls, retention limits, and workplace privacy policies when processing images or video of people. Treat model outputs as estimates, not definitive judgments about employee performance.
