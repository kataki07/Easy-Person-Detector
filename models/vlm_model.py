"""Local vision-language model client powered by Ollama."""

import base64
import json
from urllib.request import Request, urlopen

import cv2


class OllamaVLM:
    """Send an image crop to a locally running Ollama vision model."""

    def __init__(
        self,
        model="qwen3-vl:2b",
        host="http://localhost:11434",
        timeout=120,
    ):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout

    def analyze_activity(self, image):
        """Return structured activity evidence for one person's image crop."""
        ok, encoded = cv2.imencode(".jpg", image)
        if not ok:
            raise ValueError("Could not encode person crop as JPEG.")

        prompt = (
            "Analyze the visible actions of the person in this image. "
            "The crop may include nearby scene context. Do not identify the person. "
            "Return JSON only with exactly these keys: "
            '{"activity":"short description of the visible action",'
            '"evidence":"brief visible evidence",'
            '"work_status":"working or unknown",'
            '"confidence":0.0}. '
            "Use working only if a direct work-related action is clearly visible, "
            "such as handling work materials, using a tool, operating machinery, "
            "or working at a computer. Otherwise use unknown. "
            "A single still image cannot establish that someone is idle, so never "
            "return idle. Do not guess from clothing, location, or posture alone."
        )

        payload = {
            "model": self.model,
            "prompt": prompt,
            "images": [base64.b64encode(encoded.tobytes()).decode("ascii")],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0},
        }
        request = Request(
            f"{self.host}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with urlopen(request, timeout=self.timeout) as response:
            result = json.loads(response.read().decode("utf-8"))

        return json.loads(result.get("response", "{}"))
