import base64
import io
import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw, ImageOps

LM_STUDIO_URL = "http://127.0.0.1:2424"
MODEL_NAME = "medusa0.2line-9b"
PROMPT = """Transcribe only the target line of handwritten medieval Latin, mainly in Caroline minuscule, reading from left to right.

Preserve the original spelling, capitalization, numerals, and visible punctuation, including hyphens. Use Latin vocabulary, morphology, and syntax only to decide word boundaries. Put a single space between distinct words, even when they touch. Base all character readings on visible strokes.

Preserve visually distinct letterforms (e.g., s/ſ, r/ꝛ, u/v, i/j) using the appropriate Unicode characters. Use the corresponding standard letter when no suitable Unicode character exists.

Keep abbreviations unexpanded. Preserve identifiable abbreviation marks, including overlines, tildes, superscripts, strokes, and special signs, using Unicode characters or combining marks as appropriate.

Include initials and rubricated letters that belong to the target line. Omit clearly canceled text. Insert a correction or an addition above the line where it belongs if its insertion point is clear. Ignore stains, bleed-through, decoration, and writing from adjacent lines.

Use exactly one [] for each continuous stretch of visible but illegible writing. Keep the readable characters around it. Never put guesses inside brackets. Omit characters outside the crop. For example, write "non" when all three letters are legible, "[]on" when the first letter is visible but illegible, and "on" when the first letter is outside the crop. Return [] if the entire visible line is illegible. Return an empty string if no target-line writing is visible."""
LINE_MARGIN = 5

class MedusaTranscriber:
    def __init__(self, server_url: str=LM_STUDIO_URL):
        self.server_url = server_url.rstrip("/")
        self.model = None

    def _request(self, endpoint: str, payload: dict | None = None) -> dict:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = Request(
            self.server_url + endpoint,
            data=data,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=600) as response:
                return json.load(response)
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LM Studio returned HTTP {error.code}: {detail}") from error
        except URLError as error:
            raise RuntimeError(f"Cannot connect to LM Studio at {self.server_url}: {error.reason}") from error

    def _get_model(self) -> str:
        if self.model is None:
            models = self._request("/api/v1/models")["models"]
            matches = [model["key"] for model in models if MODEL_NAME in model["key"].lower()]
            if len(matches) != 1:
                raise RuntimeError(f"Expected one LM Studio model matching {MODEL_NAME}, found: {matches}")
            self.model = matches[0]
        return self.model

    def _transcribe_line(self, image: Image.Image) -> str:
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        response = self._request("/api/v1/chat", {
            "model": self._get_model(),
            "input": [
                {"type": "text", "content": PROMPT},
                {"type": "image", "data_url": f"data:image/png;base64,{encoded}"},
            ],
            "temperature": 0,
            "max_output_tokens": 512,
            "reasoning": "off",
            "store": False,
        })
        messages = [item["content"] for item in response["output"] if item["type"] == "message"]
        if len(messages) != 1 or not isinstance(messages[0], str):
            raise RuntimeError("LM Studio returned an unexpected transcription response")
        return messages[0].strip()

    def _line_image(self, page: Image.Image, boundary: list) -> Image.Image:
        xs, ys = zip(*boundary)
        left, top = max(0, min(xs)), max(0, min(ys))
        right, bottom = min(page.width, max(xs) + 1), min(page.height, max(ys) + 1)
        if left >= right or top >= bottom:
            raise ValueError("Line boundary has no pixels inside the image")

        crop = page.crop((left, top, right, bottom))
        mask = Image.new("L", crop.size, 0)
        local_boundary = [(x - left, y - top) for x, y in boundary]
        ImageDraw.Draw(mask).polygon(local_boundary, fill=255)
        bounds = mask.getbbox()
        if bounds is None:
            raise ValueError("Line boundary has no pixels inside the image")
        line = Image.new("RGB", crop.size, "white")
        line.paste(crop, mask=mask)
        line = line.crop(bounds)
        return ImageOps.expand(line, border=LINE_MARGIN, fill="white")

    def transcribe(self, instance_path: str, binarization_path: str):
        output_dir = os.path.dirname(binarization_path)
        transcription_filepath = os.path.join(output_dir, "transcription.json")

        with open(os.path.join(output_dir, "lines.json"), encoding="utf-8") as file: lines = json.load(file)["lines"]

        transcriptions = []
        with Image.open(instance_path) as image:
            page = image.convert("RGB")
            for line in lines:
                record = {"line": line["line"], "status": line["status"], "text": None}
                try: record["text"] = self._transcribe_line(self._line_image(page, line["boundary"]))
                except Exception as error: raise RuntimeError(f"Failed to transcribe line {line['line']} in {output_dir}") from error
                transcriptions.append(record)

        result = {"lines": transcriptions}
        with open(transcription_filepath, "w", encoding="utf-8") as file: json.dump(result, file, ensure_ascii=False, indent=4)
