"""Private line protocol for the isolated PaddleOCR interpreter."""

import base64
import json
import os
import sys
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import TextIO

import numpy as np

from anpr.application.models import validate_plate_image
from anpr.infrastructure.recognition.paddleocr import PaddleOCRPlateRecognizer


def _send(stream: TextIO, message: dict[str, object]) -> None:
    stream.write(json.dumps(message, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


def _serve(protocol: TextIO, model: Path, device: str) -> int:
    try:
        reader = PaddleOCRPlateRecognizer(model, device=device)
    except Exception:
        traceback.print_exc(file=sys.stderr)
        _send(protocol, {"status": "error"})
        return 1
    _send(protocol, {"status": "ready"})
    for line in sys.stdin:
        try:
            request = json.loads(line)
            shape = request["shape"]
            image = np.frombuffer(base64.b64decode(request["pixels"], validate=True), dtype=np.uint8).reshape(shape)
            validate_plate_image(image)
            result = reader.recognize(image)
            _send(protocol, {"status": "ok", "result": asdict(result) if result is not None else None})
        except Exception:
            traceback.print_exc(file=sys.stderr)
            _send(protocol, {"status": "error"})
    return 0


def main() -> int:
    # Keep provider and native library output out of the JSON response pipe.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", newline="\n") as protocol:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sys.stdout = sys.stderr
        return _serve(protocol, Path(sys.argv[1]), sys.argv[2])


if __name__ == "__main__":
    raise SystemExit(main())
