"""Run one of the four models and save one prediction per photo."""

import argparse
import json
import os
import time
from pathlib import Path

from collect import read_rows
from evaluate import FIELDS, corners, iou, read_index

CONFIGS = {
    "dino": {"repo": "IDEA-Research/grounding-dino-tiny", "query": "butterfly.",
             "score": 0.28, "text_score": 0.22, "nms": 0.70},
    "owl": {"repo": "google/owlv2-base-patch16-ensemble",
            "query": ["a photo of a butterfly", "a photo of a moth"],
            "score": 0.10, "nms": 0.70},
    "qwen": {"repo": "Qwen/Qwen3-VL-2B-Instruct", "max_side": 1536, "max_new_tokens": 512},
    "yolo": {"classes": ["butterfly", "moth"], "imgsz": 640,
             "score": 0.015, "nms": 0.20, "candidate_score_floor": 0.001,
             "candidate_nms": 0.95, "max_det": 300},
}

PROMPT = (
    "Locate every identifiable adult butterfly or moth in the image. Include small, partially "
    "occluded or cropped adults. Put a tight separate box around the visible wings, body, "
    "antennae and legs of each individual. Do not include caterpillars, pupae, shadows or "
    "other insects. Return only a JSON array of boxes, each as [x_min,y_min,x_max,y_max] "
    "with integer coordinates normalized from 0 to 1000 over the entire image. "
    "If there are no identifiable adult butterflies or moths, return []."
)


def as_normalized(raw, width, height):
    x1, y1, x2, y2 = [max(0.0, min(1.0, float(value) / size))
                      for value, size in zip(raw, (width, height, width, height))]
    if x1 >= x2 or y1 >= y2:
        return None
    return dict(zip(FIELDS, (x1, y1, x2 - x1, y2 - y1)))


def suppress(candidates, threshold):
    """Keep the highest-scoring box when detections overlap (NMS)."""
    kept = []
    for score, box in sorted(candidates, key=lambda item: -item[0]):
        if all(iou(corners(box), corners(other)) <= threshold for other in kept):
            kept.append(box)
    return kept


def parse_qwen(text):
    raw = text.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.partition("\n")[2][:-3].strip()
    payload = json.loads(raw)
    if not isinstance(payload, list):
        raise ValueError("Qwen response is not a JSON array")
    boxes = []
    for item in payload:
        if isinstance(item, dict):
            item = item["bbox_2d"]
        if len(item) != 4 or not all(0 <= value <= 1000 for value in item):
            raise ValueError("Qwen produced invalid box coordinates")
        box = as_normalized(item, 1000, 1000)
        if box is None:
            raise ValueError("Qwen produced an empty or reversed box")
        if box not in boxes:
            boxes.append(box)
    return boxes


class Model:
    def __init__(self, name, snapshot, device, config):
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Qwen3VLForConditionalGeneration

        self.torch = torch
        self.config = config
        self.name = name
        self.device = device
        torch.manual_seed(2026)
        if name == "yolo":
            from ultralytics import YOLOWorld
            self.model = YOLOWorld(snapshot)
            self.model.set_classes(config["classes"])
            self.model.to(device)
        else:
            self.processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
            model_class = Qwen3VLForConditionalGeneration if name == "qwen" else AutoModelForZeroShotObjectDetection
            dtype = torch.float16 if name == "qwen" and device != "cpu" else torch.float32
            self.model = model_class.from_pretrained(snapshot, local_files_only=True, dtype=dtype).to(device).eval()

    def predict(self, image):
        with self.torch.inference_mode():
            if self.name == "qwen":
                return self.predict_qwen(image)
            if self.name == "yolo":
                return self.predict_yolo(image)
            return self.predict_detector(image)

    def predict_qwen(self, image):
        config = self.config
        image.thumbnail((config["max_side"], config["max_side"]))
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": config.get("prompt", PROMPT)},
        ]}]
        inputs = self.processor.apply_chat_template(messages, tokenize=True,
            add_generation_prompt=True, return_dict=True, return_tensors="pt").to(self.device)
        output = self.model.generate(**inputs, do_sample=False, max_new_tokens=config["max_new_tokens"])
        tokens = output[:, inputs.input_ids.shape[1]:]
        raw = self.processor.batch_decode(tokens, skip_special_tokens=True)[0]
        return parse_qwen(raw)

    def predict_detector(self, image):
        config = self.config
        query = [config["query"]] if self.name == "owl" else config["query"]
        inputs = self.processor(images=image, text=query, return_tensors="pt").to(self.device)
        output = self.model(**inputs)
        options = {"outputs": output, "threshold": config["score"],
                   "target_sizes": [(image.height, image.width)]}
        if self.name == "dino":
            options.update(input_ids=inputs.input_ids, text_threshold=config["text_score"])
        result = self.processor.post_process_grounded_object_detection(**options)[0]
        candidates = []
        for score, raw in zip(result["scores"].cpu().tolist(), result["boxes"].cpu().tolist()):
            box = as_normalized(raw, image.width, image.height)
            if box is not None:
                candidates.append((score, box))
        return suppress(candidates, config["nms"])

    def predict_yolo(self, image):
        config = self.config
        result = self.model.predict(source=image, imgsz=config["imgsz"],
            conf=config["candidate_score_floor"], iou=config["candidate_nms"],
            agnostic_nms=True, max_det=config["max_det"], device=self.device,
            half=False, augment=False, verbose=False, save=False)[0]
        candidates = []
        for score, raw in zip(result.boxes.conf.cpu().tolist(), result.boxes.xyxy.cpu().tolist()):
            box = as_normalized(raw, image.width, image.height)
            if box is not None and score > config["score"]:
                candidates.append((score, box))
        return suppress(candidates, config["nms"])


def main():
    from PIL import Image, ImageOps

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=CONFIGS, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--settings", type=Path, help="JSON configuration; defaults use the original prompts")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true", help="Continue a run with the same arguments")
    args = parser.parse_args()
    settings = json.loads(args.settings.read_text()) if args.settings else {}
    config = {**CONFIGS[args.model], **settings}
    images = read_rows(args.manifest)[:args.limit]
    existing = read_index(args.output) if args.resume and args.output.exists() else {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not existing:
        metadata = {**config, "model": args.model, "snapshot": str(args.snapshot), "device": args.device}
        args.output.with_suffix(".config.json").write_text(json.dumps(metadata, indent=2) + "\n")

    model = Model(args.model, args.snapshot, args.device, config)
    with args.output.open("a" if args.resume else "w", encoding="utf-8") as stream:
        for index, source in enumerate(images, 1):
            photo_id = source["photo_id"]
            if photo_id in existing:
                continue
            start = time.perf_counter()
            try:
                with Image.open(args.image_root / source["file"]) as raw:
                    image = ImageOps.exif_transpose(raw).convert("RGB")
                boxes = model.predict(image)
                row = {"photo_id": photo_id, "boxes": boxes, "error": None}
            except (OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
                row = {"photo_id": photo_id, "boxes": [], "error": f"{type(exc).__name__}: {exc}"}
            row["seconds"] = time.perf_counter() - start
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            if index <= 5 or index % 20 == 0 or row["error"]:
                print(index, photo_id, len(row["boxes"]), round(row["seconds"], 2), row["error"], flush=True)


if __name__ == "__main__":
    main()
