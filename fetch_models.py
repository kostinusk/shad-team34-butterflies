import argparse
import json
from pathlib import Path
from urllib.request import urlretrieve

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("models", nargs="+", choices=("dino", "owl", "qwen", "yolo"))
    args = parser.parse_args()
    for name in args.models:
        config_name = "yolo-world" if name == "yolo" else name
        config = json.loads((ROOT / "configs" / f"{config_name}.json").read_text())
        if name == "yolo":
            args.cache.mkdir(parents=True, exist_ok=True)
            snapshot = args.cache / "yolov8l-worldv2.pt"
            if not snapshot.exists():
                urlretrieve(config["weights_url"], snapshot)
        else:
            snapshot = snapshot_download(config["repo"], revision=config["revision"], cache_dir=args.cache,
                allow_patterns=["*.json", "*.jinja", "*.txt", "*.model", "*.safetensors"], max_workers=3)
        print(name, snapshot, flush=True)


if __name__ == "__main__":
    main()
