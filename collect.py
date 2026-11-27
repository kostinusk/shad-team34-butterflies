import argparse
import hashlib
import io
import json
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API = "https://api.inaturalist.org/v1/observations"
ADULT = {"term_id": 1, "term_value_id": 2}
MOTH = {"taxon_id": 47157, "without_taxon_id": 47224, **ADULT}
QUERIES = {
    "day": ({"taxon_id": 47224, **ADULT}, 2),
    "moth": (MOTH, 2),
    "pair": ({"taxon_id": 47157, "q": "mating", **ADULT}, 2),
    "larva": ({"taxon_id": 47157, "term_id": 1, "term_value_id": 4}, 1),
    "odonata": ({"taxon_id": 47792}, 2),
    "lacewing": ({"taxon_id": 48763}, 2),
    "flowers": ({"taxon_id": 47604}, 2),
    "other_plants": ({"taxon_id": 47126, "without_taxon_id": 47604}, 2),
}
USER_AGENT = "shad-crowdsourcing-course-2026/1.0"


def request(url):
    req = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(req, timeout=30) as response:
        return response.read()


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def photo_record(observation, photo, group):
    if photo.get("license_code") != "cc0":
        return None
    taxon = observation.get("taxon") or {}
    owner = observation.get("user") or {}
    return {
        "photo_id": photo["id"],
        "observation_id": observation["id"],
        "observation_url": f"https://www.inaturalist.org/observations/{observation['id']}",
        "url": photo["url"].replace("/square.", "/original."),
        "thumbnail_url": photo["url"].replace("/square.", "/small."),
        "license_code": "cc0",
        "attribution": photo["attribution"],
        "source_group": group,
        "source_taxon_id": taxon.get("id"),
        "source_taxon": taxon.get("name"),
        "observer_id": owner.get("id"),
    }


def collect(out):
    queries = []
    observed = set()
    records = []
    pages_dir = out / "observation-pages"
    pages_dir.mkdir(exist_ok=True)
    for group, (filters, pages) in QUERIES.items():
        group_rows = []
        page_size = 200 if group in ("day", "moth", "pair", "larva") else 50
        for page in range(1, pages + 1):
            url = API + "?" + urlencode({
                "photos": "true", "photo_license": "cc0", "per_page": page_size,
                "quality_grade": "research", "d1": "2019-01-01", "d2": "2026-09-01",
                "order_by": "created_at", "order": "desc", "page": page, **filters,
            })
            cache = pages_dir / f"{group}-{page}.jsonl"
            if cache.exists():
                meta, *page_rows = read_rows(cache)
            else:
                data = json.loads(request(url))
                meta = {"group": group, "url": url, "total_results": data["total_results"],
                        "observations": len(data["results"])}
                page_rows = []
                for observation in data["results"]:
                    for photo in observation.get("photos", []):
                        record = photo_record(observation, photo, group)
                        if record:
                            page_rows.append(record)
                            break
                jsonl(cache, [meta, *page_rows])
            queries.append(meta)
            for record in page_rows:
                key = group, record["observation_id"]
                if key not in observed:
                    observed.add(key)
                    group_rows.append(record)
            if meta["observations"] < page_size:
                break
            time.sleep(1.05)
        random.Random(f"shad-2026-{group}").shuffle(group_rows)
        records.extend(group_rows)
        print(group, len(group_rows), flush=True)
        jsonl(out / "candidates.jsonl", records)
    (out / "queries.json").write_text(json.dumps({
        "collected_at": datetime.now(UTC).isoformat(), "requests": queries,
    }, indent=2) + "\n", encoding="utf-8")


def fetch_images(out, mode, group, limit, selection):
    from PIL import Image, ImageOps
    candidates = read_rows(selection or out / "candidates.jsonl")
    if group:
        candidates = [r for r in candidates if r["source_group"] == group]
    if limit is not None:
        candidates = candidates[:limit]
    directory = out / ("thumbnails" if mode == "preview" else "images")
    directory.mkdir(exist_ok=True)

    def download(record):
        url = record["thumbnail_url"] if mode == "preview" else record["url"]
        ext = url.rsplit(".", 1)[-1]
        path = directory / f"{record['photo_id']}.{ext}"
        try:
            data = path.read_bytes() if path.exists() else request(url)
            with Image.open(io.BytesIO(data)) as image:
                image = ImageOps.exif_transpose(image)
                image.load()
                width, height = image.size
            if not path.exists():
                path.write_bytes(data)
            return {"photo_id": record["photo_id"], "file": str(path.relative_to(out)), "width": width, "height": height,
                    "sha256": hashlib.sha256(data).hexdigest(), "error": None}
        except (OSError, ValueError) as exc:
            return {"photo_id": record["photo_id"], "error": f"{type(exc).__name__}: {exc}"}

    unique = {r["photo_id"]: r for r in candidates}
    photo_records = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        for result in pool.map(download, unique.values()):
            photo_records[result["photo_id"]] = result
    rows = [{**record, **photo_records[record["photo_id"]]} for record in candidates]
    key = group or ("selected" if selection else "all")
    jsonl(out / f"{mode}-{key}.jsonl", rows)
    print(dict(Counter("ok" if r["error"] is None else r["error"] for r in rows)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("collect")
    for mode in ("preview", "download"):
        args = sub.add_parser(mode)
        args.add_argument("--group", choices=QUERIES)
        args.add_argument("--limit", type=int)
        args.add_argument("--selection", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "collect":
        collect(args.out)
    else:
        fetch_images(args.out, args.command, args.group, args.limit, args.selection)


if __name__ == "__main__":
    main()
