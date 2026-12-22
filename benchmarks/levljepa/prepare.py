"""Rebuild the ordered benchmark subsets from local, pinned CC12M WebDataset shards."""

import argparse
import base64
import zlib
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

import PIL
from PIL import Image


def keys(block):
    """Decode ordered numeric WebDataset keys from a shard membership bitmap."""
    bitmap = zlib.decompress(base64.b64decode(block["bitmap"], validate=True))
    for offset, byte in enumerate(bitmap):
        for bit in range(8):
            if byte & (1 << bit):
                yield f"{block['first'] + 8 * offset + bit:09d}"


def materialize(section, shards, output, config):
    digest = hashlib.sha256()
    rows = []
    for block in section["blocks"]:
        shard = block["shard"]
        path = shards / shard
        with path.open("rb") as stream:
            if (
                hashlib.file_digest(stream, "sha256").hexdigest()
                != config["shards"][shard]
            ):
                raise ValueError(f"Source shard mismatch: {path}")
        with tarfile.open(path) as archive:
            members = {m.name: m for m in archive if m.isfile()}
            for key in keys(block):
                caption = (
                    archive.extractfile(members[key + ".txt"]).read().decode().strip()
                )
                member = next(
                    members[key + ext]
                    for ext in (".jpg", ".jpeg", ".png")
                    if key + ext in members
                )
                with Image.open(archive.extractfile(member)) as image:
                    rgb = image.convert("RGB")
                    rgb.thumbnail((384, 384))
                    encoded = io.BytesIO()
                    rgb.save(encoded, "JPEG", quality=92)
                raw = encoded.getvalue()
                sha = hashlib.sha256(raw).digest()
                digest.update(sha + caption.encode() + b"\0")
                filename = sha.hex() + ".jpg"
                (output / "images" / filename).write_bytes(raw)
                rows.append({"file": filename, "caption": caption, "sha256": sha.hex()})
    if len(rows) != section["count"] or digest.hexdigest() != section["sha256"]:
        raise ValueError(
            "Ordered image/caption identities differ from the recorded run"
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", choices=["128k", "1m"], required=True)
    args = parser.parse_args()
    with gzip.open(Path(__file__).with_name("selection.json.gz"), "rt") as stream:
        config = json.load(stream)
    if PIL.__version__ != config["pillow"]:
        parser.error(f"Canonical JPEG conversion requires Pillow {config['pillow']}")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "images").mkdir()
    splits = config["splits"]
    train = materialize(splits["small"], args.shards, args.output, config)
    if args.size == "1m":
        train.extend(materialize(splits["extension"], args.shards, args.output, config))
    validation = materialize(splits["validation"], args.shards, args.output, config)
    for name, rows in [("validation", validation), ("train", train)]:
        (args.output / f"{name}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
