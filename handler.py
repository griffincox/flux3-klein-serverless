#!/usr/bin/env python3
"""Runpod Serverless worker: FLUX.3 Image Klein (step-distilled, 16 steps).

Text-to-image and reference-conditioned image editing through the Hugging Face
diffusers modular pipeline (Flux3DistilledAutoBlocks). Reference images are
optional (0-10): with none the model runs text-to-image; with one or more it
runs image editing / multi-reference composition.

The prompt upsampler block is intentionally not loaded: the model receives the
caller's caption verbatim. Write prompts as full captions describing the target
image (subject, composition, lighting, atmosphere).

Weights: FLUX.3 Image Klein (FLUX Kommunity License), fp8r transformer variant,
Qwen3-VL-4B text encoder, FLUX.2 VAE. No safety classifier is loaded.
"""

from __future__ import annotations

import base64
import hashlib
import io
import math
import os
import random
import re
import threading
import time
import urllib.request
from typing import Any

import torch
from PIL import Image, ImageOps

MODEL_DIR = os.environ.get("FLUX3_DIR", "/opt/models/flux3")
CKPT_PATH = os.environ.get(
    "FLUX3_CKPT", os.path.join(MODEL_DIR, "variants", "fp8r", "model.safetensors")
)
MAX_INLINE_BYTES = 12 * 1024 * 1024
MAX_REFERENCES = 10
MIN_SIDE = 64
MAX_SIDE = 4096
MAX_SEQUENCE_LENGTH = 8192
DEFAULT_LAYERS = [4, 8, 12, 16, 20, 24, 28, 32]

DEFAULTS: dict[str, Any] = {
    "steps": 16,
    "output_format": "png",
    "jpeg_quality": 95,
    "max_sequence_length": 8192,
    "num_images": 1,
}

_PIPE = None
_PIPE_LOCK = threading.Lock()
_CALL_LOCK = threading.Lock()


def _log(msg: str) -> None:
    print(f"[flux3-worker] {msg}", flush=True)


def get_pipe():
    global _PIPE
    if _PIPE is None:
        with _PIPE_LOCK:
            if _PIPE is None:
                from diffusers import BFLQuantizationConfig, Flux3Transformer2DModel, ModularPipeline

                if not os.path.isdir(MODEL_DIR):
                    raise RuntimeError(f"model directory not found: {MODEL_DIR}")
                if not os.path.exists(CKPT_PATH):
                    raise RuntimeError(f"checkpoint not found: {CKPT_PATH}")

                t0 = time.time()
                base = ModularPipeline.from_pretrained(MODEL_DIR)
                blocks = base.blocks
                if "prompt_upsampler" in getattr(blocks, "sub_blocks", {}):
                    blocks.sub_blocks.pop("prompt_upsampler")
                pipe = blocks.init_pipeline(MODEL_DIR)
                _log(f"loading text encoder, tokenizer and VAE ({time.time() - t0:.1f}s)")
                pipe.load_components(
                    names=["text_encoder", "tokenizer", "vae"],
                    dtype={"vae": torch.float32, "default": torch.bfloat16},
                )
                _log(f"loading transformer {CKPT_PATH} ({time.time() - t0:.1f}s)")
                transformer = Flux3Transformer2DModel.from_single_file(
                    CKPT_PATH,
                    config=MODEL_DIR,
                    subfolder="transformer",
                    quantization_config=BFLQuantizationConfig(compute_dtype=torch.bfloat16),
                    dtype=torch.bfloat16,
                )
                pipe.update_components(transformer=transformer)
                pipe.to("cuda")
                _PIPE = pipe
                _log(f"pipeline ready in {time.time() - t0:.1f}s")
    return _PIPE


def _decode_data_url(s: str) -> bytes:
    if s.startswith("data:"):
        _, _, s = s.partition(",")
    return base64.b64decode(s)


def _load_image_bytes(item: Any, index: int) -> tuple[str, bytes]:
    """Accept a base64 string, data URL, dict {filename, data_base64, url}, or http(s) URL."""
    if isinstance(item, str):
        if item.startswith("http://") or item.startswith("https://"):
            req = urllib.request.Request(item, headers={"User-Agent": "flux3-worker/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read(MAX_INLINE_BYTES + 1)
            if len(data) > MAX_INLINE_BYTES:
                raise ValueError(f"image {index + 1} exceeds {MAX_INLINE_BYTES} bytes")
            return f"{index + 1:02d}.img", data
        return f"{index + 1:02d}.img", _decode_data_url(item)
    if isinstance(item, dict):
        fname = str(item.get("filename") or item.get("name") or f"{index + 1:02d}.img")
        if item.get("url"):
            return _load_image_bytes(item["url"], index)
        b64 = item.get("data_base64") or item.get("base64") or item.get("data")
        if not b64:
            raise ValueError(f"image {index + 1} dict needs data_base64 or url")
        return fname, _decode_data_url(str(b64))
    raise ValueError(f"unsupported image entry at index {index}")


def _collect_images(inp: dict[str, Any]) -> list[Image.Image]:
    raw: list[Any] = []
    for key in ("images", "image_base64", "images_base64", "image_urls"):
        v = inp.get(key)
        if v is None:
            continue
        raw.extend(v if isinstance(v, (list, tuple)) else [v])
    if inp.get("image") is not None:
        v = inp["image"]
        raw.extend(v if isinstance(v, (list, tuple)) else [v])
    if len(raw) > MAX_REFERENCES:
        raise ValueError(f"at most {MAX_REFERENCES} reference images (got {len(raw)})")

    images: list[Image.Image] = []
    for i, item in enumerate(raw):
        _, data = _load_image_bytes(item, i)
        try:
            img = Image.open(io.BytesIO(data))
            img = ImageOps.exif_transpose(img)
            if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                img = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba)
            images.append(img.convert("RGB"))
        except Exception as exc:
            raise ValueError(f"could not decode image {i + 1}: {exc}") from exc
    return images


def _get_int(inp: dict[str, Any], key: str, default: int, lo: int | None = None, hi: int | None = None) -> int:
    v = inp.get(key, default)
    if v is None:
        v = default
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        raise ValueError(f"{key} must be an integer")
    v = int(v)
    if lo is not None and v < lo:
        raise ValueError(f"{key} must be >= {lo} (got {v})")
    if hi is not None and v > hi:
        raise ValueError(f"{key} must be <= {hi} (got {v})")
    return v


def _round_side(v: int) -> int:
    v = max(MIN_SIDE, min(MAX_SIDE, v))
    return int(round(v / 16) * 16)


def _get_side(inp: dict[str, Any], key: str) -> int | None:
    v = inp.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        raise ValueError(f"{key} must be an integer")
    v = int(v)
    if v < MIN_SIDE or v > MAX_SIDE:
        raise ValueError(f"{key} must be between {MIN_SIDE} and {MAX_SIDE} (got {v})")
    return _round_side(v)


def _sanitize_name(name: str) -> str:
    name = (name or "").strip().replace("/", "_").replace("\\", "_")
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    return name[:120]


def _encode_image(img: Image.Image, fmt: str, quality: int) -> tuple[bytes, str]:
    buf = io.BytesIO()
    fmt = fmt.lower()
    if fmt in ("jpg", "jpeg"):
        img.save(buf, format="JPEG", quality=quality, subsampling=0)
        return buf.getvalue(), "image/jpeg"
    if fmt == "webp":
        img.save(buf, format="WEBP", quality=quality)
        return buf.getvalue(), "image/webp"
    img.save(buf, format="PNG")
    return buf.getvalue(), "image/png"


def run_job(inp: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(inp, dict):
        raise ValueError("input must be a JSON object")

    prompt = inp.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt is required and must be a non-empty string")
    prompt = prompt.strip()

    images = _collect_images(inp)
    width = _get_side(inp, "width")
    height = _get_side(inp, "height")
    if (width is None) != (height is None):
        raise ValueError("pass both width and height, or neither")

    steps = _get_int(inp, "steps", inp.get("num_inference_steps", DEFAULTS["steps"]), 1, 50)
    num_images = _get_int(inp, "num_images", inp.get("num_images_per_prompt", DEFAULTS["num_images"]), 1, 4)
    max_sequence_length = _get_int(
        inp, "max_sequence_length", DEFAULTS["max_sequence_length"], 128, MAX_SEQUENCE_LENGTH
    )
    jpeg_quality = _get_int(inp, "jpeg_quality", DEFAULTS["jpeg_quality"], 1, 100)
    out_format = str(inp.get("output_format", DEFAULTS["output_format"])).lower().lstrip(".")
    if out_format not in ("png", "jpeg", "jpg", "webp"):
        raise ValueError("output_format must be png, jpeg or webp")
    response_format = str(inp.get("response_format", "b64_json")).lower()
    if response_format != "b64_json":
        raise ValueError("response_format must be b64_json")

    boxes = inp.get("boxes")
    if boxes is not None and not isinstance(boxes, list):
        raise ValueError("boxes must be a list of box objects")

    layers = inp.get("text_encoder_out_layers")
    if layers is None:
        layers = DEFAULT_LAYERS
    elif isinstance(layers, (list, tuple)) and all(isinstance(x, int) for x in layers) and len(layers) > 0:
        layers = list(layers)
    else:
        raise ValueError("text_encoder_out_layers must be a non-empty list of integers")

    seed_v = inp.get("seed")
    if seed_v is None:
        seed = random.randrange(0, 2**32)
    else:
        if isinstance(seed_v, bool) or not isinstance(seed_v, (int, float, str)):
            raise ValueError("seed must be an integer")
        seed = int(seed_v) % (2**32)
    name = _sanitize_name(str(inp.get("filename") or inp.get("name") or "flux3_klein"))

    pipe = get_pipe()
    kwargs: dict[str, Any] = {
        "prompt": prompt,
        "num_inference_steps": steps,
        "max_sequence_length": max_sequence_length,
        "text_encoder_out_layers": tuple(layers),
        "num_images_per_prompt": num_images,
        "output": "images",
    }
    if images:
        kwargs["image"] = images[0] if len(images) == 1 else images
    if width is not None:
        kwargs["width"] = width
        kwargs["height"] = height
    if boxes:
        kwargs["boxes"] = boxes

    t0 = time.time()
    with _CALL_LOCK:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        kwargs["generator"] = generator
        with torch.inference_mode():
            out = pipe(**kwargs)
    gen_seconds = round(time.time() - t0, 2)

    if isinstance(out, Image.Image):
        out_images = [out]
    elif isinstance(out, (list, tuple)):
        out_images = [x for x in out if isinstance(x, Image.Image)]
    else:
        raise RuntimeError(f"unexpected pipeline output type: {type(out)}")

    results = []
    for i, img in enumerate(out_images):
        data, mime = _encode_image(img, out_format, jpeg_quality)
        ext = {"image/jpeg": "jpg", "image/webp": "webp", "image/png": "png"}[mime]
        suffix = f"_{i + 1:02d}" if len(out_images) > 1 else ""
        results.append(
            {
                "filename": f"{name}{suffix}.{ext}",
                "mime": mime,
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "width": img.width,
                "height": img.height,
                "data_base64": base64.b64encode(data).decode("ascii"),
            }
        )

    first = results[0]
    resp: dict[str, Any] = {
        "filename": first["filename"],
        "mime": first["mime"],
        "size": first["size"],
        "sha256": first["sha256"],
        "width": first["width"],
        "height": first["height"],
        "data_base64": first["data_base64"],
        "seed": seed,
        "steps": steps,
        "references": len(images),
        "output_format": "jpeg" if first["mime"] == "image/jpeg" else out_format,
        "generation_seconds": gen_seconds,
        "images": results,
    }
    return resp


def handler(job: dict[str, Any]) -> dict[str, Any]:
    inp = job.get("input") if isinstance(job, dict) else None
    if not isinstance(inp, dict):
        raise ValueError("job['input'] must be a JSON object")
    if inp.get("ping"):
        return {"ok": True}
    return run_job(inp)


if __name__ == "__main__":
    import runpod

    _log("starting worker")
    get_pipe()
    runpod.serverless.start({"handler": handler})
