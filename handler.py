#!/usr/bin/env python3
"""Runpod Serverless worker: FLUX.3 Image Klein (step-distilled and base).

Text-to-image and reference-conditioned image editing through the Hugging Face
diffusers modular pipelines. Reference images are optional (0-10): with none the
model runs text-to-image; with one or more it runs image editing /
multi-reference composition.

Two checkpoints are loaded:
  - "distilled" (default): 16 steps, no CFG, flow-map checkpoint.
  - "base": 50 steps, CFG (guidance, default 4.0), the LoRA-ready checkpoint.
    If "loras" is passed and "model" is omitted, "base" is selected.
LoRAs are diffusers/Comfy-style FLUX.3 LoRAs loaded via Flux3LoraLoaderMixin.

The prompt upsampler block is intentionally not loaded: the model receives the
caller's caption verbatim. Write prompts as full captions describing the target
image (subject, composition, lighting, atmosphere).

Weights: FLUX.3 Image Klein (FLUX Kommunity License), bf16 transformers,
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
BASE_MODEL_DIR = os.environ.get("FLUX3_BASE_DIR", "/opt/models/flux3-base")
CKPT_PATH = os.environ.get("FLUX3_CKPT", os.path.join(MODEL_DIR, "model.safetensors"))
BASE_CKPT_PATH = os.environ.get("FLUX3_BASE_CKPT", os.path.join(BASE_MODEL_DIR, "model.safetensors"))
LORA_CACHE_DIR = os.environ.get("FLUX3_LORA_CACHE", "/tmp/flux3_loras")
MAX_LORA_BYTES = 2 * 1024 * 1024 * 1024
MAX_LORAS = 8
MAX_INLINE_BYTES = 12 * 1024 * 1024
MAX_REFERENCES = 10
MIN_SIDE = 64
MAX_SIDE = 4096
MAX_SEQUENCE_LENGTH = 8192
DEFAULT_LAYERS = [4, 8, 12, 16, 20, 24, 28, 32]

DEFAULTS: dict[str, Any] = {
    "output_format": "png",
    "jpeg_quality": 95,
    "max_sequence_length": 8192,
    "num_images": 1,
    "guidance": 4.0,
}
DEFAULT_STEPS = {"distilled": 16, "base": 50}

_PIPES: dict[str, Any] | None = None
_PIPE_LOCK = threading.Lock()
_CALL_LOCK = threading.Lock()
_LORA_STATE: dict[str, dict[str, Any]] = {}


def _log(msg: str) -> None:
    print(f"[flux3-worker] {msg}", flush=True)


def _build_pipe(model_dir: str, ckpt_path: str, shared: dict[str, Any] | None = None):
    from diffusers import Flux3Transformer2DModel, ModularPipeline

    if not os.path.isdir(model_dir):
        raise RuntimeError(f"model directory not found: {model_dir}")
    if not os.path.exists(ckpt_path):
        raise RuntimeError(f"checkpoint not found: {ckpt_path}")

    base = ModularPipeline.from_pretrained(model_dir)
    blocks = base.blocks
    if "prompt_upsampler" in getattr(blocks, "sub_blocks", {}):
        blocks.sub_blocks.pop("prompt_upsampler")
    pipe = blocks.init_pipeline(model_dir)
    if shared is None:
        pipe.load_components(
            names=["text_encoder", "tokenizer", "vae"],
            dtype={"vae": torch.float32, "default": torch.bfloat16},
        )
    else:
        pipe.update_components(**shared)
    transformer = Flux3Transformer2DModel.from_single_file(
        ckpt_path,
        config=model_dir,
        subfolder="transformer",
        dtype=torch.bfloat16,
    )
    pipe.update_components(transformer=transformer)
    pipe.to("cuda")
    return pipe


def get_pipes() -> dict[str, Any]:
    """Load both checkpoints once: step-distilled (16 steps) and base (50 steps, CFG, LoRA-ready)."""
    global _PIPES
    if _PIPES is None:
        with _PIPE_LOCK:
            if _PIPES is None:
                t0 = time.time()
                _log("loading distilled pipeline (text encoder, tokenizer, VAE, transformer)")
                distilled = _build_pipe(MODEL_DIR, CKPT_PATH)
                _log(f"distilled ready ({time.time() - t0:.1f}s); loading base pipeline")
                shared = {
                    "text_encoder": distilled.text_encoder,
                    "tokenizer": distilled.tokenizer,
                    "vae": distilled.vae,
                }
                base = _build_pipe(BASE_MODEL_DIR, BASE_CKPT_PATH, shared=shared)
                _PIPES = {"distilled": distilled, "base": base}
                _log(f"both pipelines ready in {time.time() - t0:.1f}s")
    return _PIPES


def get_pipe():
    """Backward-compatible accessor for the default (distilled) pipeline."""
    return get_pipes()["distilled"]


def _parse_loras(inp: dict[str, Any]) -> list[dict[str, Any]]:
    raw = inp.get("loras")
    if raw is None and inp.get("lora") is not None:
        raw = inp["lora"]
    if raw is None and inp.get("lora_source") is not None:
        raw = [{"source": inp["lora_source"], "weight": inp.get("lora_weight", 1.0)}]
    if raw is None:
        return []
    if isinstance(raw, (str, dict)):
        raw = [raw]
    if not isinstance(raw, list):
        raise ValueError("loras must be a list of sources or {source, weight} objects")
    if len(raw) > MAX_LORAS:
        raise ValueError(f"at most {MAX_LORAS} LoRAs per request (got {len(raw)})")
    out = []
    for i, item in enumerate(raw):
        if isinstance(item, str):
            src, weight, weight_name = item.strip(), 1.0, None
        elif isinstance(item, dict):
            src = item.get("source") or item.get("repo") or item.get("path") or item.get("url") or item.get("id")
            weight = item.get("weight", item.get("scale", 1.0))
            weight_name = item.get("weight_name") or item.get("file")
            if src is not None:
                src = str(src).strip()
        else:
            raise ValueError(f"unsupported lora entry at index {i}")
        if not src:
            raise ValueError(f"lora {i + 1} needs a source")
        try:
            weight = float(weight)
        except (TypeError, ValueError):
            raise ValueError(f"lora {i + 1} weight must be a number")
        if not (0.0 <= weight <= 2.0):
            raise ValueError(f"lora {i + 1} weight must be between 0 and 2 (got {weight})")
        out.append({"source": src, "weight": weight, "weight_name": str(weight_name) if weight_name else None})
    return out


def _download_lora(url: str) -> str:
    os.makedirs(LORA_CACHE_DIR, exist_ok=True)
    key = hashlib.sha256(url.encode()).hexdigest()[:32]
    dest = os.path.join(LORA_CACHE_DIR, f"{key}.safetensors")
    if os.path.exists(dest) and os.path.getsize(dest) > 1024:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "flux3-worker/1.0"})
    tmp = dest + ".part"
    total = 0
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_LORA_BYTES:
                f.close()
                os.remove(tmp)
                raise ValueError(f"lora download exceeds {MAX_LORA_BYTES} bytes")
            f.write(chunk)
    os.replace(tmp, dest)
    return dest


def _resolve_lora_source(entry: dict[str, Any]) -> tuple[str, str | None]:
    src = os.path.expanduser(entry["source"])
    weight_name = entry.get("weight_name")
    if src.startswith(("http://", "https://")):
        m = re.match(r"https?://huggingface\.co/([^/]+/[^/?#]+)", src)
        if m and "resolve/" not in src and "/blob/" not in src:
            return m.group(1), weight_name
        return _download_lora(src), None
    if src.startswith(("/", "./", "../", "~")) or os.path.exists(src):
        if not os.path.exists(src):
            raise ValueError(f"lora file not found: {src}")
        return src, None
    # Hugging Face repo id, e.g. "owner/repo"
    return src, weight_name


def _apply_loras(pipe: Any, model: str, loras: list[dict[str, Any]]) -> list[dict[str, Any]]:
    state = _LORA_STATE.setdefault(model, {"sig": None, "names": []})
    if not loras:
        if state["sig"] is not None:
            _log("unloading LoRAs")
            pipe.unload_lora_weights()
            state["sig"] = None
            state["names"] = []
        return []
    resolved = []
    for entry in loras:
        src, wn = _resolve_lora_source(entry)
        resolved.append((src, wn, entry["weight"]))
    sig = tuple((s, w) for s, w, _ in resolved)
    if sig != state["sig"]:
        if state["sig"] is not None:
            _log("unloading previous LoRAs")
            pipe.unload_lora_weights()
        names = []
        for i, (src, wn, wt) in enumerate(resolved):
            name = f"lora_{i}"
            kwargs: dict[str, Any] = {"adapter_name": name}
            if wn:
                kwargs["weight_name"] = wn
            _log(f"loading LoRA {name}: {src} (weight_name={wn}) weight={wt}")
            pipe.load_lora_weights(src, **kwargs)
            names.append(name)
        pipe.set_adapters(names, adapter_weights=[float(w) for _, _, w in resolved])
        state["sig"] = sig
        state["names"] = names
    else:
        pipe.set_adapters(state["names"], adapter_weights=[float(w) for _, _, w in resolved])
    return [{"source": l["source"], "weight": l["weight"], "weight_name": l.get("weight_name")} for l in loras]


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

    loras = _parse_loras(inp)
    model = str(inp.get("model") or ("base" if loras else "distilled")).lower().strip()
    if model not in ("distilled", "base"):
        raise ValueError("model must be 'distilled' or 'base'")

    images = _collect_images(inp)
    width = _get_side(inp, "width")
    height = _get_side(inp, "height")
    if (width is None) != (height is None):
        raise ValueError("pass both width and height, or neither")

    steps_raw = inp.get("steps")
    if steps_raw is None:
        steps_raw = inp.get("num_inference_steps")
    if steps_raw is None:
        steps = DEFAULT_STEPS[model]
    else:
        if isinstance(steps_raw, bool) or not isinstance(steps_raw, (int, float, str)):
            raise ValueError("steps must be an integer")
        steps = int(steps_raw)
        if steps < 1 or steps > 100:
            raise ValueError(f"steps must be between 1 and 100 (got {steps})")

    guidance = float(DEFAULTS["guidance"])
    if model == "base" and inp.get("guidance") is not None:
        g = inp["guidance"]
        if isinstance(g, bool) or not isinstance(g, (int, float, str)):
            raise ValueError("guidance must be a number")
        guidance = float(g)
        if not (0.0 <= guidance <= 20.0):
            raise ValueError(f"guidance must be between 0 and 20 (got {guidance})")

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

    pipe = get_pipes()[model]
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
        applied_loras = _apply_loras(pipe, model, loras)
        if model == "base":
            pipe.guider = pipe.guider.new(guidance_scale=guidance)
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
        "model": model,
        "guidance": guidance if model == "base" else None,
        "loras": applied_loras,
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
    get_pipes()
    runpod.serverless.start({"handler": handler})
