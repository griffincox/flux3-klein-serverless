# FLUX.3 Image Klein — Runpod Serverless worker

Text-to-image, reference-conditioned image editing and LoRA support with
**FLUX.3 Image Klein**, served through the Hugging Face diffusers modular
pipelines. Runs on Runpod Serverless with scale-to-zero.

- Reference images are optional: 0 references = text-to-image; 1–10 references =
  image editing / multi-reference composition.
- Two checkpoints: `distilled` (16 steps, no CFG, default) and `base` (50 steps,
  CFG, default when LoRAs are requested). LoRAs are applied to `base` at
  runtime; see `loras` below.
- All generation parameters are exposed per request.
- Prompts are passed to the model verbatim (the prompt-upsampler model is not
  bundled). Write prompts as full captions of the target image: subject,
  composition, lighting, and atmosphere.

## Security

See [AGENTS.md](AGENTS.md). Never commit secrets, credentials, images, or
personal data. Pass the Runpod key through `RUNPOD_API_KEY` or a local keychain.

## Model and license

- Weights: FLUX.3 Image Klein (Black Forest Labs) under the **FLUX Kommunity
  License** — free for non-commercial use; commercial use is limited to
  Qualifying Users under the license terms. The license and notice files are
  included in the image at `/opt/models/flux3/`.
- Components: bf16 distilled transformer + bf16 base transformer, Qwen3-VL-4B
  text encoder, FLUX.2 VAE.
- No safety classifier is loaded.

## Request

`POST https://api.runpod.ai/v2/<endpoint-id>/run` (or `/runsync?wait=570000`)
with header `Authorization: Bearer $RUNPOD_API_KEY` and body `{"input": {...}}`.

| Parameter | Default | Notes |
|---|---|---|
| `prompt` | required | Full caption of the target image |
| `images` | `[]` | 0–10 reference images: URL, base64, data URL, or `{filename, data_base64}` |
| `model` | `distilled` (or `base` if `loras` is set) | `distilled` (16 steps, no CFG) or `base` (50 steps, CFG, LoRA-ready) |
| `loras` | `[]` | Up to 8 LoRAs: strings (HF repo id, URL, local path) or `{source, weight, weight_name?}`. Weights 0–2, default 1.0. Unloaded when a job requests none or a different set |
| `guidance` | `4.0` | CFG scale, only used with `model: "base"` |
| `width`, `height` | derived | Both or neither; 64–4096, rounded to a multiple of 16. Default: 1024×1024 without references, else the first reference's size |
| `steps` | `16` (`distilled`) / `50` (`base`) | 1–100 (distilled model is trained for 4–16) |
| `seed` | random | 32-bit integer |
| `num_images` | `1` | 1–4 |
| `boxes` | none | Layout boxes: `[{id, desc, bbox: [y0, x0, y1, x1]}]` on a 0–1 grid; edits also accept `from`, `src_bbox`, `tgt_bbox` |
| `max_sequence_length` | `8192` | 128–8192 |
| `text_encoder_out_layers` | `[4,8,12,16,20,24,28,32]` | Hidden layers stacked for the text embedding |
| `output_format` | `png` | `png`, `jpeg`, or `webp` |
| `jpeg_quality` | `95` | For jpeg/webp |
| `response_format` | `b64_json` | Only `b64_json` is supported |
| `filename` | `flux3_klein` | Output name prefix |

Response: `filename`, `mime`, `size`, `sha256`, `width`, `height`,
`data_base64`, `seed`, `steps`, `model`, `guidance`, `loras`, `references`,
`generation_seconds`, and an `images` list with the same fields for every
generated image.

Example (text-to-image):

```bash
curl -sS -X POST "https://api.runpod.ai/v2/<endpoint-id>/runsync?wait=570000" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"input":{"prompt":"A red fox standing alert in a snow-covered forest clearing at golden hour, full-color wildlife photograph, low eye-level angle, soft rim light, shallow depth of field.","width":1024,"height":1024,"seed":7}}'
```

Example (reference edit): add `"images":["<base64 or https URL>"]`.

Example (LoRA, e.g. the Multiple Angles LoRA):

```json
{
  "input": {
    "prompt": "<mva> right side view, elevated shot",
    "images": ["<base64 or https URL>"],
    "model": "base",
    "loras": [{"source": "akhaliq/flux-3-image-klein-angles-lora", "weight": 1.0}],
    "steps": 50,
    "seed": 7
  }
}
```

## Rebuilds

Push a change to `Dockerfile` or `handler.py` on `main`; GitHub Actions builds
and pushes `ghcr.io/<owner>/flux3-klein-serverless:latest` (and a commit tag).
The endpoint pulls `:latest` on a new worker.
