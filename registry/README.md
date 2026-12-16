# Dotsmith LoRA Registry

LoRA packs for [Dotsmith](https://github.com/michyaraque/dotsmith), each with its author, license, usage guide and the settings Dotsmith needs to run it. Dotsmith reads `index.json` and shows every pack in its LoRA browser (the **LoRAs** button in the title bar), where each LoRA installs with one click.

Bucket: https://huggingface.co/buckets/michyaraque/dotsmith-loras

## Packs

| Pack | Author | LoRAs | Base | License |
| --- | --- | --- | --- | --- |
| `frost/pixelart` | [Frost](https://github.com/Fr0st97) | 12 | Krea 2 | Krea 2 Community License |
| `dannywb/tibia-sprites` | [dannywb](https://huggingface.co/dannywb) | 11 | Krea 2 | Krea 2 Community License |
| `dannywb/omni-items` | [dannywb](https://huggingface.co/dannywb) | 1 | Krea 2 | Krea 2 Community License |
| `michyaraque/tibiastyle-items` | [michyaraque](https://github.com/michyaraque) | 1 | Qwen-Image 2.1 | Qwen Research License |
| `michyaraque/tibiastyle-krea2` | [michyaraque](https://github.com/michyaraque) | 1 | Krea 2 | Krea 2 Community License |

## Layout

```
index.json                       generated: every pack, every file with its size and SHA-256
schema/pack.schema.json          JSON Schema of pack.json
packs/<author>/<pack>/
  pack.json                      the pack manifest (source of index.json)
  README.md                      the usage guide shown in Dotsmith
  LICENSE*, NOTICE               license files installed with the LoRAs
  loras/<lora>.safetensors       weights
  previews/*.png                 showcase images and example sprites
```

Every pack hosts its weights in `loras/`. The format also accepts a `url` to a file hosted elsewhere, pinned to a fixed revision, with its size and SHA-256; Dotsmith downloads either kind the same way and checks the hash.

## Installing

In Dotsmith, press **LoRAs** in the title bar, open a pack and press **Download** next to a LoRA, or **Download all**. Files go to `<LoRA folder>/registry/<author>/<pack>/`, together with a `<lora>.dotsmith.json` that sets its trigger, prompt template, pixel scale and background.

Without Dotsmith, every file is served at `https://huggingface.co/buckets/michyaraque/dotsmith-loras/resolve/<path>`, or at the `url` given in `index.json`.

## pack.json

```json
{
  "id": "author/pack",
  "name": "Display name",
  "version": "1.0.0",
  "author": { "name": "Author", "url": "https://...", "huggingface": "hf-user" },
  "summary": "One sentence.",
  "family": "krea2",
  "license": { "id": "krea-2-community", "name": "Krea 2 Community License", "url": "https://..." },
  "homepage": "https://...",
  "files": [{ "path": "NOTICE" }],
  "tags": ["pixel-art"],
  "previews": [{ "path": "previews/showcase.png" }],
  "loras": [
    {
      "id": "flora",
      "name": "Flora",
      "summary": "One sentence.",
      "status": "stable",
      "trigger": "trigger_word",
      "file": { "path": "loras/flora.safetensors" },
      "settings": { "scale": 16, "background": "#808080", "template": "trigger_word, ..., {prompt}, plain gray background" },
      "recommended": { "variant": "turbo", "steps": 8, "strength": 1.0, "width": 1024, "height": 1024 },
      "examples": ["a complete prompt"],
      "notes": "Limits or tips.",
      "requires": [],
      "previews": [{ "path": "previews/flora-1.png" }]
    }
  ]
}
```

| Field | Meaning |
| --- | --- |
| `id` | `<author>/<pack>`, equal to the folder under `packs/`; lowercase letters, digits and `-` |
| `family` | Dotsmith base model family: `krea2`, `qwen21` |
| `version` | The pack's version; raise it whenever a file or setting changes |
| `files` | Files installed with any LoRA of the pack, such as the license and NOTICE |
| `loras[].id` | File name once installed; unique within the pack |
| `loras[].status` | `stable`, `experimental` or `deprecated` |
| `loras[].file` | `path` inside the pack folder, or `url` + `size` + `sha256` for a file hosted elsewhere |
| `loras[].settings` | What Dotsmith writes to the LoRA's `.dotsmith.json`: `scale` (image pixels per sprite pixel), `background` (`#RRGGBB` or `null`), `template` (prompt with `{prompt}`), `modes` (studio modes it serves: `single`, `variants`, `regions`, `angle`, `photo`, `creature`, ...), `walk` (walk-sheet layout) |
| `loras[].recommended` | Base variant, steps, strength and canvas size the author recommends |
| `loras[].requires` | Inputs beyond a text prompt, such as `reference-image` |
| `previews`, `loras[].previews` | PNG images: the pack's showcase, and sprites each LoRA drew (at sprite size or a whole-number enlargement) |

## Licenses

Each pack keeps its author's license and ships its license text and NOTICE; the registry adds no terms. Krea 2 derivatives are covered by the Krea 2 Community License Agreement and the Krea 2 Acceptable Use Policy (https://krea.ai/krea-2-use-policy). Qwen-Image 2.1 derivatives are covered by the Qwen Research License Agreement: research and evaluation only, and built with Qwen.
