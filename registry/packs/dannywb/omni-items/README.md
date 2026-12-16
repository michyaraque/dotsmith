# Omni 32x32 & 16x16 RPG Items

A Krea 2 LoRA by dannywb that draws any 32x32 RPG item sprite with a crisp 1 px black outline and high-contrast shading. One sprite pixel is one 16x16 image block, which is also one token of the model, so the same LoRA draws native 16x16 icons on a smaller canvas. The file is hosted in this registry, unchanged from the author's Hugging Face repository at revision 050b66f.

Source, previews, training recipe and the open dataset: https://huggingface.co/dannywb/krea2-pixel-art-32x32-sprite-items-lora

## Using it in Dotsmith

- Base model: Krea 2 Turbo, 6 steps (4 is fastest, 8 gives the most detail), LoRA strength 1.0. It was trained on Krea 2 Raw.
- Pick the LoRA and describe the item; Dotsmith adds the trigger word and the trained wording. The scale (x16) and the gray background come with the LoRA, so the result is keyed and shrunk to 32x32.
- Canvas: 640x640 holds the 32x32 sprite with a margin (512x512 also works). A 384x384 canvas gives native 16x16 icons.

## Prompts

Name the item, its material and its colors in one phrase.

- ornate crimson ruby dragonbone greatsword with golden crossguard
- glowing emerald wizard potion bottle
- gleaming pure-gold royal sun coin

## Stack progressions

The same LoRA draws an item in 8 stack sizes (x1, x2, x3, x4, x5, x10, x25, x100) on a 2048x1024 canvas. Replace the start of the prompt with: omni_itm32_stack8, max quality 8-stage stackable 32x32 isometric RPG pixel art item progression (x1, x2, x3, x4, x5, x10, x25, x100), crisp 1-pixel black outline, high contrast shading, followed by the item and plain gray background.

## License

The LoRA is a Derivative of Krea 2 and is distributed under the Krea 2 Community License Agreement (LICENSE-Krea-2.pdf, NOTICE) and the Krea 2 Acceptable Use Policy (https://krea.ai/krea-2-use-policy). The author's dataset, studio and scripts are Apache-2.0.
