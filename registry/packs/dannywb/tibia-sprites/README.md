# Tibia-Style 36-Frame Sprite Suite

Krea 2 LoRAs by dannywb for 45 degree oblique characters and monsters. A full sheet has 36 frames: four directions, each with an idle pose and an 8-frame walk cycle. The files are hosted in this registry, unchanged from the author's Hugging Face repository at revision 879705c.

Source, previews and the author's standalone studio: https://huggingface.co/dannywb/krea2-pixel-art-tibia-sprites-lora

## How the suite works

- Stage 1, turnaround: a body-type LoRA draws the south and north idle poses side by side, 64x64 cells at x8 (1024x512).
- East and west are not drawn: they are the transposes (x and y swapped) of south and north.
- Stage 2, walk: a walk LoRA receives one idle pose as a reference image and draws 8 walk frames for that direction (4x2 grid, 2048x1024).
- small-critters draws all frames of a 32x32 critter in one pass (9x2 grid, 2304x512); it needs no second stage.

## Using them in Dotsmith

- Base model: Krea 2 Turbo, 8 steps, LoRA strength 1.0.
- Turnaround LoRAs (player-bipeds, biped-monsters, quadrupeds, spiders-insects, dragons-exotics): pick the LoRA and describe the character; Dotsmith adds the trigger word and the trained layout text. Generate at 1024x512.
- small-critters: use the Character mode. Dotsmith cuts the 9x2 sheet, derives east and west, and plays the 8-frame walk.
- Walk LoRAs need a reference image as input. Dotsmith does not run reference conditioning yet; they can be downloaded, and the author's studio runs the full two-stage pipeline.

## Prompts

Describe one character in a single phrase with materials and colors. Cross-genre ideas work well: fantasy, sci-fi, mechs, steampunk, horror.

- player-bipeds: unarmed knight paladin in gleaming silver steel plate armor with crimson cape and golden trim
- biped-monsters: towering cracked dark basalt stone golem glowing with molten orange lava veins and heavy rocky fists
- quadrupeds: celestial starry-galaxy dire wolf with deep midnight-blue fur and glowing golden constellation lines
- spiders-insects: Victorian brass steampunk clockwork tarantula spider with a glowing cyan pocket-watch abdomen and copper gear legs
- dragons-exotics: sleek silver-and-obsidian mechanical cyber dragon with glowing cyan plasma wings and armored tail
- small-critters: small orange-red forest fox with white tail tip and pointed ears

Tall heroes and bosses: the author blends player-bipeds at 0.40 with biped-monsters at 0.70 for stage 1 and animates them with humans-walk.

## Known limits

- These LoRAs are experimental: complex prompts can take a few seed rerolls.
- dragons-exotics: wide wings and long tails are prone to anatomy quirks and clipping inside a 64x64 cell.
- small-critters: lower fine detail and walk consistency than the 64x64 two-stage rigs.

## License

The LoRAs are Derivatives of Krea 2 and are distributed under the Krea 2 Community License Agreement (LICENSE-Krea-2.pdf, NOTICE) and the Krea 2 Acceptable Use Policy (https://krea.ai/krea-2-use-policy). Pass on the license and the NOTICE with the files.
