# Tibiastyle (Krea 2)

Tibia-style pixel art on Krea 2 by michyaraque: single items, 3x2 equipment sets, walls, props and 8-frame creature walk sheets. It was trained on the same items as Tibiastyle Items (v14) plus creature walk sheets, at x8, which makes each sprite about four times cheaper to generate than at x16.

## Using it in Dotsmith

- Base model: Krea 2 Turbo, 8 steps, LoRA strength 1.0. The LoRA was trained on Krea 2 Raw.
- Sprite, Pack and the image modes draw items, sets, walls and props; Dotsmith adds the trigger word and the format tags.
- Character draws walk sheets: one direction per sheet, 8 frames in 2 rows of 4.
- Krea 2 has no alpha channel, so everything is drawn on flat magenta and keyed out for you.

## Prompts

- Single item: tibiastyle pixel art, modern detailed, format single, flat magenta background, flaming longsword, diagonal view, angled 45 degrees, red flaming blade, orange flame tips, golden crossguard, black leather grip, fiery magic weapon, pixel art, retro rpg style
- Equipment set: tibiastyle pixel art, modern detailed, format set 3x2, flat magenta background, matching equipment set, top row: helmet, armor, shield; bottom row: legs, boots, axe; then one short description per piece, pixel art, retro rpg style
- Wall set: tibiastyle pixel art, format wall set 2x2, flat magenta background, matching wall set, tibia oblique view, top row: wall pile, north wall; bottom row: east wall, wall corner; then one description per piece
- Walk sheet: tibiastyle pixel art, format walk sheet, tibia oblique camera, facing south. An 8 frame walk cycle, 2 rows of 4 frames, on a flat magenta background. skeleton warrior, bone white body, rusty iron helmet, round wooden shield, undead, pixel art, retro rpg style

Walk sheets also take "top-down 3/4 camera" instead of "tibia oblique camera", and the directions south, west, north and east.

## Limits

- Judge a creature on several seeds: directions and back views vary from seed to seed.
- Do not go below x8: Krea's VAE loses the pixel grid at smaller scales.

## License

The LoRA is a Derivative of Krea 2 and is licensed under the Krea 2 Community License Agreement (LICENSE-Krea-2.pdf, NOTICE) and the Krea 2 Acceptable Use Policy (https://krea.ai/krea-2-use-policy). Pass on the license and the NOTICE with the file.
