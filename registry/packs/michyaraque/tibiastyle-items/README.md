# Tibiastyle Items

Modern detailed pixel art for Tibia-style items, equipment sets and packs, drawn with real transparency. A LoRA by michyaraque, fine-tuned from Qwen-Image 2.1 on 4,500 sprites (internal version v14, checkpoint 5000). Built with Qwen.

## Using it in Dotsmith

- Base model: Qwen-Image 2.1 Turbo, LoRA strength 1.0.
- Sprite draws one item, Pack draws a 3x3 grid, and a 3x2 equipment set is a Pack with a set description. Dotsmith writes the trigger word and the format tags for you.
- The LoRA draws at x16 on a transparent background, so the result is already an RGBA sprite.
- Recommended canvases: 512x512 for a single item, 1536x1024 for a 3x2 set, 1536x1536 for a 3x3 pack.

## Prompts

The full prompt the LoRA was trained on starts with the trigger and a format tag, then lists the items, and ends with the style words:

- Single item: tibiastyle pixel art, modern detailed, format single, transparent background, demon kite shield, flat view, front facing, red face, black horned demon face in the centre, gold rim, menacing infernal shield, pixel art, retro rpg style
- 3x3 pack: tibiastyle pixel art, modern detailed, format pack 3x3, transparent background, row 1: red health potion, blue mana potion, gold coins; row 2: ruby ring, bone amulet, parchment scroll; row 3: leather backpack, wooden chest, green emerald, pixel art, retro rpg style
- 3x2 set: tibiastyle pixel art, modern detailed, format set 3x2, transparent background, matching equipment set, top row: helmet, armor, shield; bottom row: legs, boots, sword; then one short description per piece, pixel art, retro rpg style

## Tips

- Always keep "transparent background" for clean PNG results.
- Use the exact format tags: format single, format pack 3x3, format set 3x2.
- Clear, specific item descriptions work best: material, colors and one distinctive detail.

## Limits

This LoRA is not trained on outfits or full characters. It can be steered towards them, but the results are poor. It is made for items, equipment, potions, objects and packs.

## License

The LoRA is a derivative of Qwen-Image 2.1 and is licensed under the Qwen Research License Agreement (LICENSE, NOTICE): research and evaluation only; commercial use needs a separate license from Qwen. Pass on the license and the NOTICE with the file.
