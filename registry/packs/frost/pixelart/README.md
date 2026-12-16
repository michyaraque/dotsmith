# Krea 2 PixelArt

Krea 2 LoRAs by Frost that draw game graphics as pixel art in a top-down oblique 45 degree view: plants, rocks, furniture, equipment, inventory items, walls and walk cycles. Each LoRA covers one kind of graphics at a fixed pixel scale on a plain gray background, so every image shrinks back to exact game size.

Source and full documentation: https://github.com/Fr0st97/PixelArt-LoRAs

## Using them in Dotsmith

- Base model: Krea 2 Turbo, 8 steps, LoRA strength 1.0. The LoRAs were trained on Krea 2 Raw.
- Pick the LoRA, then describe the object. Dotsmith wraps your description in the exact wording the LoRA was trained on, starting with its trigger word.
- Begin the description with the kind (for example "plant in a pot" or "potion"), then a short plain description of shape and colors.
- The pixel scale and the gray background come with the LoRA, so the result is keyed and shrunk to sprite size for you.
- If a result ignores the description, lower the strength to 0.7: it keeps less of the style and follows the prompt more.

## Single objects

- flora (x16): tree leaning toward the upper left, plant, plant in a pot, mushroom. Trees always lean toward the upper left.
- nature (x16): rock, crystal, bones lying on the ground, dead wood lying on the ground.
- accessories (x16): amulet or necklace, ring, backpack or bag.
- consumables (x16): magic rune stone, potion, food, tool, valuable treasure.
- loot (x16): monster loot.

## Sheets and pairs

These LoRAs draw several cells in one image. Start the description with one layout text, copied exactly.

- sheets, lamps: top row facing south, bottom row facing east, left column unlit, right column lit, lamp
- sheets, wall decorations: top left hung on a north wall facing south, top right hung on a west wall facing east, bottom left lying on the floor as a loose item, bottom right empty, wall decoration
- sheets, furniture: top left facing south, top right facing east, bottom left facing north seen from the back, bottom right facing west seen from the back, furniture standing on the floor
- pairs, two directions: direction pair, left: facing south with the front facing down, right: facing east with the front facing right
- pairs, light sources: unlit and lit pair, left: unlit, right: lit, no direction, looks the same from every side, light source
- equipment, knight: top left sword, top right axe, bottom left club, bottom right shield, all pieces share one matching design, knight weapon set
- equipment, paladin: top left bow, top right crossbow, bottom left arrow, bottom right bolt, all pieces share one matching design, paladin weapon set
- equipment, armor: top left helmet, top right armor, bottom left legs, bottom right boots, all pieces share one matching design, armor set
- equipment, mage: top left wand, top right rod, bottom left sorcerer spellbook, bottom right druid spellbook, left column one sorcerer set, right column one druid set, mage weapon set
- walls, wall set: 4 separate wall parts, top left horizontal wall segment, top right vertical wall segment, bottom left thin corner pole, bottom right corner joint, wall
- walls, stairs: stairs going up in separate cells, top left facing north, top right facing east, bottom left facing south, bottom right facing west, empty cell where that direction does not exist, stairs

## Walk cycles

monsters-small, monsters-large and outfits draw a 3x2 sheet: the top row faces south, the bottom row faces north, and the columns are the idle pose and two walk frames with opposite steps. Use the Character mode: choose the kind and describe the creature. East and west are made by transposing south and north, not by mirroring.

- monsters-small: creatures up to about 36 px, cells of 48 px.
- monsters-large: large monsters of any shape, cells of 80 px. Keep them on a 96x96 canvas.
- outfits: player characters on magenta, cells of 64 px. Name the color of every main part (hat, shirt or armor, trousers, boots) and avoid naming existing game outfits.

Monster descriptions work best as a creature followed by three to five details: gnoll hunter, hyena head, spotted fur, crude bow, bone necklace.

## Known limits

- South and east of lamps are often identical; cabinets and dressers often repeat one direction.
- Stairs sometimes show only two of four directions. Floor openings and ladders were trained on few examples.
- Only flora, consumables and the wall parts have been checked in depth; the other LoRAs are marked experimental.

## License

The LoRAs are Derivatives of Krea 2 and are licensed under the Krea 2 Community License Agreement (LICENSE-Krea-2.pdf, NOTICE). Using them means agreeing to it and to the Krea 2 Acceptable Use Policy (https://krea.ai/krea-2-use-policy). Pass on the license and the NOTICE with the files.
