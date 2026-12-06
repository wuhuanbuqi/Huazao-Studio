---
name: realtime-lora-captioner
description: Generate concise, feature-isolating English training captions for ComfyUI Realtime LoRA Trainer and ai-toolkit (especially for vehicles, industrial design, and 3D concepts). Before captioning, always confirm the trigger word with the user; if none is given, derive it from J/M/S/K + brand pinyin initials + the next per-brand number in lora-registry.md. Always output each caption as an individual previewable and downloadable .txt file matching the image filename (e.g. 1 (1).txt).
---

# Realtime LoRA Captioner

Generate concise, separate per-image English training captions designed for `ai-toolkit` and `comfyUI-Realtime-Lora`. The core strategy is **Feature Isolation**: explicitly describe variable elements (camera angle, paint color, temporary artifacts like license plates or watermarks, floor/background, lighting) so they are decoupled from the weights, while omitting core structural/design features so they bind tightly to the trigger word.

## When to Use

* The user uploads one or more images (especially cars, trucks, concepts, products, or characters) and asks for LoRA training captions ("打标", "写caption", "训练标签").
* The user wants to strip backgrounds, studio lighting, or unwanted artifacts from being baked into a FLUX/SD LoRA.

## Trigger Word (Ask First)

**Do not generate any caption before the trigger word is settled.** If the user already gave one in the request, use it exactly; otherwise ask: "这次用哪个触发词？" and wait for the answer. Never infer it from the folder name, image filename, or previous captions.

If the user has no trigger word, build one with:

`<type letter><brand pinyin initials><two-digit sequence>`

* **Type letter**: `J` = sedan / sports car, `M` = MPV, `S` = SUV, `K` = truck (卡车). If the body type is unclear (concept car, wagon, etc.), ask which letter to use.
* **Brand initials**: pinyin initials of the Chinese brand, e.g. 名爵 `MJ`, 法拉利 `FLL`, 阿维塔 `AWT`, 奔驰 `BC`.
* **Sequence**: read `lora-registry.md` next to this SKILL.md, take the brand's **下一个编号**, and zero-pad to two digits. The number is per brand and is never reused.
* **Example**: 法拉利 already has 01, 02, 03, so the next Ferrari is `JFLL04` for a sports car or `SFLL04` for an SUV. A Mercedes-Benz Actros truck is `KBC01`.

If the proposed trigger conflicts with an existing number in the registry, stop and ask before writing files.

## Steps

1. **Settle the trigger word** using the section above, then read `lora-registry.md`.
2. **Analyze Each Image for Variable Elements (What to INCLUDE)**:
   * **Camera Angle / View**: Be precise about elevation and angle (e.g., `front three-quarter view`, `rear three-quarter view`, `side profile view`).
   * **Base Color & Broad Category**: e.g., `of a white electric concept vehicle`, `of a metallic orange electric hatchback`.
   * **Unwanted Artifacts / Temporary Details**: Explicitly call out license plates, watermarks (`a watermark in the bottom right corner`), or reflections so they do not get baked into the geometry.
   * **Environment, Surface & Lighting**: e.g., `standing on a round white studio turntable floor`, `bright white studio background`, `soft studio lighting`.
3. **Identify Core Design Features (What to OMIT)**:
   Do **NOT** describe unique geometric shapes, body lines, headlight/taillight shapes, signature grilles, pillar styles, or wheel rim designs. Leaving these out forces the LoRA trainer to bind all structural language directly to the trigger word.
4. **Output as Individual `.txt` File Blocks (CRITICAL)**:
   * Always output each image's caption as a standalone `.txt` file block matching the exact image filename provided by the user (e.g. `1 (1).txt`, `1 (2).txt`).
   * Each `.txt` file must contain **only** the raw English caption string on a single line with no markdown commentary inside the file block.
   * Do not overwrite an existing non-empty `.txt`; only fill images that lack a caption unless the user explicitly asks to rewrite.
5. **Update the registry**:
   * After writing a new training set's captions, add its number and model/dataset name under the brand row and advance **下一个编号**.
   * Add a new row for a brand that is not listed yet.
   * Never renumber or rewrite historical triggers to fit the rule; record exceptions in the remarks.

## Registry

`lora-registry.md` sits next to this SKILL.md and is the source of truth for per-brand numbering. It records assigned numbers (including prepared-but-not-yet-trained sets), not training completion. Read it before assigning a number and update it after writing captions.
