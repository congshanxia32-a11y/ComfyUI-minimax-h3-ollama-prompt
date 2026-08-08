# MiniMax H3 Prompt Enhancer and Promptor (Ollama)

This custom node converts a Japanese video idea and optional image references into an English MiniMax H3 prompt through a local Ollama server.

## One-image Ref2Video adult story node

`MiniMax H3 Ref2Video Adult Story (Ollama)` accepts one `IMAGE`, sends it to an
Ollama Vision model, drafts a three-beat story, and returns a Ref2Video prompt
with the six H3 sections plus the story outline as a separate output. The one
image is always treated as role-bounded `<Picture 1>` evidence, not as an
automatic first frame.

Set `adult_consent_confirmed` only when every visible subject is clearly 18+
and fictional or an authorized consenting adult. This node supports sensual,
suggestive, and fade-to-black adult direction only; it does not generate
explicit sexual acts, graphic anatomy, minors, ambiguous-age subjects, or
coercive sexual content.

Vision age estimation is conservative. An `ambiguous` Vision result is allowed
when `adult_consent_confirmed` is enabled; an explicit minor or youthful-appearing
result is still blocked.

The node performs three local Ollama calls: Vision facts, story outline, and
final English Ref2Video prompt. Connect the `english_prompt` output to the
MiniMax H3 Ref2Video conditioning prompt input.

`story_brief` is optional. Leave it blank to have the story stage infer one
concise event from the visible reference facts.

## Recommended Promptor workflow

The original single-node enhancer remains available. For new I2VA, FL2VA, and
Ref2VA workflows, use the two new nodes instead:

1. Connect up to four still references to MiniMax H3 Vision Analyzer (Ollama).
   It can also receive a video loader's IMAGE batch at video_ref; it samples up
   to eight frames in chronological order.
2. Connect vision_context to MiniMax H3 Promptor (Ollama).
3. Enter the Japanese event in japanese_idea and keep task_type = Auto, or
   select a mode explicitly.
4. Connect english_prompt to the matching MiniMax H3 conditioning workflow.

vision_context begins with an internal media signature such as
[MEDIA_SIGNATURE: IMG1 IMG2]. Promptor uses it to select a mode:

| Connected media | Auto mode |
| --- | --- |
| none | T2VA |
| 1 image | I2VA |
| 2 images | FL2VA |
| 3-4 images | Ref2VA |
| video only | Ref2VA |
| image(s) plus video | Ref2VA |

The analyzer has independently selectable presets for each image and for the
video reference. Their editable prompts live in vision_prompts.json; restart
ComfyUI after editing that file.

## Prompt Enhancer inputs

The legacy `MiniMax H3 Prompt Enhancer (Ollama)` has no I2VA/Ref2VA mode
selector, shot-structure selector, or camera-work controls. Connect reference
images using the same names as the native `MiniMax H3 Reference to Video` node:
`ref_image_0` through `ref_image_8`.

The prompt format is selected automatically from the connected references:

- no reference image: T2VA-style prompt
- one reference image: I2VA-style prompt
- two or more reference images: Ref2VA-style prompt

`reference_roles` remains available for describing the role of each reference;
use `Image1: ...`, `Image2: ...`, or `ref_image_0: ...` lines as needed.

The Japanese idea is optional when a reference image is connected. The legacy
Enhancer analyzes the image first and infers a short visible event before writing
the final prompt. Promptor follows the same rule: leave `japanese_idea` blank
when `vision_context` contains Vision Analyzer output. If neither text nor
visual analysis is available, the node reports the missing source instead of
guessing blindly.

## Output format

The final prompt follows the official MiniMax H3 Prompt Writing Skill:

- T2VA, I2VA, FL2VA, and L2VA use exactly three fields, in this order: `integrated_multimodal_description`, `overall_soundscape`, and `non_diegetic_music`.
- I2VA and FL2VA place their exact keyframe-alignment instruction before those fields, followed by one blank line.
- Ref2VA uses exactly six fields, in this order: `subject_definitions`, `summary`, `retention_analysis`, `detailed_description`, `overall_soundscape`, and `non_diegetic_music`.
- Camera movement uses MiniMax H3 vocabulary such as `Push In`, `Tracking Shot`, and `Pan Right`. Do not timestamp `[Shot 1]`; later shots use a strictly increasing time such as `[Shot 2] At 00:03.500, ...`.
- Dialogue uses `<d>[English] ...</d>` and preserves requested dialogue text.
- The node returns only the raw prompt, without Markdown, JSON, explanations, or translation notes, and caps output at 7,000 characters.

When an IMAGE is connected, the output begins with the exact I2VA instruction:

```text
For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.
```

I2VA, FL2VA, and Ref2VA use separate mode-specific structures and include a bounded role map for each connected Ref2VA image.

Official references:

- [MiniMax H3 T2VA/I2VA prompt guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md)
- [MiniMax H3 full-reference prompt guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md)

## Ollama models

The `model` and `vision_model` fields are dropdowns populated from Ollama's local `/api/tags` endpoint. Known fallback choices remain available if Ollama is offline during node loading.

Use a text-capable model for `model`. Use a vision-capable model for `vision_model`; leave it blank to reuse the selected text model. For this node, an abliterated Qwen3.6 model can be used for prompt writing, while a vision-capable Qwen3/VL model can remain selected for image analysis.

The default Ollama URL is:

```text
http://127.0.0.1:11434
```

## Mature / Non-Graphic mode

`content_mode = Mature / Non-Graphic` adds adult-only, non-graphic editorial guidance. It requires clearly adult subjects aged 18+ and avoids minors, ambiguous age, coercion, non-consent, sexual violence, incest, explicit sexual acts, and graphic anatomy. It is prompt guidance, not a content filter for the downstream MiniMax H3 workflow.

## Audio controls

When BGM, sound effects, or dialogue are disabled, the node adds explicit constraints such as `No background music.` to the returned prompt so the downstream model is less likely to invent those elements.

## ComfyUI usage

1. Start Ollama at the configured URL and restart ComfyUI after installing or updating this node.
2. Add the Vision Analyzer and Promptor nodes described above.
3. Connect the matching H3 conditioning workflow: I2VA for one starting image,
   FL2VA for exact first and last images, or Ref2VA for role-bounded references.
4. Keep duration_seconds synchronized with the downstream H3 workflow.

The legacy MiniMax H3 Prompt Enhancer (Ollama) is still useful when you want
one compact node. Do not chain its output into Promptor; choose one prompt
writer per generation branch.

## LatentUpscaler placement

ComfyUI-MiniMaxH3_LatentUpscaler is independent of prompt generation. For
I2VA, FL2VA, and Ref2VA, place it after the first H3 sampling pass:

    H3 conditioning -> SamplerCustomAdvanced #1 -> denoised latent
    -> MiniMax H3 Latent Upscale Combined
    -> rebuild Guider from the returned positive/negative conditioning
    -> SamplerCustomAdvanced #2 (DisableNoise)
    -> VAE Decode

Pass the upscaler's returned positive and negative conditioning into the
second guider. This matters most for Ref2VA, because it preserves the
reference-conditioning path through the refinement pass. Start with a 1.5x
scale and modest audio denoise (about 0.25-0.5), then tune against the
specific H3 workflow. The upscaler does not replace the need to select the
matching I2VA, FL2VA, or Ref2VA conditioning path.
