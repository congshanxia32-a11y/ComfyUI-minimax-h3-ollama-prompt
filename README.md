# MiniMax H3 Prompt Enhancer (Ollama)

This custom node converts a Japanese video idea and optional I2V reference image into an English MiniMax H3 prompt through a local Ollama server.

## Installation

Clone this repository into the `custom_nodes` directory of your ComfyUI installation:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/congshanxia32-a11y/ComfyUI-minimax-h3-ollama-prompt.git
```

Install Ollama separately, start it, pull at least one text-capable model, and restart ComfyUI. The node does not download or include Ollama, MiniMax H3, or any model weights.

When an IMAGE is connected, the first image is sent to the configured Ollama server for vision analysis. The default URL is local (`127.0.0.1`); review the URL before using a remote Ollama server.

## Output format

The final prompt follows the official MiniMax H3 Video Prompt Writing Guide:

- `integrated_multimodal_description` contains the visual and audiovisual timeline.
- `overall_soundscape` contains ambience, physical action sounds, and non-verbal human sounds.
- `non_diegetic_music` contains audience-only background music, or `N/A` when none is requested.
- Camera movement uses MiniMax H3 vocabulary such as `Push In`, `Tracking Shot`, and `Pan Right`.
- Dialogue uses `<d>[English] ...</d>` and preserves requested dialogue text.
- The node returns only the English prompt, without Markdown, JSON, explanations, or translation notes.

When an IMAGE is connected, the output begins with the exact I2VA instruction:

```text
For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.
```

This node currently supports one optional IMAGE, so it uses the official T2VA/I2VA guide. The full-reference six-section format (`subject_definitions`, `summary`, `retention_analysis`, `detailed_description`, `overall_soundscape`, `non_diegetic_music`) is not used here because the node does not receive multiple reference images, videos, or audio assets.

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

1. Start Ollama at the configured URL.
2. Add `MiniMax H3 Prompt Enhancer (Ollama)`.
3. Enter the Japanese event or action in the idea field.
4. Optionally connect an IMAGE as the I2V first-frame reference.
5. Select text and Vision models, then connect the `english_prompt` output to the MiniMax H3 workflow.

The node does not expose duration, aspect-ratio, or FPS controls. Configure those in the downstream MiniMax H3 workflow.
