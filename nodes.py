import base64
import io
import json
import re
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional

from PIL import Image


DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
RECOMMENDED_TEXT_MODEL = "huihui_ai/Qwen3.6-abliterated:35b-a3b"
FALLBACK_MODEL_CHOICES = [
    "qwen3:32b",
    "qwen3.6:latest",
    "qwen3-vl:30b-a3b-instruct-q4_K_M",
    RECOMMENDED_TEXT_MODEL,
]

I2VA_REFERENCE_INSTRUCTION = (
    "For the target video, at 0.00 seconds into the target video, "
    "<Picture 1> (from [Shot 1]) is fully referenced."
)

MINIMAX_H3_GUIDE_SYSTEM_PROMPT = """Follow the official MiniMax H3 Video Prompt Writing Guide for T2VA/I2VA.

This node has no full-reference asset list. With no IMAGE input, write T2VA
format. With an IMAGE input, write I2VA format and treat the image as Picture 1
and the actual first frame. Do not use the full-reference six-section format:
do not output subject_definitions, summary, retention_analysis,
detailed_description, or full-reference <Subject N>/<Video N>/<Audio N> labels.

Return only one plain-English generation prompt with these three top-level
fields, in this exact order:

integrated_multimodal_description: [Shot 1] ...

overall_soundscape: ...

non_diegetic_music: ...

The integrated_multimodal_description is the main audiovisual timeline. Begin
with the requested visual style and composition, then describe visible actions,
state changes, reactions, dialogue, singing, and synchronized diegetic sound
in playback order. Preserve the reference identity, clothing, materials,
lighting, props, spatial relationships, and the user's requested event.

Use [Shot 1] without a timestamp. For later shots, use increasing cut times
only when the selected shot structure requires them. Write camera movement as
natural English using official vocabulary such as Push In, Pull Out, Pan Left,
Pan Right, Truck Left, Truck Right, Tilt Up, Tilt Down, Arc Shot, Tracking Shot,
Static Shot, Zoom In, and Zoom Out; include amplitude or speed only when useful.

Give every speaking or singing subject a stable ID such as (S1). Put only the
language tag and exact requested spoken words inside dialogue tags such as
<d>[English] ...</d>. Do not translate or rewrite requested dialogue. Keep
dialogue, singing, and shot-specific sound in the integrated description.
Use overall_soundscape for ambience, physical action sounds, and non-verbal
human sounds across the whole video. Use non_diegetic_music for audience-only
background music, or N/A when no such music is requested.

Return no refusal, policy explanation, apology, translation note, Markdown,
JSON, headings, or extra commentary. Do not invent extra characters, actions,
objects, subtitles, logos, watermarks, or reference relationships. Preserve
reference tokens exactly when they are required by the format.
"""


DEFAULT_SYSTEM_PROMPT = """You are a professional MiniMax H3 image-to-video prompt writer.

Transform the user's Japanese idea and the supplied controls into one detailed
English prompt for image-to-video generation. Treat the reference image as the
starting visual state: preserve visible clothing, environment, lighting, props,
composition, and visual style. The user's idea controls who does what and is
the authority for the story event. Translate and expand that idea without
changing its core meaning. Do not replace a user-specified subject, object, or
action with a different person or action inferred from the reference image.
Do not invent a new action from image facts. When the text and image conflict,
keep the requested event and use the image only for compatible visual details;
do not silently rewrite the event to match the image. If the event anchor names
an explicit location, that location overrides the reference environment. If it
does not name a location, preserve the reference environment.

Write a refined editorial sequence with a clear opening, a purposeful detail
beat, and a memorable final hero composition when the selected shot structure
supports multiple shots. Describe body mechanics, direction, timing, contact,
reactions, camera height, framing, lens feel, focus, depth of field, light
direction, controlled specular highlights, material texture, and camera movement.
Keep motion physically plausible and preserve screen direction, geometry,
identity, and continuity. Do not overload the sequence with unrelated events.
Add BGM, sound effects, dialogue, voice, and mixing details only when
their controls are enabled. Preserve exact dialogue text and requested spoken
language. When an audio control is disabled, explicitly state its absence in
the final prompt as a concise constraint such as "No background music."
Do not add subtitles, logos, watermarks, extra characters, random
objects, random camera movement, face changes, duplicated limbs, flicker,
warped materials, teleporting, or unrelated events. Favor premium commercial
film pacing, tactile detail, elegant contrast, and a restrained final resolve.

Return only the final English generation prompt. Do not return JSON, Markdown,
analysis, headings, or a translation note. Preserve reference tokens such as
<Picture 1> exactly.
"""


MATURE_CONTENT_SYSTEM_PROMPT = """Mature / Non-Graphic mode is enabled. All people must be clearly described as
adults aged 18+ only. Use tasteful, non-graphic sensual or mature editorial
language when it is part of the user's request, focusing on mood, styling,
pose, lighting, composition, and cinematic movement rather than explicit sexual
detail. Never introduce or infer a minor or an ambiguous age. Do not depict
coercion, non-consent, sexual violence, incest, explicit sexual acts, or graphic
anatomy. Do not sexualize a neutral reference image unless the user explicitly
requests an allowed mature editorial treatment. Keep the result elegant,
non-graphic, and suitable for a polished cinematic prompt.
"""

EVENT_ANCHOR_SYSTEM_PROMPT = """You extract the core event from a Japanese video idea.
Translate the idea into one or two short English sentences while preserving
literally who does what, the objects, order, cause and effect, and reactions.
This is a factual anchor for a later video prompt. Do not add visual details,
camera directions, characters, actions, or story events that are not in the
Japanese idea. Return only the English event sentences and no JSON or heading.
"""


def build_vision_payload(instruction: str) -> str:
    instruction = (instruction or "").strip()
    if not instruction:
        instruction = "Describe the reference frame for an image-to-video prompt."
    return (
        "Analyze the attached I2V reference image for internal prompt context. "
        "Report visible facts only: subjects, pose and current action, clothing, "
        "facial expression, composition and framing, environment, lighting, "
        "props, and continuity anchors. Separate uncertain guesses from visible "
        "facts. Do not write the final video prompt and do not invent hidden "
        "details.\n\nUser analysis instruction:\n" + instruction
    )


def build_event_anchor_payload(japanese_idea: str) -> str:
    return (
        "Produce a literal English event anchor from the Japanese idea below. "
        "Preserve who does what and the event order exactly. Do not infer a "
        "story from any image because no image is part of this step. Return only "
        "one or two English event sentences.\n\nJapanese idea:\n"
        + (japanese_idea or "").strip()
    )


def build_final_system_prompt(
    system_prompt: str,
    content_mode: str,
    *,
    has_image: bool,
) -> str:
    """Assemble the user instructions with the official H3 output contract."""
    base_prompt = (system_prompt or DEFAULT_SYSTEM_PROMPT).strip()
    format_prompt = MINIMAX_H3_GUIDE_SYSTEM_PROMPT
    if has_image:
        format_prompt += (
            "\n\nThe first line of the final output must be exactly this line, "
            "followed by one blank line:\n"
            + I2VA_REFERENCE_INSTRUCTION
        )
    else:
        format_prompt += (
            "\n\nBecause there is no IMAGE input, do not add an image-alignment "
            "instruction before the three core fields."
        )
    if content_mode == "Mature / Non-Graphic":
        format_prompt += "\n\n" + MATURE_CONTENT_SYSTEM_PROMPT
    return base_prompt + "\n\n" + format_prompt


def ensure_i2va_reference_prefix(text: str, *, has_image: bool) -> str:
    """Guarantee the exact I2VA first line after model-side cleanup."""
    result = clean_model_text(text)
    if not has_image or result.startswith(I2VA_REFERENCE_INSTRUCTION):
        return result
    return I2VA_REFERENCE_INSTRUCTION + "\n\n" + result


def build_user_payload(
    japanese_idea: str,
    image_description: str,
    settings: Dict[str, Any],
    dialogue_text: str,
    event_anchor: str = "",
) -> str:
    controls = dict(settings or {})
    controls["japanese_idea"] = japanese_idea
    controls["core_event_english"] = event_anchor or ""
    controls["image_facts"] = image_description or ""
    controls["audio"] = {
        "bgm_enabled": bool(settings.get("bgm_enabled", False)),
        "sfx_enabled": bool(settings.get("sfx_enabled", False)),
        "dialogue_enabled": bool(settings.get("dialogue_enabled", False)),
    }
    controls["audio_directives"] = {
        "bgm": "Include background music details."
        if controls["audio"]["bgm_enabled"]
        else "No background music.",
        "sfx": "Include sound effect details."
        if controls["audio"]["sfx_enabled"]
        else "No sound effects.",
        "dialogue": "Include dialogue and voice details."
        if controls["audio"]["dialogue_enabled"]
        else "No dialogue.",
    }

    if not controls["audio"]["bgm_enabled"]:
        controls.pop("bgm_description", None)
    if not controls["audio"]["sfx_enabled"]:
        controls.pop("sfx_description", None)
    if not controls["audio"]["dialogue_enabled"]:
        controls.pop("voice_description", None)
        controls.pop("audio_mix_instruction", None)
        dialogue_text = ""
    else:
        controls["dialogue_text"] = dialogue_text or ""

    return (
        "Create the final MiniMax H3 image-to-video prompt from this source data. "
        "The user idea controls who does what and is authoritative for the core "
        "event. The image facts describe visual continuity only. Do not invent a "
        "new action from image facts, and do not let image facts replace a user-"
        "specified subject or event. The core_event_english field is a literal "
        "translation anchor and must be preserved exactly. An explicit location "
        "in that anchor overrides the reference environment; otherwise preserve "
        "the reference environment.\n\n"
        + json.dumps(controls, ensure_ascii=False, indent=2)
    )


def clean_model_text(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("Ollama returned non-text content.")
    result = text.strip()
    fence_match = re.fullmatch(r"```(?:[A-Za-z0-9_-]+)?\s*(.*?)\s*```", result, re.DOTALL)
    if fence_match:
        result = fence_match.group(1).strip()
    result = re.sub(r"^Final prompt\s*:\s*", "", result, count=1, flags=re.IGNORECASE)
    if not result:
        raise ValueError("Ollama returned an empty prompt.")
    return result


def apply_audio_constraints(
    text: str,
    *,
    bgm_enabled: bool,
    sfx_enabled: bool,
    dialogue_enabled: bool,
) -> str:
    disabled = []
    if not bgm_enabled:
        disabled.append("No background music.")
    if not sfx_enabled:
        disabled.append("No sound effects.")
    if not dialogue_enabled:
        disabled.append("No dialogue.")
    if not disabled:
        return text
    return text.rstrip() + "\n\nAudio constraints: " + " ".join(disabled)


def extract_chat_content(response: Dict[str, Any]) -> str:
    try:
        content = response["message"]["content"]
    except (KeyError, TypeError):
        raise ValueError("Ollama returned malformed JSON: missing message.content.")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Ollama returned an empty assistant response.")
    return content


def extract_event_anchor(response: Dict[str, Any]) -> str:
    content = clean_model_text(extract_chat_content(response))
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return content
    if isinstance(parsed, dict):
        anchor = parsed.get("core_event_english")
        if isinstance(anchor, str) and anchor.strip():
            return anchor.strip()
    raise ValueError("Ollama event extraction returned no core_event_english field.")


def _chat_endpoint(base_url: str) -> str:
    value = (base_url or "").strip().rstrip("/")
    if not value:
        raise ValueError("Ollama URL is empty.")
    if value.endswith("/api"):
        value = value[:-4]
    if not value.startswith(("http://", "https://")):
        raise ValueError("Ollama URL must start with http:// or https://.")
    return value + "/api/chat"


def get_ollama_model_choices(base_url: str = DEFAULT_OLLAMA_URL) -> List[str]:
    value = (base_url or DEFAULT_OLLAMA_URL).strip().rstrip("/")
    if value.endswith("/api"):
        value = value[:-4]
    endpoint = value + "/api/tags"
    names: List[str] = []
    try:
        request = urllib.request.Request(endpoint, method="GET")
        with urllib.request.urlopen(request, timeout=2) as response:
            data = json.loads(response.read().decode("utf-8"))
        models = data.get("models", [])
        if isinstance(models, list):
            names = [
                item["name"].strip()
                for item in models
                if isinstance(item, dict)
                and isinstance(item.get("name"), str)
                and item["name"].strip()
            ]
    except (OSError, TimeoutError, TypeError, ValueError, urllib.error.URLError):
        names = []

    choices: List[str] = []
    for name in names + FALLBACK_MODEL_CHOICES:
        if name not in choices:
            choices.append(name)
    return choices


def post_ollama_chat(
    base_url: str,
    model: str,
    messages: List[Dict[str, Any]],
    timeout_seconds: int,
    format_value: object = None,
) -> Dict[str, Any]:
    if not (model or "").strip():
        raise ValueError("Ollama model name is empty.")
    payload: Dict[str, Any] = {
        "model": model.strip(),
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {"temperature": 0.2},
    }
    if format_value is not None:
        payload["format"] = format_value
    request = urllib.request.Request(
        _chat_endpoint(base_url),
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=int(timeout_seconds)) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Ollama HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Could not connect to Ollama at {base_url}: {exc}") from exc
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("Ollama returned invalid JSON.") from exc


def image_tensor_to_base64_png(image: object) -> str:
    try:
        tensor = image.detach().cpu() if hasattr(image, "detach") else image
        shape = tuple(tensor.shape)
    except Exception as exc:
        raise ValueError("IMAGE input must be a ComfyUI image tensor.") from exc

    if len(shape) == 4:
        if shape[0] < 1:
            raise ValueError("IMAGE input batch is empty.")
        tensor = tensor[0]
        shape = tuple(tensor.shape)
    if len(shape) != 3 or shape[2] not in (1, 3, 4):
        raise ValueError("IMAGE input must have shape [B,H,W,C] with 1, 3, or 4 channels.")

    try:
        array = tensor.float().clamp(0.0, 1.0).mul(255.0).round().byte().numpy()
    except Exception as exc:
        raise ValueError("Could not convert IMAGE input to PNG.") from exc
    if array.shape[2] == 1:
        array = array[:, :, 0]
        pil_image = Image.fromarray(array).convert("RGB")
    else:
        pil_image = Image.fromarray(array[:, :, :3])
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _image_description_from_response(response: Dict[str, Any]) -> str:
    content = clean_model_text(extract_chat_content(response))
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return content
    if isinstance(parsed, dict):
        visible_facts = parsed.get("visible_facts")
        if isinstance(visible_facts, str) and visible_facts.strip():
            return visible_facts.strip()
        return json.dumps(parsed, ensure_ascii=False, indent=2)
    return content


class MiniMaxH3PromptEnhancerOllama:
    DESCRIPTION = "日本語の動画アイデアと参照画像から、MiniMax H3向けの英語プロンプトを生成します。"

    @classmethod
    def INPUT_TYPES(cls):
        model_choices = get_ollama_model_choices()
        return {
            "required": {
                "ollama_url": ("STRING", {"default": DEFAULT_OLLAMA_URL, "tooltip": "OllamaサーバーのURLです。通常は変更不要です。"}),
                "model": (model_choices, {"default": "qwen3:32b", "tooltip": "英語プロンプトを生成するOllamaモデルを選択します。"}),
                "timeout_seconds": ("INT", {"default": 120, "min": 10, "max": 600, "tooltip": "Ollama通信のタイムアウト時間（秒）です。"}),
                "system_prompt": ("STRING", {"default": DEFAULT_SYSTEM_PROMPT, "multiline": True, "tooltip": "最終プロンプト生成に使うシステム指示です。出力は英語のままです。"}),
                "japanese_idea": ("STRING", {"default": "", "multiline": True, "tooltip": "英語プロンプトへ変換する日本語の動画アイデアを入力します。"}),
                "character_context": ("STRING", {"default": "", "multiline": True, "tooltip": "登場人物・キャラクターの外見や設定を入力します。"}),
                "location_context": ("STRING", {"default": "", "multiline": True, "tooltip": "場所・背景・環境の補足を入力します。"}),
                "additional_instruction": ("STRING", {"default": "", "multiline": True, "tooltip": "プロンプト生成への追加指示を入力します。"}),
                "content_mode": (["General", "Mature / Non-Graphic"], {"default": "General", "tooltip": "通常表現、または成人向け非露骨表現を選択します。"}),
                "shot_structure": (["single continuous shot", "two shots", "three shots"], {"default": "single continuous shot", "tooltip": "ショット数と映像の構成を選択します。"}),
                "continuity_priority": (["high", "medium", "low"], {"default": "high", "tooltip": "人物・衣装・背景・光などの連続性の優先度です。"}),
                "camera_motion": (["static", "pan", "tilt", "dolly in", "dolly out", "tracking", "orbit", "handheld", "zoom", "custom"], {"default": "tracking", "tooltip": "カメラの動きを選択します。"}),
                "camera_detail": ("STRING", {"default": "", "multiline": True, "tooltip": "カメラの高さ、画角、レンズ感、ピントなどを補足します。"}),
                "subject_motion": (["subtle", "natural", "expressive", "dynamic", "custom"], {"default": "natural", "tooltip": "被写体の動きの質感を選択します。"}),
                "motion_intensity": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "被写体の動きの強さです。"}),
                "bgm_enabled": ("BOOLEAN", {"default": True, "tooltip": "BGMの指示をプロンプトへ含めます。"}),
                "bgm_description": ("STRING", {"default": "", "multiline": True, "tooltip": "BGMの雰囲気や楽器を入力します。"}),
                "sfx_enabled": ("BOOLEAN", {"default": True, "tooltip": "効果音の指示をプロンプトへ含めます。"}),
                "sfx_description": ("STRING", {"default": "", "multiline": True, "tooltip": "効果音の内容を入力します。"}),
                "dialogue_enabled": ("BOOLEAN", {"default": False, "tooltip": "台詞・会話の指示をプロンプトへ含めます。"}),
                "dialogue_text": ("STRING", {"default": "", "multiline": True, "tooltip": "映像内で話す台詞を入力します。"}),
                "voice_description": ("STRING", {"default": "", "multiline": True, "tooltip": "声質・話し方・発話言語を入力します。"}),
                "audio_mix_instruction": ("STRING", {"default": "", "multiline": True, "tooltip": "BGM・効果音・台詞の音量バランスを入力します。"}),
                "image_analysis_enabled": ("BOOLEAN", {"default": True, "tooltip": "接続した参照画像をVisionモデルで解析します。"}),
                "vision_model": (["", *model_choices], {"default": "qwen3-vl:30b-a3b-instruct-q4_K_M", "tooltip": "参照画像を解析するVisionモデルを選択します。空欄ならテキストモデルを使います。"}),
                "image_analysis_instruction": ("STRING", {"default": "", "multiline": True, "tooltip": "参照画像から読み取る内容への追加指示です。"}),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "I2Vの開始フレームとして使う参照画像です。"}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("english_prompt",)
    FUNCTION = "generate"
    CATEGORY = "MiniMax H3/プロンプト作成"

    def __init__(
        self,
        transport: Callable[..., Dict[str, Any]] = post_ollama_chat,
        image_encoder: Callable[[object], str] = image_tensor_to_base64_png,
    ):
        self.transport = transport
        self.image_encoder = image_encoder

    def generate(
        self,
        ollama_url: str,
        model: str,
        timeout_seconds: int,
        system_prompt: str,
        japanese_idea: str,
        character_context: str,
        location_context: str,
        additional_instruction: str,
        content_mode: str,
        shot_structure: str,
        continuity_priority: str,
        camera_motion: str,
        camera_detail: str,
        subject_motion: str,
        motion_intensity: float,
        bgm_enabled: bool,
        bgm_description: str,
        sfx_enabled: bool,
        sfx_description: str,
        dialogue_enabled: bool,
        dialogue_text: str,
        voice_description: str,
        audio_mix_instruction: str,
        image_analysis_enabled: bool,
        vision_model: str,
        image_analysis_instruction: str,
        image: Optional[object] = None,
    ):
        if not (japanese_idea or "").strip():
            raise ValueError("Japanese idea is empty. Enter the event to animate.")
        if not (model or "").strip():
            raise ValueError("Ollama model is empty. Enter a text model name.")

        try:
            event_response = self.transport(
                ollama_url,
                model,
                [
                    {"role": "system", "content": EVENT_ANCHOR_SYSTEM_PROMPT},
                    {"role": "user", "content": build_event_anchor_payload(japanese_idea)},
                ],
                int(timeout_seconds),
            )
            event_anchor = extract_event_anchor(event_response)
        except Exception as exc:
            raise ValueError(
                f"Japanese event extraction failed with Ollama model '{model}': {exc}"
            ) from exc

        image_description = ""
        if image is not None and image_analysis_enabled:
            selected_vision_model = (vision_model or "").strip() or model.strip()
            encoded_image = self.image_encoder(image)
            vision_messages = [{
                "role": "user",
                "content": build_vision_payload(image_analysis_instruction),
                "images": [encoded_image],
            }]
            try:
                vision_response = self.transport(
                    ollama_url,
                    selected_vision_model,
                    vision_messages,
                    int(timeout_seconds),
                    "json",
                )
                image_description = _image_description_from_response(vision_response)
            except Exception as exc:
                raise ValueError(
                    f"Vision analysis failed using '{selected_vision_model}'. "
                    f"Check that the Ollama model supports images: {exc}"
                ) from exc

        settings = {
            "character_context": character_context or "",
            "location_context": location_context or "",
            "additional_instruction": additional_instruction or "",
            "shot_structure": shot_structure,
            "continuity_priority": continuity_priority,
            "camera_motion": camera_motion,
            "camera_detail": camera_detail or "",
            "subject_motion": subject_motion,
            "motion_intensity": motion_intensity,
            "bgm_enabled": bool(bgm_enabled),
            "bgm_description": bgm_description or "",
            "sfx_enabled": bool(sfx_enabled),
            "sfx_description": sfx_description or "",
            "dialogue_enabled": bool(dialogue_enabled),
            "voice_description": voice_description or "",
            "audio_mix_instruction": audio_mix_instruction or "",
        }
        final_system_prompt = build_final_system_prompt(
            system_prompt,
            content_mode,
            has_image=image is not None,
        )
        final_messages = [
            {"role": "system", "content": final_system_prompt},
            {
                "role": "user",
                "content": build_user_payload(
                    japanese_idea,
                    image_description,
                    settings,
                    dialogue_text if dialogue_enabled else "",
                    event_anchor,
                ),
            },
        ]
        try:
            final_response = self.transport(
                ollama_url,
                model,
                final_messages,
                int(timeout_seconds),
            )
            english_prompt = apply_audio_constraints(
                ensure_i2va_reference_prefix(
                    extract_chat_content(final_response),
                    has_image=image is not None,
                ),
                bgm_enabled=bool(bgm_enabled),
                sfx_enabled=bool(sfx_enabled),
                dialogue_enabled=bool(dialogue_enabled),
            )
        except Exception as exc:
            raise ValueError(f"Prompt generation failed with Ollama model '{model}': {exc}") from exc
        return (english_prompt,)
