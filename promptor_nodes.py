"""Split Vision Analyzer and Promptor nodes for local Ollama."""

import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    from .nodes import (
        DEFAULT_OLLAMA_URL,
        FALLBACK_MODEL_CHOICES,
        I2VA_REFERENCE_INSTRUCTION,
        MATURE_CONTENT_SYSTEM_PROMPT,
        clean_model_text,
        extract_chat_content,
        final_shot_number,
        get_ollama_model_choices,
        image_tensor_to_base64_png,
        post_ollama_chat,
        post_process_h3_prompt,
    )
except ImportError:
    from nodes import (  # type: ignore
        DEFAULT_OLLAMA_URL,
        FALLBACK_MODEL_CHOICES,
        I2VA_REFERENCE_INSTRUCTION,
        MATURE_CONTENT_SYSTEM_PROMPT,
        clean_model_text,
        extract_chat_content,
        final_shot_number,
        get_ollama_model_choices,
        image_tensor_to_base64_png,
        post_ollama_chat,
        post_process_h3_prompt,
    )

TASK_TYPE_OPTIONS = ("Auto", "T2VA", "I2VA", "FL2VA", "L2VA", "Ref2VA")
PROMPTOR_TASK_TYPES = TASK_TYPE_OPTIONS[1:]
MAX_VIDEO_FRAMES = 8


def _load_vision_presets() -> Dict[str, Dict[str, str]]:
    fallback = {
        "image_presets": {"Comprehensive": "Describe all visible facts."},
        "video_presets": {"Comprehensive": "Describe the video in playback order."},
    }
    try:
        parsed = json.loads(Path(__file__).with_name("vision_prompts.json").read_text(encoding="utf-8"))
        images, video = parsed.get("image_presets"), parsed.get("video_presets")
        if not isinstance(images, dict) or not isinstance(video, dict) or not images or not video:
            return fallback
        return {
            "image_presets": {str(key): str(value) for key, value in images.items()},
            "video_presets": {str(key): str(value) for key, value in video.items()},
        }
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return fallback


VISION_PRESETS = _load_vision_presets()
IMAGE_PRESET_NAMES = tuple(VISION_PRESETS["image_presets"])
VIDEO_PRESET_NAMES = tuple(VISION_PRESETS["video_presets"])

VISION_SYSTEM_PROMPT = """You are a rigorous visual-reference analyst for MiniMax H3 video generation.
Describe only what is visibly supported by the supplied media. Keep each source label
exactly as given, organize by label, distinguish continuity-critical facts from
incidental facts, and return plain English. Do not write a generation prompt."""

PROMPTOR_SYSTEM_BASE = """You are a professional MiniMax H3 video-and-audio prompt writer.
Return only the raw English generation prompt: no Markdown fence, explanation, JSON,
or preamble. Keep it under 7,000 characters. The Japanese idea is authoritative for
who does what and in what order. Vision analysis provides visual source facts only and
must not replace that event. Do not invent extra characters, objects, actions, subtitles,
logos, or watermarks.

The Japanese idea may be blank. When it is blank, infer one concise, physically
plausible core event from the supplied vision analysis and reference roles. Keep the
inference grounded in visible subjects, poses, objects, and setting; do not invent hidden
details, a backstory, or extra characters.

Describe picture and sound in playback order. Maintain identity, wardrobe, props,
lighting, geometry, screen direction, and physical causality. Use concrete camera
language. Give speakers stable IDs such as (S1), and put only exact requested spoken
words inside <d>[English] ...</d> tags. Honor audio controls inside the required
output fields; never append a separate audio-constraints section."""

PROMPTOR_MODE_TEMPLATES = {
    "T2VA": "Output exactly these three lowercase fields in order: integrated_multimodal_description: [Shot 1] ..., overall_soundscape: ..., non_diegetic_music: ....",
    "I2VA": "Start from <Picture 1> as the exact first frame. After the required alignment line, output exactly: integrated_multimodal_description: [Shot 1] ..., overall_soundscape: ..., non_diegetic_music: ....",
    "FL2VA": "Picture 1 is the exact first frame and Picture 2 is the exact last frame. After the required alignment line, output exactly: integrated_multimodal_description: [Shot 1] ..., overall_soundscape: ..., non_diegetic_music: .... Describe their continuous causal path.",
    "L2VA": "<Picture 1> is the exact final frame. After the required alignment line, output exactly: integrated_multimodal_description: [Shot 1] ..., overall_soundscape: ..., non_diegetic_music: .... Infer a plausible opening and land on <Picture 1>.",
    "Ref2VA": "Output exactly these six lowercase sections in order: subject_definitions:, summary:, retention_analysis:, detailed_description:, overall_soundscape:, non_diegetic_music:. Keep <Subject N>, <Picture N>, <Video N>, and <Audio N> labels stable. References are role-bounded, not automatic first or last frames.",
}


def _model_choices() -> List[str]:
    return get_ollama_model_choices() or list(FALLBACK_MODEL_CHOICES)


def _model_default(choices: Sequence[str], preferred: str) -> str:
    return preferred if preferred in choices else choices[0]


def _call_transport(
    transport: Callable[..., Dict[str, Any]],
    base_url: str,
    model: str,
    messages: List[Dict[str, Any]],
    timeout_seconds: int,
    *,
    temperature: float,
    max_tokens: int,
) -> Dict[str, Any]:
    if transport is post_ollama_chat:
        return transport(
            base_url, model, messages, timeout_seconds,
            temperature=temperature, max_tokens=max_tokens,
        )
    return transport(base_url, model, messages, timeout_seconds)


def _tensor_batch_to_pngs(image: object, max_frames: int) -> List[str]:
    try:
        tensor = image.detach().cpu() if hasattr(image, "detach") else image
        shape = tuple(tensor.shape)
    except Exception as exc:
        raise ValueError("IMAGE input must be a ComfyUI image tensor.") from exc
    if len(shape) == 3:
        return [image_tensor_to_base64_png(tensor)]
    if len(shape) != 4 or shape[0] < 1:
        raise ValueError("IMAGE input must have a non-empty [B,H,W,C] batch shape.")
    count = min(int(shape[0]), max(1, min(int(max_frames), MAX_VIDEO_FRAMES)))
    indexes = [0] if count == 1 else [round(i * (shape[0] - 1) / (count - 1)) for i in range(count)]
    return [image_tensor_to_base64_png(tensor[index:index + 1]) for index in indexes]


def _media_signature(image_count: int, has_video: bool) -> str:
    tags = [f"IMG{index}" for index in range(1, image_count + 1)]
    if has_video:
        tags.append("VID")
    return "[MEDIA_SIGNATURE: " + " ".join(tags) + "]"


def parse_media_signature(vision_context: str) -> Tuple[int, bool, str]:
    text = (vision_context or "").strip()
    match = re.search(r"\[MEDIA_SIGNATURE:\s*([^\]]*)\]", text, flags=re.IGNORECASE)
    if not match:
        return 0, False, text
    tags = match.group(1).upper().split()
    image_count = sum(bool(re.fullmatch(r"IMG\d+", tag)) for tag in tags)
    return image_count, "VID" in tags, (text[:match.start()] + text[match.end():]).strip()


def detect_task_type(selected_task: str, vision_context: str) -> str:
    if selected_task != "Auto":
        if selected_task not in PROMPTOR_TASK_TYPES:
            raise ValueError(f"Unsupported task type: {selected_task}")
        return selected_task
    images, has_video, _ = parse_media_signature(vision_context)
    if has_video and images:
        return "Ref2VA"
    if has_video:
        return "Ref2VA"
    if images >= 3:
        return "Ref2VA"
    if images == 2:
        return "FL2VA"
    if images == 1:
        return "I2VA"
    return "T2VA"


def _validate_task_media(task: str, image_count: int, has_video: bool) -> None:
    requirements = {
        "I2VA": image_count >= 1,
        "FL2VA": image_count >= 2,
        "L2VA": image_count >= 1,
        "Ref2VA": bool(image_count or has_video),
    }
    if task in requirements and not requirements[task]:
        expected = {
            "I2VA": "an Image1 reference",
            "FL2VA": "Image1 and Image2 references",
            "L2VA": "an Image1 reference",
            "Ref2VA": "at least one image or video reference",
        }[task]
        raise ValueError(f"{task} requires {expected} from Vision Analyzer.")


def _fl2va_alignment(duration_seconds: float, final_shot: int) -> str:
    return (
        "How the reference pictures align with the target video — Picture 1 "
        "(from Shot 1) aligns with the 0.00-second mark of the target video; "
        f"Picture 2 (from Shot {max(1, int(final_shot))}) aligns with the {max(0.1, float(duration_seconds)):.2f}-second mark "
        "of the target video."
    )


def _ensure_alignment(prompt: str, task: str, image_count: int, duration: float, final_shot: int) -> str:
    result = clean_model_text(prompt)
    if task == "I2VA":
        return result if result.startswith(I2VA_REFERENCE_INSTRUCTION) else I2VA_REFERENCE_INSTRUCTION + "\n\n" + result
    if task == "FL2VA":
        alignment = _fl2va_alignment(duration, final_shot)
        return result if result.startswith(alignment) else alignment + "\n\n" + result
    if task == "L2VA":
        alignment = (
            "How the reference pictures align with the target video — <Picture 1> "
            f"(from [Shot {max(1, int(final_shot))}]) aligns with the {max(0.1, float(duration)):.2f}-second mark "
            "of the target video."
        )
        return result if result.startswith(alignment) else alignment + "\n\n" + result
    return result


def _system_prompt(task: str, content_mode: str, image_count: int, has_video: bool) -> str:
    prompt = PROMPTOR_SYSTEM_BASE + "\n\nMode: " + task + ".\n" + PROMPTOR_MODE_TEMPLATES[task]
    if task == "I2VA":
        prompt += "\n\nThe first line must be exactly:\n" + I2VA_REFERENCE_INSTRUCTION
    elif task == "FL2VA":
        prompt += "\n\nThe first line must state the exact Picture 1/Picture 2 alignment and target duration."
    elif task == "L2VA":
        prompt += "\n\nThe first line must state the exact <Picture 1> final-frame alignment and target duration."
    if task in ("T2VA", "I2VA", "FL2VA", "L2VA"):
        prompt += "\n\nDo not add other headings or a trailing constraints section. Use N/A for an explicitly absent non-diegetic music track."
    prompt += f"\n\nAvailable media: {image_count} image reference(s); video reference: {'yes' if has_video else 'no'}."
    if content_mode == "Mature / Non-Graphic":
        prompt += "\n\n" + MATURE_CONTENT_SYSTEM_PROMPT
    return prompt


def _user_payload(
    japanese_idea: str,
    vision_analysis: str,
    task: str,
    duration_seconds: int,
    reference_roles: str,
    controls: Dict[str, Any],
) -> str:
    source = {
        "task_type": task,
        "duration_seconds": int(duration_seconds),
        "japanese_idea": (japanese_idea or "").strip(),
        "vision_analysis": (vision_analysis or "").strip(),
        "reference_roles": (reference_roles or "").strip(),
        "controls": controls,
    }
    return (
        "Write the final MiniMax H3 prompt from this source data. If japanese_idea is "
        "non-empty, preserve its requested event. If it is empty, infer the core event "
        "from vision_analysis and reference roles. Use vision_analysis only for visible "
        "facts and continuity.\n\n"
        + json.dumps(source, ensure_ascii=False, indent=2)
    )


class MiniMaxH3VisionAnalyzerOllama:
    DESCRIPTION = "Analyzes up to four image references and one IMAGE-batch video reference with local Ollama."

    @classmethod
    def INPUT_TYPES(cls):
        choices = _model_choices()
        default_model = _model_default(choices, "qwen3-vl:30b-a3b-instruct-q4_K_M")
        return {
            "required": {
                "ollama_url": ("STRING", {"default": DEFAULT_OLLAMA_URL}),
                "vision_model": (choices, {"default": default_model}),
                "timeout_seconds": ("INT", {"default": 120, "min": 10, "max": 600}),
                "temperature": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.05}),
                "max_tokens": ("INT", {"default": 2048, "min": 128, "max": 8192, "step": 128}),
                "image_mode_1": (IMAGE_PRESET_NAMES, {"default": IMAGE_PRESET_NAMES[0]}),
                "image_mode_2": (IMAGE_PRESET_NAMES, {"default": IMAGE_PRESET_NAMES[0]}),
                "image_mode_3": (IMAGE_PRESET_NAMES, {"default": IMAGE_PRESET_NAMES[0]}),
                "image_mode_4": (IMAGE_PRESET_NAMES, {"default": IMAGE_PRESET_NAMES[0]}),
                "video_mode": (VIDEO_PRESET_NAMES, {"default": VIDEO_PRESET_NAMES[0]}),
                "video_max_frames": ("INT", {"default": 4, "min": 1, "max": MAX_VIDEO_FRAMES}),
                "additional_instruction": ("STRING", {"default": "", "multiline": True}),
            },
            "optional": {
                "image_ref_1": ("IMAGE",),
                "image_ref_2": ("IMAGE",),
                "image_ref_3": ("IMAGE",),
                "image_ref_4": ("IMAGE",),
                "video_ref": ("IMAGE", {"tooltip": "Connect an IMAGE batch, such as the image output of a video loader."}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("vision_context",)
    FUNCTION = "analyze"
    CATEGORY = "MiniMax H3/Promptor (Ollama)"

    def __init__(
        self,
        transport: Callable[..., Dict[str, Any]] = post_ollama_chat,
        image_encoder: Callable[[object], str] = image_tensor_to_base64_png,
    ):
        self.transport = transport
        self.image_encoder = image_encoder

    def _encode(self, image: object, max_frames: int) -> List[str]:
        if self.image_encoder is image_tensor_to_base64_png:
            return _tensor_batch_to_pngs(image, max_frames)
        return [self.image_encoder(image)]

    def analyze(
        self, ollama_url: str, vision_model: str, timeout_seconds: int, temperature: float,
        max_tokens: int, image_mode_1: str, image_mode_2: str, image_mode_3: str,
        image_mode_4: str, video_mode: str, video_max_frames: int, additional_instruction: str,
        image_ref_1: Optional[object] = None, image_ref_2: Optional[object] = None,
        image_ref_3: Optional[object] = None, image_ref_4: Optional[object] = None,
        video_ref: Optional[object] = None,
    ):
        if not (vision_model or "").strip():
            return ("[Vision Analyzer Error] Ollama vision model is empty.",)
        instructions: List[str] = []
        media: List[str] = []
        image_count = 0
        for image, mode in zip(
            (image_ref_1, image_ref_2, image_ref_3, image_ref_4),
            (image_mode_1, image_mode_2, image_mode_3, image_mode_4),
        ):
            if image is None:
                continue
            image_count += 1
            media.extend(self._encode(image, 1))
            fallback = VISION_PRESETS["image_presets"][IMAGE_PRESET_NAMES[0]]
            instructions.append(f"[Image {image_count}] " + VISION_PRESETS["image_presets"].get(mode, fallback))
        has_video = video_ref is not None
        if has_video:
            frames = self._encode(video_ref, video_max_frames)
            media.extend(frames)
            fallback = VISION_PRESETS["video_presets"][VIDEO_PRESET_NAMES[0]]
            instruction = VISION_PRESETS["video_presets"].get(video_mode, fallback)
            instructions.append(f"[Video] {instruction} Analyze the {len(frames)} sampled frame(s) in supplied order.")
        if not media:
            return ("[Vision Analyzer Error] Connect at least one image_ref or video_ref.",)
        if (additional_instruction or "").strip():
            instructions.append("[Additional instruction] " + additional_instruction.strip())
        instructions.append("Return a compact labeled report. Do not make a final video prompt.")
        try:
            response = _call_transport(
                self.transport, ollama_url, vision_model,
                [
                    {"role": "system", "content": VISION_SYSTEM_PROMPT},
                    {"role": "user", "content": "\n\n".join(instructions), "images": media},
                ],
                int(timeout_seconds), temperature=float(temperature), max_tokens=int(max_tokens),
            )
            report = clean_model_text(extract_chat_content(response))
            return (_media_signature(image_count, has_video) + "\n\n" + report,)
        except Exception as exc:
            return (f"[Vision Analyzer Error] {exc}",)


class MiniMaxH3PromptorOllama:
    DESCRIPTION = "Promptor-style Ollama writer. Auto selects T2VA, I2VA, FL2VA, or Ref2VA from media signature."

    @classmethod
    def INPUT_TYPES(cls):
        choices = _model_choices()
        return {
            "required": {
                "ollama_url": ("STRING", {"default": DEFAULT_OLLAMA_URL}),
                "model": (choices, {"default": _model_default(choices, "qwen3:32b")}),
                "timeout_seconds": ("INT", {"default": 180, "min": 10, "max": 600}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.5, "step": 0.05}),
                "max_tokens": ("INT", {"default": 4096, "min": 256, "max": 8192, "step": 128}),
                "task_type": (TASK_TYPE_OPTIONS, {"default": "Auto"}),
                "japanese_idea": ("STRING", {"default": "", "multiline": True, "placeholder": "Optional; leave blank to infer the event from Vision analysis.", "tooltip": "Optional Japanese event. Leave blank when vision_context contains the reference analysis; the prompt writer will infer a grounded event.",}),
                "vision_context": ("STRING", {"default": "", "multiline": True, "forceInput": True}),
                "duration_seconds": ("INT", {"default": 5, "min": 1, "max": 15}),
                "reference_roles": ("STRING", {"default": "<Picture 1>: subject identity and wardrobe.\n<Picture 2>: end frame, scene, or lighting.\n<Picture 3>: optional prop or style detail.", "multiline": True}),
                "character_context": ("STRING", {"default": "", "multiline": True}),
                "location_context": ("STRING", {"default": "", "multiline": True}),
                "additional_instruction": ("STRING", {"default": "", "multiline": True}),
                "content_mode": (["General", "Mature / Non-Graphic"], {"default": "General"}),
                "shot_structure": (["single continuous shot", "two shots", "three shots"], {"default": "single continuous shot"}),
                "camera_motion": (["static", "pan", "tilt", "dolly in", "dolly out", "tracking", "orbit", "handheld", "zoom", "custom"], {"default": "tracking"}),
                "bgm_enabled": ("BOOLEAN", {"default": True}),
                "bgm_description": ("STRING", {"default": "", "multiline": True}),
                "sfx_enabled": ("BOOLEAN", {"default": True}),
                "sfx_description": ("STRING", {"default": "", "multiline": True}),
                "dialogue_enabled": ("BOOLEAN", {"default": False}),
                "dialogue_text": ("STRING", {"default": "", "multiline": True}),
                "voice_description": ("STRING", {"default": "", "multiline": True}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("english_prompt",)
    FUNCTION = "generate"
    CATEGORY = "MiniMax H3/Promptor (Ollama)"

    def __init__(self, transport: Callable[..., Dict[str, Any]] = post_ollama_chat):
        self.transport = transport

    def generate(
        self, ollama_url: str, model: str, timeout_seconds: int, temperature: float,
        max_tokens: int, task_type: str, japanese_idea: str, vision_context: str,
        duration_seconds: int, reference_roles: str, character_context: str,
        location_context: str, additional_instruction: str, content_mode: str,
        shot_structure: str, camera_motion: str, bgm_enabled: bool, bgm_description: str,
        sfx_enabled: bool, sfx_description: str, dialogue_enabled: bool,
        dialogue_text: str, voice_description: str,
    ):
        try:
            if not (model or "").strip():
                raise ValueError("Ollama model name is empty.")
            task = detect_task_type(task_type, vision_context)
            image_count, has_video, analysis = parse_media_signature(vision_context)
            japanese_idea = (japanese_idea or "").strip()
            if not japanese_idea and not analysis:
                raise ValueError(
                    "Japanese idea is empty and vision_context has no analysis. "
                    "Enter an idea or connect the Vision Analyzer output."
                )
            _validate_task_media(task, image_count, has_video)
            controls = {
                "character_context": character_context or "",
                "location_context": location_context or "",
                "additional_instruction": additional_instruction or "",
                "shot_structure": shot_structure,
                "camera_motion": camera_motion,
                "audio": {
                    "bgm_enabled": bool(bgm_enabled),
                    "bgm_description": bgm_description if bgm_enabled else "",
                    "sfx_enabled": bool(sfx_enabled),
                    "sfx_description": sfx_description if sfx_enabled else "",
                    "dialogue_enabled": bool(dialogue_enabled),
                    "dialogue_text": dialogue_text if dialogue_enabled else "",
                    "voice_description": voice_description if dialogue_enabled else "",
                },
            }
            response = _call_transport(
                self.transport, ollama_url, model,
                [
                    {"role": "system", "content": _system_prompt(task, content_mode, image_count, has_video)},
                    {"role": "user", "content": _user_payload(japanese_idea, analysis, task, duration_seconds, reference_roles, controls)},
                ],
                int(timeout_seconds), temperature=float(temperature), max_tokens=int(max_tokens),
            )
            prompt = _ensure_alignment(
                extract_chat_content(response), task, image_count, duration_seconds,
                final_shot_number(shot_structure),
            )
            return (post_process_h3_prompt(prompt, task),)
        except Exception as exc:
            return (f"[H3-Promptor Error] {exc}",)


__all__ = ["MiniMaxH3VisionAnalyzerOllama", "MiniMaxH3PromptorOllama", "detect_task_type", "parse_media_signature"]
