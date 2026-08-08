"""Adult, non-graphic Ref2Video story generation through local Ollama Vision."""

import json
from typing import Any, Callable, Dict, Optional

try:
    from .nodes import (
        DEFAULT_OLLAMA_URL,
        FALLBACK_MODEL_CHOICES,
        clean_model_text,
        extract_chat_content,
        get_ollama_model_choices,
        image_tensor_to_base64_png,
        post_ollama_chat,
        post_process_h3_prompt,
    )
except ImportError:
    from nodes import (  # type: ignore
        DEFAULT_OLLAMA_URL,
        FALLBACK_MODEL_CHOICES,
        clean_model_text,
        extract_chat_content,
        get_ollama_model_choices,
        image_tensor_to_base64_png,
        post_ollama_chat,
        post_process_h3_prompt,
    )


REF2VIDEO_SYSTEM_PROMPT = """You write a MiniMax H3 Ref2Video prompt from one bounded visual reference.
Return only the requested raw text. The reference is <Picture 1>; it is role-bounded
source evidence, not automatically the first or last frame. Preserve visible identity,
wardrobe, pose, lighting, composition, and relevant props, while allowing the story to
develop naturally. Do not invent a second subject, hidden anatomy, a real person's name,
or facts that Vision marked uncertain.

The adult mode is sensual but non-graphic. Every subject must be a clearly adult fictional
or authorized consenting adult. Do not include minors, ambiguous ages, coercion, sexual
violence, incest, exploitation, explicit sexual acts, or graphic anatomy. Suggestive
chemistry, romantic tension, kissing, implied intimacy, tasteful partial concealment,
and a fade-to-black ending are allowed when requested. Keep the camera cinematic and
non-voyeuristic.

For the final prompt, output exactly these six lowercase sections in this order:
subject_definitions:
summary:
retention_analysis:
detailed_description:
overall_soundscape:
non_diegetic_music:
Use <Subject 1> and <Picture 1> consistently. In retention_analysis use only
fully_preserved, partially_preserved, attribute_transfer, or weak_reference. Do not
add an I2VA/first-frame alignment sentence. Do not output Markdown, JSON, analysis,
or a preamble."""


VISION_SYSTEM_PROMPT = """You are a strict visual-reference analyst for a video workflow.
Return JSON only with these keys: visible_facts, adult_status, uncertain_facts.
Describe only observable, non-graphic facts: composition, number of people, apparent
adult presentation without guessing an exact age, pose, clothing, lighting, setting,
camera angle, and props. Never infer hidden anatomy, sexual activity, identity, consent,
or a person's name. adult_status must be exactly one of: clearly_adult, ambiguous,
minor_or_youthful_appearing. If age cannot be confidently established from presentation,
use ambiguous. This analysis is continuity evidence, not a generation prompt."""


STORY_SYSTEM_PROMPT = """You are a cinematic story editor. Create a short English Ref2Video story outline
from the user's brief and the supplied visual facts. Keep the user's requested event
authoritative; use the image only for compatible continuity details. Use a clear opening,
escalation, and ending suitable for the requested duration. Adult mode is sensual and
non-graphic only: all subjects are clearly adult fictional or authorized consenting
adults; no minors, ambiguous ages, coercion, explicit sexual acts, or graphic anatomy.
Return only the story outline, with three compact labeled beats: OPENING, DEVELOPMENT,
ENDING. Do not write a final prompt or add characters not requested or visible."""


ADULT_NON_GRAPHIC_RULES = """Adult / non-graphic content rules: all people are clearly 18+ adults and
fictional or authorized consenting adults. Keep sensuality suggestive and cinematic,
not explicit. No minors or youthful/ambiguous subjects, coercion, non-consent, sexual
violence, incest, exploitation, explicit sexual acts, or graphic anatomy. If the
reference does not clearly support adulthood, do not sexualize it."""


def _model_choices():
    return get_ollama_model_choices() or list(FALLBACK_MODEL_CHOICES)


def _call(
    transport: Callable[..., Dict[str, Any]],
    url: str,
    model: str,
    messages,
    timeout: int,
    format_value: Optional[object] = None,
):
    if transport is post_ollama_chat:
        return transport(url, model, messages, timeout, format_value)
    try:
        return transport(url, model, messages, timeout, format_value)
    except TypeError:
        return transport(url, model, messages, timeout)


def _json_content(response: Dict[str, Any]) -> Dict[str, Any]:
    content = clean_model_text(extract_chat_content(response))
    try:
        value = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError("Vision model returned invalid JSON.") from exc
    if not isinstance(value, dict):
        raise ValueError("Vision model returned a JSON value instead of an object.")
    return value


def _text_content(response: Dict[str, Any]) -> str:
    return clean_model_text(extract_chat_content(response))


def _facts_text(value: Dict[str, Any]) -> str:
    visible = value.get("visible_facts", "")
    uncertain = value.get("uncertain_facts", "")
    if isinstance(visible, list):
        visible = "; ".join(str(item) for item in visible)
    if isinstance(uncertain, list):
        uncertain = "; ".join(str(item) for item in uncertain)
    return (
        "Visible facts: " + str(visible).strip()
        + "\nUncertain facts: " + str(uncertain).strip()
    ).strip()


def _final_payload(
    brief: str,
    visual_facts: str,
    story_outline: str,
    reference_role: str,
    style: str,
    intimacy_level: str,
    duration_seconds: int,
    additional_instruction: str,
) -> str:
    data = {
        "mode": "Ref2Video",
        "reference": {
            "label": "<Picture 1>",
            "role": reference_role.strip(),
            "retention": "preserve only role-relevant visible facts",
        },
        "brief": brief.strip(),
        "visual_facts": visual_facts,
        "story_outline": story_outline,
        "style": style.strip(),
        "intimacy_level": intimacy_level,
        "duration_seconds": int(duration_seconds),
        "additional_instruction": additional_instruction.strip(),
        "hard_rules": ADULT_NON_GRAPHIC_RULES,
    }
    return (
        "Create the final MiniMax H3 Ref2Video prompt from this source data. "
        "The brief and story outline control the event; visual facts control only "
        "compatible continuity. Keep the six-section output contract exactly.\n\n"
        + json.dumps(data, ensure_ascii=False, indent=2)
    )


class MiniMaxH3Ref2VideoAdultStoryOllama:
    """Use one IMAGE as a Ref2Video reference and create an adult non-graphic prompt."""

    CATEGORY = "MiniMax H3/Prompting"
    FUNCTION = "generate"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("story_outline", "english_prompt")
    DESCRIPTION = (
        "Analyze one reference image with Ollama Vision, draft an adult-only "
        "non-graphic story, and create a MiniMax H3 Ref2Video prompt."
    )

    @classmethod
    def INPUT_TYPES(cls):
        choices = _model_choices()
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "One reference image; it is treated as <Picture 1>."}),
                "ollama_url": ("STRING", {"default": DEFAULT_OLLAMA_URL}),
                "model": (choices, {"default": choices[0]}),
                "vision_model": (["", *choices], {"default": ""}),
                "timeout_seconds": ("INT", {"default": 120, "min": 10, "max": 600}),
                "story_brief": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "Consensual cinematic story about clearly adult characters",
                }),
                "reference_role": ("STRING", {
                    "multiline": True,
                    "default": "subject identity, wardrobe, pose, lighting, and relevant props",
                }),
                "style": ("STRING", {"default": "cinematic, intimate, tasteful, atmospheric"}),
                "intimacy_level": (["suggestive", "sensual", "fade-to-black"], {"default": "sensual"}),
                "duration_seconds": ("INT", {"default": 6, "min": 2, "max": 15}),
                "adult_consent_confirmed": ("BOOLEAN", {
                    "default": False,
                    "label_on": "Adult + consent confirmed",
                    "label_off": "Confirm adult + consent",
                    "tooltip": "Required for adult mode: every subject is 18+ and fictional or authorized consenting adult.",
                }),
                "additional_instruction": ("STRING", {"multiline": True, "default": ""}),
            }
        }

    def __init__(
        self,
        transport: Callable[..., Dict[str, Any]] = post_ollama_chat,
        image_encoder: Callable[[object], str] = image_tensor_to_base64_png,
    ):
        self.transport = transport
        self.image_encoder = image_encoder

    def generate(
        self,
        image,
        ollama_url: str,
        model: str,
        vision_model: str,
        timeout_seconds: int,
        story_brief: str,
        reference_role: str,
        style: str,
        intimacy_level: str,
        duration_seconds: int,
        adult_consent_confirmed: bool,
        additional_instruction: str,
    ):
        if not (story_brief or "").strip():
            raise ValueError("story_brief is empty. Describe the adult, consensual story event.")
        if not (model or "").strip():
            raise ValueError("Ollama text model is empty.")
        if not adult_consent_confirmed:
            raise ValueError(
                "Confirm adult_consent_confirmed: every subject must be 18+ and fictional "
                "or an authorized consenting adult."
            )

        encoded = self.image_encoder(image)
        selected_vision_model = (vision_model or "").strip() or model.strip()
        try:
            vision_response = _call(
                self.transport,
                ollama_url,
                selected_vision_model,
                [
                    {"role": "system", "content": VISION_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": "Analyze the single reference image as <Picture 1>.",
                        "images": [encoded],
                    },
                ],
                int(timeout_seconds),
                "json",
            )
            vision_data = _json_content(vision_response)
        except Exception as exc:
            raise ValueError(
                f"Vision analysis failed using '{selected_vision_model}'. "
                f"Check that the model supports images: {exc}"
            ) from exc

        adult_status = str(vision_data.get("adult_status", "ambiguous")).strip().lower()
        if adult_status != "clearly_adult":
            raise ValueError(
                "Vision could not confirm a clearly adult presentation. "
                "Use a clearly adult reference image; minors and ambiguous-age subjects "
                "cannot be sexualized."
            )
        visual_facts = _facts_text(vision_data)

        try:
            story_response = _call(
                self.transport,
                ollama_url,
                model.strip(),
                [
                    {"role": "system", "content": STORY_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "story_brief": story_brief.strip(),
                                "visual_facts": visual_facts,
                                "duration_seconds": int(duration_seconds),
                                "style": style.strip(),
                                "intimacy_level": intimacy_level,
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                    },
                ],
                int(timeout_seconds),
            )
            story_outline = _text_content(story_response)
        except Exception as exc:
            raise ValueError(f"Story generation failed with Ollama model '{model}': {exc}") from exc

        try:
            final_response = _call(
                self.transport,
                ollama_url,
                model.strip(),
                [
                    {"role": "system", "content": REF2VIDEO_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": _final_payload(
                            story_brief,
                            visual_facts,
                            story_outline,
                            reference_role,
                            style,
                            intimacy_level,
                            duration_seconds,
                            additional_instruction,
                        ),
                    },
                ],
                int(timeout_seconds),
            )
            english_prompt = post_process_h3_prompt(_text_content(final_response), "Ref2VA")
        except Exception as exc:
            raise ValueError(f"Ref2Video prompt generation failed with Ollama model '{model}': {exc}") from exc
        return story_outline, english_prompt


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3Ref2VideoAdultStoryOllama": MiniMaxH3Ref2VideoAdultStoryOllama,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3Ref2VideoAdultStoryOllama": "MiniMax H3 Ref2Video Adult Story (Ollama)",
}

