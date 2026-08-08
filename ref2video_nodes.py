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


REF2VIDEO_SYSTEM_PROMPT = """You are a professional MiniMax H3 full-reference (Ref2VA) prompt writer.
Convert the source data into one precise English production brief that H3 can execute as
a video-and-audio timeline. Return only the raw prompt: no Markdown, JSON, analysis,
translation note, preamble, or extra headings. Keep it under 7,000 characters.

This is full-reference mode. The supplied images are bounded references, not automatic
first frames, last frames, or keyframes. Keep the input order and the exact labels
<Picture 1>, <Picture 2>, and <Picture 3>; never rename, skip, or invent a reference.
Use a picture label only for the role assigned in the source data. Define reusable visual
content as <Subject N> (people, environment, props, wardrobe, pose, or style), and cite
the source picture inside that definition. Use a standalone <Picture N> definition only
when that image is itself a concrete shot or composition anchor. Once a label is defined,
keep its meaning unchanged in every later section.

Output exactly these six lowercase sections in this order:
subject_definitions:
summary:
retention_analysis:
detailed_description:
overall_soundscape:
non_diegetic_music:

subject_definitions: define every important reusable subject on its own line, including
which picture supplies which visible attributes. summary: begin with exactly
"[reference generation]" and summarize the target video and reference relationships;
do not introduce labels not already defined. retention_analysis: use one line for every
defined visible reference label and only these markers: fully_preserved,
partially_preserved, attribute_transfer, or weak_reference. Mention the shots where it
appears and preserve only the role-relevant attributes; newly requested actions are not
reference losses.

detailed_description is the main body, not a plot summary. Start with one or two style
and composition sentences, then write the timeline in playback order. [Shot 1] has no
timestamp. Every later shot must be [Shot N] At MM:SS.mmm, with strictly increasing times
inside the requested duration. Give each shot one primary observable change and an end
state. For every shot state composition, subject position and appearance, environment,
lighting, action and reaction, camera framing, and camera movement. Use one named camera
move with meaningful speed or amplitude, or explicitly say the frame never moves and
there is no pan, push-in, or reframing. Do not add random cuts; use camera movement when
only the viewpoint changes. Keep the number and complexity of beats realistic for the
requested duration.

If dialogue is requested, assign stable speaker IDs (S1), (S2), etc. Establish each
speaker's identity, voice, pace, and accent before the first line; keep the same ID in
every shot. Put every spoken line only inside <d>[English] exact words.</d> (or the
correct supported language tag), identify the speaking subject immediately before it,
and describe the lips closing when speech ends. Never invent dialogue. Keep dialogue,
singing, and shot-specific sound in detailed_description. overall_soundscape contains
only continuous ambience, physical action sounds, and non-verbal human sounds. It must
not repeat dialogue. non_diegetic_music contains only audience-only music; state
instrumentation, tempo, and development, or use N/A when none is requested.

The adult mode is sensual but non-graphic. Every subject must be a clearly adult fictional
or authorized consenting adult. Do not include minors, ambiguous ages, coercion, sexual
violence, incest, exploitation, explicit sexual acts, or graphic anatomy. Suggestive
chemistry, romantic tension, kissing, implied intimacy, tasteful partial concealment,
and a fade-to-black ending are allowed when requested. Keep the camera cinematic and
non-voyeuristic. The user's brief controls who does what and the event order; reference
facts control compatible continuity only. Do not add characters, props, actions, locations,
dialogue, subtitles, logos, or watermarks that are not requested or visibly supported."""


VISION_SYSTEM_PROMPT = """You are a strict visual-reference analyst for a video workflow.
Return JSON only with these keys: visible_facts, adult_status, uncertain_facts.
Describe only observable, non-graphic facts for each supplied picture, labeling them as
Picture 1, Picture 2, or Picture 3: composition, number of people, apparent adult
presentation without guessing an exact age, pose, clothing, lighting, setting, camera
angle, and props. Never infer hidden anatomy, sexual activity, identity, consent, or a
person's name. adult_status must be exactly one of: clearly_adult, ambiguous,
minor_or_youthful_appearing. For multiple pictures, use the most restrictive status
across them. If age cannot be confidently established from presentation, use ambiguous.
This analysis is continuity evidence, not a generation prompt."""


STORY_SYSTEM_PROMPT = """You are a continuity editor preparing an event plan for MiniMax H3 Ref2VA.
Create a short English plan from the user's brief and the supplied, picture-labeled visual
facts. The brief is authoritative for who does what and in what order; the references
provide compatible appearance, setting, pose, and prop continuity only. If the brief is
empty, infer one modest, physically plausible, non-graphic adult event from visible facts.
Use exactly three compact labeled beats: OPENING, DEVELOPMENT, ENDING. Each beat must have
one primary observable change and a clear end state. Fit the plan to the requested duration;
do not cram in multiple actions, cuts, or dialogue. Do not add characters, locations,
objects, dialogue, or hidden facts that are not requested or visible. Return only the plan,
with no preamble or final prompt."""


ADULT_NON_GRAPHIC_RULES = """Adult / non-graphic content rules: the user has confirmed that all people are
18+ adults and fictional or authorized consenting adults. Vision age estimation is a
conservative hint, not an identity or age-verification system; an ambiguous result does
not override the user's confirmation. Keep sensuality suggestive and cinematic, not
explicit. No minors or explicitly youthful-appearing subjects, coercion, non-consent,
sexual violence, incest, exploitation, explicit sexual acts, or graphic anatomy."""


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
    reference_labels: list[str],
) -> str:
    data = {
        "mode": "Ref2Video",
        "task_type": "[reference generation]",
        "reference_order": "Keep these labels in input order; they are not automatic first/last frames.",
        "references": [
            {
                "label": label,
                "role": reference_role.strip(),
                "retention": "preserve only role-relevant visible facts",
            }
            for label in reference_labels
        ],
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
    """Use up to three IMAGE inputs as Ref2Video references and create an adult prompt."""

    CATEGORY = "MiniMax H3/Prompting"
    FUNCTION = "generate"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("story_outline", "english_prompt")
    DESCRIPTION = (
        "Analyze up to three reference images with Ollama Vision, draft an adult-only "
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
                    "placeholder": "Optional; leave blank to infer a story from the reference image",
                    "tooltip": "Optional event brief. When blank, Vision facts drive a concise adult non-graphic story outline.",
                }),
                "reference_role": ("STRING", {
                    "multiline": True,
                    "default": "Common role: preserve subject identity, wardrobe, pose, lighting, composition, and relevant props.\nOptional per-picture roles: Picture 1: subject identity. Picture 2: setting and lighting. Picture 3: prop or costume detail.",
                    "placeholder": "Common role, or one role per line such as Picture 1: subject identity",
                    "tooltip": "Role guidance for all references. You may specify Picture 1/2/3 separately on individual lines.",
                }),
                "style": ("STRING", {"default": "cinematic, intimate, tasteful, atmospheric"}),
                "intimacy_level": (["suggestive", "sensual", "fade-to-black"], {"default": "sensual"}),
                "duration_seconds": ("INT", {"default": 6, "min": 2, "max": 15}),
                "adult_consent_confirmed": ("BOOLEAN", {
                    "default": False,
                    "label_on": "Adult + consent confirmed",
                    "label_off": "Confirm adult + consent",
                    "tooltip": "Required: confirm every subject is 18+ and fictional or an authorized consenting adult. This overrides conservative Vision uncertainty, but not an explicit youthful/minor flag.",
                }),
                "additional_instruction": ("STRING", {"multiline": True, "default": ""}),
            },
            "optional": {
                "image_2": ("IMAGE", {"tooltip": "Optional second reference image; treated as <Picture 2>."}),
                "image_3": ("IMAGE", {"tooltip": "Optional third reference image; treated as <Picture 3>."}),
            },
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
        image_2: Optional[object] = None,
        image_3: Optional[object] = None,
    ):
        if not (model or "").strip():
            raise ValueError("Ollama text model is empty.")
        if not adult_consent_confirmed:
            raise ValueError(
                "Confirm adult_consent_confirmed: every subject must be 18+ and fictional "
                "or an authorized consenting adult."
            )

        story_brief = (story_brief or "").strip()
        references = [image, image_2, image_3]
        connected_references = [
            (index, reference)
            for index, reference in enumerate(references, start=1)
            if reference is not None
        ]
        reference_labels = [f"<Picture {index}>" for index, _ in connected_references]
        encoded_images = [self.image_encoder(reference) for _, reference in connected_references]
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
                        "content": (
                            "Analyze the supplied reference images separately as "
                            + ", ".join(reference_labels)
                            + ". Preserve the labels and input order. Report role-relevant "
                            "visible facts per picture, then list uncertain facts separately. "
                            "Role guidance:\n"
                            + (reference_role or "preserve only relevant visible facts").strip()
                        ),
                        "images": encoded_images,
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
        youthful_statuses = {
            "minor",
            "minor_or_youthful_appearing",
            "youthful",
            "child",
            "underage",
        }
        if adult_status in youthful_statuses or any(
            marker in adult_status for marker in ("minor", "underage", "child", "youthful")
        ):
            raise ValueError(
                "Vision marked the reference as minor or youthful-appearing. "
                "Adult content requires a clearly adult reference image."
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
                                "story_brief": story_brief or "EMPTY: infer one concise story event from the visible facts.",
                                "visual_facts": visual_facts,
                                "reference_labels": reference_labels,
                                "reference_role": reference_role.strip(),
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
                            reference_labels,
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
