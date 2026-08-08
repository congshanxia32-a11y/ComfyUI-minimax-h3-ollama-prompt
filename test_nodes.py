import base64
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import nodes

from nodes import (
    I2VA_REFERENCE_INSTRUCTION,
    MATURE_CONTENT_SYSTEM_PROMPT,
    MiniMaxH3PromptEnhancerOllama,
    build_event_anchor_payload,
    build_inferred_event_payload,
    build_final_system_prompt,
    build_user_payload,
    build_vision_payload,
    clean_model_text,
    extract_chat_content,
    image_tensor_to_base64_png,
    apply_audio_constraints,
    post_ollama_chat,
    extract_event_anchor,
    get_ollama_model_choices,
    parse_reference_roles,
    post_process_h3_prompt,
)


def make_generate_kwargs(
    japanese_idea="A woman walks.",
    model="prompt-model",
    content_mode="General",
    reference_roles="Image1: subject identity.\nImage2: background.",
):
    return {
        "ollama_url": "http://ollama",
        "model": model,
        "timeout_seconds": 30,
        "system_prompt": "Return one English video prompt only.",
        "japanese_idea": japanese_idea,
        "character_context": "",
        "location_context": "",
        "additional_instruction": "",
        "content_mode": content_mode,
        "reference_roles": reference_roles,
        "continuity_priority": "high",
        "subject_motion": "natural",
        "motion_intensity": 0.6,
        "bgm_enabled": False,
        "bgm_description": "",
        "sfx_enabled": False,
        "sfx_description": "",
        "dialogue_enabled": False,
        "dialogue_text": "",
        "voice_description": "",
        "audio_mix_instruction": "",
        "image_analysis_enabled": True,
        "vision_model": "vision-model",
        "image_analysis_instruction": "Describe visible facts.",
    }


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self):
        return self.body


class PromptHelpersTests(unittest.TestCase):
    def test_final_system_prompt_requires_official_i2va_three_fields(self):
        prompt = build_final_system_prompt("Custom instructions.", "General", has_image=True)

        self.assertIn(I2VA_REFERENCE_INSTRUCTION, prompt)
        self.assertIn("<Picture 1>", I2VA_REFERENCE_INSTRUCTION)
        self.assertIn("integrated_multimodal_description:", prompt)
        self.assertIn("overall_soundscape:", prompt)
        self.assertIn("non_diegetic_music:", prompt)
        self.assertIn("<d>[English]", prompt)
        self.assertIn("Push In", prompt)
        self.assertIn("Tracking Shot", prompt)

    def test_final_system_prompt_uses_t2va_without_image_prefix(self):
        prompt = build_final_system_prompt("Custom instructions.", "General", has_image=False)

        self.assertNotIn(I2VA_REFERENCE_INSTRUCTION, prompt)
        self.assertIn("T2VA", prompt)

    def test_final_system_prompt_builds_fl2va_alignment(self):
        prompt = build_final_system_prompt(
            "Custom instructions.",
            "General",
            has_image=True,
            generation_mode="FL2VA",
            reference_count=2,
            duration_seconds=10,
        )
        self.assertIn("FL2VA", prompt)
        self.assertIn("Picture 2 (from Shot 1) aligns with the 10.00-second mark", prompt)
        self.assertNotIn(I2VA_REFERENCE_INSTRUCTION, prompt)

    def test_final_system_prompt_builds_official_ref2va_sections(self):
        prompt = build_final_system_prompt(
            "Custom instructions.",
            "General",
            has_image=True,
            generation_mode="Ref2VA",
            reference_count=2,
        )
        self.assertIn("Ref2VA", prompt)
        self.assertIn("subject_definitions:", prompt)
        self.assertIn("retention_analysis:", prompt)
        self.assertIn("detailed_description:", prompt)
        self.assertNotIn(I2VA_REFERENCE_INSTRUCTION, prompt)

    def test_reference_roles_parse_image_lines(self):
        roles = parse_reference_roles("Image1: face and wardrobe.\nImage2: location.")
        self.assertEqual(roles["image1"], "face and wardrobe.")
        self.assertEqual(roles["image2"], "location.")

    def test_post_process_h3_prompt_limits_output(self):
        result = post_process_h3_prompt("```text\n" + ("A. " * 4000) + "\n```", "I2VA")
        self.assertLessEqual(len(result), 7000)
        self.assertNotIn("```", result)

    def test_user_payload_contains_idea_image_facts_and_enabled_controls(self):
        payload = build_user_payload(
            japanese_idea="A woman walks down a street and a man's dog trips.",
            image_description="A young woman stands in the foreground.",
            settings={
                "bgm_enabled": True,
                "sfx_enabled": True,
                "dialogue_enabled": True,
                "shot_structure": "single continuous shot",
            },
            dialogue_text="This is the community center speaking.",
        )
        self.assertIn("A woman walks down a street", payload)
        self.assertIn("A young woman stands", payload)
        self.assertIn("This is the community center speaking.", payload)
        self.assertIn("bgm_enabled", payload)

    def test_user_payload_makes_text_event_override_image_story_inference(self):
        payload = build_user_payload(
            japanese_idea="A woman walks and a dog owned by a man trips.",
            image_description="A man is visible in an indoor room.",
            settings={"bgm_enabled": False, "sfx_enabled": False, "dialogue_enabled": False},
            dialogue_text="",
        )
        self.assertIn("user idea controls who does what", payload.lower())
        self.assertIn("do not invent a new action from image facts", payload.lower())

    def test_user_payload_prioritizes_explicit_event_location(self):
        payload = build_user_payload(
            japanese_idea="A woman walks down a street.",
            image_description="The reference frame shows an indoor room.",
            settings={"bgm_enabled": False, "sfx_enabled": False, "dialogue_enabled": False},
            dialogue_text="",
            event_anchor="A woman walks down a street.",
        )
        self.assertIn("explicit location", payload.lower())
        self.assertIn("street", payload.lower())

    def test_disabled_audio_omits_disabled_content(self):
        payload = build_user_payload(
            japanese_idea="A woman walks.",
            image_description="",
            settings={
                "bgm_enabled": False,
                "sfx_enabled": False,
                "dialogue_enabled": False,
            },
            dialogue_text="secret dialogue",
        )
        self.assertIn('"bgm_enabled": false', payload.lower())
        self.assertIn('"sfx_enabled": false', payload.lower())
        self.assertNotIn("secret dialogue", payload)

    def test_vision_payload_requests_visible_facts(self):
        payload = build_vision_payload("Describe the reference frame.")
        self.assertIn("visible", payload.lower())
        self.assertIn("reference", payload.lower())
        self.assertIn("Describe the reference frame.", payload)

    def test_event_anchor_payload_requires_literal_action_translation(self):
        payload = build_event_anchor_payload(
            "女性が道を歩いている。近くで男性が飼っている犬がつまずく。"
        )
        self.assertIn("literal", payload.lower())
        self.assertIn("who does what", payload.lower())
        self.assertIn("女性が道を歩いている", payload)

    def test_extract_event_anchor_reads_structured_response(self):
        self.assertEqual(
            extract_event_anchor({
                "message": {"content": '{"core_event_english":"A woman walks."}'},
            }),
            "A woman walks.",
        )

    def test_inferred_event_payload_uses_vision_facts_when_idea_is_blank(self):
        payload = build_inferred_event_payload("A clearly adult subject turns toward a window.")
        self.assertIn("Infer the core event", payload)
        self.assertIn("clearly adult subject", payload)

    def test_extract_event_anchor_accepts_plain_english_response(self):
        self.assertEqual(
            extract_event_anchor({"message": {"content": "A woman walks."}}),
            "A woman walks.",
        )

    def test_clean_model_text_removes_only_wrappers(self):
        self.assertEqual(
            clean_model_text("```text\nA detailed prompt.\n```") ,
            "A detailed prompt.",
        )

    def test_disabled_audio_constraints_are_explicit_in_final_prompt(self):
        prompt = apply_audio_constraints(
            "A cinematic product shot.",
            bgm_enabled=False,
            sfx_enabled=True,
            dialogue_enabled=False,
        )
        self.assertIn("No background music.", prompt)
        self.assertIn("No dialogue.", prompt)
        self.assertNotIn("No sound effects.", prompt)
        self.assertEqual(
            clean_model_text("Final prompt: A detailed prompt."),
            "A detailed prompt.",
        )

    def test_extract_chat_content_rejects_empty_response(self):
        with self.assertRaises(ValueError):
            extract_chat_content({"message": {"content": ""}})


class TransportTests(unittest.TestCase):
    def test_get_ollama_model_choices_reads_local_models(self):
        def fake_urlopen(request, timeout):
            self.assertEqual(request.full_url, "http://ollama/api/tags")
            return FakeResponse(b'{"models":[{"name":"local-text"},{"name":"local-vision"}]}')

        with patch("urllib.request.urlopen", fake_urlopen):
            choices = get_ollama_model_choices("http://ollama")

        self.assertIn("local-text", choices)
        self.assertIn("local-vision", choices)
        self.assertIn("qwen3:32b", choices)
        self.assertIn("huihui_ai/Qwen3.6-abliterated:35b-a3b", choices)

    def test_input_types_use_model_dropdowns_and_remove_obsolete_fields(self):
        with patch("nodes.get_ollama_model_choices", return_value=["qwen3:32b", "vision-model"]):
            required = MiniMaxH3PromptEnhancerOllama.INPUT_TYPES()["required"]

        self.assertIsInstance(required["model"][0], list)
        self.assertIsInstance(required["vision_model"][0], list)
        self.assertIn("content_mode", required)
        self.assertIn("reference_roles", required)
        for name in ("generation_mode", "duration_seconds", "shot_structure", "camera_motion", "camera_detail"):
            self.assertNotIn(name, required)
        optional = MiniMaxH3PromptEnhancerOllama.INPUT_TYPES()["optional"]
        self.assertEqual(
            list(optional), [f"ref_image_{index}" for index in range(9)]
        )
        self.assertNotIn("image", optional)
        self.assertNotIn("reference_image_1", optional)
        self.assertNotIn("aspect_ratio", required)
        self.assertNotIn("fps", required)

    def test_input_types_include_japanese_ui_descriptions(self):
        with patch("nodes.get_ollama_model_choices", return_value=["qwen3:32b", "vision-model"]):
            schema = MiniMaxH3PromptEnhancerOllama.INPUT_TYPES()
        required = schema["required"]

        self.assertIn("Ollama", required["ollama_url"][1]["tooltip"])
        self.assertIn("動画アイデア", required["japanese_idea"][1]["tooltip"])
        self.assertIn("英語", required["system_prompt"][1]["tooltip"])
        self.assertIn("成人向け", required["content_mode"][1]["tooltip"])
        self.assertEqual(MiniMaxH3PromptEnhancerOllama.CATEGORY, "MiniMax H3/プロンプト作成")
        self.assertIn("日本語", MiniMaxH3PromptEnhancerOllama.DESCRIPTION)

    def test_mature_mode_constant_has_adult_non_graphic_boundaries(self):
        self.assertIn("18+", MATURE_CONTENT_SYSTEM_PROMPT)
        self.assertIn("adult", MATURE_CONTENT_SYSTEM_PROMPT.lower())
        self.assertIn("non-graphic", MATURE_CONTENT_SYSTEM_PROMPT.lower())

    def test_japanese_ui_keeps_internal_widget_names(self):
        script = (Path(__file__).parent / "web" / "minimax_h3_ollama_japanese.js").read_text(encoding="utf-8")
        self.assertNotIn("widget.name = label", script)
        self.assertIn("widget.label = label", script)

    def test_post_ollama_chat_sends_non_streaming_json(self):
        captured = {}

        def fake_urlopen(request, timeout):
            captured["json"] = json.loads(request.data.decode("utf-8"))
            captured["timeout"] = timeout
            return FakeResponse(b'{"message":{"content":"ok"}}')

        with patch("urllib.request.urlopen", fake_urlopen):
            response = post_ollama_chat(
                "http://ollama", "vision-model",
                [{"role": "user", "content": "x"}], 30,
            )

        self.assertEqual(response["message"]["content"], "ok")
        self.assertFalse(captured["json"]["stream"])
        self.assertFalse(captured["json"]["think"])
        self.assertEqual(captured["timeout"], 30)

    def test_image_tensor_to_base64_png_encodes_first_batch_image(self):
        image = torch.zeros((2, 8, 8, 3), dtype=torch.float32)
        encoded = image_tensor_to_base64_png(image)
        self.assertTrue(base64.b64decode(encoded).startswith(b"\x89PNG"))


class NodeFlowTests(unittest.TestCase):
    def setUp(self):
        self.fake_calls = []

        def transport(url, model, messages, timeout_seconds, format_value=None):
            self.fake_calls.append({
                "url": url,
                "model": model,
                "messages": messages,
                "timeout_seconds": timeout_seconds,
                "format_value": format_value,
            })
            if model == "vision-model":
                return {"message": {"content": '{"visible_facts":"image facts"}'}}
            if len(self.fake_calls) == 1:
                return {"message": {"content": "A woman walks and a dog trips."}}
            return {"message": {"content": "English prompt"}}

        self.transport = transport
        self.node = MiniMaxH3PromptEnhancerOllama(
            transport=self.transport,
            image_encoder=lambda image: "encoded-image",
        )

    def test_generate_without_image_makes_one_final_call(self):
        result = self.node.generate(
            **make_generate_kwargs(japanese_idea="A woman walks.", model="prompt-model"),
        )
        self.assertEqual(len(result), 1)
        self.assertIn("English prompt", result[0])
        self.assertNotIn("Audio constraints:", result[0])
        self.assertEqual(len(self.fake_calls), 2)
        self.assertIsNone(self.fake_calls[0]["format_value"])
        self.assertEqual(self.fake_calls[1]["model"], "prompt-model")
        self.assertIn("A woman walks", self.fake_calls[1]["messages"][1]["content"])

    def test_generate_with_image_makes_vision_then_final_call(self):
        result = self.node.generate(
            **make_generate_kwargs(japanese_idea="A woman walks.", model="prompt-model"),
            ref_image_0=torch.zeros((1, 8, 8, 3), dtype=torch.float32),
        )
        self.assertEqual(len(result), 1)
        self.assertIn("English prompt", result[0])
        self.assertTrue(result[0].startswith(I2VA_REFERENCE_INSTRUCTION + "\n\n"))
        self.assertEqual(len(self.fake_calls), 3)
        self.assertIn("image facts", self.fake_calls[2]["messages"][1]["content"])
        self.assertIn("A woman walks", self.fake_calls[2]["messages"][1]["content"])

    def test_generate_with_image_infers_blank_idea_from_vision(self):
        result = self.node.generate(
            **make_generate_kwargs(japanese_idea="", model="prompt-model"),
            ref_image_0=torch.zeros((1, 8, 8, 3), dtype=torch.float32),
        )
        self.assertEqual(len(result), 1)
        self.assertIn("English prompt", result[0])
        self.assertEqual(len(self.fake_calls), 3)
        self.assertIn("Infer the core event", self.fake_calls[1]["messages"][1]["content"])

    def test_generate_automatically_uses_ref2va_for_multiple_references(self):
        result = self.node.generate(
            **make_generate_kwargs(
                japanese_idea="A woman sits down.",
            ),
            ref_image_0=torch.zeros((1, 8, 8, 3), dtype=torch.float32),
            ref_image_1=torch.ones((1, 8, 8, 3), dtype=torch.float32),
        )
        self.assertNotIn(I2VA_REFERENCE_INSTRUCTION, result[0])
        self.assertIn("subject_definitions:", self.fake_calls[-1]["messages"][0]["content"])
        self.assertIn("Ref2VA", self.fake_calls[-1]["messages"][1]["content"])
        self.assertEqual(len(self.fake_calls), 4)

    def test_generate_ref2va_analyzes_role_bounded_references(self):
        result = self.node.generate(
            **make_generate_kwargs(
                japanese_idea="A woman opens a door.",
                reference_roles="Image1: subject identity.\nImage2: door and location.",
            ),
            ref_image_0=torch.zeros((1, 8, 8, 3), dtype=torch.float32),
            ref_image_1=torch.ones((1, 8, 8, 3), dtype=torch.float32),
        )
        self.assertNotIn(I2VA_REFERENCE_INSTRUCTION, result[0])
        final_system = self.fake_calls[-1]["messages"][0]["content"]
        final_payload = self.fake_calls[-1]["messages"][1]["content"]
        self.assertIn("subject_definitions:", final_system)
        self.assertIn("retention_analysis:", final_system)
        self.assertIn("Image1", final_payload)
        self.assertIn("subject identity", final_payload)
        self.assertEqual(len(self.fake_calls), 4)

    def test_generate_rejects_blank_idea_and_model(self):
        with self.assertRaises(ValueError):
            self.node.generate(
                **make_generate_kwargs(japanese_idea="", model="prompt-model"),
            )
        with self.assertRaises(ValueError):
            self.node.generate(
                **make_generate_kwargs(japanese_idea="A woman walks.", model=""),
            )

    def test_generate_mature_mode_appends_guardrails_and_omits_removed_controls(self):
        result = self.node.generate(
            **make_generate_kwargs(
                japanese_idea="An adult model poses in a dark editorial studio.",
                model="prompt-model",
                content_mode="Mature / Non-Graphic",
            ),
        )
        self.assertEqual(len(result), 1)
        self.assertIn("English prompt", result[0])
        final_system = self.fake_calls[-1]["messages"][0]["content"]
        final_payload = self.fake_calls[-1]["messages"][1]["content"]
        self.assertIn("18+", final_system)
        self.assertIn("non-graphic", final_system.lower())
        self.assertIn("integrated_multimodal_description:", final_system)
        self.assertNotIn("duration_seconds", final_payload)
        self.assertNotIn("aspect_ratio", final_payload)
        self.assertNotIn("fps", final_payload)


if __name__ == "__main__":
    unittest.main()
