import unittest

from promptor_nodes import (
    MiniMaxH3PromptorOllama,
    MiniMaxH3VisionAnalyzerOllama,
    detect_task_type,
    parse_media_signature,
)


def promptor_kwargs(**overrides):
    values = {
        "ollama_url": "http://ollama",
        "model": "text-model",
        "timeout_seconds": 30,
        "temperature": 0.7,
        "max_tokens": 1024,
        "task_type": "Auto",
        "japanese_idea": "A woman opens a door and enters a room.",
        "vision_context": "",
        "duration_seconds": 5,
        "reference_roles": "Image1: identity.\nImage2: final frame.",
        "character_context": "",
        "location_context": "",
        "additional_instruction": "",
        "content_mode": "General",
        "shot_structure": "two shots",
        "camera_motion": "tracking",
        "bgm_enabled": False,
        "bgm_description": "",
        "sfx_enabled": False,
        "sfx_description": "",
        "dialogue_enabled": False,
        "dialogue_text": "",
        "voice_description": "",
    }
    values.update(overrides)
    return values


class PromptorRoutingTests(unittest.TestCase):
    def test_auto_detects_reference_modes_from_media_signature(self):
        self.assertEqual(detect_task_type("Auto", ""), "T2VA")
        self.assertEqual(detect_task_type("Auto", "[MEDIA_SIGNATURE: IMG1]"), "I2VA")
        self.assertEqual(detect_task_type("Auto", "[MEDIA_SIGNATURE: IMG1 IMG2]"), "FL2VA")
        self.assertEqual(detect_task_type("Auto", "[MEDIA_SIGNATURE: IMG1 IMG2 IMG3]"), "Ref2VA")
        self.assertEqual(detect_task_type("Auto", "[MEDIA_SIGNATURE: VID]"), "Ref2VA")
        self.assertEqual(detect_task_type("Auto", "[MEDIA_SIGNATURE: IMG1 VID]"), "Ref2VA")

    def test_media_signature_is_removed_before_prompting(self):
        images, has_video, report = parse_media_signature("[MEDIA_SIGNATURE: IMG1 IMG2 VID]\n\n[Image 1] facts")
        self.assertEqual(images, 2)
        self.assertTrue(has_video)
        self.assertEqual(report, "[Image 1] facts")


class VisionAnalyzerTests(unittest.TestCase):
    def test_analyzer_emits_signature_and_sends_ordered_media(self):
        calls = []

        def transport(url, model, messages, timeout):
            calls.append((url, model, messages, timeout))
            return {"message": {"content": "[Image 1] adult subject\n[Image 2] warm room"}}

        node = MiniMaxH3VisionAnalyzerOllama(
            transport=transport,
            image_encoder=lambda value: "encoded-" + value,
        )
        result = node.analyze(
            "http://ollama", "vision-model", 30, 0.2, 512,
            "Comprehensive", "Scene / Lighting", "Comprehensive", "Comprehensive",
            "Comprehensive", 4, "",
            image_ref_1="first", image_ref_2="second",
        )

        self.assertTrue(result[0].startswith("[MEDIA_SIGNATURE: IMG1 IMG2]"))
        self.assertEqual(calls[0][1], "vision-model")
        self.assertEqual(calls[0][2][1]["images"], ["encoded-first", "encoded-second"])
        self.assertIn("[Image 1]", calls[0][2][1]["content"])
        self.assertIn("[Image 2]", calls[0][2][1]["content"])

    def test_analyzer_returns_readable_error_without_media(self):
        node = MiniMaxH3VisionAnalyzerOllama()
        result = node.analyze(
            "http://ollama", "vision-model", 30, 0.2, 512,
            "Comprehensive", "Comprehensive", "Comprehensive", "Comprehensive",
            "Comprehensive", 4, "",
        )
        self.assertIn("[Vision Analyzer Error]", result[0])


class PromptorNodeTests(unittest.TestCase):
    def test_auto_fl2va_adds_exact_alignment_and_passes_analysis(self):
        calls = []

        def transport(url, model, messages, timeout):
            calls.append((url, model, messages, timeout))
            return {"message": {"content": "integrated_multimodal_description: [Shot 1] A continuous move.\n\noverall_soundscape: N/A\n\nnon_diegetic_music: N/A"}}

        node = MiniMaxH3PromptorOllama(transport=transport)
        result = node.generate(**promptor_kwargs(
            vision_context="[MEDIA_SIGNATURE: IMG1 IMG2]\n\n[Image 1] seated.\n[Image 2] standing.",
        ))

        self.assertTrue(result[0].startswith(
            "How the reference pictures align with the target video — Picture 1 "
            "(from Shot 1) aligns with the 0.00-second mark"
        ))
        self.assertIn("Picture 2 (from Shot 2) aligns with the 5.00-second mark", result[0])
        self.assertIn("integrated_multimodal_description:", result[0])
        self.assertIn("overall_soundscape: N/A", result[0])
        self.assertNotIn("Audio constraints:", result[0])
        self.assertIn("[Image 1] seated.", calls[0][2][1]["content"])
        self.assertIn("FL2VA", calls[0][2][0]["content"])

    def test_auto_ref2va_does_not_add_first_frame_alignment(self):
        def transport(url, model, messages, timeout):
            return {"message": {"content": "subject_definitions:\n<Subject 1> is the person from <Picture 1>.\n\nsummary:\n[reference generation] A portrait.\n\nretention_analysis:\n<Subject 1>: fully_preserved - identity.\n\ndetailed_description:\n[Shot 1] <Subject 1> turns.\n\noverall_soundscape:\nN/A\n\nnon_diegetic_music:\nN/A"}}

        node = MiniMaxH3PromptorOllama(transport=transport)
        result = node.generate(**promptor_kwargs(
            vision_context="[MEDIA_SIGNATURE: IMG1 IMG2 IMG3]\n\n[Image 1] face.",
        ))

        self.assertNotIn("For the target video, at 0.00 seconds", result[0])
        self.assertIn("subject_definitions:", result[0])
        self.assertIn("retention_analysis:", result[0])

    def test_blank_idea_is_inferred_from_vision_context(self):
        calls = []

        def transport(url, model, messages, timeout):
            calls.append(messages)
            return {"message": {"content": "integrated_multimodal_description: [Shot 1] A grounded action.\n\noverall_soundscape: N/A\n\nnon_diegetic_music: N/A"}}

        node = MiniMaxH3PromptorOllama(transport=transport)
        result = node.generate(**promptor_kwargs(
            japanese_idea="",
            vision_context="[MEDIA_SIGNATURE: IMG1]\n\n[Image 1] An adult subject turns toward a window.",
        ))
        self.assertIn("integrated_multimodal_description:", result[0])
        self.assertIn("infer one concise", calls[0][0]["content"].lower())

    def test_explicit_fl2va_reports_missing_second_frame(self):
        node = MiniMaxH3PromptorOllama(transport=lambda *args: {"message": {"content": "unused"}})
        result = node.generate(**promptor_kwargs(
            task_type="FL2VA",
            vision_context="[MEDIA_SIGNATURE: IMG1]\n\n[Image 1] face.",
        ))

        self.assertIn("[H3-Promptor Error]", result[0])
        self.assertIn("Image1 and Image2", result[0])


if __name__ == "__main__":
    unittest.main()
