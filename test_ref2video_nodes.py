import unittest

from ref2video_nodes import MiniMaxH3Ref2VideoAdultStoryOllama


class Ref2VideoNodeTests(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def transport(url, model, messages, timeout, format_value=None):
            self.calls.append((url, model, messages, timeout, format_value))
            system = messages[0]["content"]
            if "strict visual-reference analyst" in system:
                return {"message": {"content": (
                    '{"visible_facts":"one clearly adult subject in a dark studio",'
                    '"adult_status":"clearly_adult","uncertain_facts":"hidden details"}'
                )}}
            if "continuity editor preparing" in system:
                return {"message": {"content": (
                    "OPENING: The adult subject holds a steady gaze.\n"
                    "DEVELOPMENT: The mood becomes intimate.\n"
                    "ENDING: The scene fades to black."
                )}}
            return {"message": {"content": (
                "subject_definitions:\n<Subject 1> is the adult from <Picture 1>.\n\n"
                "summary:\nA tasteful cinematic encounter.\n\n"
                "retention_analysis:\n<Subject 1>: fully_preserved - identity and wardrobe.\n\n"
                "detailed_description:\n[Shot 1] <Subject 1> turns toward camera.\n\n"
                "overall_soundscape:\nQuiet room tone.\n\n"
                "non_diegetic_music:\nSoft atmospheric score."
            )}}

        self.node = MiniMaxH3Ref2VideoAdultStoryOllama(
            transport=transport,
            image_encoder=lambda image: "encoded-image",
        )

    def test_one_image_runs_vision_story_and_ref2video(self):
        story, prompt = self.node.generate(
            image=object(),
            ollama_url="http://ollama",
            model="text-model",
            vision_model="vision-model",
            timeout_seconds=30,
            story_brief="成人同士の合意のある、緊張感のある出会い。",
            reference_role="subject identity and lighting",
            style="cinematic noir",
            intimacy_level="fade-to-black",
            duration_seconds=6,
            adult_consent_confirmed=True,
            additional_instruction="No additional characters.",
        )
        self.assertIn("OPENING:", story)
        self.assertIn("subject_definitions:", prompt)
        self.assertIn("non_diegetic_music:", prompt)
        self.assertIn("<Picture 1>", self.calls[0][2][1]["content"])
        self.assertEqual(self.calls[0][2][1]["images"], ["encoded-image"])
        self.assertIn("Ref2Video", self.calls[-1][2][1]["content"])
        self.assertEqual(len(self.calls), 3)

    def test_empty_brief_is_inferred_from_visual_facts(self):
        story, prompt = self.node.generate(
            object(), "http://ollama", "text-model", "vision-model", 30,
            "", "subject identity", "cinematic", "sensual", 6, True, "",
        )
        self.assertIn("OPENING:", story)
        self.assertIn("subject_definitions:", prompt)
        self.assertIn("EMPTY: infer one concise story event", self.calls[1][2][1]["content"])

    def test_requires_explicit_adult_consent_confirmation(self):
        with self.assertRaisesRegex(ValueError, "adult_consent_confirmed"):
            self.node.generate(
                object(), "http://ollama", "text-model", "vision-model", 30,
                "adult story", "subject", "cinematic", "sensual", 6, False, "",
            )

    def test_allows_ambiguous_age_when_user_confirms_adult(self):
        calls = []

        def ambiguous(*args, **kwargs):
            calls.append(args)
            if len(calls) == 1:
                return {"message": {"content": (
                    '{"visible_facts":"person","adult_status":"ambiguous",'
                    '"uncertain_facts":"age"}'
                )}}
            if len(calls) == 2:
                return {"message": {"content": "OPENING: A grounded adult scene.\nDEVELOPMENT: The mood shifts.\nENDING: Fade to black."}}
            return {"message": {"content": "subject_definitions:\n<Subject 1> is from <Picture 1>.\n\nsummary:\nA scene.\n\nretention_analysis:\n<Subject 1>: fully_preserved.\n\ndetailed_description:\n[Shot 1] A turn.\n\noverall_soundscape:\nN/A\n\nnon_diegetic_music:\nN/A"}}

        node = MiniMaxH3Ref2VideoAdultStoryOllama(
            transport=ambiguous,
            image_encoder=lambda image: "encoded-image",
        )
        story, prompt = node.generate(
            object(), "http://ollama", "text-model", "vision-model", 30,
            "adult story", "subject", "cinematic", "sensual", 6, True, "",
        )
        self.assertIn("OPENING:", story)
        self.assertIn("subject_definitions:", prompt)

    def test_rejects_explicit_youthful_vision_status(self):
        def youthful(*args, **kwargs):
            return {"message": {"content": (
                '{"visible_facts":"person","adult_status":"minor_or_youthful_appearing",'
                '"uncertain_facts":"age"}'
            )}}

        node = MiniMaxH3Ref2VideoAdultStoryOllama(
            transport=youthful,
            image_encoder=lambda image: "encoded-image",
        )
        with self.assertRaisesRegex(ValueError, "minor or youthful"):
            node.generate(
                object(), "http://ollama", "text-model", "vision-model", 30,
                "adult story", "subject", "cinematic", "sensual", 6, True, "",
            )


if __name__ == "__main__":
    unittest.main()
