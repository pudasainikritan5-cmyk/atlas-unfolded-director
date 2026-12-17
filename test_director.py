import unittest
from unittest.mock import patch

from director import _detect_story_beats, _sample_camera_path, _spoken_stat, build_cue_plan


class StoryBeatTests(unittest.TestCase):
    def test_detects_narrative_turns_and_uses_aligned_times(self):
        sentences = [
            {"text": "A strange border splits this desert."},
            {"text": "In 1899, Britain drew a straight line."},
            {"text": "But both countries refuse to claim the land."},
            {"text": "Would you plant a flag here?"},
        ]
        words = [
            {"w": "A", "s": 0.0}, {"w": "strange", "s": 0.1},
            {"w": "border", "s": 0.2}, {"w": "splits", "s": 0.3},
            {"w": "this", "s": 0.4}, {"w": "desert.", "s": 0.5},
            {"w": "In", "s": 1.0}, {"w": "1899,", "s": 1.1},
            {"w": "Britain", "s": 1.2}, {"w": "drew", "s": 1.3},
            {"w": "a", "s": 1.4}, {"w": "straight", "s": 1.5},
            {"w": "line.", "s": 1.6}, {"w": "But", "s": 2.0},
            {"w": "both", "s": 2.1}, {"w": "countries", "s": 2.2},
            {"w": "refuse", "s": 2.3}, {"w": "to", "s": 2.4},
            {"w": "claim", "s": 2.5}, {"w": "the", "s": 2.6},
            {"w": "land.", "s": 2.7}, {"w": "Would", "s": 3.2},
            {"w": "you", "s": 3.3}, {"w": "plant", "s": 3.4},
            {"w": "a", "s": 3.5}, {"w": "flag", "s": 3.6},
            {"w": "here?", "s": 3.7},
        ]

        beats = _detect_story_beats(sentences, words, 5.0)

        self.assertEqual(
            [(beat["kind"], beat["t"]) for beat in beats],
            [("hook", 0.0), ("date", 1.0), ("question", 3.2)],
        )
        self.assertEqual(beats[-1]["title"], "YOUR TURN")

    def test_unmatched_sentence_uses_safe_proportional_timing(self):
        beats = _detect_story_beats(
            [{"text": "A hook."}, {"text": "However, this changes everything."}],
            [],
            8.0,
        )

        self.assertEqual(beats[1]["kind"], "contrast")
        self.assertEqual(beats[1]["t"], 4.0)

    def test_extracts_scale_from_spoken_number_words(self):
        self.assertEqual(_spoken_stat("Five billion people live in Asia."), ("5B", "PEOPLE"))
        self.assertEqual(_spoken_stat("The country covers 77% of the land."), ("77%", "KEY STAT"))
        self.assertIsNone(_spoken_stat("In 1899, the border moved."))

    def test_auto_camera_does_not_hold_for_more_than_2_5_seconds(self):
        duration = 33.22
        keyframes = _sample_camera_path(
            [[0.0, 33.75, 21.87, 0.72], [duration, 33.75, 21.87, 0.82]],
            duration,
        )
        self.assertLessEqual(max(b[0] - a[0] for a, b in zip(keyframes, keyframes[1:])), 1.25)

        max_hold = current_hold = 0.0
        previous = None
        for frame in range(round(duration * 30)):
            t = frame / 30.0
            index = next(i for i in range(len(keyframes) - 1) if t <= keyframes[i + 1][0])
            left, right = keyframes[index:index + 2]
            progress = max(0.0, min(1.0, (t - left[0]) / (right[0] - left[0])))
            progress = progress * progress * (3.0 - 2.0 * progress)
            current = tuple(
                left[axis] + (right[axis] - left[axis]) * progress
                for axis in (1, 2, 3)
            )
            if previous is not None:
                dx, dy = abs(current[0] - previous[0]), abs(current[1] - previous[1])
                dz = current[2] - previous[2]
                if dx < 0.05 and dy < 0.05 and abs(dz) < 0.0005:
                    current_hold += 1.0 / 30.0
                    max_hold = max(max_hold, current_hold)
                else:
                    current_hold = 0.0
            previous = current
        self.assertLessEqual(max_hold, 2.5)

    def test_cue_plan_focuses_named_places_and_adds_question_cta(self):
        sentences = [
            {"text": "This border hides a strange story."},
            {"text": "In 1899, Egypt changed the map."},
            {"text": "But Halaib stayed disputed."},
            {"text": "Would you visit Egypt?"},
        ]
        words = [
            {"w": "This", "s": 0.0}, {"w": "border", "s": 0.2},
            {"w": "hides", "s": 0.4}, {"w": "a", "s": 0.6},
            {"w": "strange", "s": 0.8}, {"w": "story.", "s": 1.0},
            {"w": "In", "s": 2.0}, {"w": "1899,", "s": 2.2},
            {"w": "Egypt", "s": 2.4}, {"w": "changed", "s": 2.6},
            {"w": "the", "s": 2.8}, {"w": "map.", "s": 3.0},
            {"w": "But", "s": 5.0}, {"w": "Halaib", "s": 5.2},
            {"w": "stayed", "s": 5.4}, {"w": "disputed.", "s": 5.6},
            {"w": "Would", "s": 8.0}, {"w": "you", "s": 8.2},
            {"w": "visit", "s": 8.4}, {"w": "Egypt?", "s": 8.6},
        ]
        cfg = {
            "id": "test",
            "sentences": sentences,
            "map": {"hook_ll": [32.0, 22.0], "z": 6, "tx0": 30, "ty0": 22},
            "countries": [{
                "name": "Egypt", "iso_a3": "EGY", "cue": "Egypt",
                "label_ll": [30.0, 26.0],
            }],
            "zones": [{
                "label": "Halaib", "cue": "Halaib",
                "label_ll": [35.5, 22.4],
            }],
        }

        with patch("director.EFFECTS_LOG_PATH", "/tmp/atlas-test-effects-log.json"):
            cues = build_cue_plan(cfg, words, 10.0)

        question = next(beat for beat in cues["beats"] if beat["kind"] == "question")
        dated = next(beat for beat in cues["beats"] if beat["kind"] == "date")
        self.assertEqual(question["t"], 8.0)
        self.assertEqual(cues["cta"]["t"], 8.0)
        self.assertTrue(cues["cta"]["auto"])
        self.assertEqual(dated["focus_ll"], [30.0, 26.0])
        self.assertTrue(any(kf[1:3] == [30.0, 26.0] for kf in cues["camera_kf"]))
        self.assertEqual(cues["years"][0]["year"], "1899")


if __name__ == "__main__":
    unittest.main()
