"""Offline unit tests for `ytsift.engine` (zero network requests)."""
from __future__ import annotations

import os
import tempfile
import unittest

from ytsift import engine


class YtSiftEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmp.name, "test_transcripts.db")
        engine.init_db(self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_fts5_query_sanitization_and_stopwords(self) -> None:
        q = engine.build_fts5_or_query("What's an 8086-interrupt?")
        self.assertEqual(q, '"8086" OR "interrupt"')
        # Only-stopword query still falls back gracefully instead of crashing
        self.assertTrue(engine.build_fts5_or_query("what is this?"))

    def test_full_video_indexing_stemming_and_lang_prefix(self) -> None:
        # Place the relevant explanation deep in the video (~240s) beyond a 180s intro cap
        snippets = [
            {
                "text": "the 8086 microprocessor handles interrupts using an interrupt vector table"
                if i in (60, 61)
                else f"introductory filler line {i}",
                "start": float(i * 4),
                "duration": 4.0,
            }
            for i in range(100)
        ]
        video = {"id": "vid_en", "title": "8086 Interrupts Lecture", "views": 50000, "upload_date": 1730000000}
        engine.save_cached_transcript(video, snippets, lang="en-US", db_path=self.db_path)
        engine.index_transcript_chunks("vid_en", snippets, lang="en-US", db_path=self.db_path)

        # `lang="en"` prefix matches `en-US`, and Porter stemmer matches singular `interrupt` -> `interrupts`
        hits_en = engine.search_transcript_chunks("what's an 8086-interrupt?", db_path=self.db_path, lang="en")
        self.assertGreaterEqual(len(hits_en), 1)
        self.assertGreater(hits_en[0]["start_sec"], 180.0)

        # `lang="hi"` excludes `en-US`
        hits_hi = engine.search_transcript_chunks("8086 interrupt", db_path=self.db_path, lang="hi")
        self.assertEqual(hits_hi, [])

    def test_context_window_respects_budget_and_full_mode(self) -> None:
        snippets = [{"text": f"line {i}", "start": float(i * 10), "duration": 10.0} for i in range(40)]
        engine.save_cached_transcript(
            {"id": "vid_ctx", "title": "Ctx", "views": 1000, "upload_date": 1730000000},
            snippets,
            lang="en",
            db_path=self.db_path,
        )
        win = engine.get_context_window("vid_ctx", center_sec=200.0, window_sec=60.0, db_path=self.db_path)
        starts = [s["start"] for s in win]
        self.assertTrue(all(170.0 <= t <= 230.0 for t in starts))

        full = engine.get_context_window("vid_ctx", center_sec=200.0, window_sec=None, db_path=self.db_path)
        self.assertEqual(len(full), 40)

    def test_traction_score_penalizes_low_view_new_uploads(self) -> None:
        now_ts = 1_766_000_000.0
        candidates = [
            # Brand-new upload (1 day old) with only 20 views and slightly higher raw BM25
            {
                "video_id": "slop_20",
                "title": "Keyword Stuffed Tutorial",
                "views": 20,
                "timestamp": int(now_ts - 86400),
                "bm25_score": 14.0,
                "start_sec": 0.0,
                "end_sec": 30.0,
            },
            # Proven tutorial (120 days old) with 25,000 views and strong BM25
            {
                "video_id": "proven_25k",
                "title": "Solid Engineering Lecture",
                "views": 25000,
                "timestamp": int(now_ts - 120 * 86400),
                "bm25_score": 12.5,
                "start_sec": 240.0,
                "end_sec": 280.0,
            },
        ]
        ranked = engine.score_blend_results(candidates, now_ts=now_ts)
        self.assertEqual(ranked[0]["video_id"], "proven_25k")
        self.assertGreater(ranked[0]["blend_score"], ranked[1]["blend_score"])

    def test_distinct_moments_and_metadata_fallback(self) -> None:
        chunks = [
            {"video_id": "v1", "start_sec": 100.0, "bm25_score": 10.0},
            {"video_id": "v1", "start_sec": 120.0, "bm25_score": 9.5},  # within 90s gap -> skipped
            {"video_id": "v1", "start_sec": 300.0, "bm25_score": 9.0},  # >90s away -> kept
        ]
        moments = engine.select_distinct_moments(chunks, max_per_video=2, min_gap_sec=90.0)
        self.assertEqual([m["start_sec"] for m in moments], [100.0, 300.0])

        blocked = [
            {
                "id": "b1",
                "title": "COA | CISC vs RISC | Bharat Acharya Education",
                "description": "RISC vs CISC instruction set architecture",
                "channel": "Bharat Acharya Education",
                "views": 120000,
                "upload_date": 1700000000,
            },
            {
                "id": "b2",
                "title": "RISC vs CISC quick clip",
                "description": "risc cisc",
                "channel": "NewUpload",
                "views": 15,
                "upload_date": 1760000000,
            },
        ]
        fb = engine._rank_metadata_fallback("risc vs cisc architecture", blocked)
        self.assertEqual(fb[0]["video_id"], "b1")
        self.assertEqual(fb[0]["match_source"], "metadata_fallback")
        self.assertGreater(fb[0]["bm25_score"], 0.0)

    def test_non_english_spoken_filter(self) -> None:
        self.assertTrue(engine._looks_non_english_spoken("JavaScript Tutorial in Hindi #3"))
        self.assertTrue(engine._looks_non_english_spoken("Var Let Const | Hindi / Urdu"))
        self.assertTrue(engine._looks_non_english_spoken("सीखें JavaScript"))
        self.assertTrue(engine._looks_non_english_spoken("Learn Async", "Full tutorial explained in Hindi for beginners"))
        self.assertFalse(engine._looks_non_english_spoken("JavaScript Tutorial for Beginners", "Learn var, let, and const"))

    def test_fallback_promo_stripping_and_chapters(self) -> None:
        raw_desc = "\n".join([
            "83% OFF - LIMITED TIME ONLY! https://example.com/sale",
            "Follow me on Instagram: @someone",
            "Subscribe to the channel for more tutorials!",
            "00:00 Intro",
            "01:32 Block Scope with let and const",
            "05:10 Hoisting explained clearly",
            "This lesson explains JavaScript scoping and temporal dead zone.",
        ])
        ch = engine._find_best_chapter(raw_desc, ["block", "scope", "const"])
        self.assertEqual(ch, (92, "Block Scope with let and const"))

        cleaned = engine._clean_description_excerpt(raw_desc)
        self.assertNotIn("83% OFF", cleaned)
        self.assertNotIn("Instagram", cleaned)
        self.assertNotIn("Subscribe", cleaned)
        self.assertIn("temporal dead zone", cleaned)

        # Single-row pool where BM25 IDF would normally return 0.0
        fb = engine._rank_metadata_fallback(
            "javascript block scope const",
            [{"id": "c1", "title": "JavaScript Block Scope", "description": raw_desc, "channel": "Dev", "views": 90000, "upload_date": 1730000000}],
        )
        self.assertGreater(fb[0]["bm25_score"], 0.0)
        self.assertEqual(int(fb[0]["start_sec"]), 92)

    def test_webvtt_parser_for_invidious_caption_fallback(self) -> None:
        from ytsift.fetch import _parse_webvtt

        sample_vtt = "\n".join([
            "WEBVTT",
            "",
            "00:00:01.000 --> 00:00:04.500",
            "Hello <c>world</c>",
            "",
            "00:00:04.500 --> 00:00:06.000",
            "Hello world",
            "",
            "00:01:02.250 --> 00:01:05.000",
            "Second cue",
        ])
        parsed = _parse_webvtt(sample_vtt)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["text"], "Hello world")
        self.assertAlmostEqual(parsed[0]["start"], 1.0)
        self.assertAlmostEqual(parsed[1]["start"], 62.25)


if __name__ == "__main__":
    unittest.main()
