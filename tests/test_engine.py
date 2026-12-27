"""Offline unit tests for `ytsift` (zero network requests)."""
from __future__ import annotations

import os
import tempfile
from types import SimpleNamespace
import unittest

from ytsift import engine
from ytsift.fetch import _parse_webvtt, select_transcript_track
from ytsift.rank import is_spoken_english_text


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
        self.assertTrue(engine.build_fts5_or_query("what is this?"))

    def test_full_video_indexing_stemming_and_exact_en_lang(self) -> None:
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
        # Native/manual English normalized to `en` matches default search
        video = {"id": "vid_en", "title": "8086 Interrupts Lecture", "views": 50000, "upload_date": 1730000000}
        engine.save_cached_transcript(video, snippets, lang="en", db_path=self.db_path)
        engine.index_transcript_chunks("vid_en", snippets, lang="en", db_path=self.db_path)

        # Cached regional auto-dub (`en-US` over Hindi audio) must NOT leak into strict `en` search
        dub = {"id": "vid_dub", "title": "8086 Interrupts", "views": 90000, "upload_date": 1730000000}
        engine.save_cached_transcript(dub, snippets, lang="en-US", db_path=self.db_path)
        engine.index_transcript_chunks("vid_dub", snippets, lang="en-US", db_path=self.db_path)

        hits_en = engine.search_transcript_chunks("what's an 8086-interrupt?", db_path=self.db_path, lang="en")
        self.assertEqual({h["video_id"] for h in hits_en}, {"vid_en"})
        self.assertGreater(hits_en[0]["start_sec"], 180.0)

        # `--all-langs` (`lang=None`) returns both
        hits_all = engine.search_transcript_chunks("8086 interrupt", db_path=self.db_path, lang=None)
        self.assertEqual({h["video_id"] for h in hits_all}, {"vid_en", "vid_dub"})

    def test_structural_auto_dub_track_detection(self) -> None:
        mk = lambda code, gen: SimpleNamespace(language_code=code, is_generated=gen)

        # Hindi video auto-dubbed by YouTube to en-US (Chai aur Code, TElgHiPcVU8, zNFh9orwJC0)
        tr, lang = select_transcript_track([mk("en-US", True), mk("hi", True)], english_only=True)
        self.assertIsNone(tr)
        self.assertEqual(lang, "non_en:dubbed_from_hi")

        # True English video auto-dubbed outward into 18 languages (x4eBYZ52Vgo) -> has exact `en`!
        tr, lang = select_transcript_track([mk("en", True), mk("hi", True), mk("fr-FR", True)], english_only=True)
        self.assertIsNotNone(tr)
        self.assertEqual(tr.language_code, "en")
        self.assertEqual(lang, "en")

        # True English video with both manual and auto-generated `en` -> prefers manual `en`
        tr, lang = select_transcript_track([mk("en", False), mk("en", True), mk("hi", True)], english_only=True)
        self.assertFalse(tr.is_generated)
        self.assertEqual(lang, "en")

        # Solo en-US video with no other language track -> accepted as English
        tr, lang = select_transcript_track([mk("en-US", True)], english_only=True)
        self.assertIsNotNone(tr)
        self.assertEqual(lang, "en")

    def test_zipf_english_linguistic_verification(self) -> None:
        en_snips = [
            {
                "text": (
                    "In this lecture we will look at how the 8051 microcontroller handles hardware "
                    "interrupts using the interrupt enable register and the priority register so that "
                    "you can control which signal is serviced first when two events happen at the same time."
                )
            }
        ]
        self.assertTrue(is_spoken_english_text(en_snips))

        # Romanized non-English or garbled ASR lacks English grammatical glue words
        non_en_snips = [
            {
                "text": (
                    "namaste dosto aaj hum padhenge 8051 microcontroller ke bare mein jismein "
                    "interrupt enable register aur priority register kaise kaam karta hai aur "
                    "iske andar alag alag bits ka kya matlab hota hai samajhte hain abhi"
                )
            }
        ]
        self.assertFalse(is_spoken_english_text(non_en_snips))

    def test_context_window_respects_budget_and_full_mode(self) -> None:
        snippets = [{"text": f"line {i}", "start": float(i * 10), "duration": 10.0} for i in range(40)]
        engine.save_cached_transcript(
            {"id": "vid_ctx", "title": "Ctx", "views": 1000, "upload_date": 1730000000},
            snippets,
            lang="en",
            db_path=self.db_path,
        )
        win = engine.get_context_window("vid_ctx", center_sec=200.0, window_sec=60.0, db_path=self.db_path)
        self.assertTrue(all(170.0 <= s["start"] <= 230.0 for s in win))

        full = engine.get_context_window("vid_ctx", center_sec=200.0, window_sec=None, db_path=self.db_path)
        self.assertEqual(len(full), 40)

    def test_traction_score_penalizes_low_view_new_uploads(self) -> None:
        now_ts = 1_766_000_000.0
        candidates = [
            {
                "video_id": "slop_20",
                "title": "Keyword Stuffed Tutorial",
                "views": 20,
                "timestamp": int(now_ts - 86400),
                "bm25_score": 14.0,
                "start_sec": 0.0,
                "end_sec": 30.0,
            },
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

    def test_non_english_iso_and_script_prefilter(self) -> None:
        self.assertTrue(
            engine._looks_non_english_spoken(
                "#MemoryOrganization#8051MC#Hindi Lecture 10", query="8051 memory organization"
            )
        )
        self.assertTrue(
            engine._looks_non_english_spoken(
                "Interrupt Registers (IP & IE) in 8051/ Tamil", query="8051 interrupt registers"
            )
        )
        self.assertTrue(engine._looks_non_english_spoken("सीखें JavaScript", query="javascript"))
        self.assertFalse(engine._looks_non_english_spoken("Learn Hindi Grammar", query="learn hindi grammar"))
        self.assertFalse(engine._looks_non_english_spoken("8051 Microcontroller Architecture", query="8051 architecture"))

    def test_zero_blocklist_channel_template_and_positive_extraction(self) -> None:
        # Even if a channel template MENTIONS query words ("8051", "microcontroller"),
        # repeating across >=2 videos from the same channel proves it is boilerplate!
        template = "Our academy uploads 8051 microcontroller engineering lessons every week for students."
        v1 = {
            "id": "ch_v1",
            "title": "8051 Interrupt Registers IE and IP",
            "channel": "TemplateChannel",
            "description": (
                f"{template} "
                "This lecture walks through IE and IP bit masks for hardware interrupt priority.\n"
                "00:00 Intro\n01:32 Interrupt Enable IE Register\n"
            ),
            "views": 80000,
            "upload_date": 1730000000,
        }
        v2 = {
            "id": "ch_v2",
            "title": "8051 Timer Registers TMOD and TCON",
            "channel": "TemplateChannel",
            "description": (
                f"{template} "
                "On this channel you can get education and knowledge for general issues and topics. "
                "Grab my totally novel unseen promo bundle today!"
            ),
            "views": 75000,
            "upload_date": 1730000000,
        }
        fb = engine._rank_metadata_fallback("8051 interrupt registers IE IP", [v1, v2], db_path=self.db_path)
        by_id = {x["video_id"]: x for x in fb}

        # v1 keeps ONLY the query-relevant sentence (template stripped!) + jumps to chapter 92s
        self.assertEqual(int(by_id["ch_v1"]["start_sec"]), 92)
        self.assertNotIn("uploads 8051 microcontroller", by_id["ch_v1"]["clean_excerpt"])
        self.assertIn("IE and IP bit masks", by_id["ch_v1"]["clean_excerpt"])
        self.assertGreater(by_id["ch_v1"]["bm25_score"], 0.0)

        # v2 has zero non-template sentences matching the query -> cleanly falls back to title
        # (never emits the generic channel bio OR the unseen promo phrase, with ZERO word blocklists!)
        self.assertEqual(by_id["ch_v2"]["clean_excerpt"], v2["title"])

    def test_distinct_moments_and_webvtt_parser(self) -> None:
        chunks = [
            {"video_id": "v1", "start_sec": 100.0, "bm25_score": 10.0},
            {"video_id": "v1", "start_sec": 120.0, "bm25_score": 9.5},
            {"video_id": "v1", "start_sec": 300.0, "bm25_score": 9.0},
        ]
        moments = engine.select_distinct_moments(chunks, max_per_video=2, min_gap_sec=90.0)
        self.assertEqual([m["start_sec"] for m in moments], [100.0, 300.0])

        sample_vtt = "WEBVTT\n\n00:00:01.000 --> 00:00:04.500\nHello <c>world</c>\n\n00:01:02.250 --> 00:01:05.000\nSecond cue\n"
        parsed = _parse_webvtt(sample_vtt)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["text"], "Hello world")
        self.assertAlmostEqual(parsed[1]["start"], 62.25)


if __name__ == "__main__":
    unittest.main()
