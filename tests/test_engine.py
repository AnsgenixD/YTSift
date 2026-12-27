"""Offline unit tests for `ytsift` (zero network requests)."""
from __future__ import annotations

import asyncio
from datetime import datetime
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import requests

from ytsift import engine
from ytsift.fetch import (
    _THREAD_LOCAL,
    _TimeoutSession,
    clear_cooldown,
    compute_uncapped_fetch_wait,
    fetch_one,
    is_in_cooldown,
    record_live_fetch_timestamp,
    select_transcript_track,
    set_cooldown,
)
from ytsift.rank import is_spoken_english_text


class YtSiftEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmp.name, "test_transcripts.db")
        self.log_path = os.path.join(self._tmp.name, "events.jsonl")
        self.trusted_path = os.path.join(self._tmp.name, "trusted_channels.json")
        self._prev_log_env = os.environ.get("YTSIFT_LOG_PATH")
        self._prev_trusted_env = os.environ.get("YTSIFT_TRUSTED_CHANNELS")
        os.environ["YTSIFT_LOG_PATH"] = self.log_path
        os.environ["YTSIFT_TRUSTED_CHANNELS"] = self.trusted_path
        engine.init_db(self.db_path)

    def tearDown(self) -> None:
        if self._prev_log_env is None:
            os.environ.pop("YTSIFT_LOG_PATH", None)
        else:
            os.environ["YTSIFT_LOG_PATH"] = self._prev_log_env
        if self._prev_trusted_env is None:
            os.environ.pop("YTSIFT_TRUSTED_CHANNELS", None)
        else:
            os.environ["YTSIFT_TRUSTED_CHANNELS"] = self._prev_trusted_env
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

    def test_distinct_moments_selection(self) -> None:
        chunks = [
            {"video_id": "v1", "start_sec": 100.0, "bm25_score": 10.0},
            {"video_id": "v1", "start_sec": 120.0, "bm25_score": 9.5},
            {"video_id": "v1", "start_sec": 300.0, "bm25_score": 9.0},
        ]
        moments = engine.select_distinct_moments(chunks, max_per_video=2, min_gap_sec=90.0)
        self.assertEqual([m["start_sec"] for m in moments], [100.0, 300.0])

    def test_step1_success_does_not_clear_newer_cooldown(self) -> None:
        cd_file = Path(self._tmp.name) / ".block_until"
        # Older cooldown set at t=1000, expires at t=1030
        set_cooldown(seconds=30.0, cooldown_file=cd_file, now=1000.0)
        self.assertTrue(is_in_cooldown(cooldown_file=cd_file, now=1010.0))

        # A fetch starts at t=1035 (after old cooldown expired)
        fetch_started = 1035.0
        # While that fetch is in flight, another task hits IpBlocked at t=1036 and sets a NEWER cooldown
        set_cooldown(seconds=60.0, cooldown_file=cd_file, now=1036.0)
        self.assertTrue(is_in_cooldown(cooldown_file=cd_file, now=1040.0))

        # The earlier fetch succeeds at t=1037 and tries to clear_cooldown(started_at=1035.0)
        cleared = clear_cooldown(started_at=fetch_started, cooldown_file=cd_file)
        self.assertFalse(cleared)
        self.assertTrue(is_in_cooldown(cooldown_file=cd_file, now=1040.0))

        # Later, a NEW fetch that started AFTER t=1036 (e.g. t=1100) succeeds -> CAN clear!
        cleared_after = clear_cooldown(started_at=1100.0, cooldown_file=cd_file)
        self.assertTrue(cleared_after)
        self.assertFalse(is_in_cooldown(cooldown_file=cd_file, now=1101.0))

    def test_step2_no_fallback_ytdlp_during_block_or_cooldown(self) -> None:
        from ytsift import fallback

        blocked_vids = [
            {
                "id": "blk1",
                "title": "8051 Interrupt Registers IE IP",
                "description": "",
                "channel": "EngChan",
                "views": 50000,
                "upload_date": 1730000000,
                "fetch_status": "transient:IpBlocked",
            }
        ]
        # Case A: video itself has transient:IpBlocked -> yt-dlp must NOT be called
        with patch.object(fallback, "search_with_ytdlp") as mock_ytdlp, patch.object(
            fallback, "is_in_cooldown", return_value=False
        ):
            res = fallback.rank_metadata_fallback("8051 interrupt registers", blocked_vids, db_path=self.db_path)
            mock_ytdlp.assert_not_called()
            self.assertEqual(len(res), 1)
            self.assertEqual(res[0]["video_id"], "blk1")

        # Case B: active cooldown with generic TimeoutError video -> yt-dlp must NOT be called
        timeout_vids = [dict(blocked_vids[0], fetch_status="transient:TimeoutError")]
        with patch.object(fallback, "search_with_ytdlp") as mock_ytdlp, patch.object(
            fallback, "is_in_cooldown", return_value=True
        ):
            res = fallback.rank_metadata_fallback("8051 interrupt registers", timeout_vids, db_path=self.db_path)
            mock_ytdlp.assert_not_called()
            self.assertEqual(len(res), 1)

        # Case C: search-stage fallback to yt-dlp when Invidious fails or is offline during cooldown -> must NOT call yt-dlp
        cd_file = Path(self._tmp.name) / ".block_until"
        set_cooldown(seconds=60.0, cooldown_file=cd_file)
        with patch("ytsift.engine.check_invidious_is_up", return_value=True), patch(
            "ytsift.engine.search_with_invidious", side_effect=OSError("invidious down")
        ), patch("ytsift.engine.search_with_ytdlp") as mock_engine_ytdlp:
            out = engine.search_and_rank(
                query="8051 interrupt registers",
                db_path=self.db_path,
                quiet=True,
                cooldown_file=cd_file,
            )
            mock_engine_ytdlp.assert_not_called()
            self.assertEqual(out["search_source"], "cooldown_skipped_ytdlp")
            self.assertTrue(out["provisional"])

        with patch("ytsift.engine.check_invidious_is_up", return_value=False), patch(
            "ytsift.engine.search_with_ytdlp"
        ) as mock_engine_ytdlp:
            out2 = engine.search_and_rank(
                query="8051 interrupt registers",
                db_path=self.db_path,
                quiet=True,
                cooldown_file=cd_file,
            )
            mock_engine_ytdlp.assert_not_called()
            self.assertEqual(out2["search_source"], "cooldown_skipped_ytdlp")
            self.assertTrue(out2["provisional"])

    def test_step3_single_live_fetch_and_uncapped_gap(self) -> None:
        pacing_file = Path(self._tmp.name) / ".last_fetch_ts"
        lock_file = Path(self._tmp.name) / ".live_fetch.lock"
        cd_file = Path(self._tmp.name) / ".block_until"

        # 1. Verify no cap shortens a 5-10s (or even 15-20s) gap
        record_live_fetch_timestamp(pacing_file=pacing_file, now=2000.0)
        wait_5_10 = compute_uncapped_fetch_wait(gap_min=5.0, gap_max=10.0, pacing_file=pacing_file, now=2000.0)
        self.assertGreaterEqual(wait_5_10, 5.0)
        self.assertLessEqual(wait_5_10, 10.0)

        wait_15_20 = compute_uncapped_fetch_wait(gap_min=15.0, gap_max=20.0, pacing_file=pacing_file, now=2000.0)
        self.assertGreaterEqual(wait_15_20, 15.0)
        self.assertLessEqual(wait_15_20, 20.0)

        # 2. Verify strictly 1 live fetch at a time and uncapped gap sleeps across 3 concurrent tasks
        pacing_file.unlink()
        active = 0
        max_active = 0
        slept_gaps: list[float] = []

        def fake_fetch(vid: str, english_only: bool = True, timeout: float = 5.0):
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            time.sleep(0.02)
            active -= 1
            return ([{"text": f"8051 interrupt tutorial for {vid}", "start": 0.0, "duration": 5.0}], "en")

        async def fake_sleep(sec: float) -> None:
            slept_gaps.append(sec)

        videos = [
            {"id": f"v_{i}", "title": f"Vid {i}", "views": 5000, "upload_date": 1730000000}
            for i in range(3)
        ]

        async def run_three() -> None:
            sem = asyncio.Semaphore(1)
            with patch("ytsift.fetch.fetch_transcript_api", side_effect=fake_fetch), patch(
                "ytsift.fetch.asyncio.sleep", side_effect=fake_sleep
            ):
                await asyncio.gather(
                    *(
                        fetch_one(
                            v,
                            sem,
                            db_path=self.db_path,
                            quiet=True,
                            fetch_gap_min=5.0,
                            fetch_gap_max=10.0,
                            pacing_file=pacing_file,
                            live_lock_file=lock_file,
                            cooldown_file=cd_file,
                        )
                        for v in videos
                    )
                )

        asyncio.run(run_three())
        self.assertEqual(max_active, 1)
        # First video fetches immediately; videos 2 and 3 must both observe uncapped 5-10s waits
        self.assertEqual(len(slept_gaps), 2)
        for g in slept_gaps:
            self.assertGreaterEqual(g, 4.9)
            self.assertLessEqual(g, 10.0)

    def test_step4_fetch_all_pending_resume_and_provisional(self) -> None:
        from youtube_transcript_api import IpBlocked

        pacing_file = Path(self._tmp.name) / ".last_fetch_ts"
        lock_file = Path(self._tmp.name) / ".live_fetch.lock"
        cd_file = Path(self._tmp.name) / ".block_until"

        fake_candidates = [
            {
                "id": f"cand_{i}",
                "title": f"8051 Interrupt Lecture Part {i}",
                "description": "",
                "channel": "EngTeacher",
                "duration": 600,
                "views": 10000 + i * 1000,
                "upload_date": 1730000000,
            }
            for i in range(8)
        ]

        # Pass 1: fetch_all=True; first 2 succeed, 3rd hits IpBlocked -> stops IMMEDIATELY, saves 6 pending
        pass1_calls: list[str] = []

        def fake_fetch_pass1(vid: str, english_only: bool = True, timeout: float = 5.0):
            pass1_calls.append(vid)
            if len(pass1_calls) <= 2:
                return ([{"text": f"8051 interrupt enable register IE explained in {vid}", "start": 10.0, "duration": 5.0}], "en")
            raise IpBlocked(vid)

        with patch("ytsift.engine.check_invidious_is_up", return_value=True), patch(
            "ytsift.engine.search_with_invidious", return_value=[dict(c) for c in fake_candidates]
        ) as mock_search, patch(
            "ytsift.fetch.fetch_transcript_api", side_effect=fake_fetch_pass1
        ), patch("ytsift.fallback.search_with_ytdlp") as mock_fb_ytdlp:
            res1 = engine.search_and_rank(
                query="8051 interrupt enable register",
                max_results=8,
                top_k=4,
                fetch_all=True,
                fetch_gap_min=0.0,
                fetch_gap_max=0.0,
                db_path=self.db_path,
                quiet=True,
                pacing_file=pacing_file,
                live_lock_file=lock_file,
                cooldown_file=cd_file,
            )
            mock_search.assert_called_once()
            mock_fb_ytdlp.assert_not_called()

        # Stopped on the very first IpBlocked (2 succeeded + 1 blocked = 3 total calls)
        self.assertEqual(len(pass1_calls), 3)
        self.assertTrue(res1["provisional"])
        self.assertEqual(res1["ranking_status"], "provisional")
        self.assertEqual(res1["pending_count"], 6)
        self.assertTrue(is_in_cooldown(cooldown_file=cd_file))

        # Simulate cooldown expiry
        cd_file.unlink()

        # Pass 2: resume=True with empty query -> auto-picks latest pending query, zero YouTube search calls!
        pass2_calls: list[str] = []

        def fake_fetch_pass2(vid: str, english_only: bool = True, timeout: float = 5.0):
            pass2_calls.append(vid)
            return ([{"text": f"8051 interrupt enable register IE deep dive in {vid}", "start": 45.0, "duration": 5.0}], "en")

        with patch("ytsift.engine.check_invidious_is_up", return_value=False), patch(
            "ytsift.engine.search_with_invidious"
        ) as mock_inv, patch(
            "ytsift.engine.search_with_ytdlp"
        ) as mock_ytdlp, patch(
            "ytsift.fetch.fetch_transcript_api", side_effect=fake_fetch_pass2
        ):
            res2 = engine.search_and_rank(
                query="",
                top_k=4,
                resume=True,
                fetch_gap_min=0.0,
                fetch_gap_max=0.0,
                db_path=self.db_path,
                quiet=True,
                pacing_file=pacing_file,
                live_lock_file=lock_file,
                cooldown_file=cd_file,
            )
            mock_inv.assert_not_called()
            mock_ytdlp.assert_not_called()

        # Only the 6 previously pending videos should be fetched (the 2 cached ones were skipped!)
        self.assertEqual(len(pass2_calls), 6)
        self.assertEqual(set(pass1_calls[:2]).isdisjoint(set(pass2_calls)), True)
        self.assertFalse(res2["provisional"])
        self.assertEqual(res2["ranking_status"], "complete")
        self.assertEqual(res2["pending_count"], 0)
        self.assertEqual(len(res2["results"]), 4)

    def test_step5_non_english_skip_cache_expiry_and_all_langs(self) -> None:
        from ytsift.cache import get_cached_non_english_skip, save_non_english_skip

        pacing_file = Path(self._tmp.name) / ".last_fetch_ts"
        lock_file = Path(self._tmp.name) / ".live_fetch.lock"
        cd_file = Path(self._tmp.name) / ".block_until"

        vid = {"id": "hi_vid1", "title": "8051 Memory Lecture", "views": 80000, "upload_date": 1730000000}
        calls: list[bool] = []

        def fake_fetch(video_id: str, english_only: bool = True, timeout: float = 5.0):
            calls.append(english_only)
            if english_only:
                return [], "non_en:dubbed_from_hi"
            return ([{"text": "hindi native caption content", "start": 0.0, "duration": 5.0}], "hi")

        async def run_one(english_only: bool) -> dict:
            sem = asyncio.Semaphore(1)
            v_copy = dict(vid)
            with patch("ytsift.fetch.fetch_transcript_api", side_effect=fake_fetch):
                return await fetch_one(
                    v_copy,
                    sem,
                    db_path=self.db_path,
                    quiet=True,
                    english_only=english_only,
                    fetch_gap_min=0.0,
                    fetch_gap_max=0.0,
                    pacing_file=pacing_file,
                    live_lock_file=lock_file,
                    cooldown_file=cd_file,
                    non_en_ttl_sec=3600.0,
                )

        # 1. First English run hits YouTube once and caches the skip (NOT in transcripts table)
        out1 = asyncio.run(run_one(english_only=True))
        self.assertEqual(out1["fetch_status"], "skipped:non_en_track")
        self.assertEqual(len(calls), 1)
        self.assertIsNone(engine.get_cached_transcript("hi_vid1", db_path=self.db_path))
        self.assertEqual(get_cached_non_english_skip("hi_vid1", db_path=self.db_path), "dubbed_from_hi")

        # 2. Second English run before expiry skips WITHOUT hitting YouTube (calls still 1)
        out2 = asyncio.run(run_one(english_only=True))
        self.assertEqual(out2["fetch_status"], "cached:non_en_skip")
        self.assertEqual(len(calls), 1)

        # 3. `--all-langs` (english_only=False) bypasses skip cache and fetches real Hindi transcript!
        out3 = asyncio.run(run_one(english_only=False))
        self.assertEqual(out3["fetch_status"], "fetched")
        self.assertEqual(out3["lang"], "hi")
        self.assertEqual(len(calls), 2)
        self.assertIsNotNone(engine.get_cached_transcript("hi_vid1", db_path=self.db_path))

        # 4. Expiry check: save an entry at t=1000 with TTL=60s -> valid at 1030, expired at 1070
        save_non_english_skip("exp_vid", "hi", ttl_sec=60.0, db_path=self.db_path, now=1000.0)
        self.assertEqual(get_cached_non_english_skip("exp_vid", db_path=self.db_path, now=1030.0), "hi")
        self.assertIsNone(get_cached_non_english_skip("exp_vid", db_path=self.db_path, now=1070.0))

    def test_step6_structured_event_logging(self) -> None:
        from youtube_transcript_api import IpBlocked, TranscriptsDisabled

        step6_log = Path(self._tmp.name) / "step6_events.jsonl"

        # Part A: Per-hop HTTP logging via _TimeoutSession (watch_html, innertube_player, timedtext, timeout)
        fake_responses = [
            SimpleNamespace(status_code=200, text="<html>ok</html>"),
            SimpleNamespace(
                status_code=200,
                text="{}",
                json=lambda: {"playabilityStatus": {"status": "LOGIN_REQUIRED", "reason": "Sign in to confirm you're not a bot"}},
            ),
            SimpleNamespace(status_code=429, text="Too Many Requests"),
            requests.ReadTimeout("timed out reading timedtext"),
        ]

        def fake_super_request(self_sess, method, url, **kwargs):
            nxt = fake_responses.pop(0)
            if isinstance(nxt, BaseException):
                raise nxt
            return nxt

        sess = _TimeoutSession(timeout=2.0)
        _THREAD_LOCAL.current_video_id = "hopVid12345"
        _THREAD_LOCAL.current_log_path = step6_log
        try:
            with patch.object(requests.Session, "request", fake_super_request):
                sess.request("GET", "https://www.youtube.com/watch?v=hopVid12345")
                sess.request("POST", "https://www.youtube.com/youtubei/v1/player?key=abc")
                sess.request("GET", "https://www.youtube.com/api/timedtext?v=hopVid12345&lang=en")
                with self.assertRaises(requests.ReadTimeout):
                    sess.request("GET", "https://www.youtube.com/api/timedtext?v=hopVid12345&lang=en")
        finally:
            _THREAD_LOCAL.current_video_id = None
            _THREAD_LOCAL.current_log_path = None
            sess.close()

        hop_events = [json.loads(line) for line in step6_log.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(hop_events), 4)
        for ev in hop_events:
            for req_key in ("time", "video_id", "step", "status", "error"):
                self.assertIn(req_key, ev)
            # Verify valid ISO-8601 UTC timestamp
            datetime.fromisoformat(ev["time"].replace("Z", "+00:00"))
            self.assertEqual(ev["video_id"], "hopVid12345")

        self.assertEqual((hop_events[0]["step"], hop_events[0]["status"], hop_events[0]["error"]), ("watch_html", "200", None))
        self.assertEqual(hop_events[1]["step"], "innertube_player")
        self.assertEqual(hop_events[1]["status"], "200:LOGIN_REQUIRED")
        self.assertIn("not a bot", hop_events[1]["error"])
        self.assertEqual((hop_events[2]["step"], hop_events[2]["status"], hop_events[2]["error"]), ("timedtext", "429", "HTTP 429"))
        self.assertEqual(hop_events[3]["step"], "timedtext")
        self.assertEqual(hop_events[3]["status"], "error")
        self.assertIn("ReadTimeout", hop_events[3]["error"])

        # Part B: End-to-end offline pipeline logging (search, cache, non_en skip, no_captions, IpBlocked, breaker, fallback, query_done)
        pipe_log = Path(self._tmp.name) / "pipe_events.jsonl"
        pacing_file = Path(self._tmp.name) / ".last_fetch_ts"
        lock_file = Path(self._tmp.name) / ".live_fetch.lock"
        cd_file = Path(self._tmp.name) / ".block_until"

        # Seed 1 cached video and 1 cached non-English skip
        cached_vid = {"id": "v_cached", "title": "8051 Serial Port Cached", "views": 50000, "upload_date": 1730000000}
        snips = [{"text": "8051 serial port SCON register explained clearly", "start": 12.0, "duration": 5.0}]
        engine.save_cached_transcript(cached_vid, snips, lang="en", db_path=self.db_path)
        engine.index_transcript_chunks("v_cached", snips, lang="en", db_path=self.db_path)
        from ytsift.cache import save_non_english_skip

        save_non_english_skip("v_skip_hi", "dubbed_from_hi", ttl_sec=3600.0, db_path=self.db_path)

        candidates = [
            dict(cached_vid, description="", channel="ChA", duration=300),
            {"id": "v_skip_hi", "title": "8051 Serial Port", "description": "", "channel": "ChB", "duration": 300, "views": 40000, "upload_date": 1730000000},
            {"id": "v_nocap", "title": "8051 Serial Port NoCap", "description": "", "channel": "ChC", "duration": 300, "views": 30000, "upload_date": 1730000000},
            {"id": "v_blk1", "title": "8051 Serial Port Blk1", "description": "", "channel": "ChD", "duration": 300, "views": 20000, "upload_date": 1730000000},
            {"id": "v_blk2", "title": "8051 Serial Port Blk2", "description": "", "channel": "ChE", "duration": 300, "views": 15000, "upload_date": 1730000000},
            {"id": "v_blk3", "title": "8051 Serial Port Blk3", "description": "", "channel": "ChF", "duration": 300, "views": 10000, "upload_date": 1730000000},
        ]

        def fake_fetch(vid: str, english_only: bool = True, timeout: float = 5.0, log_path=None):
            if vid == "v_nocap":
                raise TranscriptsDisabled(vid)
            raise IpBlocked(vid)

        with patch("ytsift.engine.check_invidious_is_up", return_value=True), patch(
            "ytsift.engine.search_with_invidious", return_value=candidates
        ), patch("ytsift.fetch.fetch_transcript_api", side_effect=fake_fetch):
            res = engine.search_and_rank(
                query="8051 serial port SCON",
                max_results=6,
                top_k=4,
                fetch_all=True,
                fetch_gap_min=0.0,
                fetch_gap_max=0.0,
                db_path=self.db_path,
                quiet=True,  # Must STILL write structured events.jsonl even when -q silences stderr!
                pacing_file=pacing_file,
                live_lock_file=lock_file,
                cooldown_file=cd_file,
                log_path=pipe_log,
            )

        self.assertTrue(res["provisional"])
        events = [json.loads(line) for line in pipe_log.read_text(encoding="utf-8").splitlines() if line.strip()]
        steps = {e["step"] for e in events}
        self.assertTrue(
            {
                "invidious_search",
                "cache_hit",
                "non_en_skip_cache",
                "fetch_transcript",
                "circuit_breaker",
                "fallback_ytdlp_enrich",
                "metadata_fallback",
                "query_done",
            }.issubset(steps)
        )
        # Every line has time, video_id, step, status, error
        for ev in events:
            for req_key in ("time", "video_id", "step", "status", "error"):
                self.assertIn(req_key, ev)

        # Verify specific error & video_id bindings
        nocap_ev = next(e for e in events if e["step"] == "fetch_transcript" and e["video_id"] == "v_nocap")
        self.assertEqual(nocap_ev["status"], "no_captions")
        self.assertIn("TranscriptsDisabled", nocap_ev["error"])

        blk_evs = [e for e in events if e["step"] == "fetch_transcript" and e["status"] == "transient:IpBlocked"]
        self.assertEqual(len(blk_evs), 1)
        self.assertTrue(all("IpBlocked" in (e["error"] or "") for e in blk_evs))

        cb_ev = next(e for e in events if e["step"] == "circuit_breaker")
        self.assertEqual(cb_ev["status"], "transient:IpBlocked")
        self.assertIn("cooldown=900s", cb_ev["error"])

        fb_skip = next(e for e in events if e["step"] == "fallback_ytdlp_enrich")
        self.assertEqual(fb_skip["status"], "skipped_blocked")

        done_ev = next(e for e in events if e["step"] == "query_done")
        self.assertEqual(done_ev["status"], "provisional")

    def test_first_block_stops_all_and_escalates_15m_to_60m(self) -> None:
        from youtube_transcript_api import IpBlocked, RequestBlocked

        cd_file = Path(self._tmp.name) / ".block_until"
        pacing_file = Path(self._tmp.name) / ".last_fetch_ts"
        lock_file = Path(self._tmp.name) / ".live_fetch.lock"

        # 1. Verify cooldown escalation ladder: 15m (900s) -> 30m (1800s) -> 60m (3600s cap)
        d1 = set_cooldown(cooldown_file=cd_file, now=10_000.0)
        self.assertEqual(d1, 900.0)
        self.assertTrue(is_in_cooldown(cooldown_file=cd_file, now=10_899.0))
        self.assertFalse(is_in_cooldown(cooldown_file=cd_file, now=10_901.0))

        # Repeat right after 15m expiry -> escalates to 30m (1800s)
        d2 = set_cooldown(cooldown_file=cd_file, now=10_910.0)
        self.assertEqual(d2, 1800.0)
        self.assertTrue(is_in_cooldown(cooldown_file=cd_file, now=12_709.0))

        # Repeat after 30m expiry -> escalates to 60m (3600s)
        d3 = set_cooldown(cooldown_file=cd_file, now=12_720.0)
        self.assertEqual(d3, 3600.0)
        self.assertTrue(is_in_cooldown(cooldown_file=cd_file, now=16_319.0))

        # Further repeat stays capped at 60m (3600s)
        d4 = set_cooldown(cooldown_file=cd_file, now=16_330.0)
        self.assertEqual(d4, 3600.0)

        # After a later successful fetch clears cooldown, next block starts back at 15m (900s)
        self.assertTrue(clear_cooldown(started_at=20_000.0, cooldown_file=cd_file))
        self.assertEqual(set_cooldown(cooldown_file=cd_file, now=20_010.0), 900.0)
        cd_file.unlink()

        # 2. Verify FIRST IpBlocked OR FIRST RequestBlocked stops all live fetching immediately (1 call out of 5)
        for exc_cls in (IpBlocked, RequestBlocked):
            if cd_file.exists():
                cd_file.unlink()
            calls: list[str] = []
            cands = [
                {
                    "id": f"{exc_cls.__name__}_{i}",
                    "title": f"8051 Timers Lecture {i}",
                    "description": "",
                    "channel": "EngCh",
                    "duration": 400,
                    "views": 20000,
                    "upload_date": 1730000000,
                }
                for i in range(5)
            ]

            def fail_immediately(vid: str, english_only: bool = True, timeout: float = 5.0):
                calls.append(vid)
                raise exc_cls(vid)

            with patch("ytsift.engine.check_invidious_is_up", return_value=True), patch(
                "ytsift.engine.search_with_invidious", return_value=cands
            ), patch("ytsift.fetch.fetch_transcript_api", side_effect=fail_immediately):
                res = engine.search_and_rank(
                    query=f"8051 timers {exc_cls.__name__}",
                    max_results=5,
                    top_k=3,
                    fetch_all=True,
                    fetch_gap_min=0.0,
                    fetch_gap_max=0.0,
                    db_path=self.db_path,
                    quiet=True,
                    pacing_file=pacing_file,
                    live_lock_file=lock_file,
                    cooldown_file=cd_file,
                )
                # Zero secondary live fetches after first block
                self.assertEqual(len(calls), 1)
                self.assertTrue(is_in_cooldown(cooldown_file=cd_file))
                self.assertTrue(res["provisional"])
                self.assertEqual(res["pending_count"], 5)

    def test_list_pending_and_resume_all(self) -> None:
        from contextlib import redirect_stdout
        import io
        from youtube_transcript_api import IpBlocked
        from ytsift.cache import list_pending_queries, save_query_candidates_state
        from ytsift.cli import main as cli_main

        pacing_file = Path(self._tmp.name) / ".last_fetch_ts"
        lock_file = Path(self._tmp.name) / ".live_fetch.lock"
        cd_file = Path(self._tmp.name) / ".block_until"

        # Seed two pending queries in SQLite
        q1_cands = [
            {"id": "q1_v1", "title": "8086 segmentation explained", "description": "", "channel": "Ch1", "duration": 300, "views": 30000, "upload_date": 1730000000},
            {"id": "q1_v2", "title": "8086 physical address", "description": "", "channel": "Ch1", "duration": 300, "views": 25000, "upload_date": 1730000000},
        ]
        q2_cands = [
            {"id": "q2_v1", "title": "8051 serial UART modes", "description": "", "channel": "Ch2", "duration": 300, "views": 40000, "upload_date": 1730000000},
        ]
        save_query_candidates_state("8086 segmentation", done_videos=[], pending_videos=q1_cands, lang="en", db_path=self.db_path)
        time.sleep(0.01)
        save_query_candidates_state("8051 serial uart", done_videos=[], pending_videos=q2_cands, lang="en", db_path=self.db_path)

        # 1. list_pending_queries and CLI `--list-pending --json -q`
        listed = list_pending_queries(db_path=self.db_path)
        self.assertEqual([x["query"] for x in listed], ["8086 segmentation", "8051 serial uart"])
        self.assertEqual([x["pending_count"] for x in listed], [2, 1])

        buf = io.StringIO()
        prev_db_env = os.environ.get("YTSIFT_DB_PATH")
        os.environ["YTSIFT_DB_PATH"] = self.db_path
        try:
            with redirect_stdout(buf):
                rc = cli_main(["--list-pending", "--json", "-q"])
        finally:
            if prev_db_env is None:
                os.environ.pop("YTSIFT_DB_PATH", None)
            else:
                os.environ["YTSIFT_DB_PATH"] = prev_db_env
        self.assertEqual(rc, 0)
        cli_listed = json.loads(buf.getvalue())["pending_queries"]
        self.assertEqual(len(cli_listed), 2)

        # 2. resume_all_pending stops immediately if IpBlocked hits mid-way, preserving remaining queries
        calls_run1: list[str] = []

        def fake_partial(vid: str, english_only: bool = True, timeout: float = 5.0):
            calls_run1.append(vid)
            if vid == "q1_v1":
                return ([{"text": "8086 segmentation divides memory into 64KB segments", "start": 10.0, "duration": 5.0}], "en")
            raise IpBlocked(vid)

        with patch("ytsift.engine.check_invidious_is_up", return_value=False), patch(
            "ytsift.engine.search_with_ytdlp"
        ) as mock_ytdlp, patch("ytsift.fetch.fetch_transcript_api", side_effect=fake_partial):
            s1 = engine.resume_all_pending(
                top_k=3,
                fetch_gap_min=0.0,
                fetch_gap_max=0.0,
                db_path=self.db_path,
                quiet=True,
                pacing_file=pacing_file,
                live_lock_file=lock_file,
                cooldown_file=cd_file,
            )
            mock_ytdlp.assert_not_called()

        self.assertTrue(s1["stopped_by_cooldown"])
        self.assertTrue(s1["provisional"])
        self.assertEqual(s1["queries_attempted"], 1)  # Never started q2 after q1 hit IpBlocked
        self.assertEqual(calls_run1, ["q1_v1", "q1_v2"])
        self.assertEqual(len(s1["remaining_pending_queries"]), 2)
        by_q = {x["query"]: x for x in s1["remaining_pending_queries"]}
        # q1_v1 stayed done while q1_v2 stayed pending; q2 stayed untouched
        self.assertEqual(by_q["8086 segmentation"]["done_count"], 1)
        self.assertEqual(by_q["8086 segmentation"]["pending_count"], 1)
        self.assertEqual(by_q["8051 serial uart"]["done_count"], 0)
        self.assertEqual(by_q["8051 serial uart"]["pending_count"], 1)

        # 3. After cooldown clears, resume_all_pending finishes ALL remaining queries without re-fetching q1_v1
        cd_file.unlink()
        calls_run2: list[str] = []

        def fake_complete(vid: str, english_only: bool = True, timeout: float = 5.0):
            calls_run2.append(vid)
            return ([{"text": f"8086 segmentation and 8051 serial uart explained in {vid}", "start": 20.0, "duration": 5.0}], "en")

        with patch("ytsift.engine.check_invidious_is_up", return_value=False), patch(
            "ytsift.engine.search_with_ytdlp"
        ) as mock_ytdlp, patch("ytsift.fetch.fetch_transcript_api", side_effect=fake_complete):
            s2 = engine.resume_all_pending(
                top_k=3,
                fetch_gap_min=0.0,
                fetch_gap_max=0.0,
                db_path=self.db_path,
                quiet=True,
                pacing_file=pacing_file,
                live_lock_file=lock_file,
                cooldown_file=cd_file,
            )
            mock_ytdlp.assert_not_called()

        self.assertEqual(set(calls_run2), {"q1_v2", "q2_v1"})
        self.assertEqual(len(calls_run2), 2)
        self.assertFalse(s2["provisional"])
        self.assertEqual(s2["ranking_status"], "complete")
        self.assertEqual(s2["queries_completed"], 2)
        self.assertEqual(list_pending_queries(db_path=self.db_path), [])

    def test_interrupt_preserves_finished_fetches_and_lock_waits_for_worker(self) -> None:
        import fcntl
        import threading
        from ytsift.cache import list_pending_queries, load_query_candidates_state
        from ytsift.fetch import _FetchAbortedError

        pacing_file = Path(self._tmp.name) / ".last_fetch_ts"
        lock_file = Path(self._tmp.name) / ".live_fetch.lock"
        cd_file = Path(self._tmp.name) / ".block_until"

        # Part A: Interrupt mid-run (simulating Ctrl+C / CancelledError)
        # Videos 0 & 1 finish; video 2 starts and holds a worker while task is cancelled;
        # Verify: (a) videos 0 & 1 stay committed in transcripts + marked done in pending_fetches,
        #         (b) lock stays held while worker is running and worker has exited when lock is released!
        cands = [
            {
                "id": f"int_v{i}",
                "title": f"8051 Addressing Modes Part {i}",
                "description": "",
                "channel": "EngProf",
                "duration": 300,
                "views": 40000 - i * 1000,
                "upload_date": 1730000000,
            }
            for i in range(5)
        ]

        v2_entered = threading.Event()
        worker_running = False
        lock_was_held_while_worker_ran = False

        def is_lock_held_externally() -> bool:
            with open(lock_file, "a+", encoding="utf-8") as probe:
                try:
                    fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
                    return False
                except BlockingIOError:
                    return True

        def fake_fetch_interrupt(vid: str, english_only: bool = True, timeout: float = 5.0):
            nonlocal worker_running, lock_was_held_while_worker_ran
            if vid in ("int_v0", "int_v1"):
                return ([{"text": f"8051 addressing modes explained in {vid}", "start": 5.0, "duration": 5.0}], "en")
            worker_running = True
            v2_entered.set()
            # Keep running briefly after cancel arrives so we can verify lock is NOT released early
            cancel_ev = getattr(_THREAD_LOCAL, "cancel_event", None)
            if cancel_ev is not None:
                cancel_ev.wait(timeout=1.0)
            time.sleep(0.08)
            lock_was_held_while_worker_ran = is_lock_held_externally()
            worker_running = False
            raise _FetchAbortedError("stopped on cancel")

        async def run_and_interrupt() -> None:
            with patch("ytsift.engine.check_invidious_is_up", return_value=True), patch(
                "ytsift.engine.search_with_invidious", return_value=[dict(c) for c in cands]
            ), patch("ytsift.fetch.fetch_transcript_api", side_effect=fake_fetch_interrupt):
                main_task = asyncio.create_task(
                    engine._search_and_rank_async(
                        query="8051 addressing modes",
                        max_results=5,
                        top_k=3,
                        fetch_all=True,
                        fetch_gap_min=0.0,
                        fetch_gap_max=0.0,
                        db_path=self.db_path,
                        quiet=True,
                        pacing_file=pacing_file,
                        live_lock_file=lock_file,
                        cooldown_file=cd_file,
                    )
                )
                while not v2_entered.is_set():
                    await asyncio.sleep(0.01)
                main_task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await main_task

        asyncio.run(run_and_interrupt())

        # Invariant 1: Lock stayed held while worker finished unwinding, and worker is DONE now
        self.assertTrue(lock_was_held_while_worker_ran)
        self.assertFalse(worker_running)
        self.assertFalse(is_lock_held_externally())

        # Invariant 2: Finished fetches (int_v0, int_v1) stayed saved in SQLite & pending_fetches
        self.assertIsNotNone(engine.get_cached_transcript("int_v0", db_path=self.db_path))
        self.assertIsNotNone(engine.get_cached_transcript("int_v1", db_path=self.db_path))
        self.assertIsNone(engine.get_cached_transcript("int_v2", db_path=self.db_path))

        q_name, done_vids, pending_vids, _, _ = load_query_candidates_state("8051 addressing modes", db_path=self.db_path)
        self.assertEqual(q_name, "8051 addressing modes")
        self.assertEqual({v["id"] for v in done_vids}, {"int_v0", "int_v1"})
        self.assertEqual({v["id"] for v in pending_vids}, {"int_v2", "int_v3", "int_v4"})
        self.assertEqual(len(list_pending_queries(db_path=self.db_path)), 1)

        # Part B: Verify timeout ALSO holds lock until worker thread exits & cancel_event blocks next hop
        timeout_worker_running = False
        timeout_lock_held = False

        def slow_fetch(vid: str, english_only: bool = True, timeout: float = 5.0):
            nonlocal timeout_worker_running, timeout_lock_held
            timeout_worker_running = True
            time.sleep(0.12)
            timeout_lock_held = is_lock_held_externally()
            timeout_worker_running = False
            return ([{"text": "too late", "start": 0.0, "duration": 2.0}], "en")

        async def run_timeout_one() -> dict:
            sem = asyncio.Semaphore(1)
            with patch("ytsift.fetch.fetch_transcript_api", side_effect=slow_fetch):
                return await fetch_one(
                    {"id": "slow_v", "title": "Slow", "views": 1000, "upload_date": 1730000000},
                    sem,
                    fetch_timeout=0.04,
                    db_path=self.db_path,
                    quiet=True,
                    fetch_gap_min=0.0,
                    fetch_gap_max=0.0,
                    pacing_file=pacing_file,
                    live_lock_file=lock_file,
                    cooldown_file=cd_file,
                )

        out_to = asyncio.run(run_timeout_one())
        self.assertEqual(out_to["fetch_status"], "transient:TimeoutError")
        self.assertTrue(timeout_lock_held)
        self.assertFalse(timeout_worker_running)
        self.assertFalse(is_lock_held_externally())

        # Part C: Verify _TimeoutSession refuses to send another HTTP hop once cancel_event is set
        ev = threading.Event()
        ev.set()
        sess = _TimeoutSession(timeout=2.0, cancel_event=ev)
        try:
            with patch.object(requests.Session, "request") as mock_req:
                with self.assertRaises(_FetchAbortedError):
                    sess.request("POST", "https://www.youtube.com/youtubei/v1/player?key=abc")
                mock_req.assert_not_called()
        finally:
            sess.close()

    def test_three_one_minute_samples_early_middle_late(self) -> None:
        from ytsift.cache import get_transcript_samples

        # 20-minute lecture (0s..1200s): genuine teaching through 1000s, followed by 200s sponsor/book outro!
        snippets = []
        for sec in range(0, 1200, 10):
            if sec < 60:
                txt = f"early motivation why virtual memory paging and page tables exist at {sec}s"
            elif 540 <= sec < 620:
                txt = f"middle worked page table address translation and TLB example at {sec}s"
            elif 820 <= sec < 1000:
                txt = f"late teaching tying page fault handling back to TLB and virtual memory paging at {sec}s"
            elif sec >= 1000:
                txt = f"buy my book on amazon link below use discount coupon subscribe to sponsor channel at {sec}s"
            else:
                txt = f"lecture body virtual memory paging page table TLB discussion at {sec}s"
            snippets.append({"text": txt, "start": float(sec), "duration": 10.0})

        vid = {
            "id": "lec_20m",
            "title": "Virtual Memory Paging Deep Dive",
            "channel": "Systems Lecture Hall",
            "views": 45000,
            "upload_date": 1730000000,
        }
        engine.save_cached_transcript(vid, snippets, lang="en", db_path=self.db_path)
        engine.index_transcript_chunks("lec_20m", snippets, lang="en", db_path=self.db_path)

        samples = get_transcript_samples(
            "lec_20m",
            sample_sec=60.0,
            db_path=self.db_path,
            query="virtual memory paging",
            title=vid["title"],
        )
        self.assertEqual([s["position"] for s in samples], ["early", "middle", "late"])
        # Strictly non-overlapping, ~60s windows, with timestamps & deep links
        self.assertLess(samples[0]["end_sec"], samples[1]["start_sec"])
        self.assertLess(samples[1]["end_sec"], samples[2]["start_sec"])
        self.assertIn("early motivation", samples[0]["text"])
        self.assertIn("middle worked page table", samples[1]["text"])
        # Late sample MUST come from the teaching portion and skip the 200s advert/book outro!
        self.assertIn("late teaching", samples[2]["text"])
        self.assertNotIn("amazon", samples[2]["text"])
        self.assertNotIn("sponsor", samples[2]["text"])
        self.assertEqual(samples[0]["timestamp"], "0:00")
        self.assertIn("&t=", samples[1]["url"])
        self.assertIn("&t=", samples[2]["url"])

        # Short video (40s) returns 1 sample without duplicating text
        short_snips = [{"text": f"short line {i}", "start": float(i * 10), "duration": 10.0} for i in range(4)]
        engine.save_cached_transcript({"id": "short_40s", "title": "Short", "views": 1000, "upload_date": 1730000000}, short_snips, lang="en", db_path=self.db_path)
        short_samples = get_transcript_samples("short_40s", sample_sec=60.0, db_path=self.db_path)
        self.assertEqual([s["position"] for s in short_samples], ["early"])

        # End-to-end search_and_rank returns `samples` ONLY (no duplicated `excerpt` key!)
        with patch("ytsift.engine.check_invidious_is_up", return_value=True), patch(
            "ytsift.engine.search_with_invidious", return_value=[dict(vid, description="", duration=1200)]
        ):
            res = engine.search_and_rank(
                query="virtual memory paging",
                top_k=3,
                db_path=self.db_path,
                quiet=True,
                trusted_file=self.trusted_path,
            )
            # Full-transcript mode (`window_sec=None`) returns `excerpt` ONLY (no duplicated `samples`)
            res_full = engine.search_and_rank(
                query="virtual memory paging",
                top_k=1,
                window_sec=None,
                max_excerpt_chars=0,
                db_path=self.db_path,
                quiet=True,
                trusted_file=self.trusted_path,
            )
        r0 = res["results"][0]
        self.assertEqual([s["position"] for s in r0["samples"]], ["early", "middle", "late"])
        self.assertNotIn("excerpt", r0)
        self.assertIn("excerpt", res_full["results"][0])
        self.assertNotIn("samples", res_full["results"][0])
        self.assertIn("early motivation", res_full["results"][0]["excerpt"])
        self.assertIn("late teaching", res_full["results"][0]["excerpt"])

    def test_multi_phrasing_search_deduplicates_before_fetch(self) -> None:
        pacing_file = Path(self._tmp.name) / ".last_fetch_ts"
        lock_file = Path(self._tmp.name) / ".live_fetch.lock"
        cd_file = Path(self._tmp.name) / ".block_until"

        # 3 phrasings return 9 raw entries -> only 5 unique videos (v_shared appears in all 3!)
        search_map = {
            "virtual memory paging": [
                {"id": "v_shared", "title": "Virtual Memory & Page Tables", "description": "", "channel": "ChA", "duration": 900, "views": 60000, "upload_date": 1730000000},
                {"id": "v_p1_only", "title": "Paging Basics", "description": "", "channel": "ChB", "duration": 600, "views": 20000, "upload_date": 1730000000},
                {"id": "v_dup12", "title": "Address Translation", "description": "", "channel": "ChC", "duration": 600, "views": 25000, "upload_date": 1730000000},
            ],
            "page table address translation": [
                {"id": "v_shared", "title": "Virtual Memory & Page Tables", "description": "Richer description merged!", "channel": "ChA", "duration": 900, "views": 65000, "upload_date": 1730000000},
                {"id": "v_dup12", "title": "Address Translation", "description": "", "channel": "ChC", "duration": 600, "views": 25000, "upload_date": 1730000000},
                {"id": "v_p2_only", "title": "Multi-level Page Tables", "description": "", "channel": "ChD", "duration": 700, "views": 30000, "upload_date": 1730000000},
            ],
            "TLB page fault": [
                {"id": "v_shared", "title": "Virtual Memory & Page Tables", "description": "", "channel": "ChA", "duration": 900, "views": 60000, "upload_date": 1730000000},
                {"id": "v_p3_only", "title": "TLB Misses and Page Faults", "description": "", "channel": "ChE", "duration": 500, "views": 35000, "upload_date": 1730000000},
                {"id": "v_p2_only", "title": "Multi-level Page Tables", "description": "", "channel": "ChD", "duration": 700, "views": 30000, "upload_date": 1730000000},
            ],
        }
        fetched_ids: list[str] = []

        def fake_search(q: str, max_results: int = 12):
            return [dict(x) for x in search_map.get(q, [])]

        def fake_fetch(vid: str, english_only: bool = True, timeout: float = 5.0):
            fetched_ids.append(vid)
            return (
                [
                    {"text": f"virtual memory paging page table TLB page fault explained in {vid}", "start": float(i * 30), "duration": 30.0}
                    for i in range(10)
                ],
                "en",
            )

        with patch("ytsift.engine.check_invidious_is_up", return_value=True), patch(
            "ytsift.engine.search_with_invidious", side_effect=fake_search
        ), patch("ytsift.fetch.fetch_transcript_api", side_effect=fake_fetch):
            res = engine.search_and_rank(
                query="virtual memory paging",
                queries=["page table address translation", "TLB page fault", "virtual memory paging"],
                max_results=12,
                top_k=5,
                fetch_all=True,
                fetch_gap_min=0.0,
                fetch_gap_max=0.0,
                db_path=self.db_path,
                quiet=True,
                pacing_file=pacing_file,
                live_lock_file=lock_file,
                cooldown_file=cd_file,
                trusted_file=self.trusted_path,
            )

        # Deduplicated before fetching: 9 raw entries -> exactly 5 unique live fetches!
        self.assertEqual(len(res["queries"]), 3)
        self.assertEqual(res["raw_candidates_before_merge"], 9)
        self.assertEqual(res["candidates_searched"], 5)
        self.assertEqual(len(fetched_ids), 5)
        self.assertEqual(len(set(fetched_ids)), 5)

        by_id = {r["video_id"]: r for r in res["results"]}
        self.assertEqual(len(by_id["v_shared"]["matched_queries"]), 3)
        self.assertEqual(by_id["v_shared"]["views"], 65000)

    def test_trusted_channels_included_alongside_new_teachers(self) -> None:
        from contextlib import redirect_stdout
        import io
        from ytsift.cli import main as cli_main
        from ytsift.trusted import load_trusted_channels

        pacing_file = Path(self._tmp.name) / ".last_fetch_ts"
        lock_file = Path(self._tmp.name) / ".live_fetch.lock"
        cd_file = Path(self._tmp.name) / ".block_until"

        # 1. Default trusted list is empty (zero hardcoded channels)
        self.assertEqual(load_trusted_channels(trusted_file=self.trusted_path), [])

        # 2. CLI --add-trusted / --list-trusted / --remove-trusted
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(cli_main(["--add-trusted", "Systems Chalkboard", "--trusted-file", self.trusted_path, "--json"]), 0)
        self.assertEqual(json.loads(buf.getvalue())["trusted_channels"], ["Systems Chalkboard"])

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            self.assertEqual(cli_main(["--list-trusted", "--trusted-file", self.trusted_path, "--json"]), 0)
        self.assertEqual(json.loads(buf2.getvalue())["trusted_channels"], ["Systems Chalkboard"])

        # 3. Regular search returns 6 high-view new channels and omits trusted channel;
        #    trusted search returns 1 relevant lower-view video + 1 off-topic video.
        new_cands = [
            {
                "id": f"new_{i}",
                "title": f"TCP Congestion Control Lecture {i}",
                "description": "TCP congestion window and AIMD",
                "channel": f"NewChannel {i}",
                "duration": 600,
                "views": 200_000 + i * 10_000,
                "upload_date": 1760000000,
            }
            for i in range(6)
        ]
        trusted_cands = [
            {
                "id": "trusted_rel",
                "title": "TCP Congestion Control — Why Slow Start Exists",
                "description": "Worked packet loss example for TCP congestion window",
                "channel": "Systems Chalkboard",
                "duration": 1200,
                "views": 6_000,  # Lower views -> ranks outside top 4 by blend score alone
                "upload_date": 1600000000,
            },
            {
                "id": "trusted_offtopic",
                "title": "Sourdough Bread Baking Tips",
                "description": "Flour hydration and oven spring",
                "channel": "Systems Chalkboard",
                "duration": 500,
                "views": 90_000,
                "upload_date": 1760000000,
            },
        ]

        fetched_ids: list[str] = []

        def fake_search(q: str, max_results: int = 12):
            if "Systems Chalkboard" in q:
                return [dict(x) for x in trusted_cands]
            return [dict(x) for x in new_cands]

        def fake_fetch(vid: str, english_only: bool = True, timeout: float = 5.0):
            fetched_ids.append(vid)
            return (
                [
                    {"text": f"TCP congestion control slow start AIMD window example in {vid}", "start": float(i * 30), "duration": 30.0}
                    for i in range(8)
                ],
                "en",
            )

        with patch("ytsift.engine.check_invidious_is_up", return_value=True), patch(
            "ytsift.engine.search_with_invidious", side_effect=fake_search
        ), patch("ytsift.fetch.fetch_transcript_api", side_effect=fake_fetch):
            res = engine.search_and_rank(
                query="TCP congestion control",
                max_results=6,
                top_k=4,
                fetch_all=False,  # Even without --fetch-all, relevant trusted video must be fetched!
                fetch_gap_min=0.0,
                fetch_gap_max=0.0,
                db_path=self.db_path,
                quiet=True,
                pacing_file=pacing_file,
                live_lock_file=lock_file,
                cooldown_file=cd_file,
                trusted_file=self.trusted_path,
            )

        # Off-topic video from trusted channel was NEVER fetched or included
        self.assertNotIn("trusted_offtopic", fetched_ids)
        self.assertIn("trusted_rel", fetched_ids)

        # Relevant trusted video is ALWAYS included alongside newly discovered teachers
        result_ids = [r["video_id"] for r in res["results"]]
        self.assertIn("trusted_rel", result_ids)
        trusted_res = [r for r in res["results"] if r["trusted_channel"]]
        new_res = [r for r in res["results"] if not r["trusted_channel"]]
        self.assertEqual([r["video_id"] for r in trusted_res], ["trusted_rel"])
        self.assertGreaterEqual(len(new_res), 3)

        # 4. Reverse case: even when 5 trusted videos outrank all new videos (top_k=4),
        #    all 5 relevant trusted videos AND >=2 new teachers are still included!
        many_trusted = [
            {
                "id": f"tr_{i}",
                "title": f"TCP Congestion Control Deep Dive {i}",
                "description": "TCP congestion control",
                "channel": "Systems Chalkboard",
                "duration": 900,
                "views": 900_000,
                "upload_date": 1765000000,
            }
            for i in range(5)
        ]
        for v in many_trusted:
            sn = [{"text": f"TCP congestion control AIMD {v['id']}", "start": 0.0, "duration": 20.0}]
            engine.save_cached_transcript(v, sn, lang="en", db_path=self.db_path)
            engine.index_transcript_chunks(v["id"], sn, lang="en", db_path=self.db_path)

        with patch("ytsift.engine.check_invidious_is_up", return_value=True), patch(
            "ytsift.engine.search_with_invidious",
            side_effect=lambda q, max_results=12: [dict(x) for x in (many_trusted if "Systems Chalkboard" in q else new_cands)],
        ), patch("ytsift.fetch.fetch_transcript_api", side_effect=fake_fetch):
            res_many = engine.search_and_rank(
                query="TCP congestion control",
                max_results=6,
                top_k=4,
                fetch_all=True,
                fetch_gap_min=0.0,
                fetch_gap_max=0.0,
                db_path=self.db_path,
                quiet=True,
                pacing_file=pacing_file,
                live_lock_file=lock_file,
                cooldown_file=cd_file,
                trusted_file=self.trusted_path,
            )

        tr_many_ids = {r["video_id"] for r in res_many["results"] if r["trusted_channel"]}
        new_many_ids = {r["video_id"] for r in res_many["results"] if not r["trusted_channel"]}
        self.assertTrue({f"tr_{i}" for i in range(5)}.issubset(tr_many_ids))
        self.assertGreaterEqual(len(new_many_ids), 2)

        # 5. CLI --remove-trusted empties the list cleanly
        buf3 = io.StringIO()
        with redirect_stdout(buf3):
            self.assertEqual(cli_main(["--remove-trusted", "Systems Chalkboard", "--trusted-file", self.trusted_path, "--json"]), 0)
        self.assertEqual(json.loads(buf3.getvalue())["trusted_channels"], [])

    def test_version_mismatch_rejects_wrong_processor_keeps_comparison(self) -> None:
        from ytsift.rank import is_version_mismatch

        # 1. Processor & model mismatches rejected
        self.assertTrue(
            is_version_mismatch(
                "8086 stack operations push pop",
                "Stack in 8085 Microprocessor: PUSH & POP Instructions | 8085 Microprocessor",
            )
        )
        self.assertTrue(is_version_mismatch("8086 interrupts", "8051 Microcontroller Interrupts"))
        self.assertTrue(is_version_mismatch("ESP32 WiFi server", "ESP8266 WiFi Setup Tutorial"))
        self.assertTrue(is_version_mismatch("Python 3 asyncio", "Python 2.7 Async Networking"))
        self.assertTrue(is_version_mismatch("Vue 3 reactivity", "Vue 2 Reactivity Deep Dive"))
        self.assertTrue(is_version_mismatch("TLS 1.3 handshake", "TLS 1.2 Handshake Explained"))
        # Comparison that doesn't involve 8086 is still rejected
        self.assertTrue(is_version_mismatch("8086 architecture", "8085 vs Z80 Architecture Comparison"))

        # Generic title whose transcript talks repeatedly about 8085 (never 8086) is rejected
        self.assertTrue(
            is_version_mismatch(
                "8086 push pop stack",
                "Push and Pop Stack Operations Explained",
                transcript_text="In the 8085 microprocessor, 8085 push and pop operate on the 8085 stack pointer.",
            )
        )

        # 2. True matches & valid comparisons kept (even when ASR has typos or memory addresses)
        self.assertFalse(
            is_version_mismatch(
                "8086 push pop stack",
                "8086 PUSH & POP instructions",
                transcript_text="in this video of 886 instruction set we move 2050 into bx and discuss 486 later",
            )
        )
        self.assertFalse(is_version_mismatch("8086 architecture", "8085 vs 8086 Microprocessor Differences"))
        self.assertFalse(is_version_mismatch("Python 3 typing", "Migrating from Python 2 to Python 3"))
        self.assertFalse(is_version_mismatch("ARM7 pipeline", "ARM7TDMI 3-Stage Pipeline Explained"))
        self.assertFalse(is_version_mismatch("Python 3.12 tutorial", "Python 3 Tutorial for Beginners 2026"))

        # 3. End-to-end: 8085 video is skipped before fetch AND blocked from ranking on an 8086 query
        pacing_file = Path(self._tmp.name) / ".last_fetch_ts"
        lock_file = Path(self._tmp.name) / ".live_fetch.lock"
        cd_file = Path(self._tmp.name) / ".block_until"

        # Seed a cached 8085 video with high views + an 8086 video + an 8085-vs-8086 comparison
        v8085 = {"id": "vid_8085", "title": "Stack in 8085 Microprocessor: PUSH & POP", "description": "", "channel": "ChA", "duration": 900, "views": 900000, "upload_date": 1750000000}
        v8086 = {"id": "vid_8086", "title": "8086 PUSH and POP Instructions", "description": "", "channel": "ChB", "duration": 600, "views": 25000, "upload_date": 1750000000}
        vcmp = {"id": "vid_cmp", "title": "8085 vs 8086 Stack Comparison", "description": "", "channel": "ChC", "duration": 600, "views": 30000, "upload_date": 1750000000}
        v8085_uncached = {"id": "vid_8085_live", "title": "8085 Stack Pointer Tutorial", "description": "", "channel": "ChD", "duration": 600, "views": 500000, "upload_date": 1750000000}

        for v, txt in [
            (v8085, "8085 push and pop stack instructions in 8085 microprocessor"),
            (v8086, "8086 push and pop stack operations with SP and SS"),
            (vcmp, "comparing 8085 vs 8086 stack push and pop instructions"),
        ]:
            sn = [{"text": txt, "start": 0.0, "duration": 30.0}]
            engine.save_cached_transcript(v, sn, lang="en", db_path=self.db_path)
            engine.index_transcript_chunks(v["id"], sn, lang="en", db_path=self.db_path)

        live_calls: list[str] = []
        with patch("ytsift.engine.check_invidious_is_up", return_value=True), patch(
            "ytsift.engine.search_with_invidious",
            return_value=[dict(v8085), dict(v8086), dict(vcmp), dict(v8085_uncached)],
        ), patch("ytsift.fetch.fetch_transcript_api", side_effect=lambda vid, *a, **k: live_calls.append(vid)):
            res = engine.search_and_rank(
                query="8086 stack operations push pop",
                max_results=10,
                top_k=5,
                fetch_all=True,
                fetch_gap_min=0.0,
                fetch_gap_max=0.0,
                db_path=self.db_path,
                quiet=True,
                pacing_file=pacing_file,
                live_lock_file=lock_file,
                cooldown_file=cd_file,
                trusted_file=self.trusted_path,
            )

        # Uncached 8085 video wasn't even fetched; cached 8085 didn't rank; 8086 + comparison DID rank
        self.assertEqual(live_calls, [])
        result_ids = {r["video_id"] for r in res["results"]}
        self.assertNotIn("vid_8085", result_ids)
        self.assertNotIn("vid_8085_live", result_ids)
        self.assertEqual(result_ids, {"vid_8086", "vid_cmp"})

    def test_resume_saves_and_restores_all_query_phrasings(self) -> None:
        from youtube_transcript_api import IpBlocked
        from ytsift.cache import list_pending_queries

        pacing_file = Path(self._tmp.name) / ".last_fetch_ts"
        lock_file = Path(self._tmp.name) / ".live_fetch.lock"
        cd_file = Path(self._tmp.name) / ".block_until"

        phrasings = ["8086 stack operations", "8086 push pop instructions", "SS SP pointer register"]
        search_results = {
            phrasings[0]: [
                {"id": "rp_1", "title": "8086 Stack Basics", "description": "", "channel": "Ch1", "duration": 400, "views": 20000, "upload_date": 1750000000},
            ],
            phrasings[1]: [
                {"id": "rp_2", "title": "8086 Push Pop Deep Dive", "description": "", "channel": "Ch2", "duration": 400, "views": 25000, "upload_date": 1750000000},
            ],
            phrasings[2]: [
                {"id": "rp_3", "title": "8086 SS and SP Register", "description": "", "channel": "Ch3", "duration": 400, "views": 30000, "upload_date": 1750000000},
            ],
        }

        # Pass 1: rp_1 succeeds, rp_2 hits IpBlocked -> saves pending state + all 3 phrasings
        def fake_fetch_p1(vid: str, english_only: bool = True, timeout: float = 5.0):
            if vid == "rp_1":
                return ([{"text": "8086 stack operations explained", "start": 0.0, "duration": 20.0}], "en")
            raise IpBlocked(vid)

        with patch("ytsift.engine.check_invidious_is_up", return_value=True), patch(
            "ytsift.engine.search_with_invidious", side_effect=lambda q, max_results=12: [dict(x) for x in search_results.get(q, [])]
        ), patch("ytsift.fetch.fetch_transcript_api", side_effect=fake_fetch_p1):
            res1 = engine.search_and_rank(
                query=phrasings[0],
                queries=phrasings[1:],
                fetch_all=True,
                fetch_gap_min=0.0,
                fetch_gap_max=0.0,
                db_path=self.db_path,
                quiet=True,
                pacing_file=pacing_file,
                live_lock_file=lock_file,
                cooldown_file=cd_file,
                trusted_file=self.trusted_path,
            )

        self.assertTrue(res1["provisional"])
        self.assertEqual(res1["queries"], phrasings)
        pending_list = list_pending_queries(db_path=self.db_path)
        self.assertEqual(len(pending_list), 1)
        self.assertEqual(pending_list[0]["queries"], phrasings)

        # Clear cooldown and resume WITHOUT passing any queries -> all 3 phrasings restored!
        cd_file.unlink()

        def fake_fetch_p2(vid: str, english_only: bool = True, timeout: float = 5.0):
            if vid == "rp_3":
                # Matches ONLY phrasing #3 ("SS SP pointer register"), not phrasing #1!
                return ([{"text": "8086 SS SP pointer register addressing", "start": 0.0, "duration": 20.0}], "en")
            return ([{"text": "8086 push pop instructions example", "start": 0.0, "duration": 20.0}], "en")

        with patch("ytsift.engine.check_invidious_is_up", return_value=False), patch(
            "ytsift.fetch.fetch_transcript_api", side_effect=fake_fetch_p2
        ):
            res2 = engine.search_and_rank(
                query="",
                resume=True,
                top_k=5,
                fetch_gap_min=0.0,
                fetch_gap_max=0.0,
                db_path=self.db_path,
                quiet=True,
                pacing_file=pacing_file,
                live_lock_file=lock_file,
                cooldown_file=cd_file,
                trusted_file=self.trusted_path,
            )

        self.assertFalse(res2["provisional"])
        self.assertEqual(res2["queries"], phrasings)
        # Video matching ONLY phrasing #3 ranks because all phrasings were restored!
        self.assertIn("rp_3", {r["video_id"] for r in res2["results"]})

    def test_skill_md_teacher_rubric_and_neutral_defaults(self) -> None:
        from ytsift.trusted import load_trusted_channels

        repo_root = Path(__file__).resolve().parent.parent
        skill_text = (repo_root / "SKILL.md").read_text(encoding="utf-8")
        skill_l = skill_text.lower()
        self.assertIn("read the syllabus", skill_l)
        self.assertIn("ask preferences once", skill_l)
        self.assertIn("language variations", skill_l)
        self.assertIn("promising teacher", skill_l)
        self.assertIn("reject off-topic results", skill_l)
        self.assertIn("evidence is weak", skill_l)
        self.assertIn("explains *why*", skill_l)
        self.assertIn("works through examples", skill_l)
        self.assertIn("builds on earlier ideas", skill_l)
        self.assertIn("quote a short verbatim line", skill_l)
        # Missing config file starts empty (no hardcoded teachers)
        self.assertEqual(load_trusted_channels(trusted_file=Path(self._tmp.name) / "nonexistent.json"), [])
        # Unused Invidious caption code is gone from fetch.py
        fetch_src = (repo_root / "src" / "ytsift" / "fetch.py").read_text(encoding="utf-8")
        self.assertNotIn("fetch_transcript_invidious", fetch_src)
        self.assertNotIn("_parse_webvtt", fetch_src)


if __name__ == "__main__":
    unittest.main()
