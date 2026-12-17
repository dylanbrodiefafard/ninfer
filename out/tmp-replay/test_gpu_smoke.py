"""Offline tests for the host-local GPU gate window."""

import os
import unittest
from datetime import datetime
from time import tzset
from unittest.mock import patch
from zoneinfo import ZoneInfo

from gpu_smoke import host_zone, work_deadline


class WorkDeadlineTest(unittest.TestCase):
    zone = ZoneInfo("America/Chicago")

    def stamp(self, day, hour=0, minute=0, second=0, *, month=12):
        return datetime(2026, month, day, hour, minute, second, tzinfo=self.zone).timestamp()

    def test_weekday_morning_cap_includes_cleanup(self):
        self.assertEqual(work_deadline(self.stamp(14), self.zone), self.stamp(14, 0, 19))
        self.assertEqual(work_deadline(self.stamp(18, 8, 15), self.zone), self.stamp(18, 8, 34))

    def test_cutoff_is_local_and_reserves_cleanup(self):
        for month, day in ((7, 6), (12, 14)):
            with self.subTest(month=month):
                start = self.stamp(day, 9, 8, 59, month=month)
                self.assertEqual(work_deadline(start, self.zone), start + 1)
                with self.assertRaisesRegex(RuntimeError, "no time before"):
                    work_deadline(start + 1, self.zone)

    def test_evening_and_weekend_starts_use_the_next_weekday_handoff(self):
        # Sunday 05:00, Saturday 00:00, Monday 09:10 and Monday 23:00 all run a full slot.
        for start in (self.stamp(13, 5), self.stamp(19), self.stamp(14, 9, 10), self.stamp(14, 23)):
            with self.subTest(start=start):
                self.assertEqual(work_deadline(start, self.zone), start + 19 * 60)

    def test_host_clock_ignores_tz(self):
        instant = self.stamp(14, 11)
        offsets = []
        try:
            for override in ("UTC0", "JST-9"):
                with patch.dict(os.environ, {"TZ": override}):
                    tzset()
                    offsets.append(datetime.fromtimestamp(instant, host_zone()).utcoffset())
        finally:
            tzset()
        self.assertEqual(*offsets)
