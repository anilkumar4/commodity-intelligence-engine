"""Exchange trading calendar & DST-aware session close timestamps (IST/ET/UTC)."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
NEW_YORK = ZoneInfo("America/New_York")


class ExchangeCalendar:
    """Deterministic trading calendar supporting holidays, trading-day steps, and DST cutoffs."""

    def __init__(self, holidays: set[date] | None = None) -> None:
        self.holidays: set[date] = holidays or set()

    def is_trading_day(self, day: date) -> bool:
        return day.weekday() < 5 and day not in self.holidays

    def add_trading_days(self, start: date, n_days: int) -> date:
        """Advance or rewind `n_days` exchange trading days."""
        step = 1 if n_days >= 0 else -1
        remaining = abs(n_days)
        curr = start
        while remaining > 0:
            curr += timedelta(days=step)
            if self.is_trading_day(curr):
                remaining -= 1
        return curr

    def trading_days_between(self, earlier: date, later: date) -> int:
        """Count trading days strictly after `earlier` up to and including `later`."""
        if later <= earlier:
            return 0
        count = 0
        curr = earlier
        while curr < later:
            curr += timedelta(days=1)
            if self.is_trading_day(curr):
                count += 1
        return count

    @staticmethod
    def is_us_dst(day: date) -> bool:
        """Check whether America/New_York observes Daylight Saving Time on `day`."""
        dt = datetime(day.year, day.month, day.day, 12, 0, tzinfo=NEW_YORK)
        dst = dt.dst()
        return dst is not None and dst > timedelta(0)

    @classmethod
    def mcx_close_utc(cls, session_date: date) -> datetime:
        """Return exact MCX bullion EOD close in UTC (23:30 IST in US DST, 23:55 IST winter)."""
        close_ist = time(23, 30) if cls.is_us_dst(session_date) else time(23, 55)
        dt_ist = datetime.combine(session_date, close_ist, tzinfo=IST)
        return dt_ist.astimezone(UTC)

    @staticmethod
    def comex_settlement_utc(session_date: date) -> datetime:
        """Return COMEX Gold/Silver 13:30 ET settlement timestamp in UTC."""
        dt_et = datetime.combine(session_date, time(13, 30), tzinfo=NEW_YORK)
        return dt_et.astimezone(UTC)

    @staticmethod
    def cftc_release_utc(tuesday_snapshot: date) -> datetime:
        """Return CFTC COT public release timestamp (Friday 15:30 ET in UTC)."""
        days_to_fri = (4 - tuesday_snapshot.weekday()) % 7
        friday = tuesday_snapshot + timedelta(days=days_to_fri)
        dt_et = datetime.combine(friday, time(15, 30), tzinfo=NEW_YORK)
        return dt_et.astimezone(UTC)
