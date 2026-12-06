"""Immutable raw payload archive and canonical Parquet normalizer store."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd


class RawAndNormalizedStore:
    """Manages immutable raw payloads and deduplicated normalized Parquet tables."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.raw_dir = data_dir / "raw"
        self.norm_dir = data_dir / "normalized"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.norm_dir.mkdir(parents=True, exist_ok=True)

    @property
    def market_parquet(self) -> Path:
        return self.norm_dir / "market_observations.parquet"

    @property
    def macro_parquet(self) -> Path:
        return self.norm_dir / "macro_observations.parquet"

    @property
    def ibja_parquet(self) -> Path:
        return self.norm_dir / "ibja_spot.parquet"

    def archive_raw(self, source_id: str, as_of: date, raw_bytes: bytes, ext: str = "dat") -> Path:
        out_dir = self.raw_dir / source_id / f"yyyy={as_of.year:04d}" / f"mm={as_of.month:02d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        out_path = out_dir / f"{as_of.isoformat()}_{ts}.{ext}"
        out_path.write_bytes(raw_bytes)
        return out_path

    def upsert_market_observations(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        new_df = pd.DataFrame(rows)
        new_df["session_date"] = pd.to_datetime(new_df["session_date"]).dt.date
        new_df["expiry_date"] = pd.to_datetime(new_df["expiry_date"]).dt.date
        if self.market_parquet.exists():
            existing = pd.read_parquet(self.market_parquet)
            combined = pd.concat([existing, new_df], ignore_index=True)
        else:
            combined = new_df
        combined = combined.drop_duplicates(subset=["contract_id", "session_date"], keep="last")
        combined = combined.sort_values(["instrument_id", "session_date", "expiry_date"]).reset_index(drop=True)
        combined.to_parquet(self.market_parquet, index=False)
        return len(new_df)

    def upsert_macro_observations(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        new_df = pd.DataFrame(rows)
        new_df["observation_date"] = pd.to_datetime(new_df["observation_date"]).dt.date
        new_df["published_at_utc"] = pd.to_datetime(new_df["published_at_utc"], utc=True)
        if self.macro_parquet.exists():
            existing = pd.read_parquet(self.macro_parquet)
            existing["published_at_utc"] = pd.to_datetime(existing["published_at_utc"], utc=True)
            combined = pd.concat([existing, new_df], ignore_index=True)
        else:
            combined = new_df
        combined = combined.drop_duplicates(subset=["series_id", "observation_date", "vintage_id"], keep="last")
        combined = combined.sort_values(["series_id", "observation_date"]).reset_index(drop=True)
        combined.to_parquet(self.macro_parquet, index=False)
        return len(new_df)

    def upsert_ibja_spot(self, rows: list[dict[str, Any]]) -> int:
        """Persist display-only IBJA physical spot rates separately from ML tables."""
        if not rows:
            return 0
        new_df = pd.DataFrame(rows)
        new_df["session_date"] = pd.to_datetime(new_df["session_date"]).dt.date
        if self.ibja_parquet.exists():
            existing = pd.read_parquet(self.ibja_parquet)
            combined = pd.concat([existing, new_df], ignore_index=True)
        else:
            combined = new_df
        combined = combined.drop_duplicates(subset=["session_date"], keep="last")
        combined = combined.sort_values("session_date").reset_index(drop=True)
        combined.to_parquet(self.ibja_parquet, index=False)
        return len(new_df)

    def query_duckdb(self, sql: str, read_only: bool = True) -> pd.DataFrame:
        con = duckdb.connect(database=":memory:", read_only=False if read_only else False)
        try:
            return con.execute(sql).df()
        finally:
            con.close()
