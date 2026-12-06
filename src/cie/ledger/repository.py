"""SQLAlchemy append-only Forecast Accountability Ledger, Model Registry, and AuditLog (SQLite WAL)."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    event,
    select,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from cie.domain.models import (
    ApprovalState,
    DriverAttribution,
    EngineRole,
    ForecastRecord,
    ForecastStatus,
    QualityStatus,
)


class Base(DeclarativeBase):
    pass


class DataSourceRow(Base):
    __tablename__ = "data_source"
    source_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    provider_name: Mapped[str] = mapped_column(String(128))
    allow_ml_training: Mapped[bool] = mapped_column(Boolean)
    allow_commercial_display: Mapped[bool] = mapped_column(Boolean)
    allow_redistribution: Mapped[bool] = mapped_column(Boolean)
    expected_cadence: Mapped[str] = mapped_column(String(32))


class IngestionRunRow(Base):
    __tablename__ = "ingestion_run"
    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_id: Mapped[str] = mapped_column(ForeignKey("data_source.source_id"), index=True)
    started_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    finished_at_utc: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(String(24))
    rows_in: Mapped[int] = mapped_column(Integer, default=0)
    rows_upserted: Mapped[int] = mapped_column(Integer, default=0)
    raw_path: Mapped[str] = mapped_column(String(512), default="")
    error_detail: Mapped[str] = mapped_column(Text, default="")


class DataQualityIssueRow(Base):
    __tablename__ = "data_quality_issue"
    issue_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_id: Mapped[str] = mapped_column(String(64), index=True)
    source_id: Mapped[str] = mapped_column(String(64), index=True)
    session_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    rule_code: Mapped[str] = mapped_column(String(64))
    severity: Mapped[str] = mapped_column(String(16))
    detail: Mapped[str] = mapped_column(Text)
    resolved_at_utc: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ModelVersionRow(Base):
    __tablename__ = "model_version"
    model_version_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    engine_plugin_id: Mapped[str] = mapped_column(String(64), index=True)
    instrument_id: Mapped[str] = mapped_column(String(64), index=True)
    horizon_td: Mapped[int] = mapped_column(Integer)
    feature_version: Mapped[str] = mapped_column(String(32))
    git_commit: Mapped[str] = mapped_column(String(64))
    train_cutoff_date: Mapped[date] = mapped_column(Date)
    approval_state: Mapped[str] = mapped_column(String(24))
    artefact_path: Mapped[str] = mapped_column(String(512))


class ExperimentRunRow(Base):
    __tablename__ = "experiment_run"
    exp_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    instrument_id: Mapped[str] = mapped_column(String(64), index=True)
    horizon_td: Mapped[int] = mapped_column(Integer)
    model_version_id: Mapped[str] = mapped_column(ForeignKey("model_version.model_version_id"))
    feature_version: Mapped[str] = mapped_column(String(32))
    git_commit: Mapped[str] = mapped_column(String(64))
    seed: Mapped[int] = mapped_column(Integer)
    train_start: Mapped[date] = mapped_column(Date)
    holdout_end: Mapped[date] = mapped_column(Date)
    metrics_json: Mapped[str] = mapped_column(Text)
    passed_gate: Mapped[bool] = mapped_column(Boolean)


class ForecastRow(Base):
    __tablename__ = "forecast"
    forecast_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    created_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    as_of_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    instrument_id: Mapped[str] = mapped_column(String(64), index=True)
    horizon_td: Mapped[int] = mapped_column(Integer, index=True)
    target_date: Mapped[date] = mapped_column(Date, index=True)
    ref_price: Mapped[float] = mapped_column(Float)
    pred_log_ret_p10: Mapped[float] = mapped_column(Float)
    pred_log_ret_p50: Mapped[float] = mapped_column(Float)
    pred_log_ret_p90: Mapped[float] = mapped_column(Float)
    pred_price_p10: Mapped[float] = mapped_column(Float)
    pred_price_p50: Mapped[float] = mapped_column(Float)
    pred_price_p90: Mapped[float] = mapped_column(Float)
    dir_prob_up: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_version_id: Mapped[str] = mapped_column(ForeignKey("model_version.model_version_id"))
    engine_role: Mapped[str] = mapped_column(String(24))
    data_quality_flag: Mapped[str] = mapped_column(String(16))
    top_drivers_json: Mapped[str] = mapped_column(Text, default="[]")
    status: Mapped[str] = mapped_column(String(24), index=True)
    metadata_json: Mapped[str] = mapped_column(Text, default="{}")


class ForecastOutcomeRow(Base):
    __tablename__ = "forecast_outcome"
    forecast_id: Mapped[str] = mapped_column(ForeignKey("forecast.forecast_id"), primary_key=True)
    scored_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    actual_price: Mapped[float] = mapped_column(Float)
    actual_log_ret: Mapped[float] = mapped_column(Float)
    abs_err: Mapped[float] = mapped_column(Float)
    sq_err: Mapped[float] = mapped_column(Float)
    pinball_loss_mean: Mapped[float] = mapped_column(Float)
    covered_80pct: Mapped[bool] = mapped_column(Boolean)


class AuditLogRow(Base):
    __tablename__ = "audit_log"
    audit_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    occurred_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    actor: Mapped[str] = mapped_column(String(64))
    action: Mapped[str] = mapped_column(String(32))
    entity_id: Mapped[str] = mapped_column(String(96))
    payload_json: Mapped[str] = mapped_column(Text)


SQLITE_IMMUTABILITY_TRIGGERS = [
    """
    CREATE TRIGGER IF NOT EXISTS trg_forecast_immutable_update
    BEFORE UPDATE ON forecast
    FOR EACH ROW
    WHEN (
        OLD.created_at_utc != NEW.created_at_utc OR
        OLD.as_of_utc != NEW.as_of_utc OR
        OLD.instrument_id != NEW.instrument_id OR
        OLD.horizon_td != NEW.horizon_td OR
        OLD.target_date != NEW.target_date OR
        OLD.ref_price != NEW.ref_price OR
        OLD.pred_log_ret_p10 != NEW.pred_log_ret_p10 OR
        OLD.pred_log_ret_p50 != NEW.pred_log_ret_p50 OR
        OLD.pred_log_ret_p90 != NEW.pred_log_ret_p90 OR
        OLD.pred_price_p10 != NEW.pred_price_p10 OR
        OLD.pred_price_p50 != NEW.pred_price_p50 OR
        OLD.pred_price_p90 != NEW.pred_price_p90 OR
        OLD.model_version_id != NEW.model_version_id OR
        OLD.engine_role != NEW.engine_role
    )
    BEGIN
        SELECT RAISE(ABORT, 'FORECAST ledger predictions and lineage are immutable');
    END;
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_forecast_no_delete
    BEFORE DELETE ON forecast
    BEGIN
        SELECT RAISE(ABORT, 'FORECAST ledger rows cannot be deleted');
    END;
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_audit_no_update
    BEFORE UPDATE ON audit_log
    BEGIN
        SELECT RAISE(ABORT, 'AUDIT_LOG rows are immutable');
    END;
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_audit_no_delete
    BEFORE DELETE ON audit_log
    BEGIN
        SELECT RAISE(ABORT, 'AUDIT_LOG rows cannot be deleted');
    END;
    """,
]


class LedgerRepository:
    """Repository wrapping SQLite (WAL) or PostgreSQL ledger persistence."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{self.db_path.as_posix()}", future=True)

        @event.listens_for(self.engine, "connect")
        def _set_sqlite_pragma(dbapi_conn: Any, _rec: Any) -> None:
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA foreign_keys=ON;")
            cur.execute("PRAGMA busy_timeout=5000;")
            cur.close()

        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False)

    def init_db(self) -> None:
        Base.metadata.create_all(self.engine)
        with self.engine.begin() as conn:
            for ddl in SQLITE_IMMUTABILITY_TRIGGERS:
                conn.execute(text(ddl))

    def hot_backup(self, backups_dir: Path, keep_last: int = 30) -> Path:
        backups_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        dest = backups_dir / f"cie_ledger_{stamp}.db"
        if self.db_path.exists():
            src = sqlite3.connect(self.db_path)
            dst = sqlite3.connect(dest)
            with dst:
                src.backup(dst)
            dst.close()
            src.close()
        all_bks = sorted(backups_dir.glob("cie_ledger_*.db"))
        for old in all_bks[:-keep_last]:
            old.unlink(missing_ok=True)
        return dest

    def sync_data_sources(self, policies: dict[str, Any]) -> None:
        with self.SessionLocal() as sess:
            for sid, pol in policies.items():
                existing = sess.get(DataSourceRow, sid)
                if existing is None:
                    sess.add(
                        DataSourceRow(
                            source_id=sid,
                            provider_name=pol.provider_name,
                            allow_ml_training=pol.allow_ml_training,
                            allow_commercial_display=pol.allow_commercial_display,
                            allow_redistribution=pol.allow_redistribution,
                            expected_cadence=pol.expected_cadence,
                        )
                    )
            sess.commit()

    def record_ingestion_run(
        self,
        source_id: str,
        status: str,
        rows_in: int = 0,
        rows_upserted: int = 0,
        raw_path: str = "",
        error_detail: str = "",
    ) -> str:
        run_id = f"run_{uuid4().hex[:12]}"
        now = datetime.now(UTC)
        with self.SessionLocal() as sess:
            sess.add(
                IngestionRunRow(
                    run_id=run_id,
                    source_id=source_id,
                    started_at_utc=now,
                    finished_at_utc=now,
                    status=status,
                    rows_in=rows_in,
                    rows_upserted=rows_upserted,
                    raw_path=raw_path,
                    error_detail=error_detail,
                )
            )
            sess.commit()
        return run_id

    def record_quality_issues(self, run_id: str, issues: list[Any]) -> None:
        if not issues:
            return
        with self.SessionLocal() as sess:
            for iss in issues:
                sess.add(
                    DataQualityIssueRow(
                        issue_id=f"dq_{uuid4().hex[:12]}",
                        run_id=run_id,
                        source_id=iss.source_id,
                        session_date=iss.session_date,
                        rule_code=iss.rule_code,
                        severity=iss.severity,
                        detail=iss.detail,
                    )
                )
            sess.commit()

    def register_model_version(
        self,
        model_version_id: str,
        engine_plugin_id: str,
        instrument_id: str,
        horizon_td: int,
        feature_version: str,
        git_commit: str,
        train_cutoff_date: date,
        approval_state: ApprovalState,
        artefact_path: str,
    ) -> None:
        with self.SessionLocal() as sess:
            row = sess.get(ModelVersionRow, model_version_id)
            if row is None:
                sess.add(
                    ModelVersionRow(
                        model_version_id=model_version_id,
                        engine_plugin_id=engine_plugin_id,
                        instrument_id=instrument_id,
                        horizon_td=horizon_td,
                        feature_version=feature_version,
                        git_commit=git_commit,
                        train_cutoff_date=train_cutoff_date,
                        approval_state=approval_state.value,
                        artefact_path=artefact_path,
                    )
                )
            else:
                row.approval_state = approval_state.value
                row.artefact_path = artefact_path
            sess.commit()

    def promote_model(self, model_version_id: str, actor: str = "owner") -> None:
        with self.SessionLocal() as sess:
            target = sess.get(ModelVersionRow, model_version_id)
            if target is None:
                raise ValueError(f"Unknown model_version_id '{model_version_id}'")
            # Demote current CHAMPION for same (instrument_id, horizon_td)
            stmt = select(ModelVersionRow).where(
                ModelVersionRow.instrument_id == target.instrument_id,
                ModelVersionRow.horizon_td == target.horizon_td,
                ModelVersionRow.approval_state == ApprovalState.CHAMPION.value,
            )
            prev_champions = sess.scalars(stmt).all()
            prev_ids = [p.model_version_id for p in prev_champions if p.model_version_id != model_version_id]
            for prev in prev_champions:
                prev.approval_state = ApprovalState.RETIRED.value
            target.approval_state = ApprovalState.CHAMPION.value
            sess.add(
                AuditLogRow(
                    audit_id=f"aud_{uuid4().hex[:12]}",
                    occurred_at_utc=datetime.now(UTC),
                    actor=actor,
                    action="PROMOTE",
                    entity_id=model_version_id,
                    payload_json=json.dumps({"demoted": prev_ids}),
                )
            )
            sess.commit()

    def rollback_model(self, instrument_id: str, horizon_td: int, actor: str = "owner") -> str:
        with self.SessionLocal() as sess:
            curr = sess.scalars(
                select(ModelVersionRow).where(
                    ModelVersionRow.instrument_id == instrument_id,
                    ModelVersionRow.horizon_td == horizon_td,
                    ModelVersionRow.approval_state == ApprovalState.CHAMPION.value,
                )
            ).first()
            prev = sess.scalars(
                select(ModelVersionRow)
                .where(
                    ModelVersionRow.instrument_id == instrument_id,
                    ModelVersionRow.horizon_td == horizon_td,
                    ModelVersionRow.approval_state == ApprovalState.RETIRED.value,
                )
                .order_by(ModelVersionRow.train_cutoff_date.desc())
            ).first()
            if prev is None:
                raise ValueError("No previous RETIRED model version available for rollback.")
            if curr is not None:
                curr.approval_state = ApprovalState.RETIRED.value
            prev.approval_state = ApprovalState.CHAMPION.value
            sess.add(
                AuditLogRow(
                    audit_id=f"aud_{uuid4().hex[:12]}",
                    occurred_at_utc=datetime.now(UTC),
                    actor=actor,
                    action="ROLLBACK",
                    entity_id=prev.model_version_id,
                    payload_json=json.dumps({"retired": curr.model_version_id if curr else None}),
                )
            )
            sess.commit()
            return prev.model_version_id

    def append_forecast(self, rec: ForecastRecord) -> None:
        with self.SessionLocal() as sess:
            sess.add(
                ForecastRow(
                    forecast_id=rec.forecast_id,
                    created_at_utc=rec.created_at_utc,
                    as_of_utc=rec.as_of_utc,
                    instrument_id=rec.instrument_id,
                    horizon_td=rec.horizon_td,
                    target_date=rec.target_date,
                    ref_price=rec.ref_price,
                    pred_log_ret_p10=rec.pred_log_ret_p10,
                    pred_log_ret_p50=rec.pred_log_ret_p50,
                    pred_log_ret_p90=rec.pred_log_ret_p90,
                    pred_price_p10=rec.pred_price_p10,
                    pred_price_p50=rec.pred_price_p50,
                    pred_price_p90=rec.pred_price_p90,
                    dir_prob_up=rec.dir_prob_up,
                    model_version_id=rec.model_version_id,
                    engine_role=rec.engine_role.value,
                    data_quality_flag=rec.data_quality_flag.value,
                    top_drivers_json=json.dumps([d.model_dump() for d in rec.top_drivers]),
                    status=rec.status.value,
                    metadata_json=json.dumps(rec.metadata),
                )
            )
            sess.commit()

    def record_blocked_audit(self, instrument_id: str, reason_code: str, detail: str) -> None:
        with self.SessionLocal() as sess:
            sess.add(
                AuditLogRow(
                    audit_id=f"aud_{uuid4().hex[:12]}",
                    occurred_at_utc=datetime.now(UTC),
                    actor="system_gate",
                    action="FORECAST_BLOCKED",
                    entity_id=instrument_id,
                    payload_json=json.dumps({"reason_code": reason_code, "detail": detail}),
                )
            )
            sess.commit()

    def save_experiment_run(
        self,
        instrument_id: str,
        horizon_td: int,
        model_version_id: str,
        feature_version: str,
        git_commit: str,
        seed: int,
        train_start: date,
        holdout_end: date,
        metrics: dict[str, Any],
        passed_gate: bool,
    ) -> str:
        exp_id = f"exp_{uuid4().hex[:12]}"
        with self.SessionLocal() as sess:
            sess.add(
                ExperimentRunRow(
                    exp_id=exp_id,
                    instrument_id=instrument_id,
                    horizon_td=horizon_td,
                    model_version_id=model_version_id,
                    feature_version=feature_version,
                    git_commit=git_commit,
                    seed=seed,
                    train_start=train_start,
                    holdout_end=holdout_end,
                    metrics_json=json.dumps(metrics),
                    passed_gate=passed_gate,
                )
            )
            sess.commit()
        return exp_id

    @staticmethod
    def row_to_forecast(row: ForecastRow) -> ForecastRecord:
        drivers = [DriverAttribution(**d) for d in json.loads(row.top_drivers_json or "[]")]
        return ForecastRecord(
            forecast_id=row.forecast_id,
            created_at_utc=row.created_at_utc,
            as_of_utc=row.as_of_utc,
            instrument_id=row.instrument_id,
            horizon_td=row.horizon_td,
            target_date=row.target_date,
            ref_price=row.ref_price,
            pred_log_ret_p10=row.pred_log_ret_p10,
            pred_log_ret_p50=row.pred_log_ret_p50,
            pred_log_ret_p90=row.pred_log_ret_p90,
            pred_price_p10=row.pred_price_p10,
            pred_price_p50=row.pred_price_p50,
            pred_price_p90=row.pred_price_p90,
            dir_prob_up=row.dir_prob_up,
            model_version_id=row.model_version_id,
            engine_role=EngineRole(row.engine_role),
            data_quality_flag=QualityStatus(row.data_quality_flag),
            top_drivers=drivers,
            status=ForecastStatus(row.status),
            metadata=json.loads(row.metadata_json or "{}"),
        )

    def get_latest_forecast(
        self,
        instrument_id: str,
        horizon_td: int,
        role: EngineRole = EngineRole.CHAMPION,
    ) -> ForecastRecord | None:
        with self.SessionLocal() as sess:
            row = sess.scalars(
                select(ForecastRow)
                .where(
                    ForecastRow.instrument_id == instrument_id,
                    ForecastRow.horizon_td == horizon_td,
                    ForecastRow.engine_role == role.value,
                )
                .order_by(ForecastRow.as_of_utc.desc())
            ).first()
            return self.row_to_forecast(row) if row else None

    def list_open_defects(self) -> list[dict[str, Any]]:
        with self.SessionLocal() as sess:
            rows = sess.scalars(
                select(DataQualityIssueRow)
                .where(DataQualityIssueRow.resolved_at_utc.is_(None))
                .order_by(DataQualityIssueRow.session_date.desc())
            ).all()
            return [
                {
                    "issue_id": r.issue_id,
                    "run_id": r.run_id,
                    "source_id": r.source_id,
                    "session_date": r.session_date.isoformat() if r.session_date else None,
                    "rule_code": r.rule_code,
                    "severity": r.severity,
                    "detail": r.detail,
                }
                for r in rows
            ]

    def resolve_defect(self, issue_id: str, actor: str = "owner", note: str = "resolved") -> bool:
        now = datetime.now(UTC)
        with self.SessionLocal() as sess:
            row = sess.get(DataQualityIssueRow, issue_id)
            if row is None:
                return False
            row.resolved_at_utc = now
            sess.add(
                AuditLogRow(
                    audit_id=f"aud_{uuid4().hex[:12]}",
                    occurred_at_utc=now,
                    actor=actor,
                    action="DEFECT_RESOLVED",
                    entity_id=issue_id,
                    payload_json=json.dumps({"note": note, "source_id": row.source_id}),
                )
            )
            sess.commit()
            return True

    def resolve_source_defects(self, source_id: str) -> int:
        now = datetime.now(UTC)
        with self.SessionLocal() as sess:
            open_rows = sess.scalars(
                select(DataQualityIssueRow).where(
                    DataQualityIssueRow.source_id == source_id,
                    DataQualityIssueRow.resolved_at_utc.is_(None),
                )
            ).all()
            for r in open_rows:
                r.resolved_at_utc = now
            sess.commit()
            return len(open_rows)

    def get_session(self) -> Session:
        return self.SessionLocal()
