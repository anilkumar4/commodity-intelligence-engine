"""Initial CIE Ledger tables and SQLite immutability triggers.

Revision ID: 0001_initial_ledger
Revises:
Create Date: 2026-12-06
"""

from __future__ import annotations

from alembic import op

from cie.ledger.repository import Base, SQLITE_IMMUTABILITY_TRIGGERS

revision = "0001_initial_ledger"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    Base.metadata.create_all(bind=bind)
    for ddl in SQLITE_IMMUTABILITY_TRIGGERS:
        op.execute(ddl)


def downgrade() -> None:
    for trg in (
        "trg_forecast_immutable_update",
        "trg_forecast_no_delete",
        "trg_audit_no_update",
        "trg_audit_no_delete",
    ):
        op.execute(f"DROP TRIGGER IF EXISTS {trg};")
    Base.metadata.drop_all(bind=op.get_bind())
