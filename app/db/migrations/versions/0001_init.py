"""init schema

Revision ID: 0001_init
Revises: None
Create Date: 2026-02-22
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql


revision = "0001_init"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "patients",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("demographics_json", postgresql.JSONB, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
    )

    op.create_table(
        "runs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("patient_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("patients.id"), nullable=False),
        sa.Column("input_json", postgresql.JSONB, nullable=False),
        sa.Column("status", sa.Text, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_runs_patient_id", "runs", ["patient_id"])

    op.create_table(
        "evidence_docs",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("source", sa.Text, nullable=False),
        sa.Column("title", sa.Text, nullable=False),
        sa.Column("uri", sa.Text, nullable=False),
        sa.Column("ingested_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
    )

    op.create_table(
        "evidence_chunks",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("doc_id", sa.BigInteger, sa.ForeignKey("evidence_docs.id"), nullable=False),
        sa.Column("page", sa.Integer, nullable=False),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("embedding", Vector(384), nullable=False),
        sa.Column("chunk_hash", sa.Text, nullable=False),
    )
    op.create_index("ix_evidence_chunks_doc_page", "evidence_chunks", ["doc_id", "page"])
    op.create_index("ix_evidence_chunks_chunk_hash", "evidence_chunks", ["chunk_hash"], unique=True)
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_evidence_chunks_embedding_ivfflat "
        "ON evidence_chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)"
    )

    op.create_table(
        "run_evidence",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("run_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("runs.id"), nullable=False),
        sa.Column("chunk_id", sa.BigInteger, sa.ForeignKey("evidence_chunks.id"), nullable=False),
        sa.Column("retrieval_score", sa.Float, nullable=False),
    )
    op.create_index("ix_run_evidence_run_id", "run_evidence", ["run_id"])

    op.create_table(
        "model_scores",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("run_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("runs.id"), nullable=False),
        sa.Column("model_name", sa.Text, nullable=False),
        sa.Column("model_version", sa.Text, nullable=False),
        sa.Column("scores_json", postgresql.JSONB, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
    )
    op.create_index("ix_model_scores_run_id", "model_scores", ["run_id"])

    op.create_table(
        "counterfactuals",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("run_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("runs.id"), nullable=False),
        sa.Column("scenario_name", sa.Text, nullable=False),
        sa.Column("change_json", postgresql.JSONB, nullable=False),
        sa.Column("risk_before_json", postgresql.JSONB, nullable=False),
        sa.Column("risk_after_json", postgresql.JSONB, nullable=False),
        sa.Column("delta_json", postgresql.JSONB, nullable=False),
        sa.Column("rationale_json", postgresql.JSONB, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
    )
    op.create_index("ix_counterfactuals_run_id", "counterfactuals", ["run_id"])

    op.create_table(
        "outputs",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("run_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("runs.id"), nullable=False),
        sa.Column("report_json", postgresql.JSONB, nullable=False),
        sa.Column("fhir_bundle_json", postgresql.JSONB, nullable=False),
        sa.Column("confidence_json", postgresql.JSONB, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
    )
    op.create_index("ix_outputs_run_id", "outputs", ["run_id"], unique=True)

    op.create_table(
        "audit_events",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("run_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("runs.id"), nullable=False),
        sa.Column("seq", sa.Integer, nullable=False),
        sa.Column("agent_name", sa.Text, nullable=False),
        sa.Column("action", sa.Text, nullable=False),
        sa.Column("inputs_json", postgresql.JSONB, nullable=False),
        sa.Column("outputs_json", postgresql.JSONB, nullable=False),
        sa.Column("evidence_chunk_ids_json", postgresql.JSONB, nullable=False),
        sa.Column("model_meta_json", postgresql.JSONB, nullable=False),
        sa.Column("timestamp", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.Column("prev_hash", sa.Text, nullable=False),
        sa.Column("event_hash", sa.Text, nullable=False),
        sa.UniqueConstraint("run_id", "seq", name="uq_audit_events_run_seq"),
    )
    op.create_index("ix_audit_events_run_id", "audit_events", ["run_id"])


def downgrade() -> None:
    op.drop_index("ix_audit_events_run_id", table_name="audit_events")
    op.drop_table("audit_events")
    op.drop_index("ix_outputs_run_id", table_name="outputs")
    op.drop_table("outputs")
    op.drop_index("ix_counterfactuals_run_id", table_name="counterfactuals")
    op.drop_table("counterfactuals")
    op.drop_index("ix_model_scores_run_id", table_name="model_scores")
    op.drop_table("model_scores")
    op.drop_index("ix_run_evidence_run_id", table_name="run_evidence")
    op.drop_table("run_evidence")
    op.execute("DROP INDEX IF EXISTS ix_evidence_chunks_embedding_ivfflat")
    op.drop_index("ix_evidence_chunks_chunk_hash", table_name="evidence_chunks")
    op.drop_index("ix_evidence_chunks_doc_page", table_name="evidence_chunks")
    op.drop_table("evidence_chunks")
    op.drop_table("evidence_docs")
    op.drop_index("ix_runs_patient_id", table_name="runs")
    op.drop_table("runs")
    op.drop_table("patients")
