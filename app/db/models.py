from __future__ import annotations

import uuid
from datetime import datetime

import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Patient(Base):
    __tablename__ = "patients"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    demographics_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(sa.DateTime(timezone=True), server_default=sa.func.now())


class Run(Base):
    __tablename__ = "runs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    patient_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), sa.ForeignKey("patients.id"), nullable=False)
    input_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    status: Mapped[str] = mapped_column(sa.Text, nullable=False, default="created")
    created_at: Mapped[datetime] = mapped_column(sa.DateTime(timezone=True), server_default=sa.func.now())
    completed_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True), nullable=True)


class EvidenceDoc(Base):
    __tablename__ = "evidence_docs"

    id: Mapped[int] = mapped_column(sa.BigInteger, primary_key=True, autoincrement=True)
    source: Mapped[str] = mapped_column(sa.Text, nullable=False)
    title: Mapped[str] = mapped_column(sa.Text, nullable=False)
    uri: Mapped[str] = mapped_column(sa.Text, nullable=False)
    ingested_at: Mapped[datetime] = mapped_column(sa.DateTime(timezone=True), server_default=sa.func.now())


class EvidenceChunk(Base):
    __tablename__ = "evidence_chunks"

    id: Mapped[int] = mapped_column(sa.BigInteger, primary_key=True, autoincrement=True)
    doc_id: Mapped[int] = mapped_column(sa.BigInteger, sa.ForeignKey("evidence_docs.id"), nullable=False)
    page: Mapped[int] = mapped_column(sa.Integer, nullable=False)
    text: Mapped[str] = mapped_column(sa.Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(384), nullable=False)
    chunk_hash: Mapped[str] = mapped_column(sa.Text, nullable=False)


class RunEvidence(Base):
    __tablename__ = "run_evidence"

    id: Mapped[int] = mapped_column(sa.BigInteger, primary_key=True, autoincrement=True)
    run_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), sa.ForeignKey("runs.id"), nullable=False)
    chunk_id: Mapped[int] = mapped_column(sa.BigInteger, sa.ForeignKey("evidence_chunks.id"), nullable=False)
    retrieval_score: Mapped[float] = mapped_column(sa.Float, nullable=False)


class ModelScore(Base):
    __tablename__ = "model_scores"

    id: Mapped[int] = mapped_column(sa.BigInteger, primary_key=True, autoincrement=True)
    run_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), sa.ForeignKey("runs.id"), nullable=False)
    model_name: Mapped[str] = mapped_column(sa.Text, nullable=False)
    model_version: Mapped[str] = mapped_column(sa.Text, nullable=False)
    scores_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(sa.DateTime(timezone=True), server_default=sa.func.now())


class Counterfactual(Base):
    __tablename__ = "counterfactuals"

    id: Mapped[int] = mapped_column(sa.BigInteger, primary_key=True, autoincrement=True)
    run_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), sa.ForeignKey("runs.id"), nullable=False)
    scenario_name: Mapped[str] = mapped_column(sa.Text, nullable=False)
    change_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    risk_before_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    risk_after_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    delta_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    rationale_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(sa.DateTime(timezone=True), server_default=sa.func.now())


class Output(Base):
    __tablename__ = "outputs"

    id: Mapped[int] = mapped_column(sa.BigInteger, primary_key=True, autoincrement=True)
    run_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), sa.ForeignKey("runs.id"), nullable=False)
    report_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    fhir_bundle_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    confidence_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(sa.DateTime(timezone=True), server_default=sa.func.now())


class AuditEvent(Base):
    __tablename__ = "audit_events"

    id: Mapped[int] = mapped_column(sa.BigInteger, primary_key=True, autoincrement=True)
    run_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), sa.ForeignKey("runs.id"), nullable=False)
    seq: Mapped[int] = mapped_column(sa.Integer, nullable=False)
    agent_name: Mapped[str] = mapped_column(sa.Text, nullable=False)
    action: Mapped[str] = mapped_column(sa.Text, nullable=False)
    inputs_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    outputs_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    evidence_chunk_ids_json: Mapped[list[int]] = mapped_column(JSONB, nullable=False)
    model_meta_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(sa.DateTime(timezone=True), server_default=sa.func.now())
    prev_hash: Mapped[str] = mapped_column(sa.Text, nullable=False)
    event_hash: Mapped[str] = mapped_column(sa.Text, nullable=False)


def ensure_pgvector_extension_sql() -> sa.TextClause:
    return sa.text("CREATE EXTENSION IF NOT EXISTS vector")

