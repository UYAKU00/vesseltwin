from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class LoginRequest(BaseModel):
    username: str = Field(min_length=3, max_length=40, pattern=r"^[A-Za-z0-9_-]+$")
    password: str = Field(min_length=8, max_length=128)


class RegisterRequest(LoginRequest):
    pass


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class SessionResponse(TokenResponse):
    username: str
    role: str


class UserRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    username: str
    role: str
    active: bool
    created_at: datetime


class CaseCreate(BaseModel):
    case_code: str = Field(min_length=1, max_length=80)
    sex: str | None = Field(default=None, max_length=16)
    height_cm: float | None = Field(default=None, ge=80, le=250)
    weight_kg: float | None = Field(default=None, ge=20, le=400)
    notes: str = Field(default="", max_length=4000)


class CaseRead(CaseCreate):
    model_config = ConfigDict(from_attributes=True)
    id: str
    owner: str
    created_at: datetime


class PhysiologyInput(BaseModel):
    heart_rate: float = Field(ge=30, le=220)
    height_cm: float = Field(ge=80, le=250)
    weight_kg: float = Field(ge=20, le=400)
    left_arm_sbp: float = Field(ge=60, le=260)
    left_arm_dbp: float = Field(ge=30, le=180)
    right_arm_sbp: float = Field(ge=60, le=260)
    right_arm_dbp: float = Field(ge=30, le=180)
    left_ankle_sbp: float = Field(ge=60, le=300)
    left_ankle_dbp: float = Field(ge=30, le=190)
    right_ankle_sbp: float = Field(ge=60, le=300)
    right_ankle_dbp: float = Field(ge=30, le=190)


class SimulationCreate(BaseModel):
    case_id: str = Field(min_length=1, max_length=80)
    physiology: PhysiologyInput


class SimulationRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    case_id: str
    owner: str
    model_version: str
    inputs: dict[str, Any]
    result: dict[str, Any]
    created_at: datetime


class ProjectCreate(BaseModel):
    name: str = Field(min_length=2, max_length=160)
    description: str = Field(default="", max_length=2000)


class ProjectRead(ProjectCreate):
    model_config = ConfigDict(from_attributes=True)
    id: str
    owner: str
    created_at: datetime


class WorkflowStep(BaseModel):
    id: str
    tool: str
    name: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)


class WorkflowDefinition(BaseModel):
    workflow_name: str = Field(min_length=2, max_length=180)
    case_id: str = Field(default="unknown", max_length=120)
    steps: list[WorkflowStep] = Field(min_length=1, max_length=12)


class WorkflowGenerateRequest(BaseModel):
    prompt: str = Field(min_length=5, max_length=4000)
    project_id: str | None = None


class WorkflowCreate(BaseModel):
    project_id: str | None = None
    prompt: str = ""
    definition: WorkflowDefinition


class WorkflowRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    project_id: str | None
    name: str
    prompt: str
    definition: dict[str, Any]
    created_by: str
    created_at: datetime


class TaskCreate(BaseModel):
    workflow_id: str | None = None
    name: str = Field(default="Imaging workflow", max_length=180)
    case_id: str = Field(max_length=120)
    definition: WorkflowDefinition


class TwinPipelineCreate(BaseModel):
    case_id: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9_-]+$")
    input_mode: Literal["existing_mask", "segment_cta"]
    mask_object_key: str | None = None
    dicom_archive_key: str | None = None
    seg_archive_key: str | None = None
    ooki_archive_key: str | None = None
    patient_csv_key: str
    ecg_object_key: str
    minimum_branch_length_mm: float = Field(default=4.0, ge=0.5, le=50.0)
    cardiac_output_l_min: float | None = Field(default=None, ge=1.0, le=15.0)


class TaskRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    workflow_id: str | None
    name: str
    case_id: str
    status: str
    progress: int
    definition: dict[str, Any]
    logs: list[Any]
    result: dict[str, Any]
    error: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class KnowledgeIngestRequest(BaseModel):
    project_id: str | None = None
    source: str = Field(min_length=1, max_length=240)
    text: str = Field(min_length=10, max_length=200_000)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RagQueryRequest(BaseModel):
    project_id: str | None = None
    question: str = Field(min_length=2, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=12)


class RagEvidence(BaseModel):
    source: str
    content: str
    score: float


class RagQueryResponse(BaseModel):
    answer: str
    evidence: list[RagEvidence]
    mode: Literal["llm", "retrieval_only"]


class PresignRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=260)
    content_type: str = Field(default="application/octet-stream", max_length=120)
    project_id: str | None = None


class PresignResponse(BaseModel):
    object_key: str
    upload_url: str
    expires_in: int
