import asyncio
import re
import subprocess
import uuid
from pathlib import Path
from urllib.parse import quote
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from .auth import authenticate, create_token, current_user, decode_token, hash_password
from .config import Settings, get_settings
from .db import Base, SessionLocal, engine, get_db
from .llm import generate_workflow
from .digital_twin import simulate_patient_specific_model
from .models import CaseRecord, Project, SimulationRecord, TaskRecord, User as UserRecord, WorkflowRecord
from .rag import ingest_document, query_knowledge
from .schemas import (
    KnowledgeIngestRequest,
    LoginRequest,
    RegisterRequest,
    SessionResponse,
    UserRead,
    CaseCreate,
    CaseRead,
    SimulationCreate,
    SimulationRead,
    PresignRequest,
    PresignResponse,
    ProjectCreate,
    ProjectRead,
    RagEvidence,
    RagQueryRequest,
    RagQueryResponse,
    TaskCreate,
    TaskRead,
    TwinPipelineCreate,
    TokenResponse,
    WorkflowCreate,
    WorkflowGenerateRequest,
    WorkflowRead,
)
from .tasks import cancel_background_task, submit_twin_pipeline, submit_workflow
from .tools import validate_definition
from .storage import object_path, save_request_stream

Db = Annotated[Session, Depends(get_db)]
CurrentUser = Annotated[str, Depends(current_user)]
SettingsDep = Annotated[Settings, Depends(get_settings)]



@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    settings.ensure_local_directories()
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        admin = db.scalar(select(UserRecord).where(UserRecord.username == settings.admin_username))
        if not admin:
            db.add(UserRecord(username=settings.admin_username, password_hash=hash_password(settings.admin_password), role="admin"))
        # Local background jobs do not survive an API process restart. Mark stale
        # in-flight records explicitly instead of leaving them RUNNING forever.
        stale_tasks = list(db.scalars(select(TaskRecord).where(TaskRecord.status.in_(["QUEUED", "RUNNING"]))))
        for record in stale_tasks:
            record.status = "FAILED"
            record.error = "API process restarted before this local background task completed"
            record.finished_at = record.finished_at or record.created_at
            record.logs = list(record.logs or []) + [{"level": "ERROR", "message": "Task interrupted by API restart"}]
        db.commit()
    yield


app = FastAPI(title="VesselTwin AI API", version="0.3.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "vesseltwin-api"}


@app.get("/api/v1/system/gpus")
def gpu_status(_: CurrentUser) -> dict:
    """Read live NVIDIA utilization without requiring NVML Python bindings."""
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=3, check=True)
        devices = []
        for line in completed.stdout.splitlines():
            values = [item.strip() for item in line.split(",")]
            if len(values) != 6:
                continue
            devices.append({
                "index": int(values[0]),
                "name": values[1],
                "utilization_percent": float(values[2]),
                "memory_used_mb": float(values[3]),
                "memory_total_mb": float(values[4]),
                "temperature_c": float(values[5]),
            })
        return {"available": bool(devices), "devices": devices}
    except (FileNotFoundError, subprocess.SubprocessError, ValueError) as exc:
        return {"available": False, "devices": [], "error": str(exc)}


def _set_session_cookies(response: Response, username: str, settings: Settings) -> str:
    access = create_token(username, settings, "access")
    refresh = create_token(username, settings, "refresh")
    response.set_cookie("access_token", access, max_age=settings.jwt_expire_minutes * 60, httponly=True, secure=settings.cookie_secure, samesite="lax")
    response.set_cookie("refresh_token", refresh, max_age=settings.refresh_expire_days * 86400, httponly=True, secure=settings.cookie_secure, samesite="lax", path="/api/v1/auth")
    return access


@app.post("/api/v1/auth/register", response_model=SessionResponse, status_code=201)
def register(payload: RegisterRequest, response: Response, db: Db, settings: SettingsDep) -> SessionResponse:
    if not settings.allow_registration:
        raise HTTPException(status_code=403, detail="Registration is disabled")
    if db.scalar(select(UserRecord).where(UserRecord.username == payload.username)):
        raise HTTPException(status_code=409, detail="Username already exists")
    user = UserRecord(username=payload.username, password_hash=hash_password(payload.password))
    db.add(user)
    db.commit()
    access = _set_session_cookies(response, user.username, settings)
    return SessionResponse(access_token=access, username=user.username, role=user.role)


@app.post("/api/v1/auth/login", response_model=SessionResponse)
def login(payload: LoginRequest, response: Response, db: Db, settings: SettingsDep) -> SessionResponse:
    existing = db.scalar(select(UserRecord).where(UserRecord.username == payload.username))
    if not existing:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="该用户名未注册")
    user = authenticate(db, payload.username, payload.password)
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="密码错误")
    access = _set_session_cookies(response, user.username, settings)
    return SessionResponse(access_token=access, username=user.username, role=user.role)


@app.post("/api/v1/auth/refresh", response_model=SessionResponse)
def refresh_session(request: Request, response: Response, db: Db, settings: SettingsDep) -> SessionResponse:
    token = request.cookies.get("refresh_token")
    if not token:
        raise HTTPException(status_code=401, detail="Missing refresh token")
    try:
        username = decode_token(token, settings, "refresh")
    except Exception as exc:
        raise HTTPException(status_code=401, detail="Invalid refresh token") from exc
    user = db.scalar(select(UserRecord).where(UserRecord.username == username, UserRecord.active.is_(True)))
    if not user:
        raise HTTPException(status_code=401, detail="Account unavailable")
    access = _set_session_cookies(response, username, settings)
    return SessionResponse(access_token=access, username=username, role=user.role)


@app.post("/api/v1/auth/logout", status_code=204)
def logout(response: Response) -> Response:
    response.delete_cookie("access_token")
    response.delete_cookie("refresh_token", path="/api/v1/auth")
    return response


@app.get("/api/v1/auth/me", response_model=UserRead)
def me(db: Db, user: CurrentUser) -> UserRecord:
    record = db.scalar(select(UserRecord).where(UserRecord.username == user))
    if not record:
        raise HTTPException(status_code=404, detail="User not found")
    return record


@app.get("/api/v1/cases", response_model=list[CaseRead])
def list_cases(db: Db, user: CurrentUser) -> list[CaseRecord]:
    return list(db.scalars(select(CaseRecord).where(CaseRecord.owner == user).order_by(CaseRecord.created_at.desc())))


@app.post("/api/v1/cases", response_model=CaseRead, status_code=201)
def create_case(payload: CaseCreate, db: Db, user: CurrentUser) -> CaseRecord:
    record = CaseRecord(owner=user, **payload.model_dump())
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


@app.post("/api/v1/simulations", response_model=SimulationRead, status_code=201)
def create_simulation(payload: SimulationCreate, db: Db, user: CurrentUser) -> SimulationRecord:
    inputs = payload.physiology.model_dump()
    try:
        result = simulate_patient_specific_model(inputs)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    record = SimulationRecord(case_id=payload.case_id, owner=user, inputs=inputs, result=result, model_version=result["model_version"])
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


@app.get("/api/v1/simulations", response_model=list[SimulationRead])
def list_simulations(db: Db, user: CurrentUser, case_id: str | None = None) -> list[SimulationRecord]:
    statement = select(SimulationRecord).where(SimulationRecord.owner == user)
    if case_id:
        statement = statement.where(SimulationRecord.case_id == case_id)
    return list(db.scalars(statement.order_by(SimulationRecord.created_at.desc()).limit(100)))


@app.get("/api/v1/projects", response_model=list[ProjectRead])
def list_projects(db: Db, user: CurrentUser) -> list[Project]:
    return list(db.scalars(select(Project).where(Project.owner == user).order_by(Project.created_at.desc())))


@app.post("/api/v1/projects", response_model=ProjectRead, status_code=201)
def create_project(payload: ProjectCreate, db: Db, user: CurrentUser) -> Project:
    record = Project(name=payload.name, description=payload.description, owner=user)
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


@app.post("/api/v1/ai/workflows/generate")
async def ai_generate_workflow(payload: WorkflowGenerateRequest, user: CurrentUser, settings: SettingsDep) -> dict:
    definition, mode = await generate_workflow(payload.prompt, settings)
    return {"definition": definition, "mode": mode, "validated": True, "created_by": user}


@app.get("/api/v1/workflows", response_model=list[WorkflowRead])
def list_workflows(db: Db, user: CurrentUser, project_id: str | None = None) -> list[WorkflowRecord]:
    statement = select(WorkflowRecord).where(WorkflowRecord.created_by == user)
    if project_id:
        statement = statement.where(WorkflowRecord.project_id == project_id)
    return list(db.scalars(statement.order_by(WorkflowRecord.created_at.desc())))


@app.post("/api/v1/workflows", response_model=WorkflowRead, status_code=201)
def save_workflow(payload: WorkflowCreate, db: Db, user: CurrentUser) -> WorkflowRecord:
    definition = validate_definition(payload.definition.model_dump())
    record = WorkflowRecord(
        project_id=payload.project_id,
        name=payload.definition.workflow_name,
        prompt=payload.prompt,
        definition=definition,
        created_by=user,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


@app.get("/api/v1/tasks", response_model=list[TaskRead])
def list_tasks(db: Db, user: CurrentUser, limit: int = Query(50, ge=1, le=200)) -> list[TaskRecord]:
    return list(db.scalars(select(TaskRecord).where(TaskRecord.owner == user).order_by(TaskRecord.created_at.desc()).limit(limit)))


@app.get("/api/v1/tasks/{task_id}", response_model=TaskRead)
def get_task(task_id: str, db: Db, user: CurrentUser) -> TaskRecord:
    record = db.get(TaskRecord, task_id)
    if not record or record.owner != user:
        raise HTTPException(status_code=404, detail="Task not found")
    return record


@app.get("/api/v1/tasks/{task_id}/artifact", response_class=FileResponse)
def download_task_artifact(
    task_id: str,
    artifact_path: str,
    db: Db,
    user: CurrentUser,
    settings: SettingsDep,
) -> FileResponse:
    record = db.get(TaskRecord, task_id)
    if not record or record.owner != user:
        raise HTTPException(status_code=404, detail="Task not found")
    artifacts = (record.result or {}).get("artifacts", {})
    object_key = artifacts.get(artifact_path)
    if not object_key:
        raise HTTPException(status_code=404, detail="Artifact not found")
    path = object_path(settings, object_key)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Artifact file is missing")
    return FileResponse(path, filename=Path(artifact_path).name)


@app.post("/api/v1/tasks", response_model=TaskRead, status_code=202)
def create_task(payload: TaskCreate, db: Db, user: CurrentUser) -> TaskRecord:
    definition = validate_definition(payload.definition.model_dump())
    record = TaskRecord(
        workflow_id=payload.workflow_id,
        name=payload.name,
        case_id=payload.case_id,
        definition=definition,
        owner=user,
        logs=[{"level": "INFO", "message": "Task queued"}],
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    record.background_task_id = submit_workflow(record.id)
    db.commit()
    db.refresh(record)
    return record


def _require_owned_upload(object_key: str | None, user: str, field: str) -> str:
    if not object_key:
        raise HTTPException(status_code=422, detail=f"{field} is required")
    if not object_key.startswith(f"uploads/{user}/"):
        raise HTTPException(status_code=403, detail=f"{field} is not owned by the current user")
    return object_key


@app.post("/api/v1/twin/jobs", response_model=TaskRead, status_code=202)
def create_twin_job(payload: TwinPipelineCreate, db: Db, user: CurrentUser) -> TaskRecord:
    definition = payload.model_dump()
    _require_owned_upload(payload.patient_csv_key, user, "patient_csv_key")
    _require_owned_upload(payload.ecg_object_key, user, "ecg_object_key")
    if payload.input_mode == "existing_mask":
        _require_owned_upload(payload.mask_object_key, user, "mask_object_key")
        for field in ("dicom_archive_key", "seg_archive_key", "ooki_archive_key"):
            definition[field] = None
    else:
        for field in ("dicom_archive_key", "seg_archive_key", "ooki_archive_key"):
            _require_owned_upload(getattr(payload, field), user, field)
        definition["mask_object_key"] = None
    definition["pipeline_type"] = "patient_specific_1d"
    record = TaskRecord(
        name="Patient-specific 1D vascular twin",
        case_id=payload.case_id,
        definition=definition,
        owner=user,
        logs=[{"level": "INFO", "message": "Twin pipeline queued"}],
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    record.background_task_id = submit_twin_pipeline(record.id)
    db.commit()
    db.refresh(record)
    return record


@app.post("/api/v1/tasks/{task_id}/cancel", response_model=TaskRead)
def cancel_task(task_id: str, db: Db, user: CurrentUser) -> TaskRecord:
    record = db.get(TaskRecord, task_id)
    if not record or record.owner != user:
        raise HTTPException(status_code=404, detail="Task not found")
    if record.status in {"SUCCESS", "FAILED", "CANCELLED"}:
        return record
    record.status = "CANCELLED"
    cancel_background_task(record.background_task_id)
    db.commit()
    db.refresh(record)
    return record


@app.websocket("/ws/tasks/{task_id}")
async def task_stream(websocket: WebSocket, task_id: str) -> None:
    settings = get_settings()
    token = websocket.cookies.get("access_token") or websocket.query_params.get("access_token")
    if not token:
        await websocket.close(code=4401, reason="Missing access token")
        return
    try:
        username = decode_token(token, settings, "access")
    except Exception:
        await websocket.close(code=4401, reason="Invalid access token")
        return

    with SessionLocal() as db:
        account = db.scalar(select(UserRecord).where(UserRecord.username == username, UserRecord.active.is_(True)))
        record = db.get(TaskRecord, task_id)
        if not account:
            await websocket.close(code=4401, reason="Account unavailable")
            return
        if not record or record.owner != username:
            await websocket.close(code=4404, reason="Task not found")
            return

    await websocket.accept()
    try:
        while True:
            with SessionLocal() as db:
                record = db.get(TaskRecord, task_id)
                if not record or record.owner != username:
                    await websocket.send_json({"error": "Task not found"})
                    return
                await websocket.send_json({"id": record.id, "status": record.status, "progress": record.progress, "logs": record.logs[-10:]})
                if record.status in {"SUCCESS", "FAILED", "CANCELLED"}:
                    return
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        return


@app.post("/api/v1/knowledge/ingest")
async def add_knowledge(payload: KnowledgeIngestRequest, db: Db, user: CurrentUser, settings: SettingsDep) -> dict:
    count = await ingest_document(db, payload.source, payload.text, payload.metadata, payload.project_id, settings)
    return {"source": payload.source, "chunks_created": count, "created_by": user}


@app.post("/api/v1/knowledge/query", response_model=RagQueryResponse)
async def query_rag(payload: RagQueryRequest, db: Db, user: CurrentUser, settings: SettingsDep) -> RagQueryResponse:
    answer, evidence, mode = await query_knowledge(db, payload.question, payload.project_id, payload.top_k, settings)
    return RagQueryResponse(answer=answer, evidence=[RagEvidence(**item) for item in evidence], mode=mode)


@app.post("/api/v1/files/presign", response_model=PresignResponse)
def presign_upload(payload: PresignRequest, user: CurrentUser, settings: SettingsDep) -> PresignResponse:
    # Keep the existing frontend contract, but return a local streaming-upload URL.
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", payload.filename)
    project = re.sub(r"[^A-Za-z0-9._-]", "_", payload.project_id or "unassigned")
    # Keep uploads immutable. Reusing the same filename must not overwrite an
    # input that a queued/running task has not consumed yet.
    object_key = f"uploads/{user}/{project}/{uuid.uuid4().hex}/{safe_name}"
    url = f"/api/v1/files/upload?object_key={quote(object_key, safe='')}"
    return PresignResponse(object_key=object_key, upload_url=url, expires_in=0)


@app.put("/api/v1/files/upload", status_code=201)
async def upload_local_file(
    request: Request,
    object_key: str,
    user: CurrentUser,
    settings: SettingsDep,
) -> dict[str, str]:
    _require_owned_upload(object_key, user, "object_key")
    await save_request_stream(settings, object_key, request.stream())
    return {"object_key": object_key, "status": "stored"}
