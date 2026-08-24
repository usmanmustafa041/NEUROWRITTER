from contextlib import asynccontextmanager
from pathlib import Path
import json
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.orm import joinedload
from starlette.middleware.sessions import SessionMiddleware
from .components import (AnalysisPipeline, AuthService, CNNInferenceComponent, EDFUploadComponent,
                         EEGPreprocessingComponent, FileStorageComponent, LimeExplainabilityComponent,
                         PDFReportComponent)
from .config import BASE_DIR, settings
from .db import Analysis, Recording, Report, SessionLocal, User, init_db

auth = AuthService()
storage = FileStorageComponent()
uploader = EDFUploadComponent(storage)
pipeline = AnalysisPipeline(
    EEGPreprocessingComponent(), CNNInferenceComponent(settings.model_path), LimeExplainabilityComponent()
)
reporter = PDFReportComponent()


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings.validate_security()
    init_db()
    with SessionLocal() as db:
        auth.seed_admin(db)
    yield


app = FastAPI(title="NeuroWriter", version="1.0.0", lifespan=lifespan)
app.add_middleware(SessionMiddleware, secret_key=settings.session_secret, same_site="lax",
                   https_only=settings.secure_cookies, max_age=settings.session_max_age)
app.mount("/static", StaticFiles(directory=BASE_DIR / "neurowriter" / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "neurowriter" / "templates")


def current_user(request: Request, db) -> User | None:
    user_id = request.session.get("user_id")
    return db.get(User, user_id) if user_id else None


def guard(request: Request, db, admin: bool = False) -> User:
    user = current_user(request, db)
    if not user or not user.enabled:
        raise HTTPException(401, "Authentication required")
    if admin and user.role != "admin":
        raise HTTPException(403, "Administrator access required")
    return user


def page(request: Request, name: str, **context):
    status_code = context.pop("status_code", 200)
    return templates.TemplateResponse(request, name, context, status_code=status_code)


@app.get("/health")
def health():
    return {"status": "ok", "xai": "LIME", "model": pipeline.inference.model_kind}


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return RedirectResponse("/dashboard" if request.session.get("user_id") else "/login", 303)


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    return page(request, "login.html")


@app.post("/login")
def login(request: Request, username: str = Form(...), password: str = Form(...)):
    with SessionLocal() as db:
        user = auth.authenticate(db, username, password)
        if not user:
            return page(request, "login.html", error="Invalid username or password, or account is disabled.", status_code=401)
        request.session.clear()
        request.session.update({"user_id": user.id, "role": user.role})
    return RedirectResponse("/dashboard", 303)


@app.post("/logout")
def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/login", 303)


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard(request: Request):
    with SessionLocal() as db:
        user = guard(request, db)
        recordings = db.scalars(select(Recording).order_by(Recording.uploaded_at.desc()).limit(5)).all()
        analyses = db.scalars(select(Analysis).order_by(Analysis.created_at.desc()).limit(5)).all()
        return page(request, "dashboard.html", user=user, recordings=recordings, analyses=analyses)


@app.get("/upload", response_class=HTMLResponse)
def upload_page(request: Request):
    with SessionLocal() as db:
        user = guard(request, db)
        recordings = db.scalars(select(Recording).order_by(Recording.uploaded_at.desc())).all()
        return page(request, "upload.html", user=user, recordings=recordings)


@app.post("/upload")
async def upload(request: Request, eeg_file: UploadFile = File(...)):
    with SessionLocal() as db:
        user = guard(request, db)
        try:
            path, size = await uploader.save(eeg_file)
            recording = Recording(original_name=eeg_file.filename or "recording.edf", stored_path=str(path),
                                  size_bytes=size, uploaded_by=user.id)
            db.add(recording); db.commit(); db.refresh(recording)
            return RedirectResponse(f"/analysis/{recording.id}", 303)
        except ValueError as exc:
            recordings = db.scalars(select(Recording).order_by(Recording.uploaded_at.desc())).all()
            return page(request, "upload.html", user=user, recordings=recordings, error=str(exc), status_code=400)


@app.get("/analysis/{recording_id}", response_class=HTMLResponse)
def analysis_page(request: Request, recording_id: int):
    with SessionLocal() as db:
        user = guard(request, db)
        recording = db.get(Recording, recording_id)
        if not recording: raise HTTPException(404, "Recording not found")
        latest = db.scalar(select(Analysis).where(Analysis.recording_id == recording_id).order_by(Analysis.created_at.desc()))
        explanation = json.loads(latest.explanation_json) if latest else None
        return page(request, "analysis.html", user=user, recording=recording, analysis=latest,
                    explanation=explanation, model_kind=pipeline.inference.model_kind)


@app.post("/analysis/{recording_id}/run")
def run_analysis(request: Request, recording_id: int):
    with SessionLocal() as db:
        user = guard(request, db)
        recording = db.get(Recording, recording_id)
        if not recording: raise HTTPException(404, "Recording not found")
        try:
            bundle = pipeline.run(Path(recording.stored_path))
            payload = {"summary": bundle.explanation.summary, "highlighted_segments": bundle.explanation.highlighted_segments,
                       "important_features": [vars(x) for x in bundle.explanation.important_features],
                       "segment_probabilities": bundle.prediction.segment_probabilities}
            analysis = Analysis(recording_id=recording.id, prediction=bundle.prediction.label,
                                confidence=bundle.prediction.confidence, explanation_method="LIME",
                                explanation_json=json.dumps(payload))
            recording.status = "analyzed"; db.add(analysis); db.commit(); db.refresh(analysis)
            return RedirectResponse(f"/analysis/{recording_id}", 303)
        except ValueError as exc:
            return page(request, "analysis.html", user=user, recording=recording, analysis=None,
                        explanation=None, error=str(exc), status_code=422)


@app.post("/analysis/{analysis_id}/report")
def generate_report(request: Request, analysis_id: int):
    with SessionLocal() as db:
        guard(request, db)
        analysis = db.scalar(select(Analysis).options(joinedload(Analysis.recording)).where(Analysis.id == analysis_id))
        if not analysis: raise HTTPException(404, "Analysis not found")
        report = db.scalar(select(Report).where(Report.analysis_id == analysis_id))
        if report is None:
            destination = storage.report_path(analysis_id)
            reporter.generate(analysis, destination)
            report = Report(analysis_id=analysis_id, file_path=str(destination)); db.add(report); db.commit()
        return RedirectResponse("/reports", 303)


@app.get("/reports", response_class=HTMLResponse)
def reports_page(request: Request):
    with SessionLocal() as db:
        user = guard(request, db)
        reports = db.scalars(select(Report).options(joinedload(Report.analysis).joinedload(Analysis.recording)).order_by(Report.generated_at.desc())).all()
        return page(request, "reports.html", user=user, reports=reports)


@app.get("/reports/{report_id}/download")
def download_report(request: Request, report_id: int):
    with SessionLocal() as db:
        guard(request, db)
        report = db.get(Report, report_id)
        if not report or not Path(report.file_path).is_file(): raise HTTPException(404, "The selected report is not available")
        return FileResponse(report.file_path, media_type="application/pdf", filename=Path(report.file_path).name)


@app.get("/users", response_class=HTMLResponse)
def users_page(request: Request):
    with SessionLocal() as db:
        user = guard(request, db, admin=True)
        users = db.scalars(select(User).order_by(User.username)).all()
        return page(request, "users.html", user=user, users=users)


@app.post("/users")
def create_user(request: Request, username: str = Form(...), password: str = Form(...), role: str = Form(...)):
    with SessionLocal() as db:
        user = guard(request, db, admin=True)
        try: auth.create_user(db, username, password, role)
        except ValueError as exc:
            return page(request, "users.html", user=user, users=db.scalars(select(User)).all(), error=str(exc), status_code=400)
    return RedirectResponse("/users", 303)


@app.post("/users/{user_id}/toggle")
def toggle_user(request: Request, user_id: int):
    with SessionLocal() as db:
        actor = guard(request, db, admin=True)
        target = db.get(User, user_id)
        if not target: raise HTTPException(404, "User not found")
        if target.id == actor.id: raise HTTPException(400, "You cannot disable your own account")
        target.enabled = not target.enabled; db.commit()
    return RedirectResponse("/users", 303)


@app.post("/users/{user_id}/update")
def update_user(request: Request, user_id: int, role: str = Form(...), password: str = Form("")):
    with SessionLocal() as db:
        actor = guard(request, db, admin=True)
        target = db.get(User, user_id)
        if not target:
            raise HTTPException(404, "User not found")
        if target.id == actor.id and role != "admin":
            raise HTTPException(400, "You cannot remove your own administrator access")
        try:
            auth.update_user(db, target, role, password or None)
        except ValueError as exc:
            return page(request, "users.html", user=actor, users=db.scalars(select(User).order_by(User.username)).all(),
                        error=str(exc), status_code=400)
    return RedirectResponse("/users", 303)
