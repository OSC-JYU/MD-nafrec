"""MessyDesk service for nafrec (https://github.com/Kansallisarkisto-AI/nafrec).

The same run as MD-roihu-slurm's pipelines/nafrec/job.sh, on this machine (CPU or GPU): RF-DETR line
and region detection + the multicentury TrOCR model. The output per page is <stem>.page.xml (file
type "page.xml"), written by nafrec; a page without text gives a PAGE XML without text lines.
Plain text is made from it by MD-text-base_fs's "pagexml2text" cruncher.
"""
import asyncio
import contextlib
import json
import logging
import os
import re
import shlex
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))

BASE_DIR = Path(__file__).resolve().parent
SERVICE_ID = "md-nafrec"
SERVICE_DESCRIPTOR_PATH = Path(os.getenv("SERVICE_DESCRIPTOR_PATH", BASE_DIR / "service.json")).resolve()
SERVICE_HELP_PATH = Path(os.getenv("SERVICE_HELP_PATH", BASE_DIR / "help" / "index.md")).resolve()
SERVICE_ID_OVERRIDE = os.getenv("SERVICE_ID")
SERVICE_NAME_OVERRIDE = os.getenv("SERVICE_NAME")
SERVICE_ADAPTER_OVERRIDE = os.getenv("SERVICE_ADAPTER")
SERVICE_LOCAL_URL_OVERRIDE = os.getenv("SERVICE_LOCAL_URL")

OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", BASE_DIR / "output")).resolve()
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", BASE_DIR / "uploads")).resolve()
MODELS_DIR = Path(os.getenv("MODELS_DIR", BASE_DIR / "models")).resolve()

DETECTION_REPO = os.getenv("DETECTION_REPO", "Kansallisarkisto/rfdetr-textline-textregion-detection-2xl")
RECOGNITION_REPO = os.getenv("RECOGNITION_REPO", "Kansallisarkisto/multicentury-htr-model")
DETECTION_MODEL_PATH = os.getenv("DETECTION_MODEL_PATH")
RECOGNITION_MODEL_PATH = os.getenv("RECOGNITION_MODEL_PATH")

# auto = cuda when torch sees a GPU, else cpu
DEVICE = os.getenv("DEVICE", "auto").strip().lower()
# Extra nafrec CLI options (see nafrec's README, "Arguments"), as in MD-roihu-slurm's NAFREC_OPTIONS.
NAFREC_OPTIONS = os.getenv("NAFREC_OPTIONS", "")
# nafrec's CPU pre/postprocessing pool size when NAFREC_OPTIONS has no --cpu_processes
CPU_PROCESSES = int(os.getenv("CPU_PROCESSES", "1"))
PRELOAD_MODELS = os.getenv("PRELOAD_MODELS", "false").strip().lower() in ("1", "true", "yes", "on")

SUPPORTED_FORMATS = ("jpg", "jpeg", "png", "tif", "tiff")
MAX_CONTENT_SIZE = int(os.getenv("MAX_CONTENT_SIZE", str(200 * 1024 * 1024)))
REQUEST_READ_CHUNK_SIZE = 1024 * 1024

# Neither MD-consumers nor MessyDesk delete anything on the service side, so outputs that are never
# fetched and uploads left by a crash are swept by age.
CLEANUP_MAX_AGE_SECONDS = int(os.getenv("CLEANUP_MAX_AGE_MS", str(24 * 60 * 60 * 1000))) / 1000
CLEANUP_INTERVAL_SECONDS = int(os.getenv("CLEANUP_INTERVAL_MS", str(60 * 60 * 1000))) / 1000

for directory in (OUTPUT_DIR, UPLOAD_DIR):
    directory.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())
logger = logging.getLogger(SERVICE_ID)


def log_event(level: str, event: str, **fields):
    getattr(logger, level, logger.info)(json.dumps({"event": event, **fields}, default=str))


# ---- descriptor and help ------------------------------------------------------------------

def load_service_descriptor() -> Dict[str, Any]:
    try:
        descriptor = json.loads(SERVICE_DESCRIPTOR_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError as err:
        raise RuntimeError(f"Descriptor file not found: {SERVICE_DESCRIPTOR_PATH}") from err
    except json.JSONDecodeError as err:
        raise RuntimeError(f"Descriptor file is not valid JSON: {err}") from err
    overrides = {
        "id": SERVICE_ID_OVERRIDE,
        "name": SERVICE_NAME_OVERRIDE,
        "adapter": SERVICE_ADAPTER_OVERRIDE,
        "local_url": SERVICE_LOCAL_URL_OVERRIDE,
    }
    for key, value in overrides.items():
        if isinstance(value, str) and value.strip():
            descriptor[key] = value.strip()
    return descriptor


# ---- models and the nafrec instance -------------------------------------------------------

def find_detection_model(directory: Path) -> Optional[Path]:
    """The first .pth under the directory, as job.sh picks it."""
    found = sorted(directory.rglob("*.pth")) if directory.is_dir() else []
    return found[0] if found else None


def ensure_models() -> Dict[str, str]:
    """Model paths; the Hugging Face models are downloaded into MODELS_DIR on first use."""
    detection = Path(DETECTION_MODEL_PATH) if DETECTION_MODEL_PATH else None
    recognition = Path(RECOGNITION_MODEL_PATH) if RECOGNITION_MODEL_PATH else None
    if detection is None:
        detection = find_detection_model(MODELS_DIR / "detection")
        if detection is None:
            from huggingface_hub import snapshot_download
            log_event("info", "model_download", repo=DETECTION_REPO)
            snapshot_download(repo_id=DETECTION_REPO, local_dir=str(MODELS_DIR / "detection"))
            detection = find_detection_model(MODELS_DIR / "detection")
            if detection is None:
                raise RuntimeError(f"No .pth detection model in {DETECTION_REPO}")
    if recognition is None:
        recognition = MODELS_DIR / "recognition"
        if not (recognition / "config.json").exists():
            from huggingface_hub import snapshot_download
            log_event("info", "model_download", repo=RECOGNITION_REPO)
            snapshot_download(repo_id=RECOGNITION_REPO, local_dir=str(recognition))
    return {"detection": str(detection), "recognition": str(recognition)}


def resolve_device() -> str:
    if DEVICE in ("cpu", "cuda"):
        return DEVICE
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_nafrec_options(models: Dict[str, str], device: str) -> Dict[str, Any]:
    from nafrec.main import parse_args

    options = vars(parse_args(shlex.split(NAFREC_OPTIONS), library=True))
    options.pop("input_folder", None)
    # The consumer sends one page per request, so extra CPU workers would only hold memory.
    if not options.get("cpu_processes"):
        options["cpu_processes"] = CPU_PROCESSES
    options.update(
        device=device,
        detection_model_path=models["detection"],
        recognition_model_path=models["recognition"],
        processor_path=models["recognition"],
        # The same outputs as job.sh: PAGE XML only.
        page_xml=1,
        alto_xml=0,
        output_json=0,
        xml_folder=str(OUTPUT_DIR),
    )
    return options


# NAFRec starts the model workers and a CPU pool (spawned processes) once and keeps them; it is
# created on first use, so /health and /config stay fast and the models download only when needed.
_nafrec = None
_nafrec_lock = threading.Lock()


def get_nafrec():
    global _nafrec
    with _nafrec_lock:
        if _nafrec is None:
            from nafrec import NAFRec

            models = ensure_models()
            device = resolve_device()
            options = build_nafrec_options(models, device)
            log_event("info", "nafrec_start", device=device, options=NAFREC_OPTIONS, **models)
            _nafrec = NAFRec(**options)
            log_event("info", "nafrec_started", devices=_nafrec.devices, cpu_processes=_nafrec.cpu_processes)
        return _nafrec


def reset_nafrec():
    """After a worker has died: close what is left, the next request starts a new instance."""
    global _nafrec
    with _nafrec_lock:
        if _nafrec is not None:
            with contextlib.suppress(Exception):
                _nafrec.close()
        _nafrec = None


# ---- recognition --------------------------------------------------------------------------

# A page without text lines still gets a PAGE XML (no TextRegion), so every page has one result.
# MD-roihu-slurm's job.sh writes the same file.
EMPTY_PAGE_COMMENT = "No text lines were found on the page."


def write_empty_page_xml(image_path: Path, image_name: str, target: Path) -> None:
    from nafrec.page_writer import write_page_xml
    from PIL import Image

    with Image.open(image_path) as image:
        width, height = image.size
    page = {"image_path": image_name, "width": width, "height": height, "regions": []}
    write_page_xml(page, str(target), comments=EMPTY_PAGE_COMMENT)


def recognise(image_path: Path, out_dir: Path, image_name: str) -> bool:
    """Writes out_dir/page.xml; False when the page has no text (the PAGE XML has no lines).
    image_name goes to the PAGE XML's imageFilename instead of our temp path."""
    from nafrec.xml_output import save_xml

    try:
        result = get_nafrec().process(image_path)
    except RuntimeError as err:
        if "worker process died" in str(err) or "closed" in str(err):
            reset_nafrec()
        raise
    if result is None:
        write_empty_page_xml(image_path, image_name, out_dir / "page.xml")
        return False
    page, xml_input = result
    save_xml({**page, "image_path": image_name}, xml_input.model_copy(update={"xml_path": str(out_dir)}))
    written = out_dir / "page" / f"{image_path.stem}.xml"
    written.replace(out_dir / "page.xml")
    shutil.rmtree(out_dir / "page", ignore_errors=True)
    return True


# ---- requests -----------------------------------------------------------------------------

def parse_request_payload(raw: bytes) -> Dict[str, Any]:
    try:
        payload = json.loads(raw.decode("utf-8"))
    except Exception as err:
        raise HTTPException(400, "Invalid JSON payload") from err
    if not isinstance(payload, dict):
        raise HTTPException(400, "Request payload must be a JSON object")
    return payload


async def read_upload_with_limit(upload: UploadFile, max_size: int, dest: Optional[Path] = None) -> bytes:
    chunks = []
    total = 0
    handle = dest.open("wb") if dest else None
    try:
        while True:
            chunk = await upload.read(REQUEST_READ_CHUNK_SIZE)
            if not chunk:
                break
            total += len(chunk)
            if total > max_size:
                raise HTTPException(413, f"Input exceeds the {max_size} byte limit")
            if handle:
                handle.write(chunk)
            else:
                chunks.append(chunk)
    finally:
        if handle:
            handle.close()
    return b"".join(chunks)


def file_stem(label: str) -> str:
    """The input's name without extension (roihu's {stem})."""
    return re.sub(r"\.[^./]+$", "", label or "") or "output"


def input_extension(file_info: Dict[str, Any], upload_name: str) -> str:
    for candidate in (file_info.get("extension"), Path(file_info.get("label") or "").suffix, Path(upload_name or "").suffix):
        ext = str(candidate or "").lstrip(".").lower()
        if ext:
            return ext
    return ""


def safe_name(stem: str) -> str:
    return re.sub(r"[^\w.-]+", "_", stem).strip("._") or "page"


# ---- cleanup ------------------------------------------------------------------------------

def run_clean_sweep(directories: Iterable[Path], max_age_seconds: float = CLEANUP_MAX_AGE_SECONDS) -> int:
    cutoff = time.time() - max_age_seconds
    removed = 0
    for directory in directories:
        try:
            entries = list(os.scandir(directory))
        except OSError:
            continue
        for entry in entries:
            if entry.name == ".gitignore":
                continue
            try:
                if entry.stat(follow_symlinks=False).st_mtime >= cutoff:
                    continue
                if entry.is_dir(follow_symlinks=False):
                    shutil.rmtree(entry.path)
                else:
                    os.remove(entry.path)
                removed += 1
            except OSError as err:
                log_event("warning", "cleanup_failed", path=entry.path, error=str(err))
    return removed


async def clean_sweep_loop():
    while True:
        await asyncio.sleep(CLEANUP_INTERVAL_SECONDS)
        removed = await asyncio.to_thread(run_clean_sweep, (OUTPUT_DIR, UPLOAD_DIR))
        if removed:
            log_event("info", "cleanup", removed=removed)


# ---- app ----------------------------------------------------------------------------------

@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    run_clean_sweep((OUTPUT_DIR, UPLOAD_DIR))
    sweeper = asyncio.create_task(clean_sweep_loop())
    if PRELOAD_MODELS:
        threading.Thread(target=get_nafrec, name="nafrec-preload", daemon=True).start()
    yield
    sweeper.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await sweeper
    reset_nafrec()


app = FastAPI(
    title="nafrec API",
    description="Historical text recognition (nafrec) for MessyDesk",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/files", StaticFiles(directory=str(OUTPUT_DIR)), name="files")


@app.get("/")
async def root():
    return {"message": "nafrec API for MessyDesk"}


@app.get("/health")
async def health():
    return {"status": "ok", "service": SERVICE_ID, "model_loaded": _nafrec is not None}


@app.get("/config")
async def config():
    try:
        return load_service_descriptor()
    except RuntimeError as err:
        raise HTTPException(500, str(err))


@app.get("/help", response_class=PlainTextResponse)
async def help_markdown():
    if not SERVICE_HELP_PATH.exists():
        raise HTTPException(404, "Help markdown file not found")
    return SERVICE_HELP_PATH.read_text(encoding="utf-8")


@app.post("/process")
async def process(message: UploadFile = File(...), content: UploadFile = File(...)):
    work_dir = Path(tempfile.mkdtemp(prefix="nafrec-", dir=UPLOAD_DIR))
    try:
        request_json = parse_request_payload(await read_upload_with_limit(message, 1024 * 1024))
        task = request_json.get("task") if isinstance(request_json.get("task"), dict) else {}
        task_id = task.get("id")
        if task_id != "htr":
            raise HTTPException(400, f"Unsupported task: {task_id}")

        file_info = request_json.get("file") if isinstance(request_json.get("file"), dict) else {}
        extension = input_extension(file_info, content.filename)
        if extension not in SUPPORTED_FORMATS:
            raise HTTPException(400, f"nafrec reads {', '.join(SUPPORTED_FORMATS)} files, not {extension or 'this file type'}")

        stem = file_stem(file_info.get("label") or Path(content.filename or "").stem)
        image_path = work_dir / f"{safe_name(stem)}.{extension}"
        await read_upload_with_limit(content, MAX_CONTENT_SIZE, dest=image_path)

        output_id = uuid.uuid4().hex
        out_dir = OUTPUT_DIR / output_id
        out_dir.mkdir(parents=True)

        log_event("info", "process_start", file=file_info.get("label"), rid=file_info.get("@rid"))
        started = time.time()
        image_name = Path(file_info.get("label") or image_path.name).name
        has_text = await run_in_threadpool(recognise, image_path, out_dir, image_name)
        log_event("info", "process_done", file=file_info.get("label"), has_text=has_text,
                  seconds=round(time.time() - started, 2))

        return {"response": {"uri": [
            {"uri": f"/files/{output_id}/page.xml", "label": f"{stem}.page.xml", "type": "page.xml"},
        ]}}
    except HTTPException:
        raise
    except Exception as err:
        log_event("error", "process_failed", error=str(err))
        raise HTTPException(500, f"Processing failed: {err}")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "9016")))
