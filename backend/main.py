
import os
import shutil
import uuid
import subprocess
from pathlib import Path
from typing import Optional


from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

from dotenv import load_dotenv, dotenv_values


# ---------- Config ----------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=True)          # puts values into os.environ
ENV_FROM_DOTENV = dotenv_values(PROJECT_ROOT / ".env") 
UPLOADS_DIR = PROJECT_ROOT / "uploads"
DATA_DIR = PROJECT_ROOT / "data_uploads" # used as DATA_FOLDER for generate_vectors
LOG_CHUNK = PROJECT_ROOT / "_chunking.log"
LOG_CHAT = PROJECT_ROOT / "_chat_2.log"


UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)


app = FastAPI(title="RAG Runner API")
app.add_middleware(
CORSMiddleware,
allow_origins=["*"],
allow_credentials=True,
allow_methods=["*"],
allow_headers=["*"],
)

def _env_with_data_folder(extra: Optional[dict] = None) -> dict:
    env = os.environ.copy()
    env.update(ENV_FROM_DOTENV)  # include everything from .env

    # Safe defaults
    env.setdefault("DATA_FOLDER", str(DATA_DIR))
    env.setdefault("CHROMA_DB", str(PROJECT_ROOT / "CHROMA_DB"))
    env.setdefault("CHROMA_DB_COLLECTION_NAME", "llm_test")
    env.setdefault("MODEL_NAMES", "gpt-4o")
    env.setdefault("COMPARISON", "0")

    if extra:
        env.update(extra)

    # ✅ log check
    print("DEBUG ENV:", {k: env[k] for k in ["OPENAI_API_KEY", "MODEL_NAMES"] if k in env})

    return env
def _run_script(script: str, env: Optional[dict] = None) -> subprocess.CompletedProcess:
    """Run a python script in the project root so relative paths/logs work."""
    return subprocess.run(
        ["python", script],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
@app.post("/run")
async def run_pipeline(
pdf: UploadFile = File(...),
questions_json: UploadFile = File(...),
# Optional overrides — usually you can just use .env for these
comparison: Optional[str] = Form(None), # "0" or "1"
):
    session_id = str(uuid.uuid4())
    session_dir = UPLOADS_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)


    # Save PDF to DATA_DIR (DATA_FOLDER)
    pdf_path = DATA_DIR / f"{session_id}_{pdf.filename}"
    with open(pdf_path, "wb") as f:
        f.write(await pdf.read())


    # Save questions JSON to temp, then move/overwrite to compare_final_test_1.json in PROJECT_ROOT
    q_json_tmp = session_dir / questions_json.filename
    with open(q_json_tmp, "wb") as f:
        f.write(await questions_json.read())


    q_json_final = PROJECT_ROOT / "compare_final_test_1.json"
    shutil.copyfile(q_json_tmp, q_json_final)

    # Prepare env
    env = _env_with_data_folder()
    if comparison is not None:
        env["COMPARISON"] = comparison


    # 1) Run generate_vectors.py first
    gen_proc = _run_script("generate_vectors.py", env=env)


    # 2) Then run chat_2.py
    chat_proc = _run_script("chat_2.py", env=env)

    result = {
    "session_id": session_id,
    "generate_vectors": {
    "returncode": gen_proc.returncode,
    "stdout": gen_proc.stdout[-4000:], # last chunk for brevity
    "stderr": gen_proc.stderr[-4000:],
    },
    "chat_2": {
    "returncode": chat_proc.returncode,
    "stdout": chat_proc.stdout[-4000:],
    "stderr": chat_proc.stderr[-4000:],
    },
    "logs": {
    "chunking_log_exists": LOG_CHUNK.exists(),
    "chat_log_exists": LOG_CHAT.exists(),
    },
    }
    # Non-zero exit? Still return payload so user can see logs/errors.
    status = 200 if (gen_proc.returncode == 0 and chat_proc.returncode == 0) else 207
    return JSONResponse(content=result, status_code=status)

@app.get("/logs/chunking")
async def get_chunking_log():
    if LOG_CHUNK.exists():
        return FileResponse(str(LOG_CHUNK))
    return JSONResponse({"detail": "_chunking.log not found"}, status_code=404)




@app.get("/logs/chat")
async def get_chat_log():
    if LOG_CHAT.exists():
        return FileResponse(str(LOG_CHAT))
    return JSONResponse({"detail": "_chat_2.log not found"}, status_code=404)