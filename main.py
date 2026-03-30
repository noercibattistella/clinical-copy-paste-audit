from __future__ import annotations

import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse


BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "dados.csv"

OUTPUT_FILES = {
    "resultado_enriquecido": BASE_DIR / "resultado_enriquecido.csv",
    "doctor_pattern_result": BASE_DIR / "doctor_pattern_result.csv",
    "audit_base_final": BASE_DIR / "audit_base_final.csv",
    "audit_top_notes": BASE_DIR / "audit_top_notes.csv",
    "audit_top_doctors": BASE_DIR / "audit_top_doctors.csv",
}

PIPELINE_SCRIPTS = [
    "batch_detector.py",
    "doctor_pattern_detector.py",
    "audit_export.py",
]

app = FastAPI(
    title="Clinical Copy-Paste Audit API",
    version="1.0.0",
    description=(
        "API para auditoria de possível copy/paste em evoluções clínicas. "
        "Recebe um CSV, executa o pipeline e disponibiliza os resultados."
    ),
)


def validate_csv_columns(csv_path: Path) -> Dict[str, object]:
    required_cols = {
        "patient_id",
        "doctor_id",
        "note_text",
        "created_at",
        "edit_time_seconds",
        "num_edit_events",
        "max_insert_burst",
    }

    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Erro ao ler CSV: {exc}") from exc

    missing = required_cols - set(df.columns)
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"CSV inválido. Colunas obrigatórias ausentes: {sorted(missing)}"
        )

    return {
        "num_rows": int(len(df)),
        "num_patients": int(df["patient_id"].nunique()),
        "num_doctors": int(df["doctor_id"].nunique()),
        "columns": list(df.columns),
    }


def run_script(script_name: str) -> str:
    script_path = BASE_DIR / script_name

    if not script_path.exists():
        raise HTTPException(
            status_code=500,
            detail=f"Script não encontrado: {script_name}"
        )

    try:
        completed = subprocess.run(
            ["python", str(script_path)],
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            check=True,
            encoding="utf-8",
            errors="replace",
        )
        return completed.stdout.strip()
    except subprocess.CalledProcessError as exc:
        error_message = (
            f"Falha ao executar {script_name}\n\n"
            f"STDOUT:\n{exc.stdout}\n\n"
            f"STDERR:\n{exc.stderr}"
        )
        raise HTTPException(status_code=500, detail=error_message) from exc


def run_pipeline() -> Dict[str, object]:
    logs: List[Dict[str, str]] = []

    for script in PIPELINE_SCRIPTS:
        output = run_script(script)
        logs.append({
            "script": script,
            "output": output[-4000:] if output else ""
        })

    generated_files = {
        name: str(path.name)
        for name, path in OUTPUT_FILES.items()
        if path.exists()
    }

    if not OUTPUT_FILES["audit_base_final"].exists():
        raise HTTPException(
            status_code=500,
            detail="Pipeline executou, mas audit_base_final.csv não foi gerado."
        )

    summary = get_latest_summary()

    return {
        "message": "Pipeline executado com sucesso.",
        "generated_files": generated_files,
        "logs": logs,
        "summary": summary,
    }


def get_latest_summary() -> Dict[str, object]:
    summary: Dict[str, object] = {
        "input_exists": INPUT_FILE.exists(),
        "outputs": {},
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }

    for name, path in OUTPUT_FILES.items():
        file_info: Dict[str, object] = {
            "exists": path.exists(),
            "filename": path.name,
        }

        if path.exists():
            try:
                df = pd.read_csv(path)
                file_info["rows"] = int(len(df))
                file_info["columns"] = list(df.columns)
            except Exception:
                file_info["rows"] = None
                file_info["columns"] = None

        summary["outputs"][name] = file_info

    audit_path = OUTPUT_FILES["audit_base_final"]
    if audit_path.exists():
        try:
            audit_df = pd.read_csv(audit_path)

            summary["audit_base_final_preview"] = audit_df.head(10).to_dict(orient="records")
            summary["audit_base_final_metrics"] = {
                "total_rows": int(len(audit_df)),
                "review_recommended": int(audit_df["review_recommended"].sum()) if "review_recommended" in audit_df.columns else None,
                "critical_priority": int((audit_df["final_audit_priority"] == "critica").sum()) if "final_audit_priority" in audit_df.columns else None,
                "high_priority": int((audit_df["final_audit_priority"] == "alta").sum()) if "final_audit_priority" in audit_df.columns else None,
            }
        except Exception:
            summary["audit_base_final_preview"] = []
            summary["audit_base_final_metrics"] = {}

    return summary


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/")
def root() -> Dict[str, object]:
    return {
        "service": "Clinical Copy-Paste Audit API",
        "status": "running",
        "docs": "/docs",
        "redoc": "/redoc",
        "downloadable_files": list(OUTPUT_FILES.keys()),
    }


@app.post("/audit/upload-and-run")
async def upload_and_run(file: UploadFile = File(...)) -> JSONResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Arquivo sem nome.")

    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Envie um arquivo .csv")

    try:
        with INPUT_FILE.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    finally:
        await file.close()

    dataset_info = validate_csv_columns(INPUT_FILE)
    pipeline_result = run_pipeline()

    return JSONResponse(
        content={
            "dataset_info": dataset_info,
            "pipeline_result": pipeline_result,
        }
    )


@app.post("/audit/run")
def audit_run_existing_file() -> JSONResponse:
    if not INPUT_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="dados.csv não encontrado na pasta do projeto."
        )

    dataset_info = validate_csv_columns(INPUT_FILE)
    pipeline_result = run_pipeline()

    return JSONResponse(
        content={
            "dataset_info": dataset_info,
            "pipeline_result": pipeline_result,
        }
    )


@app.get("/audit/summary")
def audit_summary() -> JSONResponse:
    return JSONResponse(content=get_latest_summary())


@app.get("/audit/download/{file_key}")
def download_file(file_key: str):
    if file_key not in OUTPUT_FILES:
        raise HTTPException(
            status_code=404,
            detail=f"Arquivo inválido. Use um destes: {list(OUTPUT_FILES.keys())}"
        )

    path = OUTPUT_FILES[file_key]
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Arquivo ainda não gerado: {path.name}"
        )

    return FileResponse(
        path=str(path),
        filename=path.name,
        media_type="text/csv",
    )


@app.get("/audit/download-input")
def download_input():
    if not INPUT_FILE.exists():
        raise HTTPException(status_code=404, detail="dados.csv não encontrado.")

    return FileResponse(
        path=str(INPUT_FILE),
        filename=INPUT_FILE.name,
        media_type="text/csv",
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)