# -*- coding: utf-8 -*-
"""JointBERT-CRF 聊天查询后端（Starlette + Uvicorn）。

启动：
    .venv/Scripts/python.exe -m webapp.server --host 127.0.0.1 --port 8000
或：
    uvicorn webapp.server:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route
from starlette.staticfiles import StaticFiles

from webapp.nlu_service import CrossWOZAssistant

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"

assistant: CrossWOZAssistant | None = None


def get_assistant() -> CrossWOZAssistant:
    global assistant
    if assistant is None:
        assistant = CrossWOZAssistant(
            checkpoint_path=PROJECT_ROOT / "checkpoints" / "best_model.pt",
            db_dir=PROJECT_ROOT / "data" / "raw" / "database",
        )
    return assistant


@asynccontextmanager
async def lifespan(app: Starlette):
    get_assistant()  # 启动即预热模型与数据库，避免首条消息卡顿
    yield


async def index_page(request: Request) -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


async def health_api(request: Request) -> JSONResponse:
    try:
        svc = get_assistant()
        return JSONResponse({
            "status": "ok",
            "device": str(svc.device),
            "model": str(svc.ckpt_path.name),
            "threshold": svc.threshold,
            "num_da_labels": svc.vocab.num_da,
            "num_bio_labels": svc.vocab.num_bio,
            "load_seconds": svc.load_seconds,
        })
    except Exception as e:
        return JSONResponse({"status": "error", "detail": str(e)}, status_code=500)


async def chat_api(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "请求体必须是 JSON"}, status_code=400)
    message = str(payload.get("message", "")).strip()
    session_id = str(payload.get("session_id", "default"))[:64] or "default"
    if not message:
        return JSONResponse({"error": "消息不能为空"}, status_code=400)
    if len(message) > 500:
        return JSONResponse({"error": "单条消息请控制在 500 字以内"}, status_code=400)

    svc = get_assistant()
    result = await run_in_threadpool(svc.chat, session_id, message)
    return JSONResponse(result)


async def reset_api(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    session_id = str(payload.get("session_id", "default"))[:64] or "default"
    get_assistant().reset_session(session_id)
    return JSONResponse({"status": "ok"})


def create_app() -> Starlette:
    from starlette.routing import Mount

    routes = [
        Route("/", index_page, methods=["GET"]),
        Route("/api/health", health_api, methods=["GET"]),
        Route("/api/chat", chat_api, methods=["POST"]),
        Route("/api/reset", reset_api, methods=["POST"]),
        Mount("/static", app=StaticFiles(directory=str(STATIC_DIR)), name="static"),
    ]
    return Starlette(routes=routes, lifespan=lifespan)


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="JointBERT-CRF 对话查询服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run("webapp.server:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
