import sys, os
# Ensure user-installed packages (/tmp/.local) are visible on the K8s pod where
# pip --user is written there. Harmless on Windows (path simply does not exist).
if sys.platform.startswith("linux"):
    _user_site = "/tmp/.local/lib/python3.10/site-packages"
    if _user_site not in sys.path and os.path.isdir(_user_site):
        sys.path.insert(0, _user_site)

import base64
import json
import time
import tempfile
import asyncio
import os
import shutil
import subprocess
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

import config

# Modules built in previous steps
from core.llm import stream_llm_response, ConversationHistory, list_ollama_models
from core.tts import text_to_speech_stream
from core.stt import transcribe_audio
from core.rag import retrieve
from core.sentences import SentenceSplitter

def _load_tts_engines():
    engines = {"edge": text_to_speech_stream}
    try:
        from core.chatterbox_tts import chatterbox_tts_stream
        engines["chatterbox"] = chatterbox_tts_stream
        print("[TTS] chatterbox loaded")
    except Exception as e:
        print(f"[TTS] chatterbox unavailable: {e}")
    return engines

_TTS_ENGINES = _load_tts_engines()
_DEFAULT_TTS = "edge"
print(f"[TTS] Available: {list(_TTS_ENGINES.keys())} | Default: {_DEFAULT_TTS}")

# Lip-sync engines — loaded lazily so missing optional engines don't crash startup

from core import avatar_engine
_AVAILABLE = avatar_engine.available_engines()
# D-021: prefer wav2lip_fast for live demo (RTF 0.48, truly real-time)
# over musetalk (RTF 5.04, needs ~30s worker warm-up before first answer)
_PREFERRED = ["wav2lip_fast", "musetalk", "wav2lip", "sadtalker"]
_DEFAULT_ENGINE = next((e for e in _PREFERRED if e in _AVAILABLE), _AVAILABLE[0] if _AVAILABLE else None)
print(f"[ENGINE] Available: {_AVAILABLE} | Default: {_DEFAULT_ENGINE}")
app = FastAPI(title="Real-Time Physics Tutor Voice Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/api/models")
async def get_models():
    """Return list of available Ollama models plus cloud options.

    D-021: expose popular cloud models when their API key is in the environment,
    so the UI can let the user pick any provider.
    """
    models = list_ollama_models()
    import os

    # Direct Google Gemini
    if os.getenv("GEMINI_API_KEY"):
        models.append("cloud:google:gemini-3.5-flash")

    # Groq (free tier, fast)
    if os.getenv("GROQ_API_KEY"):
        models.extend([
            "cloud:groq:llama-3.3-70b-versatile",
            "cloud:groq:openai/gpt-oss-120b",
        ])

    # OpenRouter unified gateway — many providers via one key
    if os.getenv("OPENROUTER_API_KEY"):
        models.extend([
            "cloud:openrouter:anthropic/claude-sonnet-4-6",
            "cloud:openrouter:anthropic/claude-haiku-4-5",
            "cloud:openrouter:openai/gpt-4o",
            "cloud:openrouter:openai/gpt-4o-mini",
            "cloud:openrouter:google/gemini-3.5-flash-lite",
            "cloud:openrouter:x-ai/grok-4.3",
            "cloud:openrouter:deepseek/deepseek-chat-v3",
            "cloud:openrouter:meta-llama/llama-3.3-70b-instruct:free",
        ])

    # Legacy single-cloud env var (kept for backward compatibility)
    cloud_provider = os.getenv("CLOUD_LLM_PROVIDER", "")
    cloud_key = os.getenv("CLOUD_LLM_API_KEY", "")
    cloud_model = os.getenv("CLOUD_LLM_MODEL", "gpt-4o-mini")
    if cloud_key:
        label = f"cloud:{cloud_provider or 'openai'}:{cloud_model}"
        if label not in models:
            models.append(label)

    return {"models": models, "default": config.OLLAMA_MODEL}

@app.get("/api/engines")
async def get_engines():
    """Return lipsync engines available on this host (Rule D)."""
    return {"engines": _AVAILABLE, "default": _DEFAULT_ENGINE}

@app.websocket("/ws/chat")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("Websocket connection established")

    audio_buffer = bytearray()
    lipsync_engine = _DEFAULT_ENGINE
    tts_engine = _DEFAULT_TTS
    llm_model = config.OLLAMA_MODEL
    avatar_mode = False
    history = ConversationHistory()

    try:
        while True:
            data = await websocket.receive_text()
            payload = json.loads(data)

            input_type = payload.get("type")

            # 0. ENGINE SELECTION
            if input_type == "set_engine":
                engine = payload.get("engine", "wav2lip")
                lipsync_engine = engine if engine in _AVAILABLE else _DEFAULT_ENGINE
                print(f"Lipsync engine set to: {lipsync_engine}")
                await websocket.send_json({"type": "engine_ack", "engine": lipsync_engine})

            # 0b. TTS SELECTION
            elif input_type == "set_tts":
                tts = payload.get("tts", "edge")
                tts_engine = tts if tts in _TTS_ENGINES else _DEFAULT_TTS
                print(f"TTS engine set to: {tts_engine}")
                await websocket.send_json({"type": "tts_ack", "tts": tts_engine})

            # 0c. LLM MODEL SELECTION
            elif input_type == "set_model":
                llm_model = payload.get("model", config.OLLAMA_MODEL)
                print(f"LLM model set to: {llm_model}")
                await websocket.send_json({"type": "model_ack", "model": llm_model})

            # 0d. AVATAR MODE TOGGLE (skip lipsync when off → audio-only)
            elif input_type == "set_mode":
                avatar_mode = bool(payload.get("avatar", False))
                print(f"Avatar mode set to: {avatar_mode}")
                await websocket.send_json({"type": "mode_ack", "avatar": avatar_mode})

            # CLEAR HISTORY
            elif input_type == "clear_history":
                history.clear()
                print("[HISTORY] Cleared by user.")
                await websocket.send_json({"type": "history_cleared"})

            # 1. TEXT INPUT
            elif input_type == "text":
                user_message = payload.get("data")
                print(f"User (text): {user_message}")
                rag_context = retrieve(user_message)
                await process_and_stream_response(user_message, websocket, lipsync_engine, history, rag_context, tts_engine, llm_model, avatar_mode)

            # 2. AUDIO CHUNKS (streaming from microphone)
            elif input_type == "audio_chunk":
                chunk_b64 = payload.get("data")
                if chunk_b64:
                    audio_buffer.extend(base64.b64decode(chunk_b64))

            # 3. END OF SPEECH (user stopped talking)
            elif input_type == "audio_end":
                print(f"User finished speaking. Processing {len(audio_buffer)} bytes...")
                if len(audio_buffer) > 0:
                    stt_start = time.time()
                    loop = asyncio.get_event_loop()
                    transcript = await loop.run_in_executor(
                        None, transcribe_audio, bytes(audio_buffer)
                    )
                    print(f"[TIMING] STT: {time.time() - stt_start:.2f}s -> '{transcript}'")

                    if transcript.strip():
                        await websocket.send_json({"type": "transcript", "data": transcript})
                        rag_context = retrieve(transcript)
                        await process_and_stream_response(transcript, websocket, lipsync_engine, history, rag_context, tts_engine, llm_model, avatar_mode)

                audio_buffer.clear()

    except WebSocketDisconnect:
        print("Websocket disconnected")
    except Exception as e:
        print(f"Error in websocket: {e}")


def _run_lipsync(engine: str, audio_path: str) -> str:
    name = engine if engine in _AVAILABLE else _DEFAULT_ENGINE
    if name is None:
        raise RuntimeError("No lipsync engine available.")
    return avatar_engine.get(name).generate(audio_path).video_path


_ASSETS_DIR = os.path.join(os.path.dirname(__file__), "frontend", "assets")


async def process_and_stream_response(message: str, websocket: WebSocket, lipsync_engine: str = "wav2lip", history: "ConversationHistory | None" = None, rag_context: str = "", tts_engine: str = "edge", llm_model: str = "", avatar_mode: bool = False):
    """Core pipeline: sends text to the LLM and streams lip-synced avatar output."""
    splitter = SentenceSplitter()

    pipeline_start = time.time()
    first_token_time = None
    total_tts_time = 0.0
    total_lipsync_time = 0.0
    sentence_count = 0
    saved_video_url = None

    # Collect per-sentence videos → concat into one last_response.mp4 at the end.
    seg_dir = tempfile.mkdtemp(prefix="resp_")
    sentence_videos: list[str] = []

    print(f"Assistant is thinking & speaking... [engine: {lipsync_engine}]")

    loop = asyncio.get_event_loop()

    async def _process_sentence(text: str, idx: int, label: str = ""):
        nonlocal total_tts_time, total_lipsync_time

        await websocket.send_json({"type": "text_chunk", "data": text + " "})

        tts_start = time.time()
        audio_bytes = bytearray()
        tts_fn = _TTS_ENGINES.get(tts_engine, text_to_speech_stream)
        async for audio_chunk in tts_fn(text):
            audio_bytes.extend(audio_chunk)
        tts_elapsed = time.time() - tts_start
        total_tts_time += tts_elapsed
        print(f"[TIMING] TTS({tts_engine}) sentence #{idx}{label}: {tts_elapsed:.2f}s")

        if not audio_bytes:
            return

        # Avatar OFF → audio-only (skip Wav2Lip entirely, huge latency win)
        if not avatar_mode:
            audio_b64 = base64.b64encode(bytes(audio_bytes)).decode("utf-8")
            await websocket.send_json({"type": "audio_chunk", "data": audio_b64})
            return

        tmp_audio_path = None
        video_path = None
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(bytes(audio_bytes))
            tmp_audio_path = tmp.name

        try:
            ls_start = time.time()
            video_path = await loop.run_in_executor(None, _run_lipsync, lipsync_engine, tmp_audio_path)
            ls_elapsed = time.time() - ls_start
            total_lipsync_time += ls_elapsed
            print(f"[TIMING] {lipsync_engine} sentence #{idx}{label}: {ls_elapsed:.2f}s")

            with open(video_path, "rb") as f:
                video_bytes = f.read()
            video_b64 = base64.b64encode(video_bytes).decode("utf-8")
            await websocket.send_json({"type": "video_chunk", "data": video_b64})

            # Keep a copy of this sentence video for the end-of-response concat
            # (video_path gets deleted in the finally block below).
            try:
                seg_path = os.path.join(seg_dir, f"seg_{idx:03d}.mp4")
                with open(seg_path, "wb") as sf:
                    sf.write(video_bytes)
                sentence_videos.append(seg_path)
            except Exception as save_err:
                print(f"[SAVE] Could not stash segment #{idx}: {save_err}")

        except Exception as e:
            err_msg = str(e)
            print(f"[LIPSYNC ERROR] {lipsync_engine} sentence #{idx}{label}:\n{err_msg}")
            await websocket.send_json({"type": "lipsync_error", "engine": lipsync_engine, "detail": err_msg})
            audio_b64 = base64.b64encode(bytes(audio_bytes)).decode("utf-8")
            await websocket.send_json({"type": "audio_chunk", "data": audio_b64})

        finally:
            for p in (tmp_audio_path, video_path):
                if p and os.path.exists(p):
                    try:
                        os.unlink(p)
                    except Exception:
                        pass

    # 1. Stream LLM tokens and process sentence by sentence
    for token in stream_llm_response(message, history=history, context=rag_context, model=llm_model or None):
        if first_token_time is None:
            first_token_time = time.time()
            print(f"[TIMING] Time to first LLM token: {first_token_time - pipeline_start:.2f}s")

        # Sentence boundaries (D-019): same policy as D-017 (. ! ? / , ; : above 100 chars /
        # forced at 200), but detected inside the text, so it also works when a cloud API
        # streams several words per chunk.
        for sentence_to_speak in splitter.feed(token):
            sentence_count += 1
            await _process_sentence(sentence_to_speak, sentence_count)

    llm_total = time.time() - pipeline_start

    # 2. Handle trailing text without terminal punctuation
    for rest in splitter.flush():
        sentence_count += 1
        await _process_sentence(rest, sentence_count, " (trailing)")

    # 2b. Concatenate all sentence videos into one last_response.mp4
    #     (measured separately — NOT counted in lipsync_total).
    if sentence_videos:
        try:
            os.makedirs(_ASSETS_DIR, exist_ok=True)
            out_path = os.path.join(_ASSETS_DIR, "last_response.mp4")
            concat_start = time.time()

            if len(sentence_videos) == 1:
                shutil.copyfile(sentence_videos[0], out_path)
            else:
                list_path = os.path.join(seg_dir, "concat.txt")
                with open(list_path, "w", encoding="utf-8") as lf:
                    for p in sentence_videos:
                        # ffmpeg concat demuxer requires POSIX-style forward slashes in quoted paths
                        lf.write(f"file '{p.replace(os.sep, '/')}'\n")
                r = subprocess.run(
                    ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_path,
                     "-c:v", "libx264", "-pix_fmt", "yuv420p",
                     "-c:a", "aac", "-movflags", "+faststart", out_path],
                    capture_output=True, text=True,
                )
                if r.returncode != 0:
                    raise RuntimeError(f"ffmpeg concat exit {r.returncode}: {r.stderr[-800:]}")

            concat_elapsed = time.time() - concat_start
            print(f"[TIMING] concat: {concat_elapsed:.2f}s  ({len(sentence_videos)} segment(s))")
            saved_video_url = "/app/assets/last_response.mp4"
        except Exception as save_err:
            print(f"[SAVE] concat failed: {save_err}")

    shutil.rmtree(seg_dir, ignore_errors=True)

    total_elapsed = time.time() - pipeline_start
    avg_lipsync = total_lipsync_time / sentence_count if sentence_count else 0.0
    avg_tts = total_tts_time / sentence_count if sentence_count else 0.0

    print(
        f"[TIMING] SUMMARY -> total: {total_elapsed:.2f}s | "
        f"LLM: {llm_total:.2f}s | TTS total: {total_tts_time:.2f}s | "
        f"{lipsync_engine} total: {total_lipsync_time:.2f}s | sentences: {sentence_count}"
    )

    await websocket.send_json({
        "type": "timing",
        "engine": lipsync_engine,
        "model": llm_model or config.OLLAMA_MODEL,
        "tts": tts_engine,
        "total": round(total_elapsed, 2),
        "llm": round(llm_total, 2),
        "tts_total": round(total_tts_time, 2),
        "tts_avg": round(avg_tts, 2),
        "lipsync_total": round(total_lipsync_time, 2),
        "lipsync_avg": round(avg_lipsync, 2),
        "sentences": sentence_count,
    })
    if saved_video_url:
        await websocket.send_json({"type": "video_saved", "url": saved_video_url})
    await websocket.send_json({"type": "end_of_response"})


# Mount the frontend folder to serve the page
frontend_dir = os.path.join(os.path.dirname(__file__), "frontend")
if os.path.exists(frontend_dir):
    app.mount("/app", StaticFiles(directory=frontend_dir, html=True), name="frontend")

# D-021: new split-screen UI at /v2 (shares the same /ws/chat backend)
frontend_v2_dir = os.path.join(frontend_dir, "v2")
if os.path.exists(frontend_v2_dir):
    app.mount("/v2", StaticFiles(directory=frontend_v2_dir, html=True), name="frontend_v2")


@app.get("/")
async def root_redirect():
    """Default landing is the new v2 UI."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/v2/")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)