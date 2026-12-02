"""Live call avatar agent.

Browser mic -> VAD -> Whisper (STT) -> Claude (streaming) -> Kokoro (TTS)
-> SoulX-FlashHead Lite (+ streaming GFPGAN) -> JPEG frames + audio back to the browser.

The avatar runs continuously: while nobody is speaking it is fed silence (idle motion);
when the agent talks, its TTS audio drives the lips. One call at a time.

Run (on the pod):  python -m uvicorn server:app --host 0.0.0.0 --port 7860
Env:
  ANTHROPIC_API_KEY   required
  CLAUDE_MODEL        default claude-opus-5-5
  CLAUDE_EFFORT       default low (fastest replies)
  AGENT_PROMPT        persona / instructions (system prompt)
  AVATAR_IMAGE        face image, default <repo>/examples/girl.png
  WHISPER_MODEL       default large-v3-turbo      STT_LANG  e.g. en, hi, ta (empty = auto)
  TTS_LANG            kokoro lang code: a=US English, b=UK English, h=Hindi   TTS_VOICE  default af_heart
  END_SILENCE_MS      pause that ends your turn, default 600
  LEAD_SECONDS        how far video generation may run ahead of playback, default 0.8
"""
import asyncio
import collections
import json
import logging
import os
import re
import struct
import sys
import threading
import time
from fractions import Fraction

import anthropic
import cv2
import numpy as np
import torch
import webrtcvad
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from scipy.signal import resample_poly

REPO = os.environ.get("FLASHHEAD_REPO", "/workspace/SoulX-FlashHead")
sys.path.insert(0, REPO)
from flash_head.inference import (  # noqa: E402
    get_audio_embedding, get_base_data, get_infer_params, get_pipeline, run_pipeline,
)
import gfpgan_stage  # noqa: E402  (written into the repo by flashhead.sh)

log = logging.getLogger("call_agent")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

MODEL = os.environ.get("CLAUDE_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("CLAUDE_EFFORT", "low")
SYSTEM = os.environ.get("AGENT_PROMPT", (
    "You are a friendly assistant on a live video call. Your words are spoken aloud by an avatar, so "
    "answer like a person talking: one to three short sentences, plain words, no lists, no markdown, "
    "no emojis, no stage directions. If you did not catch something, ask the caller to repeat it."
))
AVATAR_IMAGE = os.environ.get("AVATAR_IMAGE", f"{REPO}/examples/girl.png")
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "large-v3-turbo")
STT_LANG = os.environ.get("STT_LANG") or None
TTS_LANG = os.environ.get("TTS_LANG", "a")
TTS_VOICE = os.environ.get("TTS_VOICE", "af_heart")
END_SILENCE_MS = int(os.environ.get("END_SILENCE_MS", "600"))
LEAD_SECONDS = float(os.environ.get("LEAD_SECONDS", "0.8"))
JPEG_QUALITY = int(os.environ.get("JPEG_QUALITY", "80"))

MIC_SR = 16000          # browser sends 16 kHz mono int16
VAD_FRAME = 320         # 20 ms at 16 kHz
KOKORO_SR = 24000


# --------------------------------------------------------------------------- avatar
class Avatar:
    """FlashHead Lite streaming generator: one chunk of frames per slice of audio."""

    def __init__(self):
        log.info("loading FlashHead Lite ...")
        self.pipe = get_pipeline(world_size=1, ckpt_dir=f"{REPO}/models/SoulX-FlashHead-1_3B",
                                 model_type="lite", wav2vec_dir=f"{REPO}/models/wav2vec2-base-960h")
        get_base_data(self.pipe, cond_image_path_or_dir=AVATAR_IMAGE, base_seed=9999, use_face_crop=False)
        p = get_infer_params()
        self.sr = int(p["sample_rate"])
        self.fps = int(p["tgt_fps"])
        cached = int(p["cached_audio_duration"])
        frame_num = int(p["frame_num"])
        self.motion = int(p["motion_frames_num"])
        self.slice_samples = (frame_num - self.motion) * self.sr // self.fps
        self.dq = collections.deque([0.0] * (self.sr * cached), maxlen=self.sr * cached)
        self.end_idx = cached * self.fps
        self.start_idx = self.end_idx - frame_num
        self.speech = np.zeros(0, np.float32)
        self.lock = threading.Lock()
        if gfpgan_stage.enabled():
            gfpgan_stage.load()
        log.info("avatar ready: %d fps, %.2fs per chunk", self.fps, self.slice_samples / self.sr)

    def push_speech(self, pcm):
        with self.lock:
            self.speech = np.concatenate([self.speech, pcm.astype(np.float32)])

    def clear_speech(self):
        with self.lock:
            self.speech = np.zeros(0, np.float32)

    def pending_seconds(self):
        with self.lock:
            return len(self.speech) / self.sr

    @torch.no_grad()
    def next_chunk(self):
        with self.lock:
            take, self.speech = self.speech[:self.slice_samples], self.speech[self.slice_samples:]
        if len(take) < self.slice_samples:
            take = np.concatenate([take, np.zeros(self.slice_samples - len(take), np.float32)])
        self.dq.extend(take.tolist())
        t0 = time.time()
        emb = get_audio_embedding(self.pipe, np.array(self.dq), self.start_idx, self.end_idx)
        video = run_pipeline(self.pipe, emb)[self.motion:]
        frames = video.cpu().numpy()
        gen_s = time.time() - t0
        frames, gf_s = gfpgan_stage.enhance_frames(frames)
        return frames, take, gen_s, gf_s

    def run(self, send_bytes, stop: threading.Event):
        """Generate chunks until `stop` is set, staying at most LEAD_SECONDS ahead of real time."""
        t0, produced = None, 0.0
        while not stop.is_set():
            if t0 is not None:
                ahead = produced - (time.time() - t0)
                if ahead > LEAD_SECONDS:
                    stop.wait(ahead - LEAD_SECONDS)
                    continue
                elif ahead < -0.5:  # fell behind (GPU too slow): resync instead of piling up lag
                    log.warning("avatar fell %.2fs behind real time", -ahead)
                    t0 = time.time() - produced
            try:
                frames, audio, gen_s, gf_s = self.next_chunk()
            except Exception:
                log.exception("avatar chunk failed")
                stop.wait(0.5)
                continue
            dur = len(audio) / self.sr
            if t0 is None:
                t0 = time.time()
            produced += dur
            if gen_s + gf_s > dur:
                log.warning("chunk took %.2fs (gen %.2f + gfpgan %.2f) for %.2fs of video: NOT real-time",
                            gen_s + gf_s, gen_s, gf_s, dur)
            if not send_bytes(pack_chunk(frames, audio, self.sr, self.fps)):
                break
        log.info("avatar loop stopped")


def pack_chunk(frames, audio, sr, fps):
    """[u8 type=1][u32 sr][u16 fps][u16 nframes][u32 pcm_len][pcm int16][{u32 len, jpeg}*nframes]"""
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
    parts = [struct.pack("<BIHHI", 1, sr, fps, len(frames), len(pcm)), pcm]
    for f in frames:
        ok, jpg = cv2.imencode(".jpg", np.ascontiguousarray(f[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        b = jpg.tobytes()
        parts += [struct.pack("<I", len(b)), b]
    return b"".join(parts)


# --------------------------------------------------------------------------- speech in / out
class STT:
    def __init__(self):
        from faster_whisper import WhisperModel
        log.info("loading Whisper %s ...", WHISPER_MODEL)
        self.model = WhisperModel(WHISPER_MODEL, device="cuda", compute_type="float16")

    def transcribe(self, pcm16: bytes) -> str:
        audio = np.frombuffer(pcm16, np.int16).astype(np.float32) / 32768.0
        segments, _ = self.model.transcribe(audio, language=STT_LANG, beam_size=1, vad_filter=False,
                                            condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segments).strip()


class TTS:
    def __init__(self, out_sr):
        from kokoro import KPipeline
        log.info("loading Kokoro TTS (lang %s, voice %s) ...", TTS_LANG, TTS_VOICE)
        self.pipe = KPipeline(lang_code=TTS_LANG)
        r = Fraction(out_sr, KOKORO_SR)
        self.up, self.down = r.numerator, r.denominator

    def synth(self, text: str) -> np.ndarray:
        parts = []
        for _, _, audio in self.pipe(text, voice=TTS_VOICE):
            if audio is not None:
                parts.append(audio.cpu().numpy() if hasattr(audio, "cpu") else np.asarray(audio))
        if not parts:
            return np.zeros(0, np.float32)
        return resample_poly(np.concatenate(parts), self.up, self.down).astype(np.float32)


# --------------------------------------------------------------------------- one call
SENTENCE_END = re.compile(r"[.!?…](?:[\"')\]]*)\s+|\n+")


class Call:
    def __init__(self, ws: WebSocket, loop):
        self.ws, self.loop = ws, loop
        self.vad = webrtcvad.Vad(2)
        self.pre_roll = collections.deque(maxlen=15)   # 300 ms before speech starts
        self.utt = bytearray()
        self.in_utt = False
        self.speech_run = 0
        self.silence_run = 0
        self.mic_buf = bytearray()
        self.history = []
        self.carry_user = ""      # user text whose turn was interrupted before any reply
        self.turn_task = None
        self.stop = threading.Event()

    # ---- outbound
    async def send_json(self, **msg):
        try:
            await self.ws.send_text(json.dumps(msg))
        except Exception:
            pass

    def send_bytes_threadsafe(self, b: bytes) -> bool:
        fut = asyncio.run_coroutine_threadsafe(self.ws.send_bytes(b), self.loop)
        try:
            fut.result(timeout=5)
            return True
        except Exception:
            self.stop.set()          # socket gone -> end this call's avatar stream
            return False

    # ---- inbound mic audio (int16 16 kHz, any length)
    def on_mic(self, data: bytes):
        self.mic_buf += data
        while len(self.mic_buf) >= VAD_FRAME * 2:
            frame = bytes(self.mic_buf[:VAD_FRAME * 2])
            del self.mic_buf[:VAD_FRAME * 2]
            self.on_vad_frame(frame)

    def agent_busy(self):
        return (self.turn_task is not None and not self.turn_task.done()) or AVATAR.pending_seconds() > 0

    def on_vad_frame(self, frame: bytes):
        speech = self.vad.is_speech(frame, MIC_SR)
        if not self.in_utt:
            self.pre_roll.append(frame)
            self.speech_run = self.speech_run + 1 if speech else 0
            if self.speech_run >= 3:                  # 60 ms of speech -> utterance starts
                self.in_utt, self.silence_run = True, 0
                self.utt = bytearray(b"".join(self.pre_roll))
                self.pre_roll.clear()
            return
        self.utt += frame
        if speech:
            self.speech_run += 1
            self.silence_run = 0
            if self.speech_run == 15 and self.agent_busy():   # 300 ms of talking over the agent
                self.interrupt("caller started talking")
        else:
            self.silence_run += 1
            if self.silence_run * 20 >= END_SILENCE_MS:
                pcm = bytes(self.utt)
                self.in_utt, self.speech_run, self.utt = False, 0, bytearray()
                if len(pcm) >= MIC_SR * 2 * 0.3:      # ignore blips under 300 ms
                    self.start_turn(pcm=pcm)

    # ---- turns
    def start_turn(self, pcm=None, text=None):
        if self.agent_busy():
            self.interrupt("new turn")
        self.turn_task = asyncio.ensure_future(self.turn(pcm=pcm, text=text))

    def interrupt(self, why):
        AVATAR.clear_speech()
        if self.turn_task and not self.turn_task.done():
            self.turn_task.cancel()
        # tell the page to drop audio/frames it already buffered so the avatar stops talking at once
        asyncio.ensure_future(self.send_json(type="flush", text=f"interrupted ({why})"))

    async def turn(self, pcm=None, text=None):
        if pcm is not None:
            await self.send_json(type="status", text="transcribing ...")
            text = await self.loop.run_in_executor(None, STT_MODEL.transcribe, pcm)
        text = (text or "").strip()
        if not text:
            await self.send_json(type="status", text="(heard nothing)")
            return
        await self.send_json(type="user", text=text)
        if self.carry_user:
            text, self.carry_user = f"{self.carry_user} {text}", ""
        self.history.append({"role": "user", "content": text})

        spoken, pending = "", ""
        try:
            async with CLAUDE.beta.messages.stream(
                model=MODEL,
                max_tokens=4096,
                system=SYSTEM,
                messages=self.history,
                output_config={"effort": EFFORT},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            ) as stream:
                async for delta in stream.text_stream:
                    pending += delta
                    while True:
                        m = SENTENCE_END.search(pending)
                        if not m or m.end() < 12:          # avoid speaking tiny fragments
                            break
                        sentence, pending = pending[:m.end()].strip(), pending[m.end():]
                        spoken += sentence + " "
                        await self.speak(sentence)
                if pending.strip():
                    spoken += pending.strip()
                    await self.speak(pending.strip())
                final = await stream.get_final_message()
            if final.stop_reason == "refusal":
                log.warning("Claude declined this turn")
                if not spoken:
                    await self.speak("Sorry, I can't help with that one.")
            # pass the whole assistant turn back unchanged (keeps thinking blocks valid)
            self.history.append({"role": "assistant", "content": final.content})
            await self.send_json(type="agent_done")
        except asyncio.CancelledError:
            if spoken.strip():
                self.history.append({"role": "assistant", "content": spoken.strip() + " ..."})
            else:   # nothing said: keep alternation by folding this user text into the next turn
                self.history.pop()
                self.carry_user = text
            raise
        except anthropic.APIStatusError as e:
            log.error("Claude API error %s: %s", e.status_code, e.message)
            self.history.pop()
            await self.send_json(type="status", text=f"Claude API error {e.status_code}")
        except anthropic.APIConnectionError:
            log.exception("Claude connection error")
            self.history.pop()
            await self.send_json(type="status", text="Claude connection error")

    async def speak(self, sentence: str):
        await self.send_json(type="agent", text=sentence)
        audio = await self.loop.run_in_executor(None, TTS_MODEL.synth, sentence)
        AVATAR.push_speech(audio)


# --------------------------------------------------------------------------- app
app = FastAPI()
HERE = os.path.dirname(os.path.abspath(__file__))
AVATAR: Avatar = None
STT_MODEL: STT = None
TTS_MODEL: TTS = None
CLAUDE = anthropic.AsyncAnthropic()
ACTIVE = {"call": None, "thread": None}


@app.on_event("startup")
def load_models():
    global AVATAR, STT_MODEL, TTS_MODEL
    AVATAR = Avatar()
    STT_MODEL = STT()
    TTS_MODEL = TTS(AVATAR.sr)
    log.info("all models loaded - open the page and press Start call")


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "index.html"))


# pod-start.sh stops the pod after IDLE_STOP_MIN minutes without a call; a live call keeps this file fresh.
ACTIVITY_FILE = os.environ.get("ACTIVITY_FILE", "/tmp/flashhead_activity")


def mark_activity():
    try:
        with open(ACTIVITY_FILE, "a"):
            os.utime(ACTIVITY_FILE, None)
    except OSError:
        pass


async def _heartbeat():
    while True:
        mark_activity()
        await asyncio.sleep(30)


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    heartbeat = asyncio.create_task(_heartbeat())
    loop = asyncio.get_running_loop()
    # one call at a time: stop the previous avatar stream
    if ACTIVE["call"] is not None:
        ACTIVE["call"].stop.set()
        await loop.run_in_executor(None, ACTIVE["thread"].join, 10)
    AVATAR.clear_speech()
    call = Call(ws, loop)
    ACTIVE["call"] = call
    th = threading.Thread(target=AVATAR.run, args=(call.send_bytes_threadsafe, call.stop), daemon=True)
    ACTIVE["thread"] = th
    th.start()
    await call.send_json(type="status", text="connected - start talking")
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("bytes"):
                call.on_mic(msg["bytes"])
            elif msg.get("text"):
                data = json.loads(msg["text"])
                if data.get("type") == "text" and data.get("text", "").strip():
                    call.start_turn(text=data["text"])
    except WebSocketDisconnect:
        pass
    finally:
        heartbeat.cancel()
        mark_activity()          # idle timer restarts from the end of the call
        if call.turn_task and not call.turn_task.done():
            call.turn_task.cancel()
        call.stop.set()
        if ACTIVE["call"] is call:
            AVATAR.clear_speech()
        log.info("call ended")
