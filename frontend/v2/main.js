// =========================================================================
// AI Physics Tutor — v2 UI (split-screen, modern)
// Reuses the existing /ws/chat WebSocket backend; no server changes needed.
// =========================================================================

// --- Elements ---
const $ = (id) => document.getElementById(id);
const avatarVideo    = $("avatar-video");
const avatarImage    = $("avatar-image");
const badge          = $("avatar-badge");
const badgeText      = $("badge-text");
const captionText    = $("caption-text");
const thread         = $("thread");
const emptyState     = $("empty-state");
const suggestions    = $("suggestions");
const inputForm      = $("input-form");
const inputText      = $("input-text");
const btnSpeak       = $("btn-speak");
const btnNew         = $("btn-new");
const btnSettings    = $("btn-settings");
const settingsModal  = $("settings");
const selModel       = $("sel-model");
const selEngine      = $("sel-engine");
const selTts         = $("sel-tts");
const chkAvatar      = $("chk-avatar");
const chkDark        = $("chk-dark");
const statusPill     = $("status");
const mMedia         = $("m-media");
const mLlm           = $("m-llm");
const mRtf           = $("m-rtf");
const mEx            = $("m-ex");

// --- State ---
let ws = null;
let isConnected = false;
let isRecording = false;
let exchangeCount = 0;
let currentExchangeEl = null;    // DOM node of active exchange
let currentAnswerEl = null;
let currentCitationEl = null;
let currentStartTs = 0;
let firstMediaTs = null;

// Audio & video queues (play sequentially)
const mediaQueue = [];
let isPlayingMedia = false;

// Recording
let mediaRecorder = null;
let audioChunks = [];

// --- Settings persistence ---
const settings = {
  model: localStorage.getItem("v2.model") || "",
  engine: localStorage.getItem("v2.engine") || "",
  tts: localStorage.getItem("v2.tts") || "edge",
  avatarOn: localStorage.getItem("v2.avatarOn") !== "false",
  dark: localStorage.getItem("v2.dark") === "true",
};

// --- Initial theme ---
if (settings.dark) document.documentElement.setAttribute("data-theme", "dark");
chkDark.checked = settings.dark;
chkAvatar.checked = settings.avatarOn;
if (!settings.avatarOn) document.body.classList.add("avatar-off");

// --- Status helpers ---
function setStatus(text, cls = "") {
  statusPill.textContent = text;
  statusPill.className = `status ${cls}`;
}
function setBadge(text, speaking) {
  badgeText.textContent = text;
  badge.classList.toggle("idle", !speaking);
}

// --- WebSocket ---
function connectWS() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const url = `${proto}://${location.host}/ws/chat`;
  setStatus("Connecting…");
  ws = new WebSocket(url);

  ws.addEventListener("open", () => {
    isConnected = true;
    setStatus("Connected", "ok");
    // apply saved settings
    if (settings.model)  wsSend({ type: "set_model",  model: settings.model });
    if (settings.engine) wsSend({ type: "set_engine", engine: settings.engine });
    if (settings.tts)    wsSend({ type: "set_tts",    tts: settings.tts });
    wsSend({ type: "set_mode", avatar: settings.avatarOn });
  });
  ws.addEventListener("close", () => {
    isConnected = false;
    setStatus("Disconnected — retrying in 3s…", "err");
    setTimeout(connectWS, 3000);
  });
  ws.addEventListener("error", () => setStatus("WebSocket error", "err"));
  ws.addEventListener("message", (ev) => {
    try { handleMessage(JSON.parse(ev.data)); }
    catch (e) { console.error("Bad message", e, ev.data); }
  });
}
function wsSend(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
}

// --- Message handler ---
function handleMessage(m) {
  switch (m.type) {
    case "transcript":
      // STT result for user's speech
      setQuestion(m.data);
      break;
    case "text_chunk":
      appendAnswer(m.data);
      break;
    case "audio_chunk":
      queueMedia({ kind: "audio", data: m.data });
      break;
    case "video_chunk":
      queueMedia({ kind: "video", data: m.data });
      break;
    case "timing":
      updateMetrics(m);
      break;
    case "video_saved":
      // final concatenated video saved — could be used for download in future
      break;
    case "end_of_response":
      finishExchange();
      break;
    case "lipsync_error":
      console.warn("Lipsync error:", m);
      break;
    case "history_cleared":
      // nothing to do (UI already cleared)
      break;
    // acks
    case "engine_ack":
    case "tts_ack":
    case "model_ack":
    case "mode_ack":
      break;
  }
}

// --- Exchange management ---
function startExchange(question) {
  if (emptyState) emptyState.style.display = "none";
  suggestions.style.display = "none";
  currentStartTs = performance.now();
  firstMediaTs = null;
  exchangeCount += 1;
  mEx.textContent = String(exchangeCount);
  // Clear previous thread — the UI shows only the current exchange (like mockup)
  thread.innerHTML = "";
  currentExchangeEl = document.createElement("div");
  currentExchangeEl.className = "exchange";
  currentExchangeEl.innerHTML = `
    <div class="question">${escapeHtml(question)}</div>
    <div class="answer" aria-live="polite"></div>
  `;
  thread.appendChild(currentExchangeEl);
  currentAnswerEl = currentExchangeEl.querySelector(".answer");
  currentCitationEl = null;
  // reset caption
  captionText.textContent = "";
  setBadge("Thinking", false);
}
function setQuestion(text) {
  // Called when STT transcript arrives (voice input)
  startExchange(text);
}
function appendAnswer(chunk) {
  if (!currentAnswerEl) startExchange(inputText.value.trim() || "…");
  currentAnswerEl.insertAdjacentText("beforeend", chunk);
  // live caption follows the answer text
  captionText.textContent = currentAnswerEl.textContent;
  scrollBody();
}
function finishExchange() {
  setBadge("Idle", false);
  // Post-process: detect equations / sources from the final text
  if (currentAnswerEl) {
    enhanceAnswer(currentAnswerEl);
    if (window.MathJax && MathJax.typesetPromise) {
      MathJax.typesetPromise([currentAnswerEl]).catch(() => {});
    }
  }
}

// --- Equation + source detection (simple heuristics) ---
const EQUATION_PATTERNS = [
  /\bF\s*=\s*m\s*\*?\s*a\b/, /\bE\s*=\s*mc\^?2\b/, /\bv\s*=\s*u\s*\+\s*at\b/,
  /\bPV\s*=\s*nRT\b/, /\bE\s*=\s*h[νf]\b/,
];
function enhanceAnswer(el) {
  let txt = el.textContent;
  // detect common physics formulas
  for (const re of EQUATION_PATTERNS) {
    const m = txt.match(re);
    if (m) {
      const card = document.createElement("div");
      card.className = "equation-card";
      card.innerHTML = `
        <div class="equation-formula">${m[0]}</div>
        <div class="equation-desc"></div>
      `;
      el.parentNode.insertBefore(card, el.nextSibling);
      break;
    }
  }
}

// --- Media queue (audio + video chunks play in order) ---
function queueMedia(item) {
  mediaQueue.push(item);
  if (!isPlayingMedia) playNextMedia();
}
async function playNextMedia() {
  if (mediaQueue.length === 0) {
    isPlayingMedia = false;
    setBadge("Idle", false);
    return;
  }
  isPlayingMedia = true;
  const item = mediaQueue.shift();
  if (!firstMediaTs) {
    firstMediaTs = performance.now();
    const delta = ((firstMediaTs - currentStartTs) / 1000).toFixed(2);
    mMedia.textContent = `${delta}s`;
  }
  setBadge("Speaking", true);
  try {
    if (item.kind === "audio") {
      await playAudio(item.data);
    } else if (item.kind === "video") {
      await playVideo(item.data);
    }
  } catch (e) {
    console.error("media playback failed", e);
  }
  playNextMedia();
}
function playAudio(b64) {
  return new Promise((res) => {
    const audio = new Audio("data:audio/mp3;base64," + b64);
    audio.onended = res;
    audio.onerror = res;
    audio.play().catch(res);
  });
}
function playVideo(b64) {
  return new Promise((res) => {
    const blob = b64ToBlob(b64, "video/mp4");
    const url = URL.createObjectURL(blob);
    avatarVideo.loop = false;
    avatarVideo.muted = false;
    avatarVideo.src = url;
    const done = () => {
      avatarVideo.onended = null;
      URL.revokeObjectURL(url);
      // return to the loop (idle) video if queue empty
      if (mediaQueue.length === 0) {
        avatarVideo.loop = true;
        avatarVideo.muted = true;
        avatarVideo.src = "/app/assets/teacher_idle_25fps.mp4";
        avatarVideo.play().catch(() => {});
      }
      res();
    };
    avatarVideo.onended = done;
    avatarVideo.onerror = done;
    avatarVideo.play().catch(done);
  });
}
function b64ToBlob(b64, type) {
  const bin = atob(b64);
  const arr = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
  return new Blob([arr], { type });
}

// --- Metrics ---
function updateMetrics(m) {
  mLlm.textContent = `${m.llm?.toFixed(2) ?? "—"}s`;
  mRtf.textContent = m.lipsync_avg ? `${m.lipsync_avg.toFixed(2)}s` : "—";
  mEx.textContent  = String(exchangeCount);
}

// --- Idle video on load ---
function startIdleVideo() {
  avatarVideo.loop = true;
  avatarVideo.muted = true;
  avatarVideo.src = "/app/assets/teacher_idle_25fps.mp4";
  avatarVideo.play().catch(() => {
    // Fallback: show static image if idle video missing
    document.body.classList.add("avatar-off");
  });
  avatarVideo.onerror = () => {
    document.body.classList.add("avatar-off");
  };
}

// --- Input handling ---
inputForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendText(inputText.value.trim());
});
function sendText(text) {
  if (!text || !isConnected) return;
  startExchange(text);
  inputText.value = "";
  wsSend({ type: "text", data: text });
}

// --- Suggestion chips ---
suggestions.addEventListener("click", (e) => {
  const c = e.target.closest(".chip");
  if (c) sendText(c.dataset.q);
});

// --- Voice recording (hold to speak) ---
async function startRecording() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    mediaRecorder = new MediaRecorder(stream, { mimeType: "audio/webm;codecs=opus" });
    audioChunks = [];
    mediaRecorder.ondataavailable = (e) => { if (e.data.size) audioChunks.push(e.data); };
    mediaRecorder.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      await sendAudioChunks();
    };
    mediaRecorder.start(250);
    isRecording = true;
    btnSpeak.classList.add("recording");
    setBadge("Listening", false);
  } catch (e) {
    alert("Microphone access denied. You can still type questions.");
  }
}
function stopRecording() {
  if (!mediaRecorder || mediaRecorder.state === "inactive") return;
  mediaRecorder.stop();
  isRecording = false;
  btnSpeak.classList.remove("recording");
}
async function sendAudioChunks() {
  const blob = new Blob(audioChunks, { type: "audio/webm" });
  const buf = await blob.arrayBuffer();
  const b64 = btoa(String.fromCharCode(...new Uint8Array(buf)));
  wsSend({ type: "audio_chunk", data: b64 });
  wsSend({ type: "audio_end" });
}

// Hold to speak + click toggle fallback
btnSpeak.addEventListener("mousedown", startRecording);
btnSpeak.addEventListener("mouseup",   stopRecording);
btnSpeak.addEventListener("mouseleave", () => isRecording && stopRecording());
btnSpeak.addEventListener("touchstart", (e) => { e.preventDefault(); startRecording(); });
btnSpeak.addEventListener("touchend",   stopRecording);

// --- New conversation ---
btnNew.addEventListener("click", () => {
  wsSend({ type: "clear_history" });
  thread.innerHTML = "";
  if (emptyState) emptyState.style.display = "";
  suggestions.style.display = "";
  captionText.textContent = "";
  exchangeCount = 0;
  mEx.textContent = "0";
  mMedia.textContent = "—";
  mLlm.textContent = "—";
  mRtf.textContent = "—";
  setBadge("Idle", false);
});

// --- Settings modal ---
btnSettings.addEventListener("click", () => settingsModal.classList.remove("hidden"));
settingsModal.addEventListener("click", (e) => {
  if (e.target.dataset.close) settingsModal.classList.add("hidden");
});

// Model / engine / tts options
async function loadOptions() {
  try {
    const [models, engines] = await Promise.all([
      fetch("/api/models").then((r) => r.json()),
      fetch("/api/engines").then((r) => r.json()),
    ]);
    selModel.innerHTML = models.models.map((m) =>
      `<option value="${m}" ${m === models.default ? "selected" : ""}>${m}</option>`).join("");
    if (settings.model) selModel.value = settings.model;
    selEngine.innerHTML = engines.engines.map((e) =>
      `<option value="${e}" ${e === engines.default ? "selected" : ""}>${e}</option>`).join("");
    if (settings.engine) selEngine.value = settings.engine;
  } catch (e) {
    console.warn("options fetch failed", e);
  }
  // TTS options are fixed (backend knows)
  selTts.innerHTML = `
    <option value="edge" ${settings.tts === "edge" ? "selected" : ""}>Edge-TTS (Sonia)</option>
    <option value="chatterbox" ${settings.tts === "chatterbox" ? "selected" : ""}>Chatterbox</option>
  `;
}
selModel.addEventListener("change", () => {
  settings.model = selModel.value;
  localStorage.setItem("v2.model", settings.model);
  wsSend({ type: "set_model", model: settings.model });
});
selEngine.addEventListener("change", () => {
  settings.engine = selEngine.value;
  localStorage.setItem("v2.engine", settings.engine);
  wsSend({ type: "set_engine", engine: settings.engine });
});
selTts.addEventListener("change", () => {
  settings.tts = selTts.value;
  localStorage.setItem("v2.tts", settings.tts);
  wsSend({ type: "set_tts", tts: settings.tts });
});
chkAvatar.addEventListener("change", () => {
  settings.avatarOn = chkAvatar.checked;
  localStorage.setItem("v2.avatarOn", settings.avatarOn);
  document.body.classList.toggle("avatar-off", !settings.avatarOn);
  wsSend({ type: "set_mode", avatar: settings.avatarOn });
});
chkDark.addEventListener("change", () => {
  settings.dark = chkDark.checked;
  localStorage.setItem("v2.dark", settings.dark);
  if (settings.dark) document.documentElement.setAttribute("data-theme", "dark");
  else document.documentElement.removeAttribute("data-theme");
});

// --- Helpers ---
function scrollBody() {
  const body = $("chat-body");
  body.scrollTop = body.scrollHeight;
}
function escapeHtml(s) {
  const d = document.createElement("div");
  d.textContent = s;
  return d.innerHTML;
}

// --- Boot ---
startIdleVideo();
loadOptions().then(connectWS);
setBadge("Idle", false);
