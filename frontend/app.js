(() => {
  "use strict";

  const state = {
    mode: "webcam", // "webcam" | "video"
    backendConnected: false,
    healthTimer: null,

    // Webcam state
    mediaStream: null,
    webcamWs: null,
    webcamActive: false,
    webcamCaptureTimer: null,
    frameInFlight: false,
    intentionalWebcamClose: false,
    lastFrameSentAt: 0,
    smoothedFps: 0,

    // Video upload state
    selectedFile: null,
    videoWs: null,
    videoActive: false,
    videoPaused: false,
    currentVideoId: null,
    intentionalVideoClose: false,

    // Latest detection & geometry state
    frameWidth: 1280,
    frameHeight: 720,
    latestBoxes: [],
    latestInferenceMs: null,
    lastDetectionAt: 0,
    stats: {
      total_entered: 0,
      total_exited: 0,
      currently_inside: 0,
      max_occupancy: 5,
      over_capacity: false,
    },
    events: [],

    // Config
    config: {
      orientation: "vertical",
      position: 0.5,
      invert_direction: false,
      conf_threshold: 0.30,
      max_occupancy: 5,
    },
  };

  // Offscreen canvas used to encode webcam JPEG frames
  const captureCanvas = document.createElement("canvas");
  const captureCtx = captureCanvas.getContext("2d", { alpha: false });

  // DOM Elements
  const el = {
    backendBadge: document.getElementById("backendBadge"),
    backendBadgeText: document.getElementById("backendBadgeText"),
    reconnectBackendBtn: document.getElementById("reconnectBackendBtn"),
    backendErrorBanner: document.getElementById("backendErrorBanner"),
    backendErrorTitle: document.getElementById("backendErrorTitle"),
    backendErrorMessage: document.getElementById("backendErrorMessage"),
    bannerReconnectBtn: document.getElementById("bannerReconnectBtn"),
    capacityAlertBanner: document.getElementById("capacityAlertBanner"),
    capacityAlertMessage: document.getElementById("capacityAlertMessage"),

    navTabs: document.querySelectorAll(".nav-tab"),
    viewLive: document.getElementById("view-live-monitoring"),
    viewSettings: document.getElementById("view-virtual-line-settings"),
    viewLogs: document.getElementById("view-safety-logs"),
    openLineSettingsBtn: document.getElementById("openLineSettingsBtn"),
    backToLiveBtn: document.getElementById("backToLiveBtn"),
    settingsResetCountsBtn: document.getElementById("settingsResetCountsBtn"),
    lineSummaryText: document.getElementById("lineSummaryText"),
    settingsPreviewCanvas: document.getElementById("settingsPreviewCanvas"),

    modeWebcamBtn: document.getElementById("modeWebcamBtn"),
    modeVideoBtn: document.getElementById("modeVideoBtn"),
    webcamControlsBar: document.getElementById("webcamControlsBar"),
    videoControlsBar: document.getElementById("videoControlsBar"),

    startWebcamBtn: document.getElementById("startWebcamBtn"),
    stopWebcamBtn: document.getElementById("stopWebcamBtn"),
    restartWebcamBtn: document.getElementById("restartWebcamBtn"),
    placeholderStartBtn: document.getElementById("placeholderStartBtn"),
    cameraSelect: document.getElementById("cameraSelect"),
    webcamStatePill: document.getElementById("webcamStatePill"),

    videoFileInput: document.getElementById("videoFileInput"),
    selectedFileName: document.getElementById("selectedFileName"),
    startVideoBtn: document.getElementById("startVideoBtn"),
    pauseVideoBtn: document.getElementById("pauseVideoBtn"),
    stopVideoBtn: document.getElementById("stopVideoBtn"),
    videoProgressRow: document.getElementById("videoProgressRow"),
    videoProgressText: document.getElementById("videoProgressText"),
    videoProgressFill: document.getElementById("videoProgressFill"),
    videoStatusText: document.getElementById("videoStatusText"),

    streamErrorBanner: document.getElementById("streamErrorBanner"),
    streamErrorTitle: document.getElementById("streamErrorTitle"),
    streamErrorMessage: document.getElementById("streamErrorMessage"),
    retryCameraBtn: document.getElementById("retryCameraBtn"),
    dismissStreamErrorBtn: document.getElementById("dismissStreamErrorBtn"),

    viewportWrapper: document.getElementById("viewportWrapper"),
    webcamVideo: document.getElementById("webcamVideo"),
    uploadedVideoCanvas: document.getElementById("uploadedVideoCanvas"),
    overlayCanvas: document.getElementById("overlayCanvas"),
    viewportPlaceholder: document.getElementById("viewportPlaceholder"),
    placeholderTitle: document.getElementById("placeholderTitle"),
    placeholderSubtitle: document.getElementById("placeholderSubtitle"),
    hudLiveBadge: document.getElementById("hudLiveBadge"),
    hudResolution: document.getElementById("hudResolution"),

    totalEnteredValue: document.getElementById("totalEnteredValue"),
    totalExitedValue: document.getElementById("totalExitedValue"),
    currentlyInsideValue: document.getElementById("currentlyInsideValue"),
    currentlyInsideCard: document.getElementById("currentlyInsideCard"),
    insideStatusTag: document.getElementById("insideStatusTag"),
    maxOccupancyLabel: document.getElementById("maxOccupancyLabel"),
    activePersonsValue: document.getElementById("activePersonsValue"),
    streamFpsTag: document.getElementById("streamFpsTag"),
    inferenceMsValue: document.getElementById("inferenceMsValue"),

    orientVerticalBtn: document.getElementById("orientVerticalBtn"),
    orientHorizontalBtn: document.getElementById("orientHorizontalBtn"),
    linePositionRange: document.getElementById("linePositionRange"),
    linePositionLabel: document.getElementById("linePositionLabel"),
    invertDirectionToggle: document.getElementById("invertDirectionToggle"),
    directionHint: document.getElementById("directionHint"),
    confThresholdRange: document.getElementById("confThresholdRange"),
    confThresholdLabel: document.getElementById("confThresholdLabel"),
    maxOccupancyInput: document.getElementById("maxOccupancyInput"),
    resetCountsBtn: document.getElementById("resetCountsBtn"),

    recentEventsList: document.getElementById("recentEventsList"),
    eventsCountBadge: document.getElementById("eventsCountBadge"),
    auditTableBody: document.getElementById("auditTableBody"),
    clearLogViewBtn: document.getElementById("clearLogViewBtn"),
  };

  const overlayCtx = el.overlayCanvas.getContext("2d");
  const uploadedCtx = el.uploadedVideoCanvas.getContext("2d");

  function getBackendOrigin() {
    const params = new URLSearchParams(window.location.search);
    const paramUrl = params.get("backend");
    if (paramUrl) {
      const cleaned = paramUrl.replace(/\/+$/, "");
      try { localStorage.setItem("confineguard_backend_url", cleaned); } catch {}
      return cleaned;
    }
    if (window.CONFINEGUARD_BACKEND_URL) {
      return String(window.CONFINEGUARD_BACKEND_URL).replace(/\/+$/, "");
    }
    try {
      const saved = localStorage.getItem("confineguard_backend_url");
      if (saved && window.location.hostname !== "127.0.0.1" && window.location.hostname !== "localhost") {
        return saved.replace(/\/+$/, "");
      }
    } catch {}
    return "";
  }

  const BACKEND_ORIGIN = getBackendOrigin();

  function apiUrl(path) {
    return `${BACKEND_ORIGIN}${path}`;
  }

  function wsUrl(path) {
    if (BACKEND_ORIGIN) {
      const url = new URL(BACKEND_ORIGIN);
      const proto = url.protocol === "https:" ? "wss:" : "ws:";
      return `${proto}//${url.host}${path}`;
    }
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${window.location.host}${path}`;
  }

  // ---------------- Backend Health ----------------
  async function checkBackendHealth() {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 3500);
    try {
      const res = await fetch(apiUrl("/api/health"), { signal: controller.signal, cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setBackendStatus(true, data);
      return true;
    } catch (err) {
      setBackendStatus(false, null, err);
      return false;
    } finally {
      clearTimeout(timeout);
    }
  }

  function setBackendStatus(connected, healthData = null, err = null) {
    state.backendConnected = connected;
    if (connected) {
      el.backendBadge.className = "status-pill status-connected";
      const modelName = healthData && healthData.model ? healthData.model : "YOLOv8";
      el.backendBadgeText.textContent = `Backend Connected (${modelName})`;
      el.reconnectBackendBtn.classList.add("hidden");
      el.backendErrorBanner.classList.add("hidden");
    } else {
      el.backendBadge.className = "status-pill status-disconnected";
      el.backendBadgeText.textContent = "Backend Disconnected";
      el.reconnectBackendBtn.classList.remove("hidden");
      el.backendErrorBanner.classList.remove("hidden");
      el.backendErrorTitle.textContent = "Backend Disconnected — FastAPI Server Unreachable";
      el.backendErrorMessage.textContent = err
        ? `Detection API connection failed (${err.message || "network error"}). Ensure FastAPI is running and click Reconnect.`
        : "Lost connection to the Python FastAPI YOLO backend. Verify the server is running and click Reconnect.";
    }
  }

  // ---------------- Stream Error UI ----------------
  function showStreamError(title, message, showRetry = true) {
    el.streamErrorTitle.textContent = title;
    el.streamErrorMessage.textContent = message;
    el.retryCameraBtn.classList.toggle("hidden", !showRetry);
    el.streamErrorBanner.classList.remove("hidden");
    el.webcamStatePill.className = "state-pill state-error";
    el.webcamStatePill.textContent = title;
  }

  function hideStreamError() {
    el.streamErrorBanner.classList.add("hidden");
  }

  // ---------------- KPI & Events Rendering ----------------
  function updateStatsUI(stats) {
    if (!stats) return;
    state.stats = { ...state.stats, ...stats };
    const entered = Number(state.stats.total_entered || 0);
    const exited = Number(state.stats.total_exited || 0);
    const inside = Number(state.stats.currently_inside ?? Math.max(0, entered - exited));
    const maxOcc = Number(state.stats.max_occupancy || state.config.max_occupancy || 5);
    const overCap = inside > maxOcc;

    el.totalEnteredValue.textContent = String(entered);
    el.totalExitedValue.textContent = String(exited);
    el.currentlyInsideValue.textContent = String(inside);
    el.maxOccupancyLabel.textContent = String(maxOcc);

    el.currentlyInsideCard.classList.toggle("over-capacity", overCap);
    el.insideStatusTag.textContent = overCap ? "OVER LIMIT" : "SAFE";
    el.capacityAlertBanner.classList.toggle("hidden", !overCap);
    if (overCap) {
      el.capacityAlertMessage.textContent =
        `Currently ${inside} personnel inside confined space (safe limit: ${maxOcc}). Immediate supervisor verification advised.`;
    }
  }

  function appendEvents(newEvents, sourceLabel) {
    if (!Array.isArray(newEvents) || newEvents.length === 0) return;
    for (let i = newEvents.length - 1; i >= 0; i--) {
      const evt = { ...newEvents[i], source: sourceLabel };
      state.events.unshift(evt);
    }
    if (state.events.length > 100) {
      state.events = state.events.slice(0, 100);
    }
    renderEventsUI();
  }

  function renderEventsUI() {
    el.eventsCountBadge.textContent = String(state.events.length);

    if (state.events.length === 0) {
      el.recentEventsList.innerHTML =
        '<div class="empty-events">No completed entries yet. A person is counted only after their full body clears the line.</div>';
      el.auditTableBody.innerHTML =
        '<tr><td colspan="8" class="table-empty">No crossing events captured in this session yet.</td></tr>';
      return;
    }

    el.recentEventsList.innerHTML = state.events
      .slice(0, 20)
      .map((evt) => {
        const isExit = evt.event_type === "EXIT";
        return `
          <div class="event-item ${isExit ? "event-exit" : ""}">
            <div class="event-left">
              <span class="event-type-pill ${isExit ? "pill-exit" : "pill-enter"}">${evt.event_type}</span>
              <span class="event-meta">Track ID #${evt.track_id}</span>
            </div>
            <span class="event-time">${evt.timestamp} • Inside: ${evt.currently_inside}</span>
          </div>
        `;
      })
      .join("");

    el.auditTableBody.innerHTML = state.events
      .map((evt) => {
        const isExit = evt.event_type === "EXIT";
        return `
          <tr>
            <td>#${evt.event_id}</td>
            <td>${evt.timestamp}</td>
            <td>${evt.source || "Live Webcam"}</td>
            <td><strong>ID #${evt.track_id}</strong></td>
            <td><span class="event-type-pill ${isExit ? "pill-exit" : "pill-enter"}">${evt.event_type}</span></td>
            <td>${evt.total_entered}</td>
            <td>${evt.total_exited}</td>
            <td><strong>${evt.currently_inside}</strong></td>
          </tr>
        `;
      })
      .join("");
  }

  // ---------------- Canvas Overlay Drawing ----------------
  function syncOverlayDimensions() {
    const rect = el.viewportWrapper.getBoundingClientRect();
    const w = Math.max(1, Math.round(rect.width));
    const h = Math.max(1, Math.round(rect.height));
    if (el.overlayCanvas.width !== w || el.overlayCanvas.height !== h) {
      el.overlayCanvas.width = w;
      el.overlayCanvas.height = h;
    }
  }

  function drawOverlay() {
    syncOverlayDimensions();
    const cw = el.overlayCanvas.width;
    const ch = el.overlayCanvas.height;
    overlayCtx.clearRect(0, 0, cw, ch);

    const streamShowing =
      (state.mode === "webcam" && state.webcamActive) ||
      (state.mode === "video" && !el.uploadedVideoCanvas.classList.contains("hidden"));

    if (!streamShowing) return;

    const fw = Math.max(1, state.frameWidth);
    const fh = Math.max(1, state.frameHeight);
    const scale = Math.min(cw / fw, ch / fh);
    const drawW = fw * scale;
    const drawH = fh * scale;
    const offX = (cw - drawW) * 0.5;
    const offY = (ch - drawH) * 0.5;

    // 1. Draw Virtual Crossing Line
    const isVertical = state.config.orientation === "vertical";
    const pos = state.config.position;
    const invert = state.config.invert_direction;

    const gateBand = 0.05;
    overlayCtx.save();
    // Subtle 50/50 zone shading (OUTSIDE vs INSIDE)
    if (isVertical) {
      const lx = offX + pos * drawW;
      overlayCtx.fillStyle = invert ? "rgba(37, 99, 235, 0.07)" : "rgba(249, 115, 22, 0.07)";
      overlayCtx.fillRect(offX, offY, lx - offX, drawH);
      overlayCtx.fillStyle = invert ? "rgba(249, 115, 22, 0.07)" : "rgba(37, 99, 235, 0.07)";
      overlayCtx.fillRect(lx, offY, offX + drawW - lx, drawH);
    } else {
      const ly = offY + pos * drawH;
      overlayCtx.fillStyle = invert ? "rgba(37, 99, 235, 0.07)" : "rgba(249, 115, 22, 0.07)";
      overlayCtx.fillRect(offX, offY, drawW, ly - offY);
      overlayCtx.fillStyle = invert ? "rgba(249, 115, 22, 0.07)" : "rgba(37, 99, 235, 0.07)";
      overlayCtx.fillRect(offX, ly, drawW, offY + drawH - ly);
    }

    overlayCtx.fillStyle = "rgba(249, 115, 22, 0.16)";
    if (isVertical) {
      const lx = offX + pos * drawW;
      const bandPx = Math.max(8, gateBand * drawW);
      overlayCtx.fillRect(lx - bandPx, offY, bandPx * 2, drawH);
    } else {
      const ly = offY + pos * drawH;
      const bandPx = Math.max(8, gateBand * drawH);
      overlayCtx.fillRect(offX, ly - bandPx, drawW, bandPx * 2);
    }
    overlayCtx.restore();

    overlayCtx.save();
    overlayCtx.lineWidth = 3;
    overlayCtx.setLineDash([10, 6]);
    overlayCtx.strokeStyle = "#f97316";
    overlayCtx.shadowColor = "rgba(249, 115, 22, 0.7)";
    overlayCtx.shadowBlur = 8;

    overlayCtx.beginPath();
    if (isVertical) {
      const lx = offX + pos * drawW;
      overlayCtx.moveTo(lx, offY);
      overlayCtx.lineTo(lx, offY + drawH);
    } else {
      const ly = offY + pos * drawH;
      overlayCtx.moveTo(offX, ly);
      overlayCtx.lineTo(offX + drawW, ly);
    }
    overlayCtx.stroke();
    overlayCtx.restore();

    overlayCtx.save();
    overlayCtx.font = "700 11px Segoe UI, sans-serif";
    drawTag(overlayCtx, "FULL BODY MUST CLEAR", offX + 8, offY + drawH - 28, "rgba(15, 23, 42, 0.82)");
    overlayCtx.restore();

    // Draw ENTER / EXIT directional badges near line
    overlayCtx.save();
    overlayCtx.font = "700 12px Segoe UI, sans-serif";
    if (isVertical) {
      const lx = offX + pos * drawW;
      const leftLabel = invert ? "← ENTER" : "← EXIT";
      const rightLabel = invert ? "EXIT →" : "ENTER →";
      drawTag(overlayCtx, leftLabel, Math.max(offX + 8, lx - 84), offY + 18, invert ? "#1d4ed8" : "#ea580c");
      drawTag(overlayCtx, rightLabel, Math.min(offX + drawW - 84, lx + 10), offY + 18, invert ? "#ea580c" : "#1d4ed8");
    } else {
      const ly = offY + pos * drawH;
      const topLabel = invert ? "↑ ENTER" : "↑ EXIT";
      const bottomLabel = invert ? "EXIT ↓" : "ENTER ↓";
      drawTag(overlayCtx, topLabel, offX + 14, Math.max(offY + 12, ly - 32), invert ? "#1d4ed8" : "#ea580c");
      drawTag(overlayCtx, bottomLabel, offX + 14, Math.min(offY + drawH - 28, ly + 10), invert ? "#ea580c" : "#1d4ed8");
    }
    overlayCtx.restore();

    // 2. Draw Person Bounding Boxes & Tracking IDs
    for (const box of state.latestBoxes) {
      const x1 = offX + box.x1 * scale;
      const y1 = offY + box.y1 * scale;
      const bw = (box.x2 - box.x1) * scale;
      const bh = (box.y2 - box.y1) * scale;
      const cx = offX + (box.cx ?? (box.x1 + box.x2) * 0.5) * scale;
      const cy = offY + (box.cy ?? (box.y1 + box.y2) * 0.5) * scale;

      const isInside = box.zone === "INSIDE";
      const isCrossing = box.zone === "CROSSING";
      const boxColor = state.stats.over_capacity && isInside
        ? "#dc2626"
        : isCrossing
          ? "#ca8a04"
          : isInside
            ? "#2563eb"
            : "#f97316";

      // Box border
      overlayCtx.save();
      overlayCtx.lineWidth = 2.5;
      overlayCtx.strokeStyle = boxColor;
      overlayCtx.strokeRect(x1, y1, bw, bh);

      // Subtle fill
      overlayCtx.fillStyle = isCrossing
        ? "rgba(202, 138, 4, 0.10)"
        : isInside
          ? "rgba(37, 99, 235, 0.08)"
          : "rgba(249, 115, 22, 0.08)";
      overlayCtx.fillRect(x1, y1, bw, bh);

      // Centroid marker (lower-torso anchor)
      overlayCtx.beginPath();
      overlayCtx.arc(cx, cy, 4.5, 0, Math.PI * 2);
      overlayCtx.fillStyle = "#ffffff";
      overlayCtx.fill();
      overlayCtx.lineWidth = 2;
      overlayCtx.strokeStyle = boxColor;
      overlayCtx.stroke();

      // Tracking ID & Confidence Label
      const confPct = Math.round((box.conf || 0) * 100);
      const label = `ID #${box.track_id} • ${box.zone || "PERSON"} (${confPct}%)`;
      overlayCtx.font = "700 12px Segoe UI, sans-serif";
      const textW = overlayCtx.measureText(label).width;
      const pillW = textW + 14;
      const pillH = 22;
      const pillY = y1 - pillH - 2 >= offY ? y1 - pillH - 2 : y1 + 2;
      const pillX = Math.max(offX, Math.min(offX + drawW - pillW, x1));

      overlayCtx.fillStyle = boxColor;
      overlayCtx.fillRect(pillX, pillY, pillW, pillH);
      overlayCtx.fillStyle = "#ffffff";
      overlayCtx.fillText(label, pillX + 7, pillY + 15);
      overlayCtx.restore();
    }
  }

  function drawTag(ctx, text, x, y, bgColor) {
    const w = ctx.measureText(text).width + 14;
    ctx.fillStyle = bgColor;
    ctx.fillRect(x, y, w, 22);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(text, x + 7, y + 15);
  }

  // ---------------- Webcam Enumeration & Lifecycle ----------------
  async function refreshCameraDevices(activeDeviceId = "") {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const videoDevices = devices.filter((d) => d.kind === "videoinput");
      const prevVal = activeDeviceId || el.cameraSelect.value;

      el.cameraSelect.innerHTML = "";
      if (videoDevices.length === 0) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "No Camera Devices Found";
        el.cameraSelect.appendChild(opt);
        return;
      }

      videoDevices.forEach((dev, idx) => {
        const opt = document.createElement("option");
        opt.value = dev.deviceId;
        opt.textContent = dev.label || `Camera ${idx + 1}`;
        el.cameraSelect.appendChild(opt);
      });

      if (prevVal && videoDevices.some((d) => d.deviceId === prevVal)) {
        el.cameraSelect.value = prevVal;
      }
    } catch {
      // Ignore enumerateDevices errors if permissions not yet granted
    }
  }

  function mapCameraError(err) {
    const name = err && err.name ? err.name : "";
    const detail = err && err.message ? ` (${err.message})` : "";
    if (name === "NotAllowedError" || name === "PermissionDeniedError") {
      return {
        title: "Camera Permission Denied",
        message:
          `Browser permission to access the camera was denied${detail}. Allow camera access in your browser's address-bar site settings (or open http://127.0.0.1:8000 in Chrome/Edge if using an embedded preview) and click Retry Camera.`,
      };
    }
    if (name === "NotFoundError" || name === "DevicesNotFoundError") {
      return {
        title: "Camera Unavailable",
        message:
          `No webcam or video input device was detected${detail}. Connect a camera and click Retry Camera.`,
      };
    }
    if (name === "NotReadableError" || name === "TrackStartError" || name === "AbortError") {
      return {
        title: "Camera Unavailable (In Use)",
        message:
          `The camera is busy in another browser tab or application${detail}. Close any other tab/app using the camera or pick a different camera from the dropdown, then click Retry Camera.`,
      };
    }
    if (name === "SecurityError") {
      return {
        title: "Secure Context Required",
        message:
          "Browser getUserMedia requires HTTPS or localhost. Open CONFINEGUARD AI on http://127.0.0.1:8000 or http://localhost:8000 in Chrome/Edge.",
      };
    }
    return {
      title: "Camera Error",
      message: `${name || "Error"}: ${(err && err.message) || "Failed to initialize webcam."}`,
    };
  }

  async function acquireWebcamStream() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw Object.assign(new Error("navigator.mediaDevices.getUserMedia is not available in this browser/context."), {
        name: "SecurityError",
      });
    }

    // Ensure no leftover tracks in this page hold the hardware device
    if (state.mediaStream) {
      state.mediaStream.getTracks().forEach((t) => {
        try { t.stop(); } catch {}
      });
      state.mediaStream = null;
    }

    const selectedDeviceId = el.cameraSelect.value;
    const primaryConstraints = {
      video: selectedDeviceId
        ? { deviceId: { exact: selectedDeviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
        : { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    };

    try {
      return await navigator.mediaDevices.getUserMedia(primaryConstraints);
    } catch (err) {
      if (err.name === "OverconstrainedError" || err.name === "ConstraintNotSatisfiedError") {
        try {
          return await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        } catch (fallbackErr) {
          err = fallbackErr;
        }
      }

      // If primary camera is busy (NotReadableError) or unavailable, try any other available videoInput
      if (
        (err.name === "NotReadableError" || err.name === "TrackStartError" || err.name === "OverconstrainedError") &&
        navigator.mediaDevices.enumerateDevices
      ) {
        try {
          const devices = await navigator.mediaDevices.enumerateDevices();
          const candidates = devices.filter(
            (d) => d.kind === "videoinput" && d.deviceId && d.deviceId !== selectedDeviceId
          );
          for (const dev of candidates) {
            try {
              return await navigator.mediaDevices.getUserMedia({
                video: { deviceId: { exact: dev.deviceId } },
                audio: false,
              });
            } catch {
              // try next camera
            }
          }
        } catch {
          // ignore enumerateDevices error
        }
      }
      throw err;
    }
  }

  async function startWebcam() {
    if (state.mode !== "webcam") {
      switchMode("webcam");
    }
    if (state.webcamActive) return;

    hideStreamError();
    el.startWebcamBtn.disabled = true;
    el.placeholderStartBtn.disabled = true;
    el.webcamStatePill.className = "state-pill state-idle";
    el.webcamStatePill.textContent = "Requesting Permission...";

    // Check backend availability early (still allow camera test/feedback, warn clearly if disconnected)
    const backendOk = await checkBackendHealth();

    let stream = null;
    try {
      stream = await acquireWebcamStream();
    } catch (err) {
      const mapped = mapCameraError(err);
      showStreamError(mapped.title, mapped.message, true);
      el.startWebcamBtn.disabled = false;
      el.placeholderStartBtn.disabled = false;
      return;
    }

    state.mediaStream = stream;
    state.webcamActive = true;
    state.latestBoxes = [];

    // Monitor hardware disconnect or revoked permission while running
    const videoTracks = stream.getVideoTracks();
    if (videoTracks.length > 0) {
      const track = videoTracks[0];
      const settings = track.getSettings ? track.getSettings() : {};
      await refreshCameraDevices(settings.deviceId || "");

      track.addEventListener("ended", () => {
        if (state.webcamActive) {
          stopWebcam({ keepError: true });
          showStreamError(
            "Camera Disconnected",
            "The active webcam stream ended unexpectedly (device unplugged or permission revoked).",
            true
          );
        }
      });
    }

    el.webcamVideo.srcObject = stream;
    try {
      await el.webcamVideo.play();
    } catch (playErr) {
      stopWebcam({ keepError: true });
      showStreamError("Playback Failed", `Unable to play webcam stream: ${playErr.message}`, true);
      return;
    }

    state.frameWidth = el.webcamVideo.videoWidth || 1280;
    state.frameHeight = el.webcamVideo.videoHeight || 720;

    el.webcamVideo.classList.remove("hidden");
    el.uploadedVideoCanvas.classList.add("hidden");
    el.viewportPlaceholder.classList.add("hidden");

    el.stopWebcamBtn.disabled = false;
    el.restartWebcamBtn.disabled = false;
    el.hudLiveBadge.className = "hud-badge hud-live";
    el.hudLiveBadge.textContent = "LIVE WEBCAM";
    el.hudResolution.textContent = `${state.frameWidth} × ${state.frameHeight}`;
    el.webcamStatePill.className = "state-pill state-active";
    el.webcamStatePill.textContent = "Webcam Active";

    drawOverlay();

    if (!backendOk) {
      showStreamError(
        "Backend Disconnected",
        "Webcam preview is active, but the FastAPI YOLO backend is disconnected. Start the server and click Restart Camera or Reconnect.",
        false
      );
      return;
    }

    connectWebcamWebSocket();
  }

  function connectWebcamWebSocket() {
    if (state.webcamWs) {
      state.intentionalWebcamClose = true;
      state.webcamWs.close();
      state.webcamWs = null;
    }

    state.intentionalWebcamClose = false;
    state.frameInFlight = false;

    const ws = new WebSocket(wsUrl("/ws/webcam"));
    ws.binaryType = "arraybuffer";
    state.webcamWs = ws;

    ws.onopen = () => {
      setBackendStatus(true);
      hideStreamError();
      sendWebcamConfig();
      startWebcamFrameLoop();
    };

    ws.onmessage = (event) => {
      state.frameInFlight = false;
      try {
        const msg = JSON.parse(event.data);
        if (msg.type === "detections") {
          state.frameWidth = msg.frame_width || state.frameWidth;
          state.frameHeight = msg.frame_height || state.frameHeight;
          state.latestBoxes = msg.boxes || [];
          state.latestInferenceMs = msg.inference_ms ?? null;
          state.lastDetectionAt = performance.now();

          const now = performance.now();
          if (state.lastFrameSentAt > 0) {
            const instFps = 1000 / Math.max(1, now - state.lastFrameSentAt);
            state.smoothedFps = state.smoothedFps === 0 ? instFps : state.smoothedFps * 0.7 + instFps * 0.3;
          }

          el.activePersonsValue.textContent = String(state.latestBoxes.length);
          el.inferenceMsValue.textContent =
            state.latestInferenceMs !== null ? `${state.latestInferenceMs} ms` : "-- ms";
          el.streamFpsTag.textContent = `${state.smoothedFps.toFixed(1)} FPS`;
          el.hudResolution.textContent = `${state.frameWidth} × ${state.frameHeight}`;

          if (msg.stats) updateStatsUI(msg.stats);
          if (msg.new_events) appendEvents(msg.new_events, "Live Webcam");
          drawOverlay();

          // Immediately queue next webcam frame with zero interval dead-time
          if (state.webcamActive) {
            requestAnimationFrame(sendNextWebcamFrame);
          }
        } else if (msg.type === "stats" && msg.stats) {
          updateStatsUI(msg.stats);
          drawOverlay();
        } else if (msg.type === "error") {
          showStreamError("Detection Backend Error", msg.message || "Error processing webcam frame.", false);
        }
      } catch {
        // Ignore malformed non-JSON messages
      }
    };

    ws.onerror = () => {
      state.frameInFlight = false;
    };

    ws.onclose = () => {
      stopWebcamFrameLoop();
      state.frameInFlight = false;
      if (!state.intentionalWebcamClose && state.webcamActive) {
        setBackendStatus(false);
        showStreamError(
          "Backend Disconnected",
          "Lost WebSocket connection to the FastAPI YOLO detection server. Click Reconnect or Restart Camera.",
          true
        );
      }
    };
  }

  function sendWebcamConfig() {
    if (state.webcamWs && state.webcamWs.readyState === WebSocket.OPEN) {
      state.webcamWs.send(JSON.stringify({ type: "config", ...state.config }));
    }
  }

  function sendNextWebcamFrame() {
    if (!state.webcamActive) return;
    if (!state.webcamWs || state.webcamWs.readyState !== WebSocket.OPEN) return;
    if (state.frameInFlight) return;
    if (el.webcamVideo.readyState < 2 || el.webcamVideo.videoWidth === 0) return;

    const srcW = el.webcamVideo.videoWidth;
    const srcH = el.webcamVideo.videoHeight;
    // 480px width pairs with imgsz=384 for higher accuracy and low latency
    const maxW = 480;
    const scale = srcW > maxW ? maxW / srcW : 1;
    const capW = Math.round(srcW * scale);
    const capH = Math.round(srcH * scale);

    if (captureCanvas.width !== capW || captureCanvas.height !== capH) {
      captureCanvas.width = capW;
      captureCanvas.height = capH;
    }
    captureCtx.drawImage(el.webcamVideo, 0, 0, capW, capH);

    state.frameInFlight = true;
    state.lastFrameSentAt = performance.now();
    captureCanvas.toBlob(
      (blob) => {
        if (!blob || !state.webcamWs || state.webcamWs.readyState !== WebSocket.OPEN) {
          state.frameInFlight = false;
          return;
        }
        blob.arrayBuffer().then((buf) => {
          if (state.webcamWs && state.webcamWs.readyState === WebSocket.OPEN) {
            state.webcamWs.send(buf);
          } else {
            state.frameInFlight = false;
          }
        }).catch(() => {
          state.frameInFlight = false;
        });
      },
      "image/jpeg",
      0.62
    );
  }

  function startWebcamFrameLoop() {
    stopWebcamFrameLoop();
    sendNextWebcamFrame();
    // Watchdog clears stale hung boxes (> 650ms) and recovers stalled frames
    state.webcamCaptureTimer = setInterval(() => {
      if (!state.webcamActive) return;
      const now = performance.now();
      if (state.latestBoxes.length > 0 && state.lastDetectionAt > 0 && now - state.lastDetectionAt > 650) {
        state.latestBoxes = [];
        drawOverlay();
      }
      if (state.frameInFlight && now - state.lastFrameSentAt > 1500) {
        state.frameInFlight = false;
      }
      if (!state.frameInFlight) {
        sendNextWebcamFrame();
      }
    }, 350);
  }

  function stopWebcamFrameLoop() {
    if (state.webcamCaptureTimer) {
      clearInterval(state.webcamCaptureTimer);
      state.webcamCaptureTimer = null;
    }
  }

  function stopWebcam(options = {}) {
    const { keepError = false } = options;
    stopWebcamFrameLoop();
    state.webcamActive = false;
    state.frameInFlight = false;
    state.smoothedFps = 0;

    if (state.webcamWs) {
      state.intentionalWebcamClose = true;
      if (state.webcamWs.readyState === WebSocket.OPEN || state.webcamWs.readyState === WebSocket.CONNECTING) {
        state.webcamWs.close(1000, "Webcam stopped by user");
      }
      state.webcamWs = null;
    }

    // Fully release all camera hardware tracks
    if (state.mediaStream) {
      state.mediaStream.getTracks().forEach((track) => {
        try {
          track.stop();
        } catch {
          // ignore
        }
      });
      state.mediaStream = null;
    }

    el.webcamVideo.pause();
    el.webcamVideo.srcObject = null;
    el.webcamVideo.classList.add("hidden");

    state.latestBoxes = [];
    overlayCtx.clearRect(0, 0, el.overlayCanvas.width, el.overlayCanvas.height);

    el.startWebcamBtn.disabled = false;
    el.placeholderStartBtn.disabled = false;
    el.stopWebcamBtn.disabled = true;
    el.restartWebcamBtn.disabled = true;

    el.activePersonsValue.textContent = "0";
    el.streamFpsTag.textContent = "0.0 FPS";
    el.inferenceMsValue.textContent = "-- ms";
    el.hudLiveBadge.className = "hud-badge hud-idle";
    el.hudLiveBadge.textContent = "STANDBY";
    el.hudResolution.textContent = "-- x --";

    if (!keepError) {
      hideStreamError();
      el.webcamStatePill.className = "state-pill state-idle";
      el.webcamStatePill.textContent = "Camera Idle";
    }

    if (state.mode === "webcam") {
      el.viewportPlaceholder.classList.remove("hidden");
    }
  }

  async function restartWebcam() {
    stopWebcam();
    await startWebcam();
  }

  // ---------------- Uploaded Video Monitoring Flow ----------------
  async function startUploadedVideo() {
    if (!state.selectedFile) return;

    hideStreamError();
    const backendOk = await checkBackendHealth();
    if (!backendOk) {
      showStreamError(
        "Backend Disconnected",
        "Cannot upload video while the FastAPI backend is unreachable.",
        false
      );
      return;
    }

    stopUploadedVideo();

    el.startVideoBtn.disabled = true;
    el.videoProgressRow.classList.remove("hidden");
    el.videoStatusText.textContent = "Uploading video...";

    const formData = new FormData();
    formData.append("file", state.selectedFile);

    let uploadMeta;
    try {
      const res = await fetch(apiUrl("/api/video/upload"), { method: "POST", body: formData });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `Upload failed (HTTP ${res.status})`);
      }
      uploadMeta = await res.json();
    } catch (err) {
      showStreamError("Video Upload Failed", err.message || "Failed to upload video file.", false);
      el.startVideoBtn.disabled = false;
      el.videoStatusText.textContent = "Upload failed";
      return;
    }

    state.currentVideoId = uploadMeta.video_id;
    state.videoActive = true;
    state.videoPaused = false;
    state.frameWidth = uploadMeta.width || 1280;
    state.frameHeight = uploadMeta.height || 720;
    state.latestBoxes = [];

    el.uploadedVideoCanvas.width = state.frameWidth;
    el.uploadedVideoCanvas.height = state.frameHeight;
    el.uploadedVideoCanvas.classList.remove("hidden");
    el.webcamVideo.classList.add("hidden");
    el.viewportPlaceholder.classList.add("hidden");

    el.pauseVideoBtn.disabled = false;
    el.pauseVideoBtn.textContent = "Pause";
    el.stopVideoBtn.disabled = false;
    el.hudLiveBadge.className = "hud-badge hud-video";
    el.hudLiveBadge.textContent = "VIDEO ANALYSIS";
    el.hudResolution.textContent = `${state.frameWidth} × ${state.frameHeight}`;
    el.videoStatusText.textContent = "Streaming YOLO detections...";

    connectVideoWebSocket(uploadMeta.video_id, uploadMeta.filename);
  }

  function connectVideoWebSocket(videoId, filename) {
    state.intentionalVideoClose = false;
    const ws = new WebSocket(wsUrl(`/ws/video/${encodeURIComponent(videoId)}`));
    state.videoWs = ws;

    ws.onopen = () => {
      sendVideoConfig();
    };

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        if (msg.type === "video_frame") {
          state.frameWidth = msg.frame_width || state.frameWidth;
          state.frameHeight = msg.frame_height || state.frameHeight;
          state.latestBoxes = msg.boxes || [];
          state.latestInferenceMs = msg.inference_ms ?? null;

          if (msg.image) {
            const img = new Image();
            img.onload = () => {
              if (
                el.uploadedVideoCanvas.width !== img.naturalWidth ||
                el.uploadedVideoCanvas.height !== img.naturalHeight
              ) {
                el.uploadedVideoCanvas.width = img.naturalWidth;
                el.uploadedVideoCanvas.height = img.naturalHeight;
              }
              uploadedCtx.drawImage(img, 0, 0);
              drawOverlay();
            };
            img.src = `data:image/jpeg;base64,${msg.image}`;
          } else {
            drawOverlay();
          }

          el.activePersonsValue.textContent = String(state.latestBoxes.length);
          el.inferenceMsValue.textContent =
            state.latestInferenceMs !== null ? `${state.latestInferenceMs} ms` : "-- ms";
          el.streamFpsTag.textContent = `${(msg.fps || 0).toFixed(1)} FPS`;

          const idx = msg.frame_index || 0;
          const total = msg.total_frames || 0;
          const pct = total > 0 ? Math.min(100, Math.round((idx / total) * 100)) : 0;
          el.videoProgressText.textContent = `Frame ${idx} / ${total || "?"}`;
          el.videoProgressFill.style.width = `${pct}%`;

          if (msg.stats) updateStatsUI(msg.stats);
          if (msg.new_events) appendEvents(msg.new_events, filename || "Uploaded Video");
        } else if (msg.type === "video_complete") {
          state.videoActive = false;
          el.pauseVideoBtn.disabled = true;
          el.startVideoBtn.disabled = false;
          el.videoStatusText.textContent = "Analysis complete";
          el.videoProgressFill.style.width = "100%";
          if (msg.stats) updateStatsUI(msg.stats);
        } else if (msg.type === "stats" && msg.stats) {
          updateStatsUI(msg.stats);
          drawOverlay();
        } else if (msg.type === "error") {
          showStreamError("Video Analysis Error", msg.message || "Error analyzing video.", false);
        }
      } catch {
        // ignore
      }
    };

    ws.onclose = () => {
      if (!state.intentionalVideoClose && state.videoActive) {
        state.videoActive = false;
        setBackendStatus(false);
        showStreamError("Backend Disconnected", "Video analysis stream closed unexpectedly.", false);
      }
    };
  }

  function sendVideoConfig() {
    if (state.videoWs && state.videoWs.readyState === WebSocket.OPEN) {
      state.videoWs.send(JSON.stringify({ type: "config", ...state.config }));
    }
  }

  function stopUploadedVideo() {
    state.videoActive = false;
    state.videoPaused = false;
    if (state.videoWs) {
      state.intentionalVideoClose = true;
      if (state.videoWs.readyState === WebSocket.OPEN || state.videoWs.readyState === WebSocket.CONNECTING) {
        state.videoWs.close(1000, "Stopped by user");
      }
      state.videoWs = null;
    }

    el.uploadedVideoCanvas.classList.add("hidden");
    uploadedCtx.clearRect(0, 0, el.uploadedVideoCanvas.width, el.uploadedVideoCanvas.height);
    overlayCtx.clearRect(0, 0, el.overlayCanvas.width, el.overlayCanvas.height);
    state.latestBoxes = [];

    el.startVideoBtn.disabled = !state.selectedFile;
    el.pauseVideoBtn.disabled = true;
    el.pauseVideoBtn.textContent = "Pause";
    el.stopVideoBtn.disabled = true;
    el.activePersonsValue.textContent = "0";
    el.streamFpsTag.textContent = "0.0 FPS";
    el.inferenceMsValue.textContent = "-- ms";
    el.hudLiveBadge.className = "hud-badge hud-idle";
    el.hudLiveBadge.textContent = "STANDBY";
    el.hudResolution.textContent = "-- x --";

    if (state.mode === "video") {
      el.viewportPlaceholder.classList.remove("hidden");
    }
  }

  // ---------------- Mode & Config Handlers ----------------
  function switchMode(newMode) {
    if (state.mode === newMode) return;
    state.mode = newMode;
    hideStreamError();

    if (newMode === "webcam") {
      stopUploadedVideo();
      el.modeWebcamBtn.classList.add("active");
      el.modeVideoBtn.classList.remove("active");
      el.modeWebcamBtn.setAttribute("aria-selected", "true");
      el.modeVideoBtn.setAttribute("aria-selected", "false");

      el.webcamControlsBar.classList.remove("hidden");
      el.videoControlsBar.classList.add("hidden");
      el.videoProgressRow.classList.add("hidden");

      el.placeholderTitle.textContent = "Live Webcam Ready";
      el.placeholderSubtitle.innerHTML =
        "Click <strong>Start Webcam</strong> above to request camera access, stream live frames to the FastAPI YOLO backend, and monitor virtual line entry &amp; exit in real time.";
      el.placeholderStartBtn.classList.remove("hidden");
      el.viewportPlaceholder.classList.remove("hidden");
    } else {
      stopWebcam();
      el.modeVideoBtn.classList.add("active");
      el.modeWebcamBtn.classList.remove("active");
      el.modeVideoBtn.setAttribute("aria-selected", "true");
      el.modeWebcamBtn.setAttribute("aria-selected", "false");

      el.videoControlsBar.classList.remove("hidden");
      el.webcamControlsBar.classList.add("hidden");

      el.placeholderTitle.textContent = "Uploaded Video Monitoring";
      el.placeholderSubtitle.textContent =
        "Choose a recorded video file (.mp4, .avi, .mov, .webm) above and click Upload & Analyze Video to run YOLOv8 person tracking and virtual line counting.";
      el.placeholderStartBtn.classList.add("hidden");
      el.viewportPlaceholder.classList.remove("hidden");
    }
  }

  function updateDirectionHint() {
    const isVert = state.config.orientation === "vertical";
    const inv = state.config.invert_direction;
    if (isVert) {
      el.directionHint.textContent = inv
        ? "Right → Left = ENTER • Left → Right = EXIT. Counted only after the full body clears the orange gate."
        : "Left → Right = ENTER • Right → Left = EXIT. Counted only after the full body clears the orange gate.";
    } else {
      el.directionHint.textContent = inv
        ? "Bottom → Top = ENTER • Top → Bottom = EXIT. Counted only after the full body clears the orange gate."
        : "Top → Bottom = ENTER • Bottom → Top = EXIT. Counted only after the full body clears the orange gate.";
    }
    updateLineSummary();
    drawSettingsPreview();
  }

  function updateLineSummary() {
    if (!el.lineSummaryText) return;
    const orient = state.config.orientation === "vertical" ? "Vertical" : "Horizontal";
    const pct = Math.round(state.config.position * 100);
    el.lineSummaryText.textContent = `${orient} • ${pct}% • Conf ${state.config.conf_threshold.toFixed(2)}`;
  }

  function drawSettingsPreview() {
    const canvas = el.settingsPreviewCanvas;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const isVert = state.config.orientation === "vertical";
    const pos = state.config.position;
    const inv = state.config.invert_direction;

    // Zone shading (OUTSIDE = subtle orange tint, INSIDE = subtle blue tint)
    if (isVert) {
      const lx = pos * w;
      ctx.fillStyle = inv ? "rgba(37, 99, 235, 0.22)" : "rgba(249, 115, 22, 0.16)";
      ctx.fillRect(0, 0, lx, h);
      ctx.fillStyle = inv ? "rgba(249, 115, 22, 0.16)" : "rgba(37, 99, 235, 0.22)";
      ctx.fillRect(lx, 0, w - lx, h);

      ctx.save();
      ctx.lineWidth = 4;
      ctx.setLineDash([12, 8]);
      ctx.strokeStyle = "#f97316";
      ctx.beginPath();
      ctx.moveTo(lx, 0);
      ctx.lineTo(lx, h);
      ctx.stroke();
      ctx.restore();

      ctx.font = "700 13px Segoe UI, sans-serif";
      drawTag(ctx, inv ? "INSIDE (← ENTER)" : "OUTSIDE (← EXIT)", Math.max(14, lx - 145), 24, inv ? "#1d4ed8" : "#ea580c");
      drawTag(ctx, inv ? "OUTSIDE (EXIT →)" : "INSIDE (ENTER →)", Math.min(w - 145, lx + 14), 24, inv ? "#ea580c" : "#1d4ed8");
    } else {
      const ly = pos * h;
      ctx.fillStyle = inv ? "rgba(37, 99, 235, 0.22)" : "rgba(249, 115, 22, 0.16)";
      ctx.fillRect(0, 0, w, ly);
      ctx.fillStyle = inv ? "rgba(249, 115, 22, 0.16)" : "rgba(37, 99, 235, 0.22)";
      ctx.fillRect(0, ly, w, h - ly);

      ctx.save();
      ctx.lineWidth = 4;
      ctx.setLineDash([12, 8]);
      ctx.strokeStyle = "#f97316";
      ctx.beginPath();
      ctx.moveTo(0, ly);
      ctx.lineTo(w, ly);
      ctx.stroke();
      ctx.restore();

      ctx.font = "700 13px Segoe UI, sans-serif";
      drawTag(ctx, inv ? "INSIDE (↑ ENTER)" : "OUTSIDE (↑ EXIT)", 20, Math.max(14, ly - 34), inv ? "#1d4ed8" : "#ea580c");
      drawTag(ctx, inv ? "OUTSIDE (EXIT ↓)" : "INSIDE (ENTER ↓)", 20, Math.min(h - 32, ly + 14), inv ? "#ea580c" : "#1d4ed8");
    }
  }

  function switchView(target) {
    el.navTabs.forEach((t) => t.classList.toggle("active", t.dataset.view === target));
    el.viewLive.classList.toggle("hidden", target !== "live-monitoring");
    if (el.viewSettings) {
      el.viewSettings.classList.toggle("hidden", target !== "virtual-line-settings");
    }
    el.viewLogs.classList.toggle("hidden", target !== "safety-logs");
    if (target === "live-monitoring") {
      drawOverlay();
    } else if (target === "virtual-line-settings") {
      drawSettingsPreview();
    }
  }

  function pushConfigUpdate() {
    updateLineSummary();
    drawSettingsPreview();
    sendWebcamConfig();
    sendVideoConfig();
    drawOverlay();
  }

  function resetAllCounters() {
    state.events = [];
    renderEventsUI();
    updateStatsUI({
      total_entered: 0,
      total_exited: 0,
      currently_inside: 0,
      max_occupancy: state.config.max_occupancy,
      over_capacity: false,
    });

    if (state.webcamWs && state.webcamWs.readyState === WebSocket.OPEN) {
      state.webcamWs.send(JSON.stringify({ type: "reset" }));
    }
    if (state.videoWs && state.videoWs.readyState === WebSocket.OPEN) {
      state.videoWs.send(JSON.stringify({ type: "reset" }));
    }
  }

  // ---------------- Event Bindings ----------------
  function bindEvents() {
    el.navTabs.forEach((tab) => {
      tab.addEventListener("click", () => switchView(tab.dataset.view));
    });
    if (el.openLineSettingsBtn) {
      el.openLineSettingsBtn.addEventListener("click", () => switchView("virtual-line-settings"));
    }
    if (el.backToLiveBtn) {
      el.backToLiveBtn.addEventListener("click", () => switchView("live-monitoring"));
    }
    if (el.settingsResetCountsBtn) {
      el.settingsResetCountsBtn.addEventListener("click", resetAllCounters);
    }

    el.modeWebcamBtn.addEventListener("click", () => switchMode("webcam"));
    el.modeVideoBtn.addEventListener("click", () => switchMode("video"));

    el.startWebcamBtn.addEventListener("click", startWebcam);
    el.placeholderStartBtn.addEventListener("click", startWebcam);
    el.stopWebcamBtn.addEventListener("click", () => stopWebcam());
    el.restartWebcamBtn.addEventListener("click", restartWebcam);
    el.retryCameraBtn.addEventListener("click", restartWebcam);
    el.dismissStreamErrorBtn.addEventListener("click", hideStreamError);

    el.cameraSelect.addEventListener("change", () => {
      if (state.webcamActive) {
        restartWebcam();
      }
    });

    el.reconnectBackendBtn.addEventListener("click", async () => {
      const ok = await checkBackendHealth();
      if (ok && state.webcamActive && (!state.webcamWs || state.webcamWs.readyState !== WebSocket.OPEN)) {
        connectWebcamWebSocket();
      }
    });
    el.bannerReconnectBtn.addEventListener("click", () => el.reconnectBackendBtn.click());

    el.videoFileInput.addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      state.selectedFile = file || null;
      el.selectedFileName.textContent = file ? file.name : "No video selected";
      el.startVideoBtn.disabled = !file;
    });

    el.startVideoBtn.addEventListener("click", startUploadedVideo);
    el.stopVideoBtn.addEventListener("click", stopUploadedVideo);
    el.pauseVideoBtn.addEventListener("click", () => {
      if (!state.videoWs || state.videoWs.readyState !== WebSocket.OPEN) return;
      state.videoPaused = !state.videoPaused;
      el.pauseVideoBtn.textContent = state.videoPaused ? "Resume" : "Pause";
      el.videoStatusText.textContent = state.videoPaused ? "Paused" : "Streaming YOLO detections...";
      state.videoWs.send(JSON.stringify({ type: state.videoPaused ? "pause" : "resume" }));
    });

    el.orientVerticalBtn.addEventListener("click", () => {
      state.config.orientation = "vertical";
      el.orientVerticalBtn.classList.add("active");
      el.orientHorizontalBtn.classList.remove("active");
      updateDirectionHint();
      pushConfigUpdate();
    });

    el.orientHorizontalBtn.addEventListener("click", () => {
      state.config.orientation = "horizontal";
      el.orientHorizontalBtn.classList.add("active");
      el.orientVerticalBtn.classList.remove("active");
      updateDirectionHint();
      pushConfigUpdate();
    });

    el.linePositionRange.addEventListener("input", (e) => {
      const pct = Number(e.target.value);
      state.config.position = pct / 100;
      el.linePositionLabel.textContent = `${pct}%`;
      pushConfigUpdate();
    });

    el.invertDirectionToggle.addEventListener("change", (e) => {
      state.config.invert_direction = Boolean(e.target.checked);
      updateDirectionHint();
      pushConfigUpdate();
    });

    el.confThresholdRange.addEventListener("input", (e) => {
      const val = Number(e.target.value) / 100;
      state.config.conf_threshold = val;
      el.confThresholdLabel.textContent = val.toFixed(2);
      pushConfigUpdate();
    });

    el.maxOccupancyInput.addEventListener("change", (e) => {
      const val = Math.max(1, Math.min(100, Number(e.target.value) || 5));
      e.target.value = String(val);
      state.config.max_occupancy = val;
      updateStatsUI({ ...state.stats, max_occupancy: val });
      pushConfigUpdate();
    });

    el.resetCountsBtn.addEventListener("click", resetAllCounters);
    el.clearLogViewBtn.addEventListener("click", () => {
      state.events = [];
      renderEventsUI();
    });

    window.addEventListener("resize", drawOverlay);
    if (navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
      navigator.mediaDevices.addEventListener("devicechange", () => refreshCameraDevices());
    }
    window.addEventListener("beforeunload", () => {
      stopWebcam();
      stopUploadedVideo();
    });
  }

  // ---------------- Boot ----------------
  bindEvents();
  updateDirectionHint();
  renderEventsUI();
  refreshCameraDevices();
  checkBackendHealth();
  state.healthTimer = setInterval(checkBackendHealth, 5000);
})();
