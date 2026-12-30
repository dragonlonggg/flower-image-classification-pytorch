/* Native JS front end: every prediction comes from POST /predict with local PyTorch inference. */
(function () {
  "use strict";

  const MAX_SIZE = 10 * 1024 * 1024;
  const ALLOWED_EXT = ["jpg", "jpeg", "png", "webp", "bmp"];
  const ALLOWED_MIME = ["image/jpeg", "image/png", "image/webp", "image/bmp"];

  const $ = (id) => document.getElementById(id);
  const el = {
    dropzone: $("dropzone"), fileInput: $("fileInput"), predictBtn: $("predictBtn"),
    cameraBtn: $("cameraBtn"), resetBtn: $("resetBtn"), previewWrap: $("previewWrap"),
    previewImg: $("previewImg"), fileMeta: $("fileMeta"), cameraVideo: $("cameraVideo"),
    cameraCanvas: $("cameraCanvas"), cameraActions: $("cameraActions"),
    captureBtn: $("captureBtn"), closeCameraBtn: $("closeCameraBtn"),
    statusDot: $("statusDot"), healthText: $("healthText"), modelLine: $("modelLine"),
    stateBadge: $("stateBadge"), idleState: $("idleState"), loadingState: $("loadingState"),
    errorState: $("errorState"), errorText: $("errorText"), errorDetail: $("errorDetail"),
    successState: $("successState"), predZh: $("predZh"), predEn: $("predEn"),
    confValue: $("confValue"), confBar: $("confBar"), top3List: $("top3List"),
    latencyValue: $("latencyValue"), resultModel: $("resultModel"),
    resultVersion: $("resultVersion"), lowConfHint: $("lowConfHint"),
    classChips: $("classChips"),
  };

  let selectedFile = null;
  let previewUrl = null;
  let cameraStream = null;
  let modelInfo = null;
  let predicting = false;

  function setState(state, message) {
    el.stateBadge.dataset.state = state;
    const labels = { idle: "等待上传", loading: "推理中", success: "预测成功", error: "预测失败" };
    el.stateBadge.textContent = message || labels[state] || state;
    el.idleState.hidden = state !== "idle";
    el.loadingState.hidden = state !== "loading";
    el.errorState.hidden = state !== "error";
    el.successState.hidden = state !== "success";
    el.predictBtn.disabled = predicting || !selectedFile;
  }

  function showError(msg, detail) {
    el.errorText.textContent = msg;
    el.errorDetail.textContent = detail || "";
    setState("error");
  }

  function validateFile(file) {
    if (!file) return "未选择文件";
    if (file.size === 0) return "文件为空，请选择有效的图片文件";
    if (file.size > MAX_SIZE) return "文件超过 10 MB 限制，请压缩后重新选择";
    const ext = (file.name.split(".").pop() || "").toLowerCase();
    if (!ALLOWED_EXT.includes(ext) || (file.type && !ALLOWED_MIME.includes(file.type))) {
      return "文件类型不受支持，仅允许 JPG / PNG / WEBP / BMP 图片";
    }
    return null;
  }

  function chooseFile(file) {
    const err = validateFile(file);
    if (err) {
      selectedFile = null;
      el.fileInput.value = "";
      el.previewWrap.hidden = true;
      setState("idle");
      showError(err);
      return;
    }
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    selectedFile = file;
    previewUrl = URL.createObjectURL(file);
    el.previewImg.src = previewUrl;
    const kb = (file.size / 1024).toFixed(1);
    el.fileMeta.textContent = `${file.name} · ${kb} KB · ${file.type || "未知 MIME"}`;
    el.previewWrap.hidden = false;
    setState("idle", "已选择图片");
  }

  function renderPrediction(data) {
    el.predZh.textContent = data.prediction_zh || data.prediction;
    el.predEn.textContent = data.prediction;
    const pct = (Number(data.confidence) * 100).toFixed(2) + "%";
    el.confValue.textContent = pct;
    el.confBar.style.width = pct;
    el.latencyValue.textContent = Number(data.latency_ms).toFixed(1) + " ms";
    el.resultModel.textContent = data.model_name || "—";
    el.resultVersion.textContent = data.model_version || "—";
    el.lowConfHint.hidden = Number(data.confidence) >= 0.55;

    el.top3List.innerHTML = "";
    (data.top3 || []).forEach((item, idx) => {
      const score = Number(item.score) * 100;
      const row = document.createElement("div");
      row.className = "top3-row";
      row.innerHTML =
        `<span class="rank">#${idx + 1}</span>` +
        `<span>${escapeHtml(item.class_zh || item.class)}</span>` +
        `<div class="mini-bar"><div class="mini-fill" style="width:${score.toFixed(2)}%"></div></div>` +
        `<span class="score">${score.toFixed(1)}%</span>`;
      el.top3List.appendChild(row);
    });
    setState("success");
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  }

  async function runPrediction() {
    if (!selectedFile || predicting) return;
    predicting = true;
    setState("loading");
    const form = new FormData();
    form.append("file", selectedFile);
    try {
      const resp = await fetch("/predict", { method: "POST", body: form });
      let data = null;
      try { data = await resp.json(); } catch (_) { /* non-JSON response */ }
      if (!resp.ok || !data || data.status !== "ok") {
        const msg = data && (data.error || data.message)
          ? data.error || data.message
          : `服务返回异常状态码 HTTP ${resp.status}`;
        showError(msg, data && data.detail ? data.detail : "");
        return;
      }
      renderPrediction(data);
    } catch (err) {
      showError("无法连接后端推理服务，请确认 src/app.py 已启动", String(err));
    } finally {
      predicting = false;
      el.predictBtn.disabled = !selectedFile;
    }
  }

  async function loadStatus() {
    try {
      const h = await fetch("/health");
      const hd = await h.json();
      el.statusDot.className = "dot " + (hd.model_loaded ? "ok" : "err");
      el.healthText.textContent = hd.model_loaded ? "后端服务与模型正常" : "模型未加载";
      if (hd.model_error) el.modelLine.textContent = hd.model_error;
    } catch (_) {
      el.statusDot.className = "dot err";
      el.healthText.textContent = "后端服务未连接";
    }
    try {
      const r = await fetch("/model-info");
      const info = await r.json();
      if (!r.ok) throw new Error(info.error || "model-info failed");
      modelInfo = info;
      el.modelLine.textContent = `${info.model_name} · ${info.model_version} · ${info.device} · ${info.num_classes} 类`;
      el.classChips.innerHTML = (info.classes || []).map((c) =>
        `<span class="chip"><b>${escapeHtml(c.name_zh)}</b> ${escapeHtml(c.name)}</span>`).join("");
    } catch (e) {
      el.modelLine.textContent = "模型信息获取失败：" + String(e);
      el.classChips.textContent = "模型信息不可用";
    }
  }

  function stopCamera() {
    if (cameraStream) {
      cameraStream.getTracks().forEach((t) => t.stop());
      cameraStream = null;
    }
    el.cameraVideo.hidden = true;
    el.cameraActions.hidden = true;
    el.cameraBtn.disabled = false;
  }

  async function openCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError("当前浏览器不支持摄像头采集，请使用文件上传");
      return;
    }
    try {
      cameraStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false });
      el.cameraVideo.srcObject = cameraStream;
      el.cameraVideo.hidden = false;
      el.cameraActions.hidden = false;
      el.cameraBtn.disabled = true;
    } catch (e) {
      showError("无法打开摄像头（可能未授权或设备无摄像头）", String(e));
    }
  }

  function captureFromCamera() {
    if (!cameraStream) return;
    const w = el.cameraVideo.videoWidth;
    const h = el.cameraVideo.videoHeight;
    if (!w || !h) return;
    el.cameraCanvas.width = w;
    el.cameraCanvas.height = h;
    el.cameraCanvas.getContext("2d").drawImage(el.cameraVideo, 0, 0, w, h);
    el.cameraCanvas.toBlob((blob) => {
      if (!blob) { showError("摄像头截图失败"); return; }
      const file = new File([blob], "camera_capture.png", { type: "image/png" });
      stopCamera();
      chooseFile(file);
      runPrediction();
    }, "image/png");
  }

  function reset() {
    stopCamera();
    selectedFile = null;
    el.fileInput.value = "";
    if (previewUrl) { URL.revokeObjectURL(previewUrl); previewUrl = null; }
    el.previewWrap.hidden = true;
    setState("idle");
  }

  el.dropzone.addEventListener("click", () => el.fileInput.click());
  el.dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); el.fileInput.click(); }
  });
  el.fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) chooseFile(e.target.files[0]);
  });
  ["dragenter", "dragover"].forEach((evt) =>
    el.dropzone.addEventListener(evt, (e) => { e.preventDefault(); el.dropzone.classList.add("dragover"); }));
  ["dragleave", "drop"].forEach((evt) =>
    el.dropzone.addEventListener(evt, (e) => { e.preventDefault(); el.dropzone.classList.remove("dragover"); }));
  el.dropzone.addEventListener("drop", (e) => {
    if (e.dataTransfer.files && e.dataTransfer.files[0]) chooseFile(e.dataTransfer.files[0]);
  });
  el.predictBtn.addEventListener("click", runPrediction);
  el.resetBtn.addEventListener("click", reset);
  el.cameraBtn.addEventListener("click", openCamera);
  el.captureBtn.addEventListener("click", captureFromCamera);
  el.closeCameraBtn.addEventListener("click", stopCamera);

  loadStatus();
})();
