const ALLOWED_EXTS = ["jpg", "jpeg", "png", "webp"];
const MAX_SIZE_BYTES = 10 * 1024 * 1024;

const serviceBadge = document.getElementById("service-badge");
const modelVersionPill = document.getElementById("model-version-pill");
const devicePill = document.getElementById("device-pill");
const modelDesc = document.getElementById("model-desc");

const dropZone = document.getElementById("drop-zone");
const fileInput = document.getElementById("file-input");
const cameraInput = document.getElementById("camera-input");
const uploadPlaceholder = document.getElementById("upload-placeholder");
const previewWrapper = document.getElementById("preview-wrapper");
const previewImg = document.getElementById("preview-img");
const fileNameEl = document.getElementById("file-name");
const fileSizeEl = document.getElementById("file-size");

const selectBtn = document.getElementById("select-btn");
const cameraBtn = document.getElementById("camera-btn");
const resetBtn = document.getElementById("reset-btn");
const predictBtn = document.getElementById("predict-btn");
const errorBanner = document.getElementById("error-banner");

const latencyBadge = document.getElementById("latency-badge");
const resultEmpty = document.getElementById("result-empty");
const resultLoading = document.getElementById("result-loading");
const resultContent = document.getElementById("result-content");
const lowConfWarning = document.getElementById("low-conf-warning");

const predZh = document.getElementById("pred-zh");
const predEn = document.getElementById("pred-en");
const predConf = document.getElementById("pred-conf");
const top3List = document.getElementById("top3-list");

const careLanguage = document.getElementById("care-language");
const careSunlight = document.getElementById("care-sunlight");
const careWatering = document.getElementById("care-watering");
const careTemperature = document.getElementById("care-temperature");

let selectedFile = null;

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function showError(msg) {
  errorBanner.textContent = msg;
  errorBanner.classList.remove("hidden");
}

function clearError() {
  errorBanner.textContent = "";
  errorBanner.classList.add("hidden");
}

function setResultView(mode) {
  resultEmpty.classList.toggle("hidden", mode !== "empty");
  resultLoading.classList.toggle("hidden", mode !== "loading");
  resultContent.classList.toggle("hidden", mode !== "content");
}

async function fetchStatus() {
  try {
    const [healthRes, infoRes] = await Promise.all([
      fetch("/health"),
      fetch("/model-info"),
    ]);
    const health = await healthRes.json();
    if (healthRes.ok && health.model_loaded) {
      serviceBadge.textContent = "模型服务在线";
      serviceBadge.className = "pill pill-ok";
      devicePill.textContent = `设备: ${health.device}`;
    } else {
      serviceBadge.textContent = "模型未就绪";
      serviceBadge.className = "pill pill-err";
    }

    if (infoRes.ok) {
      const info = await infoRes.json();
      modelVersionPill.textContent = `模型: ${info.model_version}`;
      const testAccTxt =
        info.test_accuracy != null
          ? `，独立测试集准确率 ${(info.test_accuracy * 100).toFixed(2)}%`
          : "";
      modelDesc.textContent = `当前加载模型为 ${info.model_name}（参数量 ${info.total_params.toLocaleString()}，输入尺寸 ${info.image_size}×${info.image_size}${testAccTxt}），支持 5 类常见花卉实时识别。`;
    }
  } catch (err) {
    serviceBadge.textContent = "后端连接失败";
    serviceBadge.className = "pill pill-err";
  }
}

function handleSelectedFile(file) {
  clearError();
  if (!file) return;

  const ext = file.name.includes(".")
    ? file.name.split(".").pop().toLowerCase()
    : "";
  if (!ALLOWED_EXTS.includes(ext)) {
    fileInput.value = "";
    cameraInput.value = "";
    showError(`不支持的文件格式（.${ext || "未知"}），请上传 JPG、PNG 或 WEBP 图片。`);
    return;
  }
  if (file.size === 0) {
    fileInput.value = "";
    cameraInput.value = "";
    showError("所选文件为空文件（0 字节），请重新选择。");
    return;
  }
  if (file.size > MAX_SIZE_BYTES) {
    fileInput.value = "";
    cameraInput.value = "";
    showError(`文件大小 (${formatBytes(file.size)}) 超过 10 MB 限制，请更换图片。`);
    return;
  }

  selectedFile = file;
  setResultView("empty");
  latencyBadge.textContent = "耗时: -- ms";
  lowConfWarning.classList.add("hidden");
  const reader = new FileReader();
  reader.onload = (e) => {
    previewImg.src = e.target.result;
    uploadPlaceholder.classList.add("hidden");
    previewWrapper.classList.remove("hidden");
  };
  reader.readAsDataURL(file);

  fileNameEl.textContent = file.name;
  fileSizeEl.textContent = formatBytes(file.size);
  predictBtn.disabled = false;
  resetBtn.disabled = false;
}

function resetSelection() {
  selectedFile = null;
  fileInput.value = "";
  cameraInput.value = "";
  previewImg.removeAttribute("src");
  previewWrapper.classList.add("hidden");
  uploadPlaceholder.classList.remove("hidden");
  predictBtn.disabled = true;
  resetBtn.disabled = true;
  latencyBadge.textContent = "耗时: -- ms";
  clearError();
  setResultView("empty");
}

function renderPrediction(data) {
  predZh.textContent = data.class_zh;
  predEn.textContent = `(${data.prediction})`;
  predConf.textContent = `${(data.confidence * 100).toFixed(2)}%`;
  latencyBadge.textContent = `耗时: ${data.latency_ms} ms`;
  lowConfWarning.classList.toggle("hidden", !data.low_confidence_warning);

  top3List.innerHTML = "";
  for (const item of data.top3) {
    const pct = (item.score * 100).toFixed(2);
    const row = document.createElement("div");
    row.className = "top3-item";
    row.innerHTML = `
      <span>${item.class_zh} (${item.class})</span>
      <div class="bar-track"><div class="bar-fill" style="width: ${pct}%"></div></div>
      <span>${pct}%</span>
    `;
    top3List.appendChild(row);
  }

  const guide = data.care_guide || {};
  careLanguage.textContent = guide.flower_language || "--";
  careSunlight.textContent = guide.sunlight || "--";
  careWatering.textContent = guide.watering || "--";
  careTemperature.textContent = guide.temperature || "--";

  setResultView("content");
}

async function runPrediction() {
  if (!selectedFile) return;
  clearError();
  setResultView("loading");
  predictBtn.disabled = true;

  const formData = new FormData();
  formData.append("file", selectedFile);

  try {
    const res = await fetch("/predict", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) {
      setResultView("empty");
      showError(data.error || `推理失败 (HTTP ${res.status})`);
      return;
    }
    renderPrediction(data);
  } catch (err) {
    setResultView("empty");
    showError("网络请求异常，请确认 Flask 后端服务正在运行。");
  } finally {
    predictBtn.disabled = false;
  }
}

dropZone.addEventListener("click", () => fileInput.click());
selectBtn.addEventListener("click", () => fileInput.click());
cameraBtn.addEventListener("click", () => cameraInput.click());
resetBtn.addEventListener("click", resetSelection);
predictBtn.addEventListener("click", runPrediction);

fileInput.addEventListener("change", (e) => handleSelectedFile(e.target.files[0]));
cameraInput.addEventListener("change", (e) => handleSelectedFile(e.target.files[0]));

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("drag-over");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  if (e.dataTransfer.files.length > 0) {
    handleSelectedFile(e.dataTransfer.files[0]);
  }
});

// Quick sample chips: fetch real image bytes and submit to /predict
document.querySelectorAll(".chip").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const sampleName = btn.dataset.sample;
    try {
      const res = await fetch(`/samples/${sampleName}`);
      if (!res.ok) throw new Error("样例获取失败");
      const blob = await res.blob();
      const file = new File([blob], sampleName, { type: blob.type || "image/jpeg" });
      handleSelectedFile(file);
      await runPrediction();
    } catch (err) {
      showError("加载样例图失败，请重试。");
    }
  });
});

fetchStatus();
