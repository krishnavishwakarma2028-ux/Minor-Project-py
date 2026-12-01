const input = document.querySelector('#fileInput');
const dropzone = document.querySelector('#dropzone');
const emptyState = document.querySelector('#emptyState');
const previewWrap = document.querySelector('#previewWrap');
const preview = document.querySelector('#preview');
const previewMeta = document.querySelector('#previewMeta');
const uploadNotice = document.querySelector('#uploadNotice');
const imageToolbar = document.querySelector('#imageToolbar');
const rotateBtn = document.querySelector('#rotateBtn');
const rotationBadge = document.querySelector('#rotationBadge');
const replaceBtn = document.querySelector('#replaceBtn');
const clearBtn = document.querySelector('#clearBtn');
const redactToggle = document.querySelector('#redactToggle');
const fullCropToggle = document.querySelector('#fullCropToggle');
const detectBtn = document.querySelector('#detectBtn');
const resultEl = document.querySelector('#result');
const engineDot = document.querySelector('#engineDot');
const engineText = document.querySelector('#engineText');

// Camera modal elements
const cameraModal = document.querySelector('#cameraModal');
const closeCameraBtn = document.querySelector('#closeCamera');
const switchCameraBtn = document.querySelector('#switchCameraBtn');
const captureBtn = document.querySelector('#captureBtn');
const video = document.querySelector('#video');

// Lightbox modal elements
const lightboxModal = document.querySelector('#lightboxModal');
const lightboxStep = document.querySelector('#lightboxStep');
const lightboxTitle = document.querySelector('#lightboxTitle');
const lightboxImg = document.querySelector('#lightboxImg');
const lightboxDesc = document.querySelector('#lightboxDesc');
const closeLightboxBtn = document.querySelector('#closeLightbox');
const prevStageBtn = document.querySelector('#prevStageBtn');
const nextStageBtn = document.querySelector('#nextStageBtn');
const downloadStageBtn = document.querySelector('#downloadStageBtn');

const MAX_BYTES = 12 * 1024 * 1024;
const ALLOWED_MIMES = new Set(['image/jpeg', 'image/jpg', 'image/png', 'image/webp', 'image/bmp']);
const ALLOWED_EXTS = new Set(['.jpg', '.jpeg', '.png', '.webp', '.bmp']);

const STAGE_META = [
  ['contour', 'STAGE 01', '01 · Contour Lock', 'Detected 4-corner quadrilateral and corner vertices overlaid on the input frame.'],
  ['edges', 'STAGE 02', '02 · Edge Map', 'Binary Canny / morphological edge response used to isolate card boundaries.'],
  ['warped', 'STAGE 03', '03 · Straightened Card', 'Perspective-flattened homography view (with sensitive 4+ digit sequences blurred when enabled).'],
  ['activation_heatmap', 'STAGE 04', '04 · Feature Map', 'Fixed Sobel + Laplacian convolution response with ReLU clipping colorized as a thermal activation overlay.'],
];

let selectedFile = null;
let currentObjectUrl = null;
let currentRotation = 0;
let hasDetectedCurrent = false;
let isDetecting = false;
let lastPayload = null;
let activeStages = [];
let lightboxIndex = 0;
let lastFocusedElement = null;

let cameraStream = null;
let cameraFacingMode = 'environment';

function esc(value) {
  return String(value ?? '').replace(/[&<>"']/g, (ch) => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;',
  }[ch]));
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function showNotice(msg) {
  if (!msg) {
    uploadNotice.hidden = true;
    uploadNotice.textContent = '';
    return;
  }
  uploadNotice.textContent = msg;
  uploadNotice.hidden = false;
}

function revokePreviewUrl() {
  if (currentObjectUrl) {
    URL.revokeObjectURL(currentObjectUrl);
    currentObjectUrl = null;
  }
}

function updateRotationUI() {
  preview.style.transform = currentRotation ? `rotate(${currentRotation}deg)` : '';
  if (currentRotation > 0) {
    rotationBadge.textContent = `${currentRotation}°`;
    rotationBadge.hidden = false;
  } else {
    rotationBadge.hidden = true;
  }
}

function placeholderHTML() {
  return `
    <div class="result-placeholder">
      <div class="mini-card" aria-hidden="true"><span>?</span><i>✦</i></div>
      <b>Your analysis will appear here</b>
      <span>Upload a card photo or pick one of the synthetic demo cards to inspect all four vision stages.</span>
    </div>
  `;
}

function scanningHTML() {
  return `
    <div class="scanning-state">
      <div class="spinner" aria-hidden="true"></div>
      <b>Analyzing card geometry &amp; features…</b>
      <span>Running Canny contour search, perspective warp, convolution heatmap, and OCR scoring.</span>
    </div>
  `;
}

function isValidImageFile(file) {
  const mime = (file.type || '').toLowerCase();
  const name = (file.name || '').toLowerCase();
  const dotIdx = name.lastIndexOf('.');
  const ext = dotIdx >= 0 ? name.slice(dotIdx) : '';
  return ALLOWED_MIMES.has(mime) || ALLOWED_EXTS.has(ext);
}

function setFile(file, autoDetect = false) {
  if (!file) return false;
  showNotice('');

  if (!isValidImageFile(file)) {
    showNotice('Unsupported file format. Please choose a JPG, PNG, WEBP, or BMP image.');
    return false;
  }
  if (file.size > MAX_BYTES) {
    showNotice('That image is larger than 12 MB. Please choose a smaller photo.');
    return false;
  }

  revokePreviewUrl();
  selectedFile = file;
  currentRotation = 0;
  hasDetectedCurrent = false;
  updateRotationUI();

  currentObjectUrl = URL.createObjectURL(file);
  preview.src = currentObjectUrl;
  previewMeta.textContent = `${file.name || 'card-photo.jpg'} · ${formatBytes(file.size)}`;

  emptyState.hidden = true;
  previewWrap.hidden = false;
  imageToolbar.hidden = false;
  detectBtn.disabled = false;

  if (autoDetect) {
    runDetection();
  }
  return true;
}

function clearSelection() {
  revokePreviewUrl();
  selectedFile = null;
  currentRotation = 0;
  hasDetectedCurrent = false;
  lastPayload = null;
  activeStages = [];
  input.value = '';
  preview.removeAttribute('src');
  updateRotationUI();
  showNotice('');

  previewWrap.hidden = true;
  imageToolbar.hidden = true;
  emptyState.hidden = false;
  detectBtn.disabled = true;
  resultEl.innerHTML = placeholderHTML();
}

// Health check on startup
async function checkHealth() {
  try {
    const res = await fetch('/api/health');
    if (!res.ok) return;
    const info = await res.json();
    if (info.status === 'ok') {
      engineDot.classList.remove('warn');
      const shortEngine = String(info.ocr_engine || '').toUpperCase().replace('RAPIDOCR-ONNX', 'RAPIDOCR');
      engineText.textContent = `READY · ${shortEngine}`;
    } else {
      engineDot.classList.add('warn');
      engineText.textContent = 'OCR ENGINE MISSING';
    }
  } catch {
    engineDot.classList.add('warn');
    engineText.textContent = 'OFFLINE';
  }
}

// Build sub-sections of the result panel
function buildVisualsHTML(visuals) {
  activeStages = [];
  if (!visuals) return '';

  STAGE_META.forEach(([key, step, label, desc]) => {
    if (visuals[key]) {
      activeStages.push({ key, step, label, src: visuals[key], desc });
    }
  });

  if (!activeStages.length) return '';

  const cards = activeStages.map((stage, idx) => `
    <figure class="stage-card" tabindex="0" role="button" data-stage-idx="${idx}" aria-label="Enlarge ${esc(stage.label)}">
      <div class="stage-img-wrap">
        <img src="${stage.src}" alt="${esc(stage.label)}">
      </div>
      <figcaption>
        <span>${esc(stage.label)}</span>
        <i aria-hidden="true">⤢</i>
      </figcaption>
    </figure>
  `).join('');

  return `
    <div class="visual-section">
      <div class="subsection-header">
        <span>Pipeline Visuals (${activeStages.length})</span>
        <small>Click any stage to enlarge</small>
      </div>
      <div class="visual-gallery">${cards}</div>
    </div>
  `;
}

function buildStatsHTML(stats, statuses = {}) {
  if (!stats) return '';
  const items = [
    ['Sharpness', stats.sharpness, statuses.sharpness, statuses.sharpness === 'Blurry'],
    ['Brightness', stats.mean_brightness, statuses.brightness, statuses.brightness && statuses.brightness !== 'Balanced'],
    ['Contrast σ', stats.brightness_std, statuses.contrast, statuses.contrast === 'Low contrast'],
    ['Edge density', stats.edge_density, 'Texture ratio', false],
    ['Aspect ratio', stats.aspect_ratio, statuses.aspect_ratio || 'w / h', statuses.aspect_ratio === 'Non-standard'],
  ];

  const cells = items.map(([label, val, badge, isWarn]) => `
    <div class="stat-cell">
      <span class="stat-cell-label">${esc(label)}</span>
      <b>${esc(val)}</b>
      ${badge ? `<span class="stat-status ${isWarn ? 'warn' : ''}">${esc(badge)}</span>` : ''}
    </div>
  `).join('');

  return `
    <div class="stats-section">
      <div class="subsection-header">
        <span>Numpy Signal Metrics</span>
      </div>
      <div class="stats-grid">${cells}</div>
    </div>
  `;
}

function buildConfidenceHTML(payload) {
  if (payload.confidence == null) return '';
  let bars = '';
  if (payload.class_probabilities) {
    const sorted = Object.entries(payload.class_probabilities).sort((a, b) => b[1] - a[1]);
    bars = sorted.map(([label, pct]) => `
      <div class="prob-row">
        <div class="prob-row-top">
          <span>${esc(label)}</span>
          <b>${pct}%</b>
        </div>
        <div class="prob-track">
          <div class="prob-fill" style="width:${Math.max(0, Math.min(100, pct))}%"></div>
        </div>
      </div>
    `).join('');
  }

  const formula = (payload.raw_top_probability != null && payload.quality_factor != null)
    ? `<div class="confidence-formula">Calibrated score: <b>${payload.raw_top_probability}%</b> keyword softmax × <b>${payload.quality_factor}%</b> sharpness factor</div>`
    : '';

  return `
    <div class="confidence-block">
      <div class="confidence-headline">
        <span>Calibrated confidence</span>
        <b>${payload.confidence}%</b>
      </div>
      ${formula}
      <div class="prob-list">${bars}</div>
    </div>
  `;
}

function buildHintsHTML(hints) {
  if (!hints || !hints.length) return '';
  const list = hints.map((h) => `<li>${esc(h)}</li>`).join('');
  return `
    <div class="hints-box">
      <b>Suggestions to improve detection</b>
      <ul>${list}</ul>
    </div>
  `;
}

function renderPayload(p) {
  lastPayload = p;
  const metaPills = [];

  if (p.digits_masked > 0) {
    metaPills.push(`<span class="meta-pill" title="4+ digit blocks blurred in preview">🛡 Masked ${p.digits_masked} number block${p.digits_masked > 1 ? 's' : ''}</span>`);
  }
  if (p.orientation_corrected) {
    metaPills.push(`<span class="meta-pill">↻ Auto-uprighted ${p.orientation_corrected}°</span>`);
  }
  if (p.detection_mode === 'full_frame' || p.detection_mode === 'full_frame_auto') {
    metaPills.push(`<span class="meta-pill">⊞ Full-frame crop</span>`);
  } else if (p.detection_mode === 'min_area_rect') {
    metaPills.push(`<span class="meta-pill">⬭ Rounded-card fit</span>`);
  }

  let statusTag = '';
  let heading = '';

  if (p.status === 'identified') {
    statusTag = '<span class="status-tag">CARD IDENTIFIED</span>';
    heading = esc(p.card_type);
  } else if (p.detected) {
    statusTag = '<span class="status-tag warn">CARD OUTLINE FOUND</span>';
    heading = 'Card found — text needs a clearer shot';
  } else {
    statusTag = '<span class="status-tag warn">NEEDS CLEARER FRAMING</span>';
    heading = 'Couldn’t isolate a 4-corner card';
  }

  const cuesHTML = (p.matched_cues && p.matched_cues.length)
    ? `<div class="cue-list" aria-label="Matched keyword cues">${p.matched_cues.map((c) => `<span class="cue-chip">${esc(c)}</span>`).join('')}</div>`
    : '';

  const html = `
    <div class="result-ready">
      <div class="result-badges">
        ${statusTag}
        ${metaPills.join('')}
      </div>
      <h3>${heading}</h3>
      <p>${esc(p.message)}</p>
      ${cuesHTML}
      ${p.status !== 'identified' ? buildHintsHTML(p.hints) : ''}
      ${buildConfidenceHTML(p)}
      ${buildVisualsHTML(p.visuals)}
      ${buildStatsHTML(p.stats, p.stat_statuses)}
      <div class="result-footer-actions">
        <button type="button" class="chip-btn" id="copyJsonBtn">⎘ Copy JSON telemetry</button>
      </div>
    </div>
  `;

  resultEl.innerHTML = html;

  resultEl.querySelectorAll('.stage-card').forEach((cardEl) => {
    const idx = Number(cardEl.dataset.stageIdx);
    cardEl.addEventListener('click', () => openLightbox(idx));
    cardEl.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter' || ev.key === ' ') {
        ev.preventDefault();
        openLightbox(idx);
      }
    });
  });

  const copyBtn = resultEl.querySelector('#copyJsonBtn');
  if (copyBtn) {
    copyBtn.addEventListener('click', async () => {
      const { visuals, ...telemetry } = p;
      try {
        await navigator.clipboard.writeText(JSON.stringify(telemetry, null, 2));
        copyBtn.textContent = '✓ Copied JSON telemetry';
        setTimeout(() => {
          copyBtn.textContent = '⎘ Copy JSON telemetry';
        }, 2000);
      } catch {
        copyBtn.textContent = 'Copy unavailable';
      }
    });
  }

  if (window.matchMedia('(max-width: 920px)').matches) {
    resultEl.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }
}

function renderError(message) {
  activeStages = [];
  resultEl.innerHTML = `
    <div class="result-ready">
      <div class="result-badges">
        <span class="status-tag warn">REQUEST ERROR</span>
      </div>
      <h3>Couldn’t complete detection</h3>
      <p>${esc(message)}</p>
    </div>
  `;
}

async function runDetection() {
  if (!selectedFile || isDetecting) return;
  isDetecting = true;
  showNotice('');
  detectBtn.disabled = true;
  detectBtn.innerHTML = '<span>Analyzing card…</span><span aria-hidden="true">⋯</span>';
  resultEl.innerHTML = scanningHTML();

  try {
    const form = new FormData();
    form.append('file', selectedFile);
    form.append('crop_mode', fullCropToggle.checked ? 'full' : 'auto');
    form.append('redact_digits', redactToggle.checked ? 'true' : 'false');
    form.append('rotation', String(currentRotation));

    const response = await fetch('/api/detect', { method: 'POST', body: form });
    const contentType = response.headers.get('content-type') || '';
    let payload = null;
    if (contentType.includes('application/json')) {
      payload = await response.json();
    } else {
      const rawText = await response.text();
      throw new Error(rawText.slice(0, 140) || `Server returned HTTP ${response.status}.`);
    }

    if (!response.ok) {
      throw new Error(payload?.detail || `Request failed (HTTP ${response.status}).`);
    }

    hasDetectedCurrent = true;
    renderPayload(payload);
  } catch (err) {
    renderError(err.message || 'Something went wrong while communicating with the server.');
  } finally {
    isDetecting = false;
    detectBtn.disabled = !selectedFile;
    detectBtn.innerHTML = '<span>Detect my card</span><span class="btn-arrow" aria-hidden="true">→</span>';
  }
}

// Dropzone & Upload Interactions
document.querySelector('#chooseBtn').addEventListener('click', (e) => {
  e.stopPropagation();
  input.click();
});

dropzone.addEventListener('click', (e) => {
  if (e.target.closest('button')) return;
  input.click();
});

dropzone.addEventListener('keydown', (e) => {
  if (e.target !== dropzone) return;
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    input.click();
  }
});

input.addEventListener('change', (e) => {
  if (e.target.files && e.target.files[0]) {
    setFile(e.target.files[0]);
  }
});

dropzone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropzone.classList.add('drag-active');
});

dropzone.addEventListener('dragleave', () => {
  dropzone.classList.remove('drag-active');
});

dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropzone.classList.remove('drag-active');
  if (e.dataTransfer?.files?.[0]) {
    setFile(e.dataTransfer.files[0]);
  }
});

// Global clipboard paste support (Ctrl+V)
window.addEventListener('paste', (e) => {
  const items = e.clipboardData?.items;
  if (!items) return;
  for (const item of items) {
    if (item.type.startsWith('image/')) {
      const blob = item.getAsFile();
      if (blob) {
        const ext = blob.type.split('/')[1] || 'png';
        const pastedFile = new File([blob], `pasted-card.${ext}`, { type: blob.type });
        setFile(pastedFile);
        break;
      }
    }
  }
});

// Image toolbar & option listeners
rotateBtn.addEventListener('click', () => {
  if (!selectedFile) return;
  currentRotation = (currentRotation + 90) % 360;
  updateRotationUI();
  if (hasDetectedCurrent) {
    runDetection();
  }
});

replaceBtn.addEventListener('click', () => input.click());
clearBtn.addEventListener('click', clearSelection);
detectBtn.addEventListener('click', runDetection);

[redactToggle, fullCropToggle].forEach((toggle) => {
  toggle.addEventListener('change', () => {
    if (selectedFile && hasDetectedCurrent) {
      runDetection();
    }
  });
});

// 1-Click Synthetic Sample Cards
document.querySelectorAll('.sample-pill').forEach((btn) => {
  btn.addEventListener('click', async () => {
    const kind = btn.dataset.sample;
    if (!kind || isDetecting) return;
    const allPills = document.querySelectorAll('.sample-pill');
    allPills.forEach((p) => { p.disabled = true; });
    showNotice('');

    try {
      const res = await fetch(`/api/sample/${encodeURIComponent(kind)}`);
      if (!res.ok) throw new Error('Could not generate sample specimen image.');
      const blob = await res.blob();
      const file = new File([blob], `sample-${kind}-card.png`, { type: 'image/png' });
      fullCropToggle.checked = false;
      setFile(file, true);
    } catch (err) {
      showNotice(err.message || 'Could not load sample card.');
    } finally {
      allPills.forEach((p) => { p.disabled = false; });
    }
  });
});

// Camera Capture Modal
async function startCamera(facing = cameraFacingMode) {
  stopCamera(false);
  captureBtn.disabled = true;

  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: facing },
        width: { ideal: 1280 },
        height: { ideal: 960 },
      },
      audio: false,
    });
    cameraFacingMode = facing;
    video.srcObject = cameraStream;
    lastFocusedElement = document.activeElement;
    cameraModal.hidden = false;
    closeCameraBtn.focus();
  } catch {
    showNotice('Camera access was blocked or no camera was found. Choose or paste an image instead.');
  }
}

video.addEventListener('loadedmetadata', () => {
  if (video.videoWidth > 0 && video.videoHeight > 0) {
    captureBtn.disabled = false;
  }
});

function stopCamera(hideModal = true) {
  if (cameraStream) {
    cameraStream.getTracks().forEach((t) => t.stop());
    cameraStream = null;
  }
  video.srcObject = null;
  captureBtn.disabled = true;
  if (hideModal) {
    cameraModal.hidden = true;
    if (lastFocusedElement && typeof lastFocusedElement.focus === 'function') {
      lastFocusedElement.focus();
    }
  }
}

document.querySelector('#cameraBtn').addEventListener('click', (e) => {
  e.stopPropagation();
  if (!navigator.mediaDevices?.getUserMedia) {
    showNotice('Camera API is not supported in this browser context. Choose an image file instead.');
    return;
  }
  startCamera(cameraFacingMode);
});

switchCameraBtn.addEventListener('click', () => {
  const nextFacing = cameraFacingMode === 'environment' ? 'user' : 'environment';
  startCamera(nextFacing);
});

closeCameraBtn.addEventListener('click', () => stopCamera(true));
cameraModal.addEventListener('click', (e) => {
  if (e.target === cameraModal) stopCamera(true);
});

captureBtn.addEventListener('click', () => {
  if (!video.videoWidth || !video.videoHeight) return;
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext('2d').drawImage(video, 0, 0);
  canvas.toBlob((blob) => {
    if (!blob) {
      showNotice('Could not capture frame from camera. Please try again.');
      return;
    }
    const file = new File([blob], 'camera-capture.jpg', { type: 'image/jpeg' });
    stopCamera(true);
    setFile(file);
  }, 'image/jpeg', 0.92);
});

// Lightbox Modal
function updateLightboxSlide() {
  const stage = activeStages[lightboxIndex];
  if (!stage) return;
  lightboxStep.textContent = `${stage.step} OF 0${activeStages.length}`;
  lightboxTitle.textContent = stage.label;
  lightboxImg.src = stage.src;
  lightboxImg.alt = stage.label;
  lightboxDesc.textContent = stage.desc;
  downloadStageBtn.href = stage.src;
  downloadStageBtn.download = `cardwise-${stage.key}.png`;
  prevStageBtn.disabled = activeStages.length <= 1;
  nextStageBtn.disabled = activeStages.length <= 1;
}

function openLightbox(idx) {
  if (!activeStages.length) return;
  lightboxIndex = Math.max(0, Math.min(activeStages.length - 1, idx));
  lastFocusedElement = document.activeElement;
  updateLightboxSlide();
  lightboxModal.hidden = false;
  closeLightboxBtn.focus();
}

function closeLightbox() {
  lightboxModal.hidden = true;
  if (lastFocusedElement && typeof lastFocusedElement.focus === 'function') {
    lastFocusedElement.focus();
  }
}

closeLightboxBtn.addEventListener('click', closeLightbox);
lightboxModal.addEventListener('click', (e) => {
  if (e.target === lightboxModal) closeLightbox();
});

prevStageBtn.addEventListener('click', () => {
  if (!activeStages.length) return;
  lightboxIndex = (lightboxIndex - 1 + activeStages.length) % activeStages.length;
  updateLightboxSlide();
});

nextStageBtn.addEventListener('click', () => {
  if (!activeStages.length) return;
  lightboxIndex = (lightboxIndex + 1) % activeStages.length;
  updateLightboxSlide();
});

// Global keyboard shortcuts for modals
window.addEventListener('keydown', (e) => {
  if (!cameraModal.hidden && e.key === 'Escape') {
    e.preventDefault();
    stopCamera(true);
    return;
  }
  if (!lightboxModal.hidden) {
    if (e.key === 'Escape') {
      e.preventDefault();
      closeLightbox();
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      prevStageBtn.click();
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      nextStageBtn.click();
    }
  }
});

checkHealth();
