(() => {
  "use strict";

  const { el, icon, toast, pct } = window.ShipUI;

  const MAX_BYTES = 8 * 1024 * 1024;
  const ALLOWED = ["image/jpeg", "image/png", "image/webp"];
  const LOW_CONFIDENCE = 0.6;
  const MODEL_HINTS = {
    mobilenet_v2: "MobileNetV2 is the smaller and faster model.",
    resnet50: "ResNet50 is larger and slower, with similar accuracy.",
    both: "Both models run on the same image so you can compare them.",
  };

  const form = document.getElementById("classifier-form");
  const stageView = document.getElementById("stage-view");
  const replaceButton = document.getElementById("replace-btn");
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const input = document.getElementById("image-input");
  const dropzone = document.getElementById("dropzone");
  const previewBox = document.getElementById("stage-preview");
  const previewImage = document.getElementById("preview-image");
  const fileName = document.getElementById("file-name");
  const fileSize = document.getElementById("file-size");
  const submit = document.getElementById("submit-btn");
  const clear = document.getElementById("clear-btn");
  const retry = document.getElementById("retry-btn");
  const message = document.getElementById("form-message");
  const messageText = document.getElementById("form-message-text");
  const messageDetail = document.getElementById("form-message-detail");
  const results = document.getElementById("results");
  const emptyState = document.getElementById("results-empty");
  const evidence = document.getElementById("evidence");
  const evidenceRows = document.getElementById("evidence-rows");
  const hint = document.getElementById("model-hint");

  let file = null;
  let objectUrl = null;

  class ApiError extends Error {
    constructor(text, status, reference) {
      super(text);
      this.status = status;
      this.reference = reference;
    }
  }

  const currentModel = () => form.querySelector('input[name="model"]:checked').value;

  function formatSize(bytes) {
    return bytes < 1024 * 1024 ? `${Math.round(bytes / 1024)} KB` : `${(bytes / 1024 / 1024).toFixed(1)} MB`;
  }

  function showMessage(text, { detail = "", canRetry = false } = {}) {
    messageText.textContent = text;
    messageDetail.textContent = detail;
    messageDetail.hidden = !detail;
    retry.hidden = !canRetry;
    message.hidden = false;
  }

  function hideMessage() {
    message.hidden = true;
  }

  function setFile(next) {
    hideMessage();
    if (!ALLOWED.includes(next.type)) {
      showMessage("This file type is not supported.", { detail: "Upload a JPEG, PNG, or WebP image." });
      return;
    }
    if (next.size > MAX_BYTES) {
      showMessage(`The image is ${formatSize(next.size)}, which is over the 8 MB limit.`, { detail: "Choose a smaller image or export it at a lower quality." });
      return;
    }
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    file = next;
    objectUrl = URL.createObjectURL(next);
    previewImage.src = objectUrl;
    fileName.textContent = next.name;
    fileSize.textContent = formatSize(next.size);
    dropzone.hidden = true;
    previewBox.hidden = false;
    submit.disabled = false;
    clear.disabled = false;
    resetResults();
  }

  function resetResults() {
    results.replaceChildren(emptyState);
    emptyState.hidden = false;
    evidence.hidden = true;
    evidenceRows.replaceChildren();
  }

  function reset() {
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = null;
    file = null;
    input.value = "";
    previewImage.removeAttribute("src");
    previewBox.hidden = true;
    dropzone.hidden = false;
    submit.disabled = true;
    clear.disabled = true;
    hideMessage();
    resetResults();
  }

  function setBusy(busy) {
    submit.setAttribute("aria-busy", String(busy));
    submit.disabled = busy || !file;
    clear.disabled = busy || !file;
    results.setAttribute("aria-busy", String(busy));
  }

  function showSkeleton() {
    results.replaceChildren(
      el("div", { class: "verdict", "aria-hidden": "true" },
        el("div", { class: "skeleton skeleton--line" }),
        el("div", { class: "skeleton skeleton--title" }),
        el("div", { class: "skeleton skeleton--block" })),
      el("p", { class: "sr-only", text: "Analyzing the image" }),
    );
  }

  function renderVerdict(result) {
    const low = result.confidence < LOW_CONFIDENCE;
    const rows = [...result.probabilities].sort((a, b) => b.probability - a.probability).map((item, index) => {
      const fill = el("span", { class: "prob-fill" });
      fill.dataset.width = `${(item.probability * 100).toFixed(1)}%`;
      return el("li", { class: "prob-row", "data-top": index === 0 ? "true" : null },
        el("span", { class: "prob-name", text: item.class }),
        el("span", { class: "prob-track", "aria-hidden": "true" }, fill),
        el("span", { class: "prob-value", text: pct(item.probability) }));
    });

    return el("article", { class: "verdict", "aria-label": `${result.model_label} result` },
      el("div", { class: "verdict-top" }, el("span", { class: "verdict-model", text: result.model_label }), el("span", { class: "num", text: `${result.inference_ms} ms` })),
      el("p", { class: "verdict-class", text: result.predicted }),
      el("p", { class: "verdict-confidence" }, el("strong", { class: "num", text: pct(result.confidence) }), el("span", { text: "confidence" })),
      low ? el("div", { class: "notice" }, icon("alert"), el("div", {}, el("p", { text: "Low confidence." }), el("p", { text: "Treat this prediction with care. The image may not show one of the five classes clearly." }))) : null,
      el("ul", { class: "probabilities", "aria-label": `Probability of each class, ${result.model_label}` }, rows),
    );
  }

  function renderAgreement(items) {
    if (items.length < 2) return null;
    const [first, second] = items;
    const agree = first.predicted === second.predicted;
    const text = agree
      ? `Both models agree: ${first.predicted}.`
      : `The models disagree: ${first.model_label} says ${first.predicted}, ${second.model_label} says ${second.predicted}.`;
    return el("div", { class: "agreement", "data-agree": String(agree), role: "status" }, icon("info"), el("span", { text }));
  }

  function renderEvidence(data) {
    evidenceRows.replaceChildren(...data.results.map((result) => el("div", { class: "evidence-row" },
      el("div", {}, el("h3", { text: result.model_label }), el("p", { text: `Heat map for the predicted class, ${result.predicted}.` })),
      el("div", { class: "evidence-images" },
        el("figure", {}, el("img", { src: data.image, alt: "Uploaded image" }), el("figcaption", { text: "Your image" })),
        el("figure", {}, el("img", { src: result.gradcam, alt: `${result.model_label} Grad-CAM heat map` }), el("figcaption", { text: "Grad-CAM" })),
      ))));
    evidence.hidden = false;
  }

  function revealResults() {
    if (!window.matchMedia("(max-width: 1180px)").matches) return;
    const top = results.getBoundingClientRect().top;
    if (top > window.innerHeight * 0.55 || top < 0) {
      results.scrollIntoView({ behavior: reduceMotion.matches ? "auto" : "smooth", block: "start" });
    }
  }

  function render(data) {
    const note = el("p", { class: "fineprint", text: "Confidence is the probability the model gives to its own answer. It is not a guarantee that the answer is correct." });
    const nodes = [renderAgreement(data.results), ...data.results.map(renderVerdict), note].filter(Boolean);
    results.replaceChildren(...nodes);
    renderEvidence(data);
    revealResults();
    requestAnimationFrame(() => requestAnimationFrame(() => {
      results.querySelectorAll(".prob-fill").forEach((fill) => { fill.style.width = fill.dataset.width; });
    }));
  }

  async function classify() {
    if (!file) return;
    hideMessage();
    setBusy(true);
    showSkeleton();

    const body = new FormData();
    body.append("image", file);
    body.append("model", currentModel());

    try {
      const response = await fetch("/predict", { method: "POST", body });
      let data = null;
      try { data = await response.json(); } catch { /* not JSON */ }
      if (!response.ok) {
        throw new ApiError(data?.error ?? "The server returned an unexpected response.", response.status, data?.reference);
      }
      render(data);
      toast("Classification complete");
    } catch (error) {
      resetResults();
      if (error instanceof ApiError) {
        const server = error.status >= 500;
        showMessage(error.message, {
          detail: server
            ? `Your image is still selected.${error.reference ? ` Reference ${error.reference}.` : ""}`
            : "Your image is still selected.",
          canRetry: server,
        });
      } else {
        showMessage("The server could not be reached.", { detail: "Check that the app is running and your connection is active. Your image is still selected.", canRetry: true });
      }
    } finally {
      setBusy(false);
    }
  }

  const hasFiles = (event) => Array.from(event.dataTransfer?.types ?? []).includes("Files");

  input.addEventListener("change", () => {
    const picked = input.files[0];
    input.value = "";
    if (picked) setFile(picked);
  });
  replaceButton.addEventListener("click", () => input.click());

  stageView.addEventListener("dragover", (event) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    stageView.dataset.dragging = "true";
  });
  stageView.addEventListener("dragleave", (event) => {
    if (!stageView.contains(event.relatedTarget)) stageView.dataset.dragging = "false";
  });
  stageView.addEventListener("drop", (event) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    stageView.dataset.dragging = "false";
    if (event.dataTransfer.files[0]) setFile(event.dataTransfer.files[0]);
  });
  ["dragover", "drop"].forEach((type) => window.addEventListener(type, (event) => {
    if (hasFiles(event)) event.preventDefault();
  }));

  form.addEventListener("submit", (event) => { event.preventDefault(); classify(); });
  clear.addEventListener("click", reset);
  retry.addEventListener("click", classify);
  form.querySelectorAll('input[name="model"]').forEach((radio) => radio.addEventListener("change", () => { hint.textContent = MODEL_HINTS[currentModel()]; }));
})();
