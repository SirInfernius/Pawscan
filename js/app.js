/* global PawModel */
(function () {
  "use strict";

  const $ = (selector) => document.querySelector(selector);
  const $$ = (selector) => Array.from(document.querySelectorAll(selector));

  const PALETTE = [
    ["#ffb347", "#ff8a5b"],
    ["#8b7bff", "#3dd6b5"],
    ["#ff6f91", "#ffd166"],
    ["#6ee7ff", "#8b7bff"],
  ];

  const els = {
    status: $("#status"),
    statusText: $("#statusText"),
    tabs: $$(".tab"),
    panels: {
      try: $("#panel-try"),
      train: $("#panel-train"),
      how: $("#panel-how"),
    },
    stage: $("#stage"),
    dropzone: $("#dropzone"),
    preview: $("#preview"),
    video: $("#video"),
    scanline: $("#scanline"),
    stageTag: $("#stageTag"),
    fileInput: $("#fileInput"),
    camBtn: $("#camBtn"),
    clearBtn: $("#clearBtn"),
    sampleCat: $("#sampleCat"),
    sampleDog: $("#sampleDog"),
    resultEmoji: $("#resultEmoji"),
    resultLabel: $("#resultLabel"),
    resultSub: $("#resultSub"),
    ring: $("#ring"),
    ringValue: $("#ringValue"),
    scores: $("#scores"),
    resultNote: $("#resultNote"),
    trainVideo: $("#trainVideo"),
    camPlaceholder: $("#camPlaceholder"),
    trainCamBtn: $("#trainCamBtn"),
    nameA: $("#nameA"),
    nameB: $("#nameB"),
    countA: $("#countA"),
    countB: $("#countB"),
    activateBtn: $("#activateBtn"),
    resetBtn: $("#resetBtn"),
    trainStatus: $("#trainStatus"),
    liveTag: $("#liveTag"),
    liveText: $("#liveText"),
    filesA: $("#filesA"),
    filesB: $("#filesB"),
    toast: $("#toast"),
  };

  const view = { tab: "try", stage: "empty", previewUrl: null, hasImage: false };
  const cam = { stream: null, active: null };
  let rafId = 0;
  let inferring = false;
  let lastInfer = 0;
  let lockedLabels = null;
  let trainingBusy = false;
  let toastTimer = 0;
  let predictToken = 0;

  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  /* ---------------------------------------------------------
     Small UI helpers
     --------------------------------------------------------- */
  function toast(message) {
    els.toast.textContent = message;
    els.toast.classList.add("is-visible");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => els.toast.classList.remove("is-visible"), 3800);
  }

  function setStatus(status) {
    const names = {
      tm: "Teachable Machine model",
      knn: "My trained model",
      demo: "Preview model",
      unavailable: "Model unavailable",
    };
    const mode = (status && status.mode) || "loading";
    const labels = status && status.labels && status.labels.length ? ` · ${status.labels.join(" vs ")}` : "";
    els.status.dataset.mode = mode;
    els.statusText.textContent = (names[mode] || "Loading model…") + labels;
    els.status.title =
      mode === "tm"
        ? `Teachable Machine model loaded from ${status.modelPath || "./model/"}`
        : mode === "demo"
        ? "No trained model found yet — using MobileNet's ImageNet classes as a preview."
        : mode === "knn"
        ? "Your in-browser k-NN model is active."
        : "";
  }

  function setTryStage(stage) {
    view.stage = stage;
    els.dropzone.hidden = stage !== "empty";
    els.preview.hidden = stage !== "image";
    els.video.hidden = stage !== "camera";
    els.stageTag.hidden = stage !== "camera";
  }

  function setBusy(busy) {
    els.scanline.hidden = !busy;
  }

  function resetResult(label, sub) {
    els.resultEmoji.textContent = "🐾";
    els.resultLabel.textContent = label;
    els.resultSub.textContent = sub;
    els.ring.style.setProperty("--p", "0");
    els.ringValue.textContent = "–";
    els.scores.innerHTML = '<p class="scores-empty">No prediction yet.</p>';
    els.resultNote.hidden = true;
    els.resultNote.textContent = "";
    setBusy(false);
  }

  const clamp01 = (n) => Math.min(1, Math.max(0, Number(n) || 0));

  function fmtPct(p) {
    if (p <= 0) return "0%";
    if (p >= 0.999) return "100%";
    if (p < 0.001) return "<0.1%";
    return (p * 100).toFixed(1) + "%";
  }

  function emojiFor(label) {
    const l = String(label).toLowerCase();
    if (l.includes("cat") || l.includes("kitten")) return "🐱";
    if (l.includes("dog") || l.includes("puppy")) return "🐶";
    if (l.includes("not sure") || l.includes("other") || l.includes("unknown")) return "🤔";
    return "🐾";
  }

  function toneFor(label) {
    const l = String(label).toLowerCase();
    if (l.includes("dog") || l.includes("puppy")) return "#ff8a5b";
    if (l.includes("cat") || l.includes("kitten")) return "#ffd166";
    return "#8b7bff";
  }

  function sourceName(mode) {
    if (mode === "tm") return "Teachable Machine";
    if (mode === "knn") return "your trained model";
    return "the built-in preview model";
  }

  function renderResult(result) {
    const scores = (result.scores || [])
      .filter((s) => Number.isFinite(s.probability))
      .slice()
      .sort((a, b) => b.probability - a.probability);

    if (!scores.length) {
      resetResult("No prediction", "The model returned an empty result. Try another photo.");
      return;
    }

    const top = scores[0];
    const pct = Math.round(clamp01(top.probability) * 100);

    els.resultEmoji.textContent = emojiFor(top.label);
    els.resultLabel.textContent = top.label;
    els.resultSub.textContent = `via ${sourceName(result.mode)}`;
    els.ring.style.setProperty("--accent", toneFor(top.label));
    els.ring.style.setProperty("--p", String(pct));
    els.ringValue.textContent = pct + "%";

    els.scores.innerHTML = "";
    scores.forEach((score, index) => {
      const value = clamp01(score.probability);
      const colors = PALETTE[index % PALETTE.length];

      const row = document.createElement("div");
      row.className = "score";

      const head = document.createElement("div");
      head.className = "score-top";

      const name = document.createElement("span");
      name.className = "score-name";
      name.textContent = String(score.label);

      const pctEl = document.createElement("span");
      pctEl.className = "score-val";
      pctEl.textContent = fmtPct(value);

      head.append(name, pctEl);

      const bar = document.createElement("div");
      bar.className = "bar";
      const fill = document.createElement("span");
      fill.style.setProperty("--bar-a", colors[0]);
      fill.style.setProperty("--bar-b", colors[1]);
      bar.appendChild(fill);

      row.append(head, bar);
      els.scores.appendChild(row);

      requestAnimationFrame(() => {
        fill.style.width = (value * 100).toFixed(1) + "%";
      });
    });

    const notes = [];
    if (result.mode === "demo") {
      notes.push("Preview mode groups ImageNet cat and dog breeds together. Add your own model for real accuracy.");
    }
    if (top.probability < 0.55) {
      notes.push("Low confidence — try a sharper, well-lit photo with the animal filling the frame.");
    }

    els.resultNote.hidden = !notes.length;
    els.resultNote.textContent = notes.join(" ");
    setBusy(false);
  }

  /* ---------------------------------------------------------
     Tabs
     --------------------------------------------------------- */
  function setTab(name) {
    if (!els.panels[name]) return;
    if (name === view.tab) return;
    stopCamera();
    view.tab = name;

    els.tabs.forEach((tab) => {
      const active = tab.dataset.tab === name;
      tab.classList.toggle("is-active", active);
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
    });

    Object.entries(els.panels).forEach(([key, panel]) => {
      panel.hidden = key !== name;
    });

    if (name === "train") PawModel.warmup();
  }

  function wireTabs() {
    els.tabs.forEach((tab, index) => {
      tab.addEventListener("click", () => setTab(tab.dataset.tab));
      tab.addEventListener("keydown", (event) => {
        let next = null;
        if (event.key === "ArrowRight") next = els.tabs[(index + 1) % els.tabs.length];
        if (event.key === "ArrowLeft") next = els.tabs[(index - 1 + els.tabs.length) % els.tabs.length];
        if (event.key === "Home") next = els.tabs[0];
        if (event.key === "End") next = els.tabs[els.tabs.length - 1];
        if (next) {
          event.preventDefault();
          next.focus();
          setTab(next.dataset.tab);
        }
      });
    });
  }

  /* ---------------------------------------------------------
     Images
     --------------------------------------------------------- */
  function handleFile(file) {
    if (!file) return;
    if (!file.type || !file.type.startsWith("image/")) {
      toast("That is not an image file.");
      return;
    }

    stopCamera();
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.decoding = "async";

    img.onload = () => {
      if (view.previewUrl) URL.revokeObjectURL(view.previewUrl);
      view.previewUrl = url;
      view.hasImage = true;
      els.preview.src = url;
      setTryStage("image");
      predictImage(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      toast("That image could not be read. Try a JPG or PNG.");
    };
    img.src = url;
  }

  async function predictImage(img) {
    const token = ++predictToken;
    setBusy(true);
    const status = PawModel.getStatus();
    const downloading = status.mode !== "tm" && !PawModel.isVisionReady();
    els.resultSub.textContent = downloading ? "Downloading the vision model (first run only)…" : "Thinking…";
    els.ringValue.textContent = "…";

    try {
      const result = await PawModel.classify(img);
      if (token !== predictToken) return;
      renderResult(result);
    } catch (err) {
      if (token !== predictToken) return;
      console.error("[PawScan]", err);
      resetResult("Could not classify that photo", err.message || "Try another image.");
      toast(err.message || "Something went wrong.");
    } finally {
      if (token === predictToken) setBusy(false);
    }
  }

  function clearStage() {
    predictToken += 1;
    stopCamera();
    if (view.previewUrl) URL.revokeObjectURL(view.previewUrl);
    view.previewUrl = null;
    view.hasImage = false;
    els.preview.removeAttribute("src");
    setTryStage("empty");
    resetResult("Waiting for a photo", "Upload a picture or start your camera to see the model think.");
  }

  function loadSample(url) {
    stopCamera();
    const img = new Image();
    img.onload = () => {
      if (view.previewUrl) URL.revokeObjectURL(view.previewUrl);
      view.previewUrl = null;
      view.hasImage = true;
      els.preview.src = url;
      setTryStage("image");
      predictImage(img);
    };
    img.onerror = () => toast("That sample image could not load.");
    img.src = url;
  }

  function wireImageInput() {
    els.dropzone.addEventListener("click", (event) => {
      if (event.target === els.fileInput) return;
      els.fileInput.click();
    });
    els.dropzone.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        els.fileInput.click();
      }
    });

    els.fileInput.addEventListener("change", () => {
      const file = els.fileInput.files && els.fileInput.files[0];
      els.fileInput.value = "";
      handleFile(file);
    });

    els.clearBtn.addEventListener("click", clearStage);

    els.sampleCat.addEventListener("click", () => loadSample("assets/samples/cat.jpg"));
    els.sampleDog.addEventListener("click", () => loadSample("assets/samples/dog.jpg"));

    els.stage.addEventListener("dragover", (event) => {
      event.preventDefault();
      els.dropzone.classList.add("is-drag");
    });
    els.stage.addEventListener("dragleave", () => els.dropzone.classList.remove("is-drag"));
    els.stage.addEventListener("drop", (event) => {
      event.preventDefault();
      els.dropzone.classList.remove("is-drag");
      const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
      if (file) {
        setTab("try");
        handleFile(file);
      }
    });

    document.addEventListener("paste", (event) => {
      const files = event.clipboardData && event.clipboardData.files;
      if (!files || !files.length) return;
      const file = Array.from(files).find((f) => f.type.startsWith("image/"));
      if (file) {
        setTab("try");
        handleFile(file);
      }
    });
  }

  /* ---------------------------------------------------------
     Camera + live loop
     --------------------------------------------------------- */
  function cameraError(err) {
    const name = err && err.name;
    if (name === "NotAllowedError" || name === "SecurityError") {
      return "Camera permission was denied. Allow it in your browser's site settings.";
    }
    if (name === "NotFoundError" || name === "OverconstrainedError") {
      return "No camera found. Use “Add photos” in the training tab instead.";
    }
    if (name === "NotReadableError") return "The camera is busy in another app. Close it and try again.";
    return "Could not start the camera. " + ((err && err.message) || "");
  }

  async function startCamera(which) {
    const video = which === "train" ? els.trainVideo : els.video;
    predictToken += 1;
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error("This browser does not expose a camera here.");
      }
      if (!cam.stream) {
        cam.stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 960 } },
          audio: false,
        });
      }
      video.srcObject = cam.stream;
      await video.play();
      cam.active = which;

      if (which === "try") {
        setTryStage("camera");
        els.camBtn.textContent = "Stop camera";
        els.camBtn.classList.add("is-on");
        resetResult("Camera is live", "Point it at a cat or a dog.");
        startLoop("try");
      } else {
        els.trainVideo.hidden = false;
        els.camPlaceholder.hidden = true;
        els.trainCamBtn.textContent = "Stop camera";
        els.trainCamBtn.classList.add("is-on");
        setTryStage(view.hasImage ? "image" : "empty");
        startLoop("train");
      }
    } catch (err) {
      console.error("[PawScan] Camera error:", err);
      stopCamera();
      toast(cameraError(err));
    }
  }

  function stopCamera() {
    cancelAnimationFrame(rafId);
    rafId = 0;
    inferring = false;

    if (cam.stream) {
      cam.stream.getTracks().forEach((track) => track.stop());
      cam.stream = null;
    }
    cam.active = null;

    els.video.srcObject = null;
    els.trainVideo.srcObject = null;
    els.video.hidden = true;
    els.trainVideo.hidden = true;

    els.camBtn.textContent = "Use camera";
    els.camBtn.classList.remove("is-on");
    els.trainCamBtn.textContent = "Start camera";
    els.trainCamBtn.classList.remove("is-on");
    els.camPlaceholder.hidden = false;
    els.liveTag.hidden = true;
    setTryStage(view.hasImage ? "image" : "empty");
  }

  function startLoop(which) {
    cancelAnimationFrame(rafId);
    const video = which === "train" ? els.trainVideo : els.video;

    const tick = async (timestamp) => {
      rafId = requestAnimationFrame(tick);
      if (!cam.stream || cam.active !== which) return;
      if (inferring || timestamp - lastInfer < 400) return;
      if (video.readyState < 2 || !video.videoWidth) return;

      inferring = true;
      lastInfer = timestamp;
      try {
        if (which === "try") {
          if (view.stage !== "camera") return;
          renderResult(await PawModel.classify(video));
        } else if (PawModel.isTrained()) {
          const result = await PawModel.classify(video, { mode: "knn" });
          const top = result.scores.slice().sort((a, b) => b.probability - a.probability)[0];
          if (top) {
            els.liveTag.hidden = false;
            els.liveText.textContent = `${top.label} · ${Math.round(clamp01(top.probability) * 100)}%`;
          }
        }
      } catch (err) {
        console.warn("[PawScan] Live prediction failed:", err.message);
      } finally {
        inferring = false;
      }
    };

    rafId = requestAnimationFrame(tick);
  }

  function wireCamera() {
    els.camBtn.addEventListener("click", () => {
      if (cam.active === "try") {
        stopCamera();
        resetResult("Waiting for a photo", "Upload a picture or start your camera to see the model think.");
      } else {
        startCamera("try");
      }
    });

    els.trainCamBtn.addEventListener("click", () => {
      if (cam.active === "train") stopCamera();
      else startCamera("train");
    });
  }

  /* ---------------------------------------------------------
     Training tab
     --------------------------------------------------------- */
  const currentNames = () => [
    (els.nameA.value || "Cat").trim().slice(0, 18) || "Cat",
    (els.nameB.value || "Dog").trim().slice(0, 18) || "Dog",
  ];

  function displayLabels() {
    return lockedLabels || currentNames();
  }

  function lockLabels() {
    if (!lockedLabels) {
      lockedLabels = currentNames();
      els.nameA.disabled = true;
      els.nameB.disabled = true;
    }
    return lockedLabels;
  }

  function setTrainingBusy(busy) {
    trainingBusy = busy;
    $$(".capture").forEach((btn) => {
      btn.disabled = busy;
    });
    $$(".file-btn").forEach((label) => {
      label.style.pointerEvents = busy ? "none" : "";
      label.style.opacity = busy ? "0.5" : "";
    });
    els.resetBtn.disabled = busy;
    if (busy) els.activateBtn.disabled = true;
  }

  function updateTrainUI(statusMessage) {
    const counts = PawModel.getTrainingCounts();
    const [a, b] = displayLabels();
    const ca = counts[a] || 0;
    const cb = counts[b] || 0;

    els.countA.textContent = String(ca);
    els.countB.textContent = String(cb);
    els.activateBtn.disabled = !(ca >= 3 && cb >= 3);

    if (typeof statusMessage === "string") {
      els.trainStatus.textContent = statusMessage;
    } else if (!trainingBusy) {
      els.trainStatus.textContent =
        ca >= 3 && cb >= 3
          ? `Ready — ${ca} × ${a} and ${cb} × ${b}. Switch models whenever you like.`
          : "Add at least 3 photos per class to activate.";
    }
  }

  async function capture(index, count) {
    if (trainingBusy) return;
    if (!cam.stream || cam.active !== "train") {
      toast("Start the camera first, or add photos from your device.");
      return;
    }

    const label = lockLabels()[index];
    const video = els.trainVideo;
    setTrainingBusy(true);
    let added = 0;

    try {
      for (let i = 0; i < count; i += 1) {
        if (!cam.stream || cam.active !== "train") break;
        if (video.readyState < 2) {
          await sleep(140);
          continue;
        }
        try {
          await PawModel.addTrainingSample(video, label);
          added += 1;
          updateTrainUI();
        } catch (err) {
          toast(err.message);
          break;
        }
        await sleep(120);
      }
    } finally {
      setTrainingBusy(false);
      updateTrainUI();
    }

    if (added) toast(`Added ${added} ${label} sample${added === 1 ? "" : "s"}.`);
  }

  function loadImageFile(file) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => {
        URL.revokeObjectURL(url);
        resolve(img);
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        reject(new Error(`Could not read ${file.name}`));
      };
      img.src = url;
    });
  }

  async function addPhotos(files, index) {
    const list = Array.from(files || []).filter((f) => f.type.startsWith("image/"));
    if (!list.length || trainingBusy) return;

    const label = lockLabels()[index];
    setTrainingBusy(true);
    els.trainStatus.textContent = `Adding photos to ${label}…`;
    let added = 0;

    for (const file of list) {
      try {
        const img = await loadImageFile(file);
        await PawModel.addTrainingSample(img, label);
        added += 1;
        updateTrainUI();
      } catch (err) {
        toast(err.message);
        if (/samples/i.test(err.message)) break;
      }
      await sleep(40);
    }

    setTrainingBusy(false);
    updateTrainUI();
    if (added) toast(`Added ${added} photo${added === 1 ? "" : "s"} to ${label}.`);
  }

  function wireTraining() {
    $$(".capture").forEach((btn) => {
      btn.addEventListener("click", () => {
        capture(Number(btn.dataset.index), Number(btn.dataset.count) || 1);
      });
    });

    els.filesA.addEventListener("change", () => {
      addPhotos(els.filesA.files, 0);
      els.filesA.value = "";
    });
    els.filesB.addEventListener("change", () => {
      addPhotos(els.filesB.files, 1);
      els.filesB.value = "";
    });

    els.activateBtn.addEventListener("click", () => {
      const counts = PawModel.getTrainingCounts();
      const [a, b] = displayLabels();
      if ((counts[a] || 0) < 3 || (counts[b] || 0) < 3) {
        toast("Add at least 3 photos for each class first.");
        return;
      }
      const status = PawModel.activateTrained();
      setStatus(status);
      setTab("try");
      resetResult("Your model is live", "Upload a photo or start the camera to put it to the test.");
      toast(`Now using your ${a} vs ${b} model.`);
    });

    els.resetBtn.addEventListener("click", () => {
      const status = PawModel.resetTrained();
      lockedLabels = null;
      els.nameA.disabled = false;
      els.nameB.disabled = false;
      els.liveTag.hidden = true;
      setStatus(status);
      updateTrainUI();
      toast("Training data cleared.");
    });

    [els.nameA, els.nameB].forEach((input) => input.addEventListener("input", () => updateTrainUI()));
  }

  /* ---------------------------------------------------------
     Boot
     --------------------------------------------------------- */
  function wire() {
    wireTabs();
    wireImageInput();
    wireCamera();
    wireTraining();
  }

  async function boot() {
    setTryStage("empty");
    resetResult("Waiting for a photo", "Upload a picture or start your camera to see the model think.");
    wire();

    if (!window.PawModel) {
      els.status.dataset.mode = "unavailable";
      els.statusText.textContent = "Model library failed to load";
      toast("TensorFlow.js could not load. Check your internet connection and reload.");
      return;
    }

    setStatus({ mode: "loading", labels: [] });

    try {
      const status = await PawModel.init();
      setStatus(status);
    } catch (err) {
      console.error("[PawScan]", err);
      els.status.dataset.mode = "unavailable";
      els.statusText.textContent = "Model unavailable";
      toast(err.message || "Could not load a model.");
    }

    updateTrainUI();
  }

  boot();
})();
