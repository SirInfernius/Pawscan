/**
 * PawScan model layer.
 *
 * Three interchangeable classifiers behind one API:
 *  - "tm"   a Teachable Machine export found in model/ (or ?model=<url>)
 *  - "knn"  MobileNet embeddings + a k-NN classifier trained in the browser
 *  - "demo" ImageNet predictions grouped into cat / dog / unsure
 */
(function () {
  "use strict";

  const CFG = Object.assign(
    {
      modelPath: "./model/",
      maxPerClass: 60,
    },
    window.PAWSCAN_CONFIG || {}
  );

  const query = new URLSearchParams(window.location.search);
  if (query.get("model")) CFG.modelPath = query.get("model");

  /**
   * TFHub retired its model hosting, so the default MobileNet lookup inside
   * @tensorflow-models/mobilenet returns HTML instead of a model. Pin the
   * graph model on Google Cloud Storage instead.
   */
  const VISION_MODEL_URL =
    "https://storage.googleapis.com/tfjs-models/savedmodel/mobilenet_v2_1.0_224/model.json";

  const state = {
    ready: false,
    mode: "demo",
    tm: null,
    tmLabels: [],
    net: null,
    netPromise: null,
    knn: null,
    knnLabels: [],
    counts: {},
  };

  const CAT_RE = /\b(tabby|tiger cat|persian cat|siamese cat|egyptian cat|cat|kitten|catamount)\b/;
  const DOG_RE = new RegExp(
    "\\b(" +
      [
        "retriever", "terrier", "spaniel", "setter", "hound", "shepherd", "sheepdog", "collie",
        "poodle", "husky", "malamute", "schnauzer", "pinscher", "rottweiler", "doberman",
        "dachshund", "beagle", "pug", "chihuahua", "maltese", "papillon", "pekinese", "shih-tzu",
        "bulldog", "mastiff", "boxer", "dalmatian", "samoyed", "pomeranian", "chow", "keeshond",
        "schipperke", "newfoundland", "pyrenees", "leonberg", "kelpie", "komondor", "bouvier",
        "briard", "groenendael", "malinois", "vizsla", "weimaraner", "wolfhound", "greyhound",
        "whippet", "saluki", "borzoi", "basenji", "dingo", "dhole", "coyote", "wolf", "fox",
        "spitz", "griffon", "water dog", "mountain dog", "ridgeback", "corgi", "great dane",
        "west highland", "lhasa", "bullterrier", "pit bull", "staffordshire", "bull terrier",
        "afghan", "basset", "bluetick", "coonhound", "elkhound", "otterhound", "deerhound",
        "foxhound", "pointer", "brittany spaniel", "hairless", "hunting dog", "wild dog",
      ].join("|") +
      ")\\b",
    "i"
  );

  /* ---------------------------------------------------------
     Small helpers
     --------------------------------------------------------- */
  const clamp01 = (n) => Math.min(1, Math.max(0, Number(n) || 0));
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  function withTimeout(promise, ms, message) {
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(message)), ms);
      promise.then(
        (value) => {
          clearTimeout(timer);
          resolve(value);
        },
        (error) => {
          clearTimeout(timer);
          reject(error);
        }
      );
    });
  }

  async function resourceExists(url) {
    try {
      const res = await fetch(url, { cache: "no-store" });
      return res.ok;
    } catch (err) {
      return false;
    }
  }

  function modelBase(path) {
    const base = String(path || "").trim();
    if (!base) return "./model/";
    return base.endsWith("/") ? base : base + "/";
  }

  /* ---------------------------------------------------------
     Teachable Machine
     --------------------------------------------------------- */
  async function tryLoadTeachableMachine(path) {
    if (typeof window.tmImage === "undefined") return null;

    const base = modelBase(path);
    const [hasModel, hasMeta] = await Promise.all([
      resourceExists(base + "model.json"),
      resourceExists(base + "metadata.json"),
    ]);
    if (!hasModel || !hasMeta) return null;

    const model = await withTimeout(
      window.tmImage.load(base + "model.json", base + "metadata.json"),
      60000,
      "The Teachable Machine model took too long to load."
    );

    const labels = typeof model.getClassLabels === "function" ? model.getClassLabels() : [];
    if (!labels.length) throw new Error("The model metadata has no class labels.");
    return { model, labels };
  }

  /* ---------------------------------------------------------
     MobileNet (shared by the preview + in-browser trainer)
     --------------------------------------------------------- */
  function loadNet() {
    if (state.net) return Promise.resolve(state.net);
    if (state.netPromise) return state.netPromise;

    if (typeof window.mobilenet === "undefined") {
      return Promise.reject(new Error("MobileNet failed to load. Check your internet connection and reload."));
    }

    state.netPromise = window.mobilenet
      .load({ version: 2, alpha: 1.0, modelUrl: VISION_MODEL_URL })
      .then((net) => {
        state.net = net;
        state.netPromise = null;
        return net;
      })
      .catch((err) => {
        state.netPromise = null;
        console.error("[PawScan] MobileNet error:", err);
        throw new Error("Could not download the vision model. Check your connection and try again.");
      });

    return state.netPromise;
  }

  async function predictDemo(el) {
    const net = await loadNet();
    const predictions = await net.classify(el, 20);

    let cat = 0;
    let dog = 0;
    predictions.forEach((pred) => {
      const name = String(pred.className || "").toLowerCase();
      if (!name) return;
      if (CAT_RE.test(name) && !name.includes("lemur")) cat += pred.probability;
      else if (DOG_RE.test(name)) dog += pred.probability;
    });

    cat = clamp01(cat);
    dog = clamp01(dog);
    if (cat + dog > 1) {
      const scale = 1 / (cat + dog);
      cat *= scale;
      dog *= scale;
    }

    return [
      { label: "Cat", probability: cat },
      { label: "Dog", probability: dog },
      { label: "Not sure", probability: clamp01(1 - cat - dog) },
    ];
  }

  /* ---------------------------------------------------------
     In-browser k-NN classifier
     --------------------------------------------------------- */
  function resetKnn() {
    if (state.knn && typeof state.knn.dispose === "function") {
      try {
        state.knn.dispose();
      } catch (err) {
        console.warn("[PawScan] Could not dispose classifier:", err);
      }
    }
    state.knn = null;
    state.knnLabels = [];
    state.counts = {};
  }

  async function predictKnn(el, labels) {
    const net = await loadNet();
    const features = net.infer(el, true);
    try {
      const result = await state.knn.predictClass(features);
      const names = labels && labels.length ? labels : state.knnLabels;
      const confidences = result.confidences || {};
      return names.map((label) => ({
        label,
        probability: clamp01(confidences[label] || 0),
      }));
    } finally {
      features.dispose();
    }
  }

  /* ---------------------------------------------------------
     Public API
     --------------------------------------------------------- */
  async function init() {
    if (state.ready) return getStatus();
    state.ready = true;

    if (typeof window.tf === "undefined") {
      state.mode = "unavailable";
      return getStatus();
    }

    try {
      const loaded = await tryLoadTeachableMachine(CFG.modelPath);
      if (loaded) {
        state.tm = loaded.model;
        state.tmLabels = loaded.labels.slice();
        state.mode = "tm";
        return getStatus();
      }
    } catch (err) {
      console.warn("[PawScan] Teachable Machine model ignored:", err);
    }

    state.mode = "demo";
    return getStatus();
  }

  async function classify(el, options) {
    if (!el) throw new Error("Nothing to classify.");
    const mode = (options && options.mode) || state.mode;

    if (mode === "tm") {
      if (!state.tm) throw new Error("The Teachable Machine model is not loaded.");
      const predictions = await state.tm.predict(el);
      return {
        mode,
        scores: predictions.map((pred) => ({
          label: pred.className,
          probability: clamp01(pred.probability),
        })),
      };
    }

    if (mode === "knn") {
      if (!state.knn || state.knnLabels.length < 2) {
        throw new Error("Train at least two classes before using this model.");
      }
      return { mode, scores: await predictKnn(el, state.knnLabels) };
    }

    if (mode === "demo") {
      return { mode, scores: await predictDemo(el) };
    }

    throw new Error("No vision model is available. Check your internet connection and reload.");
  }

  async function addTrainingSample(el, label) {
    const name = String(label || "").trim().slice(0, 18) || "Class";
    const current = state.counts[name] || 0;
    if (current >= CFG.maxPerClass) {
      throw new Error(`"${name}" already has ${CFG.maxPerClass} samples. Reset to start over.`);
    }

    if (!state.knn) {
      if (typeof window.knnClassifier === "undefined") {
        throw new Error("The on-device trainer failed to load. Check your connection and reload.");
      }
      state.knn = window.knnClassifier.create();
    }
    const net = await loadNet();
    const features = net.infer(el, true);

    try {
      state.knn.addExample(features, name);
    } catch (err) {
      features.dispose();
      throw err;
    }

    if (!state.knnLabels.includes(name)) state.knnLabels.push(name);
    state.counts[name] = current + 1;
    return state.counts[name];
  }

  function activateTrained() {
    if (!state.knn || state.knnLabels.length < 2) {
      throw new Error("Add examples for both classes first.");
    }
    state.mode = "knn";
    return getStatus();
  }

  function resetTrained() {
    resetKnn();
    state.mode = state.tm ? "tm" : "demo";
    return getStatus();
  }

  function getStatus() {
    let labels = ["Cat", "Dog"];
    if (state.mode === "tm" && state.tmLabels.length) labels = state.tmLabels.slice();
    if (state.mode === "knn" && state.knnLabels.length) labels = state.knnLabels.slice();

    return {
      mode: state.mode,
      labels,
      modelPath: modelBase(CFG.modelPath),
      ready: state.ready,
      trained: Boolean(state.knn && state.knnLabels.length >= 2),
      visionReady: Boolean(state.net),
    };
  }

  window.PawModel = {
    init,
    classify,
    addTrainingSample,
    activateTrained,
    resetTrained,
    getStatus,
    getTrainingCounts: () => Object.assign({}, state.counts),
    getLimits: () => ({ maxPerClass: CFG.maxPerClass }),
    isVisionReady: () => Boolean(state.net),
    isTrained: () => Boolean(state.knn && state.knnLabels.length >= 2),
    warmup: () => loadNet().catch((err) => console.warn("[PawScan] Warm-up skipped:", err.message)),
    clamp01,
  };
})();
