# 🐾 PawScan — Cat vs Dog Classifier

A polished, **browser-only** image classifier built with **Google Teachable Machine** and
**TensorFlow.js**. Drop in a photo of a cat or a dog and the model answers instantly — no
backend, no account, and no photo ever leaves your device.

> **Source:** https://github.com/SirInfernius/Pawscan
> **Live demo:** https://sirinfernius.github.io/Pawscan/

---

## ✨ Features

- **Four ways to input an image** — drag & drop, file picker, clipboard paste, or live webcam.
- **Instant prediction** with a confidence ring, per-class bars and a low-confidence warning.
- **Real Teachable Machine support** — drop your export into `model/` and it is detected automatically.
- **Train in the browser** — capture or upload photos for any two classes and get a working
  model in seconds (MobileNet embeddings + k-NN). Great if you cannot wait for an export.
- **Zero-shot preview** — out of the box, ImageNet's cat and dog breeds are grouped so the page
  works before you add a model.
- **Responsive, accessible UI** — keyboard navigation, reduced-motion support, ARIA live results.
- **No build step** — plain HTML, CSS and JavaScript. GitHub Pages ready.

---

## 🚀 Quick start

The app uses ES-module-free scripts from a CDN, but it **must be served over HTTP** (browsers
block webcam access and model downloads on `file://`).

```bash
# option 1 — Node
npm start                # runs: npx serve . -l 5173

# option 2 — Python
python -m http.server 8080
```

Then open **http://localhost:5173** (or `:8080`). Click **🐱 Try a cat** to see a prediction
immediately.

---

## 🎓 Your assignment, step by step

| Step | What to do | Where it lives here |
| --- | --- | --- |
| 1. Collect images | 50–150 photos per class. Mix angles, lighting, breeds and backgrounds. | any folder (not needed in the repo) |
| 2. Upload to Teachable Machine | [teachablemachine.withgoogle.com](https://teachablemachine.withgoogle.com) → **Image Project** → **Standard image model**. Name the classes `Cat` and `Dog`. | — |
| 3. Train | Keep the defaults, or open **Advanced** and try 50 epochs / batch 16 / learning rate 0.001. | — |
| 4. Test & check accuracy | Use the preview panel with photos that were **not** in the training set. Record how many it gets right. | — |
| 5. Export | **Export Model** → **TensorFlow.js** → **Download my model**. | — |
| 6. Download the TF.js files | Unzip and copy `model.json`, `metadata.json` and `weights.bin` into `model/`. | [`model/`](model/) |
| 7. Design the interface | The whole UI in `index.html` + `css/styles.css` is already built — restyle it freely. | `index.html`, `css/styles.css` |
| 8. Integrate & publish | Reload the page: the status pill should read **Teachable Machine model · Cat vs Dog**. Then push to GitHub and enable Pages. | see below |

### Drop-in model

```
model/
├── model.json
├── metadata.json
└── weights.bin
```

Reload the page and the header switches from *Preview model* to *Teachable Machine model*.
No code changes needed.

### Or point at a hosted model

Teachable Machine's share links work too — no download required:

```
https://your-site.example/?model=https://teachablemachine.withgoogle.com/models/AbCdEf123/
```

The query parameter overrides the local `model/` folder. You can also change the default in
`js/config.js`.

---

## 🧠 How it works

There are three interchangeable classifiers behind one API (`js/model.js`):

| Mode | What runs | When it is used |
| --- | --- | --- |
| **Teachable Machine** | Your exported Keras model, loaded with `tmImage` | `model/model.json` + `metadata.json` exist, or `?model=` is set |
| **Your trained model** | MobileNet v2 embeddings + a k-NN classifier, all in the browser | after you train and press **Use my model** |
| **Preview model** | MobileNet's ImageNet predictions, grouped into cat / dog / unsure | no trained model yet |

**Transfer learning in one sentence:** MobileNet already knows how to see edges, fur and shapes.
We freeze it, turn each photo into a 1280-number *fingerprint*, and compare fingerprints with
k-nearest-neighbours. Three photos per class are enough to get started; 15+ is much better.

> **Why is there a pinned model URL?** TFHub retired its model hosting in 2024, which broke the
> default download inside `@tensorflow-models/mobilenet`. `js/model.js` pins a working
> MobileNet v2 graph model on Google Cloud Storage instead. The first prediction downloads
> ~14 MB and caches it in the browser.

---

## 📊 Checking accuracy (for your write-up)

1. Collect 10 new images that are **not** in the training set (5 cats, 5 dogs).
2. Classify each one and note whether the top label is correct.
3. Report the score, e.g. **8 / 10 = 80 % accuracy**.
4. Add a short note about the misses — blurry photos, unusual breeds, or a cat that looks like a dog.

---

## ☁️ Publish to GitHub

```bash
git clone https://github.com/SirInfernius/Pawscan.git
cd Pawscan
```

To publish your own fork:

```bash
git init
git add .
git commit -m "Add PawScan cat vs dog classifier"
git branch -M main
git remote add origin https://github.com/<your-username>/pawscan.git
git push -u origin main
```

Then on GitHub: **Settings → Pages → Build and deployment → Source: Deploy from a branch →
Branch: `main` / `(root)` → Save**. Your site appears at
`https://<your-username>.github.io/<repo-name>/` within a minute (the repo name is
case-sensitive in the URL — match it exactly).

> Camera access works on the `https://` GitHub Pages URL. On `http://localhost` it also works.

---

## 📁 Project structure

```
pawscan/
├── index.html              # layout: hero, tabs, results, training panel
├── css/styles.css          # design tokens, layout, components, responsive rules
├── js/config.js            # model path + sample limit (edit me)
├── js/model.js             # Teachable Machine / k-NN / ImageNet classifiers
├── js/app.js               # UI wiring: upload, camera, tabs, training, rendering
├── model/                  # ← put your Teachable Machine export here
├── assets/samples/         # demo cat & dog photos
└── package.json            # optional local dev server
```

---

## 🧯 Troubleshooting

| Symptom | Fix |
| --- | --- |
| Status says **Preview model** even though you added files | File names must be exactly `model.json`, `metadata.json`, `weights.bin`, inside `model/`. Hard-reload (`Ctrl` + `F5`). |
| **Could not download the vision model** | You are offline or a network filter blocks `storage.googleapis.com`. The Teachable Machine path still works without it. |
| Camera does nothing | Serve over `http://localhost` or `https://`, and allow camera permission in the browser. |
| First prediction is slow | MobileNet (~14 MB) is downloading once, then cached. The status text says so. |
| Model loads but predictions are wrong | The export is probably not the one you think, or the photos look nothing like the training set. Retrain with more variety. |
| Page is blank | Open the console (`F12`). Check that the CDN scripts and `js/*.js` are loading. |

---

## 🧰 Tech

- [TensorFlow.js 4.22](https://www.tensorflow.org/js) · [MobileNet 2.1.1](https://github.com/tensorflow/tfjs-models/tree/master/mobilenet) · [kNN classifier 1.2.6](https://github.com/tensorflow/tfjs-models/tree/master/knn-classifier)
- [Teachable Machine image library 0.8.5](https://github.com/googlecreativelab/teachablemachine-libraries)
- Vanilla HTML / CSS / JS, no bundler, no dependencies to install.
- Fonts: **Fraunces** + **Outfit** (Google Fonts).

## 📸 Credits

- Sample photos from [Unsplash](https://unsplash.com) (free to use under the Unsplash License).
- Built as a student project for learning **image classification with Teachable Machine**.

---

Feel free to fork this, swap in your own two categories, and restyle the interface. 🚀
