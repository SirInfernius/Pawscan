# Teachable Machine model folder

Export your model from [Teachable Machine](https://teachablemachine.withgoogle.com):

1. **Export Model** → **TensorFlow.js** → **Download my model**
2. Unzip the download.
3. Copy these three files into this folder (keep the names exactly):

```
model/
├── model.json
├── metadata.json
└── weights.bin
```

4. Reload PawScan. The status pill changes to **Teachable Machine model · Cat vs Dog**.

The app reads the class names from `metadata.json`, so any two (or more) categories work —
not just cats and dogs.
