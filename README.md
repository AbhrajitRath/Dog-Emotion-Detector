# 🐶 Dog Emotion Recognition

A full pipeline for classifying dog emotions — **Happy, Sad, Angry, Relaxed** — using transfer learning (EfficientNet-B0) and a Streamlit web app.

---

## 📁 Project Structure

```
dog_emotion_recognition/
├── model.py          # EfficientNet-B0 model definition
├── utils.py          # Dataset, transforms, dataloaders
├── train.py          # Training script
├── app.py            # Streamlit web app
├── requirements.txt
└── data/             # ← Your images go here
    ├── happy/
    ├── sad/
    ├── angry/
    └── relaxed/
```

---

## ⚙️ Setup

```bash
pip install -r requirements.txt
```

---

## 📂 Prepare Your Data

Organise images into class folders:

```
data/
  happy/    dog1.jpg  dog2.jpg ...
  sad/      dog3.jpg  ...
  angry/    dog4.jpg  ...
  relaxed/  dog5.jpg  ...
```

**Recommended:** ≥ 100 images per class for decent accuracy. More is better!

---

## 🏋️ Train the Model

```bash
python train.py --data_dir ./data --epochs 30 --batch_size 32
```

### Key arguments

| Argument | Default | Description |
|---|---|---|
| `--data_dir` | `./data` | Path to image root folder |
| `--output_dir` | `./checkpoints` | Where to save checkpoints |
| `--epochs` | `30` | Training epochs |
| `--batch_size` | `32` | Batch size |
| `--lr` | `1e-3` | Learning rate |
| `--val_split` | `0.15` | Validation set fraction |
| `--test_split` | `0.10` | Test set fraction |

After training, `checkpoints/best_model.pt` holds the best weights.

---

## 🌐 Run the Web App

```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

**Features:**
- 📸 Single image upload with emotion card + confidence bar
- 📂 Batch prediction with CSV export
- ⚙️ Adjustable confidence threshold

---

## 🧠 Model Architecture

- **Backbone:** EfficientNet-B0 (ImageNet pretrained)
- **Head:** Dropout → Linear(1280→256) → ReLU → Dropout → Linear(256→4)
- **Training tricks:**
  - Label smoothing (0.1) to reduce overconfidence
  - Weighted random sampler for class imbalance
  - Cosine annealing LR scheduler
  - Mixed precision training (GPU)
  - Gradient clipping

---

## 💡 Tips

- **More data = better accuracy.** Aim for 200+ images per class.
- If your dataset is small, try **--epochs 50** and **--lr 5e-4**.
- For faster training on CPU, use **--num_workers 0**.
- The web app shows a ⚠️ warning when confidence is below your chosen threshold.
