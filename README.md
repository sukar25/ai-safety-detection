# AI Safety Detection

A small Flask web app that detects personal protective equipment (PPE) in an image. Upload a photo and a fine-tuned YOLOv8n model returns the annotated image and a count for each class. The interface is in French.

**Detected classes:** glove, helmet, pants, vest

## Getting started

Developed with Python 3.11. The trained weights are included in `models/best.pt`.

```bash
git clone https://github.com/sukar25/ai-safety-detection.git
cd ai-safety-detection
python -m venv venv
```

Activate the environment with `venv\Scripts\Activate.ps1` (Windows PowerShell) or `source venv/bin/activate` (Linux / macOS), then:

```bash
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 and choose a JPEG or PNG image (10 MB maximum).

## Model

YOLOv8n fine-tuned for 30 epochs at 640 px. Validation metrics stored in the checkpoint:

| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0.858 | 0.890 | 0.919 | 0.726 |

The app keeps detections with a confidence of at least 0.5.

## Limitations

- This is an educational prototype. It does not certify PPE compliance.
- It counts items; it does not check whether each person is wearing them.
- The `pants` class also fires on ordinary trousers, not only protective ones.
- Annotated images are saved in `static/results/` and are not deleted automatically.
