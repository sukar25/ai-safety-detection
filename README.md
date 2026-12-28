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

YOLOv8n fine-tuned for 30 epochs at 640 px in Google Colab (Tesla T4). Training and evaluation code: [`Notebook.ipynb`](Notebook.ipynb).

| Split | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Validation (from the checkpoint) | 0.858 | 0.890 | 0.919 | 0.726 |
| Test (161 images, 450 objects) | 0.870 | 0.884 | 0.908 | 0.708 |

Test results per class:

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| glove | 0.842 | 0.789 | 0.860 | 0.637 |
| helmet | 0.949 | 0.932 | 0.955 | 0.704 |
| pants | 0.769 | 0.841 | 0.827 | 0.657 |
| vest | 0.918 | 0.972 | 0.989 | 0.832 |

To retrain, open the notebook in Colab with a GPU and upload the dataset ZIP (YOLOv8 format) when asked.

The app keeps detections with a confidence of at least 0.5.

## Limitations

- This is an educational prototype. It does not certify PPE compliance.
- It counts items; it does not check whether each person is wearing them.
- The `pants` class also fires on ordinary trousers, not only protective ones.
- Annotated images are saved in `static/results/` and are not deleted automatically.

## Dataset and credits
Trained on the [PPE dataset, version 2](https://universe.roboflow.com/ppe1-qla6c/ppe-gzzdx/dataset/2) from Roboflow Universe (CC BY 4.0), 1,644 images, using 4 classes. Built with [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0) during a training (december 2026)
