from flask import Flask, render_template, request
from ultralytics import YOLO
from collections import Counter
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from uuid import uuid4
import cv2

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / 'models/best.pt'
if not MODEL_PATH.is_file():
    raise FileNotFoundError('Placez votre fichier best.pt dans le dossier models.')
model = YOLO(str(MODEL_PATH))
RESULTS = BASE_DIR / 'static/results'
RESULTS.mkdir(parents=True, exist_ok=True)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024

@app.route('/')
def index():
    return render_template('index.html')

@app.errorhandler(413)
def too_large(error):
    return render_template('index.html', error='Image trop volumineuse (maximum 10 Mo).'), 413

@app.route('/detect', methods=['POST'])
def detect():
    file = request.files.get('image')
    if not file or not file.filename:
        return render_template('index.html', error='Sélectionnez une image.'), 400
    try:
        image = Image.open(file.stream)
        if image.format not in {'JPEG', 'PNG'}:
            return render_template('index.html', error='Format non autorisé.'), 400
        image = image.convert('RGB')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        return render_template('index.html', error='Image invalide.'), 400
    result = model.predict(source=image, conf=0.5, verbose=False)[0]
    counts = Counter(model.names[int(box.cls.item())] for box in result.boxes)
    stats = {name: counts.get(name, 0) for name in model.names.values()}
    filename = f'{uuid4().hex}.jpg'
    if not cv2.imwrite(str(RESULTS / filename), result.plot()):
        return 'Erreur de sauvegarde', 500
    return render_template('index.html', result_image=filename, counts=stats, total=sum(stats.values()))

if __name__ == '__main__':
    app.run(debug=False)