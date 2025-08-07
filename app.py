from flask import Flask, request, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)
model = load_model('model/model.h5')

def prepare_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = x / 255.0
    x = np.expand_dims(x, axis=0)
    return x

@app.route('/', methods=['GET', 'POST'])
def upload_predict():
    if request.method == 'POST':
        f = request.files['file']
        filepath = os.path.join('uploads', f.filename)
        f.save(filepath)

        img = prepare_image(filepath)
        preds = model.predict(img)
        # Assuming preds is softmax output
        class_idx = np.argmax(preds)
        diseases = ['Healthy', 'Disease A', 'Disease B']  # example
        prediction = diseases[class_idx]

        return render_template('index.html', prediction=prediction)
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
