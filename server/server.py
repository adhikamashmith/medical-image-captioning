import os
from tempfile import NamedTemporaryFile
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # Disable GPU

# Dl imports
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image


# llm1 imports 
import json
from keras.models import Model, load_model # type: ignore
from keras.preprocessing.sequence import pad_sequences # type: ignore
from keras.preprocessing.image import img_to_array # type: ignore
from keras.applications.inception_v3 import InceptionV3, preprocess_input  # type: ignore


#llm2 imports
from flask import Flask, request, jsonify# type: ignore
from werkzeug.utils import secure_filename # type: ignore
import os
from tensorflow.keras.preprocessing import image as keras_image # type: ignore
from tensorflow.keras.applications.densenet import preprocess_input # type: ignore
from tensorflow.keras.applications import DenseNet121 # type: ignore
from tensorflow.keras.models import Model # type: ignore
import pandas as pd # type: ignore


app = Flask(__name__)
CORS(app)

# Deep Learning
print("hello first")
loaded_model = tf.keras.models.load_model(r'C:\Users\ASHMITH\Desktop\chest-x ray\Medical-Report-Generator\server\accumodelpp84.h5')

def preprocess_image(image_path):
    original_img = tf.keras.preprocessing.image.load_img(image_path)
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=(224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)
    return original_img, img_array

# Define predict_image function
def predict_image(image_path, model):
    original_img, img_array = preprocess_image(image_path)
    predicted_probs = model.predict(img_array)
    predicted_label = "Pneumothorax" if predicted_probs[0][0] > 0.5 else "No Pneumothorax"
    return predicted_label, predicted_probs


# Define a route to handle image uploads and predictions
@app.route("/predictdl", methods=["POST"])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})
    
    # Save to a temporary file
    with NamedTemporaryFile(delete=False, suffix=".png") as tmp:
        file.save(tmp.name)
        temp_path = tmp.name
    
    prediction, probabilities = predict_image(temp_path, loaded_model)
    
    return jsonify({
        'prediction': prediction,
        'probabilities': probabilities.tolist()
    })

#LLM

model = load_model(r'C:\Users\ASHMITH\Desktop\chest-x ray\Medical-Report-Generator\server\indianamodel.keras')


# Load necessary pre-processing objects (wordtoix, ixtoword, max_length)
with open(r'C:\Users\ASHMITH\Desktop\chest-x ray\Medical-Report-Generator\server\wordtoix.json', 'r') as f:
    ixtoword = json.load(f)

with open(r'C:\Users\ASHMITH\Desktop\chest-x ray\Medical-Report-Generator\server\wordtoix1.json', 'r') as f:
    wordtoix = json.load(f)

# ixtoword = {int(k): v for k, v in ixtoword.items()}
# wordtoix = {k: int(v) for k, v in wordtoix.items()}

max_length = 40
vocab_size = 408

base_model = InceptionV3(weights='imagenet') 
model1 = Model(base_model.input, base_model.layers[-2].output)


def preprocess_img(image): 
    # inception v3 excepts img in 299 * 299 * 3 
    image = image.convert('RGB')
    img = image.resize((299, 299))
    x = img_to_array(img) 
    # Add one more dimension 
    x = np.expand_dims(x, axis=0) 
    x = preprocess_input(x) 
    return x 

def encode(image): 
    image = preprocess_img(image) 
    vec = model1.predict(image) 
    vec = np.reshape(vec, (vec.shape[1])) 
    return vec 

ixtoword = {v: k for k, v in wordtoix.items()}

@app.route('/predictllm', methods=['POST'])
def predictllm():
    try:
        # 1️⃣ Check uploaded file
        if 'file' not in request.files:
            return jsonify({'error': 'No file part'})
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'})

        # 2️⃣ Save to temporary file
        with NamedTemporaryFile(delete=False, suffix=".png") as tmp:
            file.save(tmp.name)
            temp_path = tmp.name

        # 3️⃣ Open and process image
        img = Image.open(temp_path).convert('RGB')
        vec = encode(img)  # your image encoder function
        pic = vec.reshape(1, vec.shape[0])

        # 4️⃣ Generate caption
        start = ['startseq']
        for _ in range(max_length):
            # Convert words to sequence indices
            seq = [wordtoix[word] for word in start if word in wordtoix]
            seq = pad_sequences([seq], maxlen=max_length)
            
            # Predict next word
            yhat = model.predict([pic, seq], verbose=0)
            yhat_index = np.argmax(yhat[0])  # numeric index
            word = ixtoword.get(yhat_index, '')

            print(f"Predicted index: {yhat_index} -> word: {word}")

            if word == '' or word == 'endseq':
                break
            start.append(word)

        # Remove 'startseq' and build final caption
        final_caption = ' '.join(start[1:])
        print("Generated caption:", final_caption)

        return jsonify({'caption': final_caption})

    except Exception as e:
        return jsonify({'error': str(e)})



if __name__ == "__main__":
    app.run(debug=True )
