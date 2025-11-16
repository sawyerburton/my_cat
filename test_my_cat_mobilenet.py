import tensorflow as tf
from tensorflow import keras
import numpy as np

model = keras.models.load_model("best_my_cat_mobilenet.keras")
img_size = (224, 224)

# IMPORTANT: make this match what you saw printed during training
CLASS_NAMES = ["my_cat", "not_my_cat"]  # if training printed ['my_cat', 'not_my_cat']

def predict_image(path, threshold=0.5):
    img = keras.utils.load_img(path, target_size=img_size)
    x = keras.utils.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = keras.applications.mobilenet_v2.preprocess_input(x)

    pred = model.predict(x)[0][0]
    print(f"Raw sigmoid output: {pred:.4f}")

    # pred is probability of class 1 (not_my_cat) if labels are [my_cat, not_my_cat]
    if pred >= threshold:
        print(f"→ Model thinks: {CLASS_NAMES[1]} (NOT your cat)")
    else:
        print(f"→ Model thinks: {CLASS_NAMES[0]} (IS your cat)")

# change this path to your test image
predict_image("some_photo.jpg")
