import sys
import numpy as np
import tensorflow as tf
from pathlib import Path
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# Configurations
IMG_SIZE = 224
MODEL_PATH = "best_food_model.keras" # Saved model from training
FOOD_TYPES = ['apples', 'banana', 'oranges'] # Detected food classes

def resolve_model_path(model_path):
    """
    Resolve model path relative to script location first, then current directory.
    """
    p = Path(model_path)
    if p.is_absolute():
        return p

    script_relative = Path(__file__).resolve().parent / p
    if script_relative.exists():
        return script_relative

    return Path.cwd() / p

def predict_image(img_path, model, food_types, threshold=0.5):
    """
    Predict food type and quality for a single image.
    """
    try:
        img = load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    except Exception as e:
        print(f"Error loading image: {e}")
        return None

    arr = img_to_array(img) / 255.0
    batch = np.expand_dims(arr, axis=0) # Add batch dimension

    food_probs, qual_prob = model.predict(batch, verbose=0)

    food_idx = np.argmax(food_probs[0])
    food_name = food_types[food_idx]
    food_conf = float(food_probs[0][food_idx])

    quality_score = float(qual_prob[0][0])
    quality_label = "Fresh" if quality_score >= threshold else "Rotten"

    return {
        "food_type"    : food_name,
        "food_conf"    : f"{food_conf*100:.1f}%",
        "quality"      : quality_label,
        "quality_conf" : f"{quality_score*100:.1f}% fresh"
    }

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_image>")
        sys.exit(1)

    image_path = sys.argv[1]

    model_file = resolve_model_path(MODEL_PATH)
    print(f"Loading model from '{model_file}' ...")
    if not model_file.exists():
        print(f"Model file not found at: {model_file}")
        sys.exit(1)

    try:
        # For prediction, loading without compile avoids optimizer/metric
        # deserialization issues across TensorFlow/Keras versions.
        model = tf.keras.models.load_model(model_file, compile=False)
    except Exception as e:
        print(f"Failed to load model from '{model_file}'.")
        print(f"Error type: {type(e).__name__}")
        print(f"Error details: {e}")
        sys.exit(1)

    print(f"Predicting for image: {image_path}\n" + "-"*30)
    result = predict_image(image_path, model, FOOD_TYPES)
    
    if result:
        for k, v in result.items():
            print(f"{k:15s}: {v}")
