# utils.py
import os
import numpy as np
from PIL import Image
import cv2
import tensorflow as tf

# Image size — must match your training
IMG_H = 250
IMG_W = 250

# -----------------------------
# Model wrapper / loader
# -----------------------------
class ModelWrapper:
    def __init__(self, kind, model):
        self.kind = kind  # 'keras' or 'tflite'
        self.model = model

def load_model(path):
    """
    Load either a Keras model (.h5 or .keras) or a TFLite model (.tflite).
    Returns ModelWrapper(kind, model_or_interpreter_tuple).
    """
    path = str(path)
    if path.endswith(".tflite"):
        interpreter = tf.lite.Interpreter(model_path=path)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        return ModelWrapper("tflite", (interpreter, input_details, output_details))

    # default: load as Keras model
    model = tf.keras.models.load_model(path)
    return ModelWrapper("keras", model)


# -----------------------------
# Preprocessing & single-image prediction
# -----------------------------
def preprocess_image(path):
    """Load image from path, convert to RGB, resize and normalize to [0,1]."""
    img = Image.open(path).convert("RGB").resize((IMG_W, IMG_H))
    arr = np.array(img).astype("float32") / 255.0
    return arr

def predict_image(model_wrapper, image_path):
    """Predict label and score for an image file path."""
    arr = preprocess_image(image_path)
    return _predict_from_array(model_wrapper, arr)


# -----------------------------
# Prediction helper for arrays
# -----------------------------
def _predict_from_array(model_wrapper, arr):
    """
    Input: arr shape (H,W,3), float32 in [0,1]
    Returns (label, score) where label is 'Accident' or 'Non Accident' and
    score is confidence for that label (0..1).
    """
    x = np.expand_dims(arr, 0)

    # Keras model
    if model_wrapper.kind == "keras":
        preds = model_wrapper.model.predict(x)
    else:
        # TFLite interpreter
        interpreter, input_details, output_details = model_wrapper.model
        # ensure tensor shapes match
        try:
            interpreter.resize_tensor_input(input_details[0]['index'], x.shape)
            interpreter.allocate_tensors()
        except Exception:
            # some tflite interpreters don't support resize; assume already ok
            pass
        interpreter.set_tensor(input_details[0]['index'], x)
        interpreter.invoke()
        preds = interpreter.get_tensor(output_details[0]['index'])

    # Interpret outputs
    preds = np.array(preds)
    # Case: binary single-output (sigmoid) -> shape (1,1)
    if preds.ndim == 2 and preds.shape[-1] == 1:
        prob = float(preds[0][0])
        if prob >= 0.53:
            return "Accident", prob
        else:
            return "Non Accident", 1.0 - prob

    # Case: softmax two-class -> shape (1,2)
    if preds.ndim >= 2 and preds.shape[-1] == 2:
        idx = int(np.argmax(preds[0]))
        score = float(preds[0][idx])
        return ("Accident", score) if idx == 1 else ("Non Accident", score)

    # Fallback: try to interpret first element
    try:
        val = float(preds.flatten()[0])
        return ("Accident", val) if val >= 0.53 else ("Non Accident", 1.0 - val)
    except Exception:
        # Unknown shape — return Non Accident with low confidence
        return "Non Accident", 0.0


# -----------------------------
# Video-frame sampling + prediction
# -----------------------------
def predict_video_frames(model_wrapper, video_path, sample_n=30, debug=False, save_debug_dir=None, threshold_accident=0.6):
    """
    Sample up to `sample_n` frames evenly across the video, predict each frame.
    Returns: (final_label, confidence_score, frames_checked, frame_preds_list)
      - frame_preds_list: list of tuples (frame_index_in_video, label, score)
      - threshold_accident: per-frame score threshold to trigger 'Accident'
    If debug=True and save_debug_dir provided, sampled frames annotated with prediction are saved there.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return "VideoOpenError", 0.0, 0, []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    # If video metadata missing, fall back to sequential reading of up to sample_n frames
    if total_frames <= 0:
        sampled_indices = list(range(sample_n))
    else:
        sample_n = min(sample_n, max(1, total_frames))
        sampled_indices = np.linspace(0, max(0, total_frames - 1), num=sample_n, dtype=int).tolist()

    frame_preds = []
    for frame_idx in sampled_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        success, frame = cap.read()
        if not success or frame is None:
            continue
        # BGR -> RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb).resize((IMG_W, IMG_H))
        arr = np.array(pil_img).astype("float32") / 255.0

        label, score = _predict_from_array(model_wrapper, arr)
        frame_preds.append((int(frame_idx), label, float(score)))

        # debug saving per-frame
        if debug and save_debug_dir:
            os.makedirs(save_debug_dir, exist_ok=True)
            # annotate original frame (BGR)
            annotated = frame.copy()
            text = f"{label} {score:.2f}"
            cv2.putText(annotated, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
            fn = os.path.join(save_debug_dir, f"frame_{frame_idx}_{label}_{int(score*100)}.jpg")
            cv2.imwrite(fn, annotated)

    cap.release()

    if len(frame_preds) == 0:
        return "NoFrames", 0.0, 0, []

    # If any frame predicted Accident with strong confidence -> Accident
    accident_scores = [s for (_, l, s) in frame_preds if l == "Accident"]
    if accident_scores and max(accident_scores) >= threshold_accident:
        return "Accident", float(max(accident_scores)), len(frame_preds), frame_preds

    # Otherwise majority vote
    labels = [l for (_, l, _) in frame_preds]
    majority = max(set(labels), key=labels.count)
    avg_score = float(np.mean([s for (_, l, s) in frame_preds if l == majority]))
    return majority, avg_score, len(frame_preds), frame_preds
