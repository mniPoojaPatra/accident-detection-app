# app.py
import os
from datetime import datetime
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from utils import load_model, predict_image, predict_video_frames
import smtplib
from email.message import EmailMessage

UPLOAD_FOLDER = "uploads"
ALLOWED_IMG = {'png', 'jpg', 'jpeg'}
ALLOWED_VID = {'mp4', 'avi', 'mov', 'mkv'}

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# load model (Keras .h5 / .keras or TFLite - utils will handle)
# If you saved model as .keras use that path, e.g. "model/model.keras"
MODEL_PATH = "model/model.h5"
try:
    model_wrapper = load_model(MODEL_PATH)
    print(f"Loaded model from {MODEL_PATH}")
except Exception as e:
    print(f"Failed to load model from {MODEL_PATH}: {e}")
    model_wrapper = None

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

def allowed_file(filename, allowed_set):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_set

@app.route("/predict-image", methods=["POST"])
def predict_image_route():
    if model_wrapper is None:
        return jsonify({"error": "Model not loaded"}), 500

    f = request.files.get("file")
    if not f or not allowed_file(f.filename, ALLOWED_IMG):
        return jsonify({"error": "No image or invalid format"}), 400
    fname = secure_filename(f.filename)
    full = os.path.join(app.config['UPLOAD_FOLDER'], fname)
    f.save(full)
    try:
        label, score = predict_image(model_wrapper, full)
        return jsonify({"label": label, "score": float(score)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/predict-video", methods=["POST"])
def predict_video_route():
    if model_wrapper is None:
        return jsonify({"error": "Model not loaded"}), 500

    f = request.files.get("file")
    if not f or not allowed_file(f.filename, ALLOWED_VID):
        return jsonify({"error": "No video or invalid format"}), 400
    fname = secure_filename(f.filename)
    full = os.path.join(app.config['UPLOAD_FOLDER'], fname)
    f.save(full)
    try:
        # sample_n: how many frames to sample evenly across the video
        label, score, frames_checked, frame_preds = predict_video_frames(
            model_wrapper, full, sample_n=30, debug=False, save_debug_dir=None, threshold_accident=0.6
        )
        return jsonify({
            "label": label,
            "score": float(score),
            "frames_checked": frames_checked
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/predict-video-debug", methods=["POST"])
def predict_video_debug_route():
    if model_wrapper is None:
        return jsonify({"error": "Model not loaded"}), 500

    f = request.files.get("file")
    if not f:
        return jsonify({"error": "No file"}), 400
    fname = secure_filename(f.filename)
    path = os.path.join(app.config['UPLOAD_FOLDER'], fname)
    f.save(path)
    save_dir = os.path.join("debug_frames", fname + "_" + datetime.now().strftime("%Y%m%d%H%M%S"))
    try:
        label, score, frames_checked, frame_preds = predict_video_frames(
            model_wrapper, path, sample_n=40, debug=True, save_debug_dir=save_dir, threshold_accident=0.6
        )
        return jsonify({
            "label": label,
            "score": float(score),
            "frames_checked": frames_checked,
            "debug_dir": save_dir,
            "frame_preds": frame_preds
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

def send_email_alert(to_email, subject, body, smtp_cfg):
    msg = EmailMessage()
    msg['Subject'] = subject
    msg['From'] = smtp_cfg['from_email']
    msg['To'] = to_email
    msg.set_content(body)
    with smtplib.SMTP(smtp_cfg['host'], smtp_cfg['port']) as s:
        s.starttls()
        s.login(smtp_cfg['user'], smtp_cfg['pass'])
        s.send_message(msg)

@app.route("/send-alert", methods=["POST"])
def send_alert():
    data = request.json
    if not data or 'to_email' not in data:
        return jsonify({"error": "Missing to_email in request body"}), 400

    smtp_cfg = {
    "host": "smtp.gmail.com",
    "port": 587,
    "user": "kookiexarts@gmail.com",
    "pass": "unty xxms qbgo fatk",
    "from_email": "kookiexarts@gmail.com"
}

    try:
        send_email_alert(data['to_email'],
                         data.get('subject', 'Accident Alert'),
                         data.get('body', 'Accident detected'),
                         smtp_cfg)
        return jsonify({"sent": True})
    except Exception as e:
        return jsonify({"sent": False, "error": str(e)}), 500

if __name__ == "__main__":
    # run on 0.0.0.0 if you want to access from other machines:
    app.run(debug=True, host="0.0.0.0", port=5000)
