from flask import Flask, request, jsonify
import requests
from werkzeug.datastructures import FileStorage

app = Flask(__name__)

# Map logical model names to service URLs (docker-compose service names)
MODEL_SERVICES = {
    "profanity": "http://model_profanity:5001/predict",
    "jump": "http://model_jump:5002/analyze-jumps/",
}


@app.route('/')
def index():
    return jsonify({
        "service": "gateway",
        "endpoints": list(MODEL_SERVICES.keys())
    })


@app.route('/api/profanity/predict', methods=['POST'])
def proxy_profanity_predict():
    """Forward JSON POST to the profanity FastAPI service."""
    target = MODEL_SERVICES['profanity']
    try:
        resp = requests.post(target, json=request.get_json(force=True), timeout=30)
        return (resp.content, resp.status_code, resp.headers.items())
    except requests.RequestException as e:
        return jsonify({"error": "failed to contact profanity service", "detail": str(e)}), 502


@app.route('/api/jump/analyze', methods=['POST'])
def proxy_jump_analyze():
    """Accept file upload and forward multipart/form-data to the jump service."""
    target = MODEL_SERVICES['jump']
    # Expecting a file field named 'file'
    if 'file' not in request.files:
        return jsonify({"error": "file field is required (name 'file')"}), 400

    file_obj: FileStorage = request.files['file']
    files = {'file': (file_obj.filename, file_obj.stream, file_obj.mimetype)}
    try:
        resp = requests.post(target, files=files, timeout=120)
        return (resp.content, resp.status_code, resp.headers.items())
    except requests.RequestException as e:
        return jsonify({"error": "failed to contact jump service", "detail": str(e)}), 502


if __name__ == '__main__':
    # run on 0.0.0.0 so it's reachable inside the compose network
    app.run(host='0.0.0.0', port=5000)
