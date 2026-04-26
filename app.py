import os

from flask import Flask, jsonify, render_template, request

from ie_core import extract_pipeline

app = Flask(__name__)


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/extract")
def api_extract():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()

    if not text:
        return jsonify({"error": "文本不能为空", "entities": [], "relations": [], "bio": []}), 400

    result = extract_pipeline(text)
    return jsonify(result)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
