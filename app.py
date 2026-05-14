import os
import threading

from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from rag_engine import RAGEngine, DATA_FOLDER

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB

rag = RAGEngine()
rag_status = {
    "state": "initializing",
    "message": "Starting up...",
    "chunk_count": 0
}


def _build_index():
    global rag_status
    rag_status["state"] = "initializing"
    rag_status["message"] = "Loading and indexing documents..."
    try:
        docs = rag.get_document_list()
        if not docs:
            rag_status["state"] = "empty"
            rag_status["message"] = "No documents found. Upload .txt files to get started."
            return
        rag.initialize()
        rag_status["state"] = "ready"
        rag_status["message"] = f"Ready — {len(rag.chunks)} chunks indexed"
        rag_status["chunk_count"] = len(rag.chunks)
    except Exception as e:
        rag_status["state"] = "error"
        rag_status["message"] = f"Error: {e}"


threading.Thread(target=_build_index, daemon=True).start()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/status")
def status():
    return jsonify(rag_status)


@app.route("/documents")
def documents():
    return jsonify({"documents": rag.get_document_list()})


@app.route("/ask", methods=["POST"])
def ask():
    if rag_status["state"] != "ready":
        return jsonify({"error": f"System not ready: {rag_status['message']}"}), 503

    data = request.get_json() or {}
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    try:
        result = rag.answer(question)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/upload", methods=["POST"])
def upload():
    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "No files provided."}), 400

    os.makedirs(DATA_FOLDER, exist_ok=True)
    saved = []
    for f in files:
        if f.filename.endswith((".txt", ".pdf")):
            filename = secure_filename(f.filename)
            f.save(os.path.join(DATA_FOLDER, filename))
            saved.append(filename)

    if not saved:
        return jsonify({"error": "No .txt or .pdf files found in upload."}), 400

    threading.Thread(target=_build_index, daemon=True).start()
    return jsonify({"saved": saved, "message": f"Uploaded {len(saved)} file(s). Rebuilding index..."})


if __name__ == "__main__":
    app.run(debug=False, port=5000)
