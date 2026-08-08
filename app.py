import os
import sys
from flask import Flask, request, jsonify, render_template

from src.pipeline.predict_pipeline import PredictionPipeline
from src.logging.logger import logging

app = Flask(__name__)

# Global prediction pipeline
predict_pipeline = None

def get_pipeline():
    global predict_pipeline
    if predict_pipeline is None:
        try:
            logging.info("Initializing prediction pipeline for Flask web application")
            predict_pipeline = PredictionPipeline()
        except Exception as e:
            logging.error(f"Could not load prediction pipeline: {e}")
    return predict_pipeline

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        pipeline = get_pipeline()
        if pipeline is None:
            return jsonify({
                "error": "Model files (model.pth or preprocessor.pkl) are not found in models/ directory. Please run the training pipeline first to save the model."
            }), 500

        data = request.get_json()
        if not data or 'url' not in data:
            return jsonify({"error": "Invalid request parameters. Expected JSON payload with 'url' key."}), 400

        url = data['url'].strip()
        if not url:
            return jsonify({"error": "URL string cannot be empty."}), 400

        # Execute prediction
        results = pipeline.predict([url])
        return jsonify(results[0])

    except Exception as e:
        logging.error(f"Exception during web prediction endpoint call: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # Start Flask dev server
    app.run(host='0.0.0.0', port=5000, debug=True)
