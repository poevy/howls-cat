import os
from flask import Flask, request, render_template, jsonify
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from werkzeug.utils import secure_filename
from inference import run_inference

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = '/tmp/uploads'
app.config['MAX_CONTENT_LENGTH'] = 1 * 1024 * 1024 

limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=["5 per minute", "50 per day"],
    storage_uri="memory://"
)

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def read_flag():
    with open("/app/flag.txt", "r", encoding="utf-8") as f:
        return f.read().strip()

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/submit', methods=['POST'])
@limiter.limit("5 per minute")
def submit():
    if 'image' not in request.files:
        return jsonify({"error": "Kuro requires an image."}), 400
        
    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "No image was selected."}), 400
        
    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            result = run_inference(filepath)
            os.remove(filepath)
            
            flag = read_flag() if result["granted"] else None
            
            return jsonify({
                "granted": result["granted"],
                "flag": flag,
                "stats": result
            }), 200 if result["granted"] else 403
                
        except Exception as e:
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({"error": f"The castle servers experienced a disruption: {str(e)}"}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)