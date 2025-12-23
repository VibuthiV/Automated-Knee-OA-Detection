from flask import Flask, request, redirect, url_for
import os
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from groq import Groq

app = Flask(__name__)

# Configure upload folder
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Allowed extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# Initialize Groq client
try:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not set")
    client = Groq(api_key=api_key)
    GROQ_ENABLED = True
except Exception as e:
    print(f"Groq initialization failed: {e}")
    GROQ_ENABLED = False

# Load the pre-trained model
model = load_model('osteoporosis_model.h5')

# Class descriptions and fallback recommendations
class_info = {
    0: {
        "description": "Healthy knee image - No signs of osteoarthritis",
        "fallback_recommendation": "Maintain a healthy weight and regular exercise to prevent osteoarthritis. Low-impact activities like swimming or cycling are excellent for knee health."
    },
    1: {
        "description": "Grade 1 (Doubtful) - Doubtful joint narrowing with possible osteophytic lipping",
        "fallback_recommendation": """1. Short-term: Over-the-counter pain relievers as needed
2. Long-term: Consider physical therapy to strengthen supporting muscles
3. Lifestyle: Weight management and low-impact exercises
4. Specialist: Annual checkups to monitor progression"""
    },
    2: {
        "description": "Grade 2 (Minimal) - Definite presence of osteophytes and possible joint space narrowing",
        "fallback_recommendation": """1. Short-term: NSAIDs for pain and inflammation
2. Long-term: Regular physical therapy and possible bracing
3. Lifestyle: Aquatic therapy and weight reduction if needed
4. Specialist: Consult if pain persists more than 2 weeks"""
    },
    3: {
        "description": "Grade 3 (Moderate) - Multiple osteophytes, definite joint space narrowing, with mild sclerosis",
        "fallback_recommendation": """1. Short-term: May require prescription medications
2. Long-term: Consider corticosteroid injections
3. Lifestyle: Use assistive devices as needed
4. Specialist: Regular orthopedic consultations recommended"""
    },
    4: {
        "description": "Grade 4 (Severe) - Large osteophytes, significant joint narrowing, and severe sclerosis",
        "fallback_recommendation": """1. Short-term: Stronger pain management needed
2. Long-term: Surgical options should be discussed
3. Lifestyle: Significant activity modifications required
4. Specialist: Immediate orthopedic consultation advised"""
    }
}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def predict_oa(image_path):
    img = image.load_img(image_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    prediction = model.predict(img_array)
    predicted_class = np.argmax(prediction, axis=1)[0]
    confidence = np.max(prediction) * 100
    return predicted_class, confidence, class_info[predicted_class]["description"]

def get_recommendation(grade):
    if not GROQ_ENABLED:
        return class_info[grade]["fallback_recommendation"]
    
    grade_names = {
        0: "healthy with no signs of osteoarthritis",
        1: "grade 1 (doubtful) osteoarthritis",
        2: "grade 2 (minimal) osteoarthritis",
        3: "grade 3 (moderate) osteoarthritis",
        4: "grade 4 (severe) osteoarthritis"
    }
    
    prompt = f"""As an orthopedic specialist, provide concise recommendations for {grade_names[grade]}:
1. Immediate pain management strategies
2. Long-term treatment options
3. Recommended lifestyle modifications
4. When to seek specialist care
5. Potential medications (if applicable)

Format with clear headings for each section."""
    
    try:
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": "You are a helpful orthopedic doctor."},
                {"role": "user", "content": prompt}
            ],
            model="mixtral-8x7b-32768",
            temperature=0.3,
            max_tokens=1024
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"API Error: {e}")
        return class_info[grade]["fallback_recommendation"]

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            class_id, confidence, description = predict_oa(filepath)
            recommendation = get_recommendation(class_id)
            
            return f"""
            <!DOCTYPE html>
            <html>
            <head>
                <title>Results</title>
                <style>
                    body {{ font-family: Arial, sans-serif; margin: 40px; }}
                    .container {{ max-width: 800px; margin: 0 auto; }}
                    .result {{ margin: 20px 0; padding: 20px; border: 1px solid #ddd; }}
                    .recommendation {{ margin: 20px 0; padding: 20px; background: #f8f9fa; }}
                    .grade0 {{ color: green; }}
                    .grade1 {{ color: orange; }}
                    .grade2 {{ color: darkorange; }}
                    .grade3 {{ color: orangered; }}
                    .grade4 {{ color: red; }}
                    img {{ max-width: 100%; height: auto; margin-bottom: 20px; }}
                    pre {{ white-space: pre-wrap; font-family: Arial; }}
                </style>
            </head>
            <body>
                <div class="container">
                    <h1>Analysis Results</h1>
                    <img src="/static/uploads/{filename}">
                    <div class="result grade{class_id}">
                        <h2>{"No Osteoarthritis Detected" if class_id == 0 else f"Grade {class_id} Osteoarthritis"}</h2>
                        <p>{description}</p>
                        <p>Confidence: {confidence:.2f}%</p>
                    </div>
                    <div class="recommendation">
                        <h3>Recommendations</h3>
                        <pre>{recommendation}</pre>
                    </div>
                    <a href="/">Analyze another X-ray</a>
                </div>
            </body>
            </html>
            """
    
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Knee OA Detection</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; }
            .container { max-width: 600px; margin: 0 auto; text-align: center; }
            input, button { padding: 10px; margin: 10px; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Knee Osteoarthritis Detection</h1>
            <p>Upload a knee X-ray for analysis and recommendations</p>
            <form method="POST" enctype="multipart/form-data">
                <input type="file" name="file" accept="image/*" required><br>
                <button type="submit">Analyze X-ray</button>
            </form>
        </div>
    </body>
    </html>
    """

if __name__ == '__main__':
    app.run(debug=True)