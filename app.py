import streamlit as st
import face_recognition
import pickle
import numpy as np
from PIL import Image, ImageEnhance, ImageDraw
import io
import os
import math
from sklearn import neighbors
from face_recognition.face_recognition_cli import image_files_in_folder
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
from tqdm import tqdm

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Face Recognition System",
    page_icon="🧠",
    layout="wide"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0a0a0f;
    color: #e8e8f0;
}

h1, h2, h3 {
    font-family: 'Syne', sans-serif;
}

.main-title {
    font-family: 'Syne', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(135deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    margin-bottom: 0.2rem;
}

.subtitle {
    text-align: center;
    color: #6b7280;
    font-size: 1rem;
    margin-bottom: 2rem;
    font-weight: 300;
    letter-spacing: 0.05em;
}

.card {
    background: #13131a;
    border: 1px solid #1f1f2e;
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}

.result-box {
    background: linear-gradient(135deg, #1a1a2e, #16213e);
    border: 1px solid #a78bfa44;
    border-radius: 12px;
    padding: 1rem 1.5rem;
    margin: 0.5rem 0;
    font-family: 'Syne', sans-serif;
}

.result-name {
    font-size: 1.4rem;
    font-weight: 700;
    color: #a78bfa;
}

.result-unknown {
    color: #f87171;
}

.step-badge {
    display: inline-block;
    background: linear-gradient(135deg, #a78bfa, #60a5fa);
    color: white;
    border-radius: 50%;
    width: 28px;
    height: 28px;
    text-align: center;
    line-height: 28px;
    font-weight: 700;
    font-size: 0.85rem;
    margin-right: 0.5rem;
}

.stButton > button {
    background: linear-gradient(135deg, #a78bfa, #60a5fa) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.6rem 2rem !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    transition: all 0.3s ease !important;
    width: 100%;
}

.stButton > button:hover {
    opacity: 0.85 !important;
    transform: translateY(-1px) !important;
}

.stTabs [data-baseweb="tab"] {
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    color: #6b7280 !important;
}

.stTabs [aria-selected="true"] {
    color: #a78bfa !important;
}

div[data-testid="stFileUploader"] {
    background: #13131a;
    border: 2px dashed #1f1f2e;
    border-radius: 12px;
    padding: 1rem;
}

.stProgress > div > div {
    background: linear-gradient(135deg, #a78bfa, #60a5fa) !important;
}

.info-chip {
    display: inline-block;
    background: #1f1f2e;
    border-radius: 20px;
    padding: 0.2rem 0.8rem;
    font-size: 0.8rem;
    color: #9ca3af;
    margin: 0.2rem;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown('<div class="main-title">🧠 Face Recognition System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Train · Recognize · Identify — Powered by KNN + dlib</div>', unsafe_allow_html=True)
st.markdown("---")

# ─────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────
MODEL_PATH = "trained_model.clf"

def enhance_image(image_array):
    image = Image.fromarray(image_array)
    enhancer = ImageEnhance.Sharpness(image)
    image = enhancer.enhance(2.0)
    return np.array(image)

def load_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    return None

def save_model(model):
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

def train_model(uploaded_files_by_person, n_neighbors=None):
    """Train KNN model from uploaded images grouped by person name"""
    encodings_features = []
    names = []

    total = sum(len(v) for v in uploaded_files_by_person.values())
    progress = st.progress(0)
    status = st.empty()
    done = 0

    for person_name, files in uploaded_files_by_person.items():
        for file in files:
            status.markdown(f"⚙️ Processing **{person_name}** — `{file.name}`")
            image_array = np.array(Image.open(file).convert("RGB"))
            image_array = enhance_image(image_array)

            face_locations = face_recognition.face_locations(image_array, model="hog")

            if len(face_locations) != 1:
                done += 1
                progress.progress(done / total)
                continue

            encoding = face_recognition.face_encodings(image_array, face_locations)[0]
            encodings_features.append(encoding)
            names.append(person_name)

            done += 1
            progress.progress(done / total)

    status.empty()
    progress.empty()

    if len(encodings_features) == 0:
        return None, 0

    encodings_features = np.array(encodings_features)
    names = np.array(names)

    if n_neighbors is None:
        n_neighbors = max(1, int(round(math.sqrt(len(encodings_features)))))

    knn_clf = neighbors.KNeighborsClassifier(
        n_neighbors=n_neighbors,
        algorithm='ball_tree',
        weights='distance'
    )
    knn_clf.fit(encodings_features, names)
    save_model(knn_clf)

    return knn_clf, len(encodings_features)

def predict_faces(image_pil, distance_threshold=0.5):
    knn_clf = load_model()
    if knn_clf is None:
        return None, None

    image_array = np.array(image_pil.convert("RGB"))
    image_array = enhance_image(image_array)

    face_locations = face_recognition.face_locations(image_array)
    if len(face_locations) == 0:
        return [], image_pil

    face_encodings = face_recognition.face_encodings(image_array, face_locations)
    closest_distances = knn_clf.kneighbors(face_encodings, n_neighbors=1)
    are_matches = [closest_distances[0][i][0] <= distance_threshold for i in range(len(face_locations))]

    predictions = []
    for pred, loc, rec in zip(knn_clf.predict(face_encodings), face_locations, are_matches):
        name = pred if rec else "Unknown"
        predictions.append((name, loc))

    # Draw boxes on image
    draw_img = image_pil.copy().convert("RGB")
    draw = ImageDraw.Draw(draw_img)
    for name, (top, right, bottom, left) in predictions:
        color = (167, 139, 250) if name != "Unknown" else (248, 113, 113)
        draw.rectangle([(left, top), (right, bottom)], outline=color, width=3)
        draw.rectangle([(left, bottom - 25), (right, bottom)], fill=color)
        draw.text((left + 6, bottom - 22), name, fill=(255, 255, 255))

    return predictions, draw_img

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🎓  Train Model", "🔍  Recognize Faces", "ℹ️  About"])

# ══════════════════════════════════════════════
# TAB 1 — TRAIN
# ══════════════════════════════════════════════
with tab1:
    st.markdown("### <span class='step-badge'>1</span> Upload Training Images", unsafe_allow_html=True)
    st.markdown("""
    <div class="card">
    Upload <b>multiple images per person</b>. Write each person's name, then upload their photos.<br>
    <span class="info-chip">✅ min 5 images per person</span>
    <span class="info-chip">✅ JPG / PNG</span>
    <span class="info-chip">✅ clear face visible</span>
    </div>
    """, unsafe_allow_html=True)

    num_persons = st.number_input("How many persons?", min_value=1, max_value=20, value=2, step=1)

    uploaded_files_by_person = {}

    for i in range(int(num_persons)):
        col1, col2 = st.columns([1, 2])
        with col1:
            name = st.text_input(f"Person {i+1} name", key=f"name_{i}", placeholder=f"e.g. Ahmed")
        with col2:
            files = st.file_uploader(
                f"Photos for Person {i+1}",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                key=f"files_{i}"
            )
        if name and files:
            uploaded_files_by_person[name.strip()] = files
            st.markdown(f'<span class="info-chip">👤 {name} — {len(files)} photos</span>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### <span class='step-badge'>2</span> Train", unsafe_allow_html=True)

    if st.button("🚀 Start Training"):
        if len(uploaded_files_by_person) == 0:
            st.error("Please enter names and upload images first!")
        else:
            with st.spinner("Training in progress..."):
                model, total_encoded = train_model(uploaded_files_by_person)

            if model is None:
                st.error("❌ No valid faces found! Make sure images are clear and show exactly one face.")
            else:
                st.success(f"✅ Model trained successfully on **{total_encoded} face encodings** from **{len(uploaded_files_by_person)} persons**!")
                st.balloons()

    # Download model
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            st.download_button(
                label="⬇️ Download Trained Model (.clf)",
                data=f,
                file_name="trained_knn_model.clf",
                mime="application/octet-stream"
            )

# ══════════════════════════════════════════════
# TAB 2 — RECOGNIZE
# ══════════════════════════════════════════════
with tab2:
    st.markdown("### <span class='step-badge'>1</span> Load Model", unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        if os.path.exists(MODEL_PATH):
            st.success("✅ Trained model found and ready!")
        else:
            st.warning("⚠️ No model trained yet. Go to Train tab first.")

    with col_b:
        uploaded_model = st.file_uploader("Or upload a .clf model file", type=["clf"], key="model_upload")
        if uploaded_model:
            with open(MODEL_PATH, "wb") as f:
                f.write(uploaded_model.read())
            st.success("✅ Model loaded!")

    st.markdown("---")
    st.markdown("### <span class='step-badge'>2</span> Upload Test Image", unsafe_allow_html=True)

    threshold = st.slider("Recognition Sensitivity (distance threshold)", 0.3, 0.8, 0.5, 0.05,
                          help="Lower = stricter. Higher = more permissive.")

    test_image = st.file_uploader("Upload a photo to recognize", type=["jpg", "jpeg", "png"], key="test_img")

    if test_image:
        img_pil = Image.open(test_image)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Original**")
            st.image(img_pil, use_column_width=True)

        with st.spinner("Analyzing faces..."):
            predictions, result_img = predict_faces(img_pil, distance_threshold=threshold)

        with col2:
            st.markdown("**Result**")
            if result_img:
                st.image(result_img, use_column_width=True)

        if predictions is None:
            st.error("❌ No trained model found! Please train first.")
        elif len(predictions) == 0:
            st.warning("😕 No faces detected in this image.")
        else:
            st.markdown("### 🎯 Results")
            for name, location in predictions:
                css_class = "result-unknown" if name == "Unknown" else ""
                st.markdown(f"""
                <div class="result-box">
                    <span class="result-name {css_class}">
                        {"❓" if name == "Unknown" else "✅"} {name}
                    </span>
                    <br><small style="color:#6b7280">Location: top={location[0]}, right={location[1]}, bottom={location[2]}, left={location[3]}</small>
                </div>
                """, unsafe_allow_html=True)

# ══════════════════════════════════════════════
# TAB 3 — ABOUT
# ══════════════════════════════════════════════
with tab3:
    st.markdown("""
    <div class="card">
    <h3 style="font-family:'Syne',sans-serif;">How It Works</h3>
    <p>This system uses <b>K-Nearest Neighbors (KNN)</b> classifier on top of <b>dlib's 128-dimension face encodings</b>.</p>
    <br>
    <b>Pipeline:</b><br>
    1️⃣ Upload labeled training images per person<br>
    2️⃣ Each face is detected and converted to a 128-number vector<br>
    3️⃣ KNN classifier is trained on these vectors<br>
    4️⃣ For new images, faces are encoded and matched to nearest neighbor<br>
    5️⃣ If distance > threshold → marked as <b>Unknown</b>
    <br><br>
    <span class="info-chip">📦 face_recognition</span>
    <span class="info-chip">🤖 dlib</span>
    <span class="info-chip">📊 scikit-learn KNN</span>
    <span class="info-chip">🖼️ Pillow</span>
    <span class="info-chip">⚡ Streamlit</span>
    </div>
    """, unsafe_allow_html=True)
