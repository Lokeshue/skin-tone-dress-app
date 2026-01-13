import streamlit as st
import numpy as np
from PIL import Image
import cv2
from sklearn.cluster import KMeans

st.set_page_config(page_title="Skin Tone Dress Matcher", layout="centered")

# --- Helpers ---
def pil_to_bgr(pil_img):
    img = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

def bgr_to_hex(bgr):
    b, g, r = [int(x) for x in bgr]
    return f"#{r:02x}{g:02x}{b:02x}"

def lab_delta_e(lab1, lab2):
    # simple Euclidean in LAB (ok for v1)
    return float(np.linalg.norm(lab1 - lab2))

def detect_face_roi(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = face_cascade.detectMultiScale(gray, 1.2, 5)

    if len(faces) == 0:
        return None

    # take largest face
    x, y, w, h = max(faces, key=lambda f: f[2]*f[3])

    # cheek/center ROI (avoid hair/eyes/lips)
    x1 = x + int(0.30 * w)
    x2 = x + int(0.70 * w)
    y1 = y + int(0.45 * h)
    y2 = y + int(0.75 * h)

    roi = bgr[y1:y2, x1:x2]
    return roi if roi.size else None

def median_skin_color(bgr_roi):
    lab = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2LAB)
    pixels = lab.reshape(-1, 3)
    med = np.median(pixels, axis=0)
    return med  # LAB median

def estimate_undertone(lab_skin):
    # Very rough heuristic:
    # LAB: L=lightness, a=green-red, b=blue-yellow
    b = lab_skin[2]
    a = lab_skin[1]
    if b > 140 and a > 135:
        return "warm"
    if b < 135:
        return "cool"
    return "neutral"

def dominant_colors(pil_img, k=3):
    bgr = pil_to_bgr(pil_img)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pixels = rgb.reshape(-1, 3)

    # downsample for speed
    if len(pixels) > 50000:
        idx = np.random.choice(len(pixels), 50000, replace=False)
        pixels = pixels[idx]

    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = kmeans.fit_predict(pixels)
    centers = kmeans.cluster_centers_.astype(int)

    # sort by frequency
    counts = np.bincount(labels)
    order = np.argsort(counts)[::-1]
    centers = centers[order]

    # convert centers RGB -> LAB for comparisons
    centers_bgr = np.array([c[::-1] for c in centers], dtype=np.uint8)  # RGB->BGR
    lab = cv2.cvtColor(centers_bgr.reshape(-1,1,3), cv2.COLOR_BGR2LAB).reshape(-1,3)
    return centers, lab  # RGB centers, LAB centers

def recommendation_for_undertone(undertone):
    if undertone == "warm":
        return ["olive", "mustard", "cream", "warm red", "terracotta", "brown", "gold"]
    if undertone == "cool":
        return ["navy", "emerald", "purple", "burgundy", "cool pink", "gray", "silver"]
    return ["teal", "soft white", "rose", "mid blues", "charcoal"]

# --- UI ---
st.title("Skin Tone → Dress Match (2 options)")

st.write("Step 1: Upload a clear face photo (good lighting, minimal filters).")
face_file = st.file_uploader("Upload face photo", type=["png", "jpg", "jpeg"])

skin_lab = None
undertone = None

if face_file:
    face_pil = Image.open(face_file)
    st.image(face_pil, caption="Face photo", use_container_width=True)

    bgr = pil_to_bgr(face_pil)
    roi = detect_face_roi(bgr)

    if roi is None:
        st.error("No face detected. Try a clearer front-facing image with good lighting.")
    else:
        skin_lab = median_skin_color(roi)
        undertone = estimate_undertone(skin_lab)

        # show approximate skin color swatch (convert LAB -> BGR for display)
        lab_pixel = skin_lab.reshape(1,1,3).astype(np.uint8)
        skin_bgr = cv2.cvtColor(lab_pixel, cv2.COLOR_LAB2BGR).reshape(3,).astype(int)
        st.markdown(f"**Estimated undertone:** `{undertone}`")
        st.markdown(f"**Skin tone swatch:** `{bgr_to_hex(skin_bgr)}`")
        st.color_picker("Skin tone (approx)", bgr_to_hex(skin_bgr), disabled=True)

st.divider()

st.write("Step 2: Upload two dress images (Dress A and Dress B).")
dress_a = st.file_uploader("Dress A", type=["png", "jpg", "jpeg"], key="a")
dress_b = st.file_uploader("Dress B", type=["png", "jpg", "jpeg"], key="b")

if skin_lab is not None and dress_a and dress_b:
    a_pil = Image.open(dress_a)
    b_pil = Image.open(dress_b)

    st.image([a_pil, b_pil], caption=["Dress A", "Dress B"], use_container_width=True)

    a_rgb, a_lab = dominant_colors(a_pil, k=3)
    b_rgb, b_lab = dominant_colors(b_pil, k=3)

    # compute best (most suitable) dominant color by choosing moderate-high contrast:
    # score = ΔE (bigger is more contrast); but avoid extreme by soft cap
    def best_score(dress_labs):
        deltas = [lab_delta_e(skin_lab, c) for c in dress_labs]
        # prefer around 25-55; penalize very low or extremely high
        scores = []
        for d in deltas:
            if d < 15:
                s = d * 0.4
            elif d > 70:
                s = 70 - (d - 70) * 0.5
            else:
                s = d
            scores.append(s)
        return max(scores), deltas

    score_a, deltas_a = best_score(a_lab)
    score_b, deltas_b = best_score(b_lab)

    st.subheader("Dominant colors detected")
    col1, col2 = st.columns(2)

    with col1:
        st.write("Dress A")
        for c in a_rgb:
            st.color_picker("", f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}", disabled=True, key=str(c)+ "a")
        st.write("ΔE (contrast) vs skin:", [round(x, 1) for x in deltas_a])

    with col2:
        st.write("Dress B")
        for c in b_rgb:
            st.color_picker("", f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}", disabled=True, key=str(c)+ "b")
        st.write("ΔE (contrast) vs skin:", [round(x, 1) for x in deltas_b])

    st.subheader("Recommendation")
    if score_a > score_b:
        st.success("✅ Dress A is likely the better match for your skin tone (better contrast balance).")
    elif score_b > score_a:
        st.success("✅ Dress B is likely the better match for your skin tone (better contrast balance).")
    else:
        st.info("Both look similar by color contrast. Choose based on style and occasion.")

    st.caption(f"Undertone-based suggestions ({undertone}): " + ", ".join(recommendation_for_undertone(undertone)))

elif face_file and (dress_a or dress_b):
    st.info("Upload BOTH dress images to get the final recommendation.")
