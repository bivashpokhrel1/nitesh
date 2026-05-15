"""
GymMate - Food & Gym Equipment Detector
========================================
A Streamlit web app for real-time object detection using YOLOv8.
Detects food items (with calorie info) and gym equipment (with descriptions).
"""

import streamlit as st
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import io
from collections import Counter

# ─────────────────────────────────────────────
# Page Config  (must be first Streamlit call)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="GymMate – Food & Gym Detector",
    page_icon="🏋️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS – dark athletic theme
# ─────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@400;600;700;800&family=Barlow:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Barlow', sans-serif;
    }

    /* ── Hero title ── */
    .hero-title {
        font-family: 'Barlow Condensed', sans-serif;
        font-weight: 800;
        font-size: 3.2rem;
        letter-spacing: -1px;
        line-height: 1.05;
        background: linear-gradient(135deg, #FF6B35 0%, #FF9B35 60%, #FFD135 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0;
    }
    .hero-sub {
        font-size: 1.05rem;
        color: #888;
        margin-top: 4px;
        font-weight: 500;
    }

    /* ── Section headers ── */
    .section-label {
        font-family: 'Barlow Condensed', sans-serif;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 3px;
        text-transform: uppercase;
        color: #FF6B35;
        margin-bottom: 8px;
    }

    /* ── Metric cards ── */
    .metric-card {
        background: #1a1a1a;
        border: 1px solid #2a2a2a;
        border-radius: 12px;
        padding: 18px 20px;
        margin: 6px 0;
        transition: border-color 0.2s;
    }
    .metric-card:hover { border-color: #FF6B35; }
    .metric-label {
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: #666;
        margin-bottom: 4px;
    }
    .metric-value {
        font-family: 'Barlow Condensed', sans-serif;
        font-size: 2rem;
        font-weight: 800;
        color: #fff;
        line-height: 1;
    }
    .metric-unit { font-size: 0.85rem; color: #888; margin-left: 4px; }

    /* ── Detection cards ── */
    .det-card {
        background: #111;
        border-left: 3px solid #FF6B35;
        border-radius: 0 10px 10px 0;
        padding: 12px 16px;
        margin: 6px 0;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .det-emoji { font-size: 1.6rem; }
    .det-name {
        font-family: 'Barlow Condensed', sans-serif;
        font-size: 1.25rem;
        font-weight: 700;
        color: #fff;
        text-transform: capitalize;
    }
    .det-conf {
        font-size: 0.8rem;
        color: #FF9B35;
        font-weight: 600;
    }
    .det-meta { font-size: 0.78rem; color: #888; margin-top: 2px; }

    /* ── Confidence bar ── */
    .conf-bar-bg {
        background: #222;
        border-radius: 99px;
        height: 5px;
        margin-top: 5px;
    }

    /* ── Info box ── */
    .info-box {
        background: linear-gradient(135deg, #1a120a, #0d0d0d);
        border: 1px solid #3a2a1a;
        border-radius: 12px;
        padding: 16px 20px;
        margin-top: 8px;
        font-size: 0.88rem;
        color: #bbb;
    }
    .info-box strong { color: #FF9B35; }

    /* ── Footer ── */
    .footer {
        text-align: center;
        color: #444;
        font-size: 0.8rem;
        margin-top: 48px;
        padding-top: 20px;
        border-top: 1px solid #1e1e1e;
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: #0d0d0d;
        border-right: 1px solid #1e1e1e;
    }

    /* ── Buttons ── */
    .stButton > button {
        background: linear-gradient(135deg, #FF6B35, #FF9B35) !important;
        color: #000 !important;
        font-family: 'Barlow Condensed', sans-serif !important;
        font-weight: 700 !important;
        font-size: 1.1rem !important;
        letter-spacing: 1.5px !important;
        text-transform: uppercase !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 10px 28px !important;
        transition: opacity 0.2s !important;
    }
    .stButton > button:hover { opacity: 0.85 !important; }

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab"] {
        font-family: 'Barlow Condensed', sans-serif !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        letter-spacing: 1px !important;
    }

    /* Hide Streamlit branding */
    #MainMenu, footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# Knowledge Bases
# ─────────────────────────────────────────────

# Calorie lookup (kcal per typical serving) for COCO food-related classes
CALORIE_LOOKUP: dict[str, int] = {
    "pizza":        285,
    "burger":       354,
    "banana":       105,
    "apple":         95,
    "sandwich":     250,
    "hot dog":      290,
    "cake":         350,
    "donut":        253,
    "carrot":        41,
    "broccoli":      55,
    "orange":        62,
    "bowl":         200,  # assumed filled
    "cup":           15,
    "wine glass":    85,
    "bottle":       120,
}

# Gym / sports equipment descriptions from COCO classes
GYM_DESCRIPTIONS: dict[str, str] = {
    "sports ball":   "Versatile training tool — can be a basketball, soccer ball, or medicine ball.",
    "dumbbell":      "Free weight for isolated muscle training. Great for curls, presses, and rows.",
    "barbell":       "Compound movement staple. Used for squats, deadlifts, and bench press.",
    "tennis racket": "Racket sport equipment. Tennis burns ~400–600 kcal/hr.",
    "baseball bat":  "Batting training tool. Develops rotational power and hand-eye coordination.",
    "skateboard":    "Board sport gear. Great for balance, core strength, and cardio.",
    "surfboard":     "Water sport equipment. Full-body workout emphasising core stability.",
    "skis":          "Winter sport equipment. Excellent lower-body and core workout.",
    "snowboard":     "Snowboarding engages legs, core, and balance — ~450 kcal/hr.",
    "bicycle":       "Cardio machine / transport. Low-impact, excellent for endurance.",
    "frisbee":       "Disc sport — improves agility, throwing mechanics, and teamwork.",
}

# Emoji map (falls back to 🔍)
EMOJI_MAP: dict[str, str] = {
    "pizza": "🍕", "burger": "🍔", "banana": "🍌", "apple": "🍎",
    "sandwich": "🥪", "hot dog": "🌭", "cake": "🎂", "donut": "🍩",
    "carrot": "🥕", "broccoli": "🥦", "orange": "🍊", "bottle": "🍶",
    "cup": "☕", "wine glass": "🍷",
    "sports ball": "⚽", "dumbbell": "🏋️", "barbell": "🏋️",
    "tennis racket": "🎾", "baseball bat": "⚾", "skateboard": "🛹",
    "surfboard": "🏄", "bicycle": "🚲", "frisbee": "🥏",
    "person": "🧍", "dog": "🐕", "cat": "🐈", "car": "🚗",
    "chair": "🪑", "couch": "🛋️", "laptop": "💻", "phone": "📱",
    "book": "📖", "clock": "🕐", "scissors": "✂️",
}


def get_emoji(label: str) -> str:
    return EMOJI_MAP.get(label.lower(), "🔍")


# ─────────────────────────────────────────────
# Model Loading  (cached across reruns)
# ─────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading YOLOv8 model…")
def load_model():
    """Load YOLOv8n and cache it for the session lifetime."""
    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")  # nano – fast download, good accuracy
    return model


# ─────────────────────────────────────────────
# Detection Helper
# ─────────────────────────────────────────────

def run_detection(model, image: Image.Image, conf_threshold: float):
    """
    Run YOLOv8 inference and return:
      - annotated PIL image
      - list of detection dicts  {label, confidence, bbox}
    """
    img_array = np.array(image.convert("RGB"))

    results = model.predict(
        source=img_array,
        conf=conf_threshold,
        verbose=False,
    )[0]

    detections = []
    draw = ImageDraw.Draw(image.copy().convert("RGB"))
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)

    # Colour palette (cycles if many classes)
    palette = [
        "#FF6B35", "#FF9B35", "#FFD135", "#35CFFF",
        "#35FF8D", "#FF35A0", "#A035FF", "#35FFF6",
    ]

    if results.boxes is not None:
        for idx, box in enumerate(results.boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = model.names[cls_id].lower()

            color = palette[cls_id % len(palette)]

            # Draw bounding box
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

            # Label background
            label_text = f"{label}  {conf:.0%}"
            text_bbox = draw.textbbox((x1, y1 - 22), label_text)
            draw.rectangle(
                [x1, y1 - 24, x1 + (text_bbox[2] - text_bbox[0]) + 8, y1],
                fill=color,
            )
            draw.text((x1 + 4, y1 - 22), label_text, fill="#000000")

            detections.append({"label": label, "confidence": conf,
                                "bbox": (x1, y1, x2, y2)})

        # Apply drawings to annotated image
        annotated = annotated
        # Redo drawing on a fresh copy so annotations appear
        annotated = image.convert("RGB").copy()
        draw2 = ImageDraw.Draw(annotated)
        for idx, box in enumerate(results.boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = model.names[cls_id].lower()
            color = palette[cls_id % len(palette)]
            draw2.rectangle([x1, y1, x2, y2], outline=color, width=3)
            label_text = f" {label}  {conf:.0%} "
            text_w = len(label_text) * 7
            draw2.rectangle([x1, max(0, y1 - 22), x1 + text_w, y1], fill=color)
            draw2.text((x1 + 2, max(0, y1 - 20)), label_text, fill="#000000")

    return annotated, detections


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────

with st.sidebar:
    st.markdown(
        '<p class="section-label">⚙️ Detection Settings</p>',
        unsafe_allow_html=True,
    )

    confidence_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.40,
        step=0.05,
        help="Only detections above this score are shown.",
    )

    st.markdown("---")
    st.markdown(
        '<p class="section-label">ℹ️ About</p>', unsafe_allow_html=True
    )
    st.markdown(
        """
        **GymMate** uses **YOLOv8** (Ultralytics) to detect:

        🍎 **Food items** → calorie estimates  
        🏋️ **Gym equipment** → exercise tips  
        📦 **80 COCO objects** → general detection

        Model: `yolov8n.pt` (nano, fast)
        """,
    )

    st.markdown("---")
    st.markdown(
        '<p class="section-label">📊 COCO Classes</p>', unsafe_allow_html=True
    )
    st.info(
        "YOLOv8 is trained on 80 COCO classes including people, animals, "
        "vehicles, furniture, food, and sports equipment."
    )


# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────

st.markdown(
    """
    <div style="padding: 8px 0 24px 0;">
        <div class="hero-title">🏋️ GymMate</div>
        <div class="hero-sub">AI-powered Food & Gym Equipment Detector — YOLOv8 · Real-time · Calorie-aware</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# Load model (with spinner)
# ─────────────────────────────────────────────
model = load_model()

# ─────────────────────────────────────────────
# Two-column layout
# ─────────────────────────────────────────────
col_input, col_results = st.columns([1.1, 1], gap="large")

# ── LEFT COLUMN: Input ──────────────────────
with col_input:
    st.markdown(
        '<p class="section-label">📥 Image Input</p>', unsafe_allow_html=True
    )

    input_tab, camera_tab = st.tabs(["📂  Upload File", "📷  Camera"])

    input_image: Image.Image | None = None

    with input_tab:
        uploaded = st.file_uploader(
            "Drop an image here",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            label_visibility="collapsed",
        )
        if uploaded:
            input_image = Image.open(uploaded)

    with camera_tab:
        camera_snap = st.camera_input("Take a photo", label_visibility="collapsed")
        if camera_snap:
            input_image = Image.open(camera_snap)

    # Preview
    if input_image:
        st.image(input_image, caption="Input image", use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    detect_btn = st.button(
        "🔍  Detect Objects",
        disabled=(input_image is None),
        use_container_width=True,
    )

# ── RIGHT COLUMN: Results ───────────────────
with col_results:
    st.markdown(
        '<p class="section-label">📊 Detection Results</p>',
        unsafe_allow_html=True,
    )

    if detect_btn and input_image is not None:
        # ── Run detection ──
        with st.spinner("Running YOLOv8 inference…"):
            annotated_img, detections = run_detection(
                model, input_image.copy(), confidence_threshold
            )

        # ── No detections warning ──
        if not detections:
            st.warning(
                "⚠️ No objects detected above the confidence threshold. "
                "Try lowering the slider in the sidebar or use a clearer image.",
                icon="⚠️",
            )
        else:
            # ── Annotated image ──
            st.image(annotated_img, caption="Detected objects", use_container_width=True)

            # ── Summary metrics ──
            label_counts = Counter(d["label"] for d in detections)
            total_cals = sum(
                CALORIE_LOOKUP.get(label, 0) * count
                for label, count in label_counts.items()
            )
            avg_conf = np.mean([d["confidence"] for d in detections]) * 100

            m1, m2, m3 = st.columns(3)
            with m1:
                st.markdown(
                    f"""<div class="metric-card">
                        <div class="metric-label">Objects Found</div>
                        <div class="metric-value">{len(detections)}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
            with m2:
                st.markdown(
                    f"""<div class="metric-card">
                        <div class="metric-label">Est. Calories</div>
                        <div class="metric-value">{total_cals}<span class="metric-unit">kcal</span></div>
                    </div>""",
                    unsafe_allow_html=True,
                )
            with m3:
                st.markdown(
                    f"""<div class="metric-card">
                        <div class="metric-label">Avg Confidence</div>
                        <div class="metric-value">{avg_conf:.0f}<span class="metric-unit">%</span></div>
                    </div>""",
                    unsafe_allow_html=True,
                )

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(
                '<p class="section-label">🗂️ Detected Objects</p>',
                unsafe_allow_html=True,
            )

            # ── Per-detection cards ──
            for det in sorted(detections, key=lambda x: x["confidence"], reverse=True):
                label = det["label"]
                conf  = det["confidence"]
                emoji = get_emoji(label)

                # Build metadata string
                meta_parts = []
                if label in CALORIE_LOOKUP:
                    meta_parts.append(f"🔥 ~{CALORIE_LOOKUP[label]} kcal/serving")
                if label in GYM_DESCRIPTIONS:
                    meta_parts.append(f"💪 {GYM_DESCRIPTIONS[label]}")

                meta_html = "<br>".join(meta_parts) if meta_parts else ""

                # Confidence bar width
                bar_w = int(conf * 100)

                st.markdown(
                    f"""
                    <div class="det-card">
                        <div class="det-emoji">{emoji}</div>
                        <div style="flex:1">
                            <div class="det-name">{label}</div>
                            <div class="det-conf">{conf:.1%} confidence</div>
                            <div class="conf-bar-bg">
                                <div style="width:{bar_w}%;background:linear-gradient(90deg,#FF6B35,#FFD135);
                                            height:5px;border-radius:99px;"></div>
                            </div>
                            {"<div class='det-meta'>" + meta_html + "</div>" if meta_html else ""}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # ── Object count table ──
            if len(label_counts) > 1:
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown(
                    '<p class="section-label">📋 Object Count Summary</p>',
                    unsafe_allow_html=True,
                )
                count_data = [
                    {"Object": f"{get_emoji(k)} {k.title()}", "Count": v,
                     "Calories (est.)": f"{CALORIE_LOOKUP.get(k, '—')} kcal" if k in CALORIE_LOOKUP else "—"}
                    for k, v in sorted(label_counts.items(), key=lambda x: -x[1])
                ]
                st.dataframe(count_data, use_container_width=True, hide_index=True)

            # ── Download annotated image ──
            buf = io.BytesIO()
            annotated_img.save(buf, format="PNG")
            st.download_button(
                "⬇️  Download Annotated Image",
                data=buf.getvalue(),
                file_name="gymmate_detection.png",
                mime="image/png",
                use_container_width=True,
            )

    elif not detect_btn:
        # Placeholder state
        st.markdown(
            """
            <div class="info-box" style="text-align:center; padding: 48px 24px;">
                <div style="font-size:3rem; margin-bottom:12px;">🏋️</div>
                <strong style="font-size:1.1rem; color:#fff;">Ready to detect</strong>
                <br><br>
                Upload an image or take a photo on the left,<br>
                then hit <strong>Detect Objects</strong>.
                <br><br>
                <span style="font-size:0.8rem;">
                    Supports food 🍎, gym equipment 🏋️,<br>
                    people, animals, vehicles & more (80 COCO classes)
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────
st.markdown(
    """
    <div class="footer">
        GymMate · Powered by <strong>YOLOv8</strong> (Ultralytics) &amp; <strong>Streamlit</strong> ·
        Calorie data is approximate · Not medical advice
    </div>
    """,
    unsafe_allow_html=True,
)
