import os, base64, hashlib, uuid, io
from datetime import datetime
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from flask import Flask, request, jsonify, render_template, redirect, url_for, session, send_file
from flask_sqlalchemy import SQLAlchemy
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
import tensorflow as tf
from tensorflow.keras.models import load_model

# ── paths ─────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE_DIR, "models")
US_PATH   = os.path.join(MODEL_DIR, "us_binary_best.keras")
HS_PATH   = os.path.join(MODEL_DIR, "histopathology_mobilenetv2.keras")

MODEL_ACCURACY = {"Ultrasound": 0.95, "Histopathology": 0.97}
IMG_H = IMG_W = 224

# ── app & db ──────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "bc_secret_key_2024"
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///" + os.path.join(BASE_DIR, "breast_cancer.db")
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

# ── models ────────────────────────────────────────────────────────────────────
class User(db.Model):
    id       = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(64), nullable=False)
    phone    = db.Column(db.String(20), nullable=True)
    role     = db.Column(db.String(10), default="user")
    records  = db.relationship("Record", backref="user", lazy=True, cascade="all, delete-orphan")

class Record(db.Model):
    id         = db.Column(db.Integer, primary_key=True)
    uid        = db.Column(db.String(8), default=lambda: str(uuid.uuid4())[:8])
    user_id    = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    name       = db.Column(db.String(120))
    age        = db.Column(db.String(10))
    modality   = db.Column(db.String(30))
    prediction = db.Column(db.String(20))
    prob       = db.Column(db.Float)
    accuracy   = db.Column(db.Float)
    gradcam    = db.Column(db.Text)   # base64 PNG
    shap_img   = db.Column(db.Text)   # base64 PNG
    orig_img   = db.Column(db.Text)   # base64 PNG — original uploaded image
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            "id":         self.uid,
            "name":       self.name,
            "age":        self.age,
            "modality":   self.modality,
            "prediction": self.prediction,
            "prob":       self.prob,
            "accuracy":   self.accuracy,
            "gradcam":    self.gradcam,
            "shap_img":   self.shap_img,
            "orig_img":   self.orig_img,
            "time":       self.created_at.strftime("%d/%m/%Y %H:%M")
        }

with app.app_context():
    db.create_all()
    # seed admin account if not present
    if not User.query.filter_by(username="admin").first():
        db.session.add(User(username="admin", password=hash_pw("admin123"), role="admin"))
        db.session.commit()

# ── load ML models ────────────────────────────────────────────────────────────
if os.environ.get("TESTING") != "1":
    print("Loading models...")
    US_MODEL = load_model(US_PATH, compile=False)
    HS_MODEL = load_model(HS_PATH, compile=False)
    print("Loaded ✅")
else:
    from unittest.mock import MagicMock
    import numpy as _np
    US_MODEL = MagicMock()
    US_MODEL.predict.return_value = _np.array([[0.3]])
    US_MODEL.layers = []
    US_MODEL.inputs = [MagicMock()]
    HS_MODEL = MagicMock()
    HS_MODEL.predict.return_value = _np.array([[0.3]])
    HS_MODEL.layers = []
    HS_MODEL.inputs = [MagicMock()]

# ── ML helpers ────────────────────────────────────────────────────────────────
def hash_pw(pw):
    return hashlib.sha256(pw.encode()).hexdigest()

def get_model(modality):
    if modality == "Ultrasound":     return US_MODEL
    if modality == "Histopathology": return HS_MODEL
    raise ValueError("Invalid modality")

def preprocess(file_storage):
    data = np.frombuffer(file_storage.read(), np.uint8)
    bgr  = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None: raise ValueError("Invalid image file")
    rgb  = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb  = cv2.resize(rgb, (IMG_W, IMG_H))
    x    = rgb.astype(np.float32) / 255.0
    return rgb, x[None, ...]

def forward_sigmoid(model, x_np):
    y = model.predict(tf.constant(x_np, dtype=tf.float32), verbose=0)
    return float(y[0][0])

def gradcam_heatmap(model, x_np):
    conv_layer_name = None
    conv_types = (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)

    def find_last_conv(m):
        nonlocal conv_layer_name
        for layer in m.layers:
            if isinstance(layer, conv_types): conv_layer_name = layer.name
            elif isinstance(layer, tf.keras.Model): find_last_conv(layer)
    find_last_conv(model)
    if not conv_layer_name: return np.zeros((7, 7))

    all_layers = []
    def collect(m):
        for l in m.layers:
            all_layers.append(l)
            if isinstance(l, tf.keras.Model): collect(l)
    collect(model)
    conv_layer = next(l for l in all_layers if l.name == conv_layer_name)

    x = tf.constant(x_np, dtype=tf.float32)
    try:
        grad_model = tf.keras.Model(inputs=model.inputs, outputs=[conv_layer.output, model.output])
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(x, training=False)
            score = preds[:, 0]
        grads   = tape.gradient(score, conv_out)
        pooled  = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = conv_out[0] @ pooled[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
        return heatmap.numpy()
    except Exception:
        return np.zeros((7, 7))

def overlay(rgb, heatmap, alpha=0.45):
    h  = cv2.resize(heatmap, (rgb.shape[1], rgb.shape[0]))
    h  = np.uint8(255 * h)
    cm = cv2.applyColorMap(h, cv2.COLORMAP_JET)
    cm = cv2.cvtColor(cm, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(rgb, 1 - alpha, cm, alpha, 0)

def to_b64_png(rgb):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok: raise ValueError("PNG encode failed")
    return base64.b64encode(buf.tobytes()).decode("utf-8")

def shap_explanation(model, x_np, rgb):
    """Generate pixel attribution using Integrated Gradients (SHAP-style, always works)."""
    try:
        x      = tf.constant(x_np, dtype=tf.float32)
        base   = tf.zeros_like(x)
        steps  = 30
        alphas = tf.linspace(0.0, 1.0, steps)
        grads  = []

        for a in alphas:
            inp = base + a * (x - base)
            with tf.GradientTape() as tape:
                tape.watch(inp)
                pred = model(inp, training=False)
                score = pred[:, 0]
            g = tape.gradient(score, inp)
            grads.append(g)

        grads      = tf.stack(grads, axis=0)           # (steps,1,224,224,3)
        avg_grads  = tf.reduce_mean(grads, axis=0)     # (1,224,224,3)
        int_grads  = (x - base) * avg_grads            # (1,224,224,3)
        attr       = int_grads[0].numpy()              # (224,224,3)

        # sum channels, keep sign
        attr_sum  = attr.sum(axis=-1)
        abs_max   = np.abs(attr_sum).max() + 1e-8
        attr_norm = attr_sum / abs_max

        fig, axes = plt.subplots(1, 2, figsize=(9, 4), facecolor="white")
        axes[0].imshow(rgb)
        axes[0].set_title("Original Image", fontsize=11, fontweight="bold")
        axes[0].axis("off")

        im = axes[1].imshow(attr_norm, cmap="RdBu_r", vmin=-1, vmax=1)
        axes[1].set_title("Integrated Gradients (SHAP-style)", fontsize=11, fontweight="bold")
        axes[1].axis("off")
        cbar = plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
        cbar.set_label("Attribution", fontsize=9)
        cbar.ax.tick_params(labelsize=8)

        plt.tight_layout(pad=1.5)
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")
    except Exception as e:
        print(f"SHAP/IG error: {e}")
        return None

# ── auth routes ───────────────────────────────────────────────────────────────
@app.get("/")
def index():
    if "user_id" not in session:
        return redirect(url_for("login"))
    return render_template("index.html", username=session["username"])

@app.get("/login")
def login():
    return render_template("login.html")

@app.post("/login")
def do_login():
    uname = request.form.get("username", "").strip()
    pw    = request.form.get("password", "")
    user  = User.query.filter_by(username=uname, password=hash_pw(pw)).first()
    if not user:
        return render_template("login.html", error="Invalid username or password.")
    session["user_id"]  = user.id
    session["username"] = user.username
    session["role"]     = user.role
    # role-based redirect
    if user.role == "admin":
        session["is_admin"] = True
        return redirect(url_for("admin_dashboard"))
    return redirect(url_for("index"))

@app.get("/register")
def register():
    return render_template("register.html")

@app.post("/register")
def do_register():
    uname = request.form.get("username", "").strip()
    pw    = request.form.get("password", "")
    pw2   = request.form.get("password2", "")
    phone = request.form.get("phone", "").strip()
    if not uname or not pw:
        return render_template("register.html", error="All fields are required.")
    if pw != pw2:
        return render_template("register.html", error="Passwords do not match.")
    if User.query.filter_by(username=uname).first():
        return render_template("register.html", error="Username already taken.")
    user = User(username=uname, password=hash_pw(pw), phone=phone, role="user")
    db.session.add(user)
    db.session.commit()
    session["user_id"]  = user.id
    session["username"] = user.username
    session["role"]     = "user"
    return redirect(url_for("index"))

@app.get("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

# ── dashboard route ───────────────────────────────────────────────────────────
@app.get("/dashboard")
def dashboard():
    if "user_id" not in session:
        return redirect(url_for("login"))
    uid = session["user_id"]
    records = Record.query.filter_by(user_id=uid).all()
    total      = len(records)
    malignant  = sum(1 for r in records if r.prediction == "Malignant")
    benign     = total - malignant
    us_count   = sum(1 for r in records if r.modality == "Ultrasound")
    hs_count   = sum(1 for r in records if r.modality == "Histopathology")
    recent     = sorted(records, key=lambda r: r.created_at, reverse=True)[:5]
    return render_template("dashboard.html",
        username=session["username"],
        total=total, malignant=malignant, benign=benign,
        us_count=us_count, hs_count=hs_count,
        recent=[r.to_dict() for r in recent])

# ── model performance route ───────────────────────────────────────────────────
@app.get("/performance")
def performance():
    if "user_id" not in session:
        return redirect(url_for("login"))
    return render_template("performance.html", username=session["username"])

# ── history route ─────────────────────────────────────────────────────────────
@app.get("/history")
def history_page():
    if "user_id" not in session:
        return redirect(url_for("login"))
    records = Record.query.filter_by(user_id=session["user_id"])\
                          .order_by(Record.created_at.desc()).all()
    return render_template("history.html",
                           records=[r.to_dict() for r in records],
                           username=session["username"])

@app.post("/history/clear")
def clear_history():
    if "user_id" not in session:
        return redirect(url_for("login"))
    Record.query.filter_by(user_id=session["user_id"]).delete()
    db.session.commit()
    return redirect(url_for("history_page"))

# ── patient profile route ─────────────────────────────────────────────────────
@app.get("/patient/<patient_name>")
def patient_profile(patient_name):
    if "user_id" not in session:
        return redirect(url_for("login"))
    records = Record.query.filter_by(user_id=session["user_id"], name=patient_name)\
                          .order_by(Record.created_at.desc()).all()
    if not records:
        return redirect(url_for("history_page"))
    return render_template("patient.html",
                           patient_name=patient_name,
                           records=[r.to_dict() for r in records],
                           username=session["username"])

# ── PDF report route ──────────────────────────────────────────────────────────
@app.get("/report/pdf/<uid>")
def download_pdf(uid):
    if "user_id" not in session:
        return redirect(url_for("login"))
    rec = Record.query.filter_by(uid=uid, user_id=session["user_id"]).first()
    if not rec:
        return "Record not found", 404
    r = rec.to_dict()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
          leftMargin=2*cm, rightMargin=2*cm, topMargin=2*cm, bottomMargin=2*cm)

    styles = getSampleStyleSheet()
    red    = colors.HexColor("#c0392b")
    dark   = colors.HexColor("#1a202c")
    gray   = colors.HexColor("#718096")
    green  = colors.HexColor("#276749")
    is_mal = r["prediction"] == "Malignant"
    badge_color = red if is_mal else green
    confidence  = r["prob"] if is_mal else round(100 - r["prob"], 2)

    title_style = ParagraphStyle("title", fontSize=20, textColor=colors.white,
                                  alignment=TA_CENTER, fontName="Helvetica-Bold", spaceAfter=4)
    sub_style   = ParagraphStyle("sub",   fontSize=10, textColor=colors.white,
                                  alignment=TA_CENTER, fontName="Helvetica")
    h2_style    = ParagraphStyle("h2",    fontSize=13, textColor=red,
                                  fontName="Helvetica-Bold", spaceBefore=14, spaceAfter=6)
    body_style  = ParagraphStyle("body",  fontSize=10, textColor=dark,
                                  fontName="Helvetica", leading=16)
    label_style = ParagraphStyle("lbl",   fontSize=8,  textColor=gray,
                                  fontName="Helvetica-Bold", spaceAfter=2)
    val_style   = ParagraphStyle("val",   fontSize=11, textColor=dark,
                                  fontName="Helvetica-Bold")

    story = []

    # Header banner
    header_data = [[Paragraph("🩺 Breast Cancer Detection Report", title_style)],
                   [Paragraph(f"Generated on {r['time']}", sub_style)]]
    header_tbl = Table(header_data, colWidths=[17*cm])
    header_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), red),
        ("ROUNDEDCORNERS", [8]),
        ("TOPPADDING",    (0,0), (-1,-1), 14),
        ("BOTTOMPADDING", (0,0), (-1,-1), 14),
    ]))
    story.append(header_tbl)
    story.append(Spacer(1, 0.5*cm))

    # Patient details
    story.append(Paragraph("Patient Details", h2_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#e2e8f0")))
    story.append(Spacer(1, 0.2*cm))
    pd_data = [
        [Paragraph("PATIENT NAME", label_style), Paragraph("AGE", label_style),
         Paragraph("MODALITY", label_style),     Paragraph("DATE", label_style)],
        [Paragraph(r["name"], val_style), Paragraph(f"{r['age']} years", val_style),
         Paragraph(r["modality"], val_style), Paragraph(r["time"], val_style)],
    ]
    pd_tbl = Table(pd_data, colWidths=[4.25*cm]*4)
    pd_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), colors.HexColor("#f7fafc")),
        ("ROWBACKGROUNDS", (0,0), (-1,-1), [colors.HexColor("#f7fafc")]),
        ("BOX", (0,0), (-1,-1), 0.5, colors.HexColor("#e2e8f0")),
        ("INNERGRID", (0,0), (-1,-1), 0.5, colors.HexColor("#e2e8f0")),
        ("TOPPADDING", (0,0), (-1,-1), 8),
        ("BOTTOMPADDING", (0,0), (-1,-1), 8),
        ("LEFTPADDING", (0,0), (-1,-1), 10),
        ("ROUNDEDCORNERS", [6]),
    ]))
    story.append(pd_tbl)
    story.append(Spacer(1, 0.4*cm))

    # Diagnosis
    story.append(Paragraph("Diagnosis", h2_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#e2e8f0")))
    story.append(Spacer(1, 0.2*cm))
    badge_style = ParagraphStyle("badge", fontSize=13, textColor=badge_color,
                                  fontName="Helvetica-Bold", alignment=TA_LEFT)
    story.append(Paragraph(f"● {r['prediction']}", badge_style))
    story.append(Spacer(1, 0.2*cm))
    diag_data = [
        [Paragraph("CONFIDENCE", label_style), Paragraph("MALIGNANT PROB.", label_style),
         Paragraph("MODEL ACCURACY", label_style)],
        [Paragraph(f"{confidence}%", val_style), Paragraph(f"{r['prob']}%", val_style),
         Paragraph(f"{r['accuracy']}%", val_style)],
    ]
    diag_tbl = Table(diag_data, colWidths=[5.67*cm]*3)
    diag_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), colors.HexColor("#f7fafc")),
        ("BOX", (0,0), (-1,-1), 0.5, colors.HexColor("#e2e8f0")),
        ("INNERGRID", (0,0), (-1,-1), 0.5, colors.HexColor("#e2e8f0")),
        ("TOPPADDING", (0,0), (-1,-1), 8),
        ("BOTTOMPADDING", (0,0), (-1,-1), 8),
        ("LEFTPADDING", (0,0), (-1,-1), 10),
    ]))
    story.append(diag_tbl)
    story.append(Spacer(1, 0.4*cm))

    # Interpretation
    story.append(Paragraph("Interpretation", h2_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#e2e8f0")))
    story.append(Spacer(1, 0.2*cm))
    if is_mal:
        interp = f"The model predicts <b>Malignant</b> tissue with a malignant probability of <b>{r['prob']}%</b>. This suggests the presence of cancerous cells. Immediate clinical review is strongly recommended."
    else:
        interp = f"The model predicts <b>Benign</b> tissue with a benign confidence of <b>{confidence}%</b>. No strong indicators of malignancy were detected. Routine follow-up is advised."
    story.append(Paragraph(interp, body_style))
    story.append(Spacer(1, 0.4*cm))

    # Grad-CAM
    story.append(Paragraph("Grad-CAM Heatmap Overlay", h2_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#e2e8f0")))
    story.append(Spacer(1, 0.2*cm))
    img_data = base64.b64decode(r["gradcam"])
    img_buf  = io.BytesIO(img_data)
    rl_img   = RLImage(img_buf, width=15*cm, height=10*cm)
    story.append(rl_img)
    story.append(Spacer(1, 0.4*cm))

    # Footer
    footer_style = ParagraphStyle("footer", fontSize=8, textColor=gray,
                                   alignment=TA_CENTER, fontName="Helvetica")
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#e2e8f0")))
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph("⚠ This report is generated by an AI model and must be reviewed by a qualified medical professional before any clinical decision is made.", footer_style))

    doc.build(story)
    buf.seek(0)
    return send_file(buf, mimetype="application/pdf", as_attachment=True,
                     download_name=f"report_{r['name'].replace(' ','_')}_{uid}.pdf")

# ── predict route ─────────────────────────────────────────────────────────────
@app.post("/predict")
def predict():
    if "user_id" not in session:
        return jsonify(error="Not logged in"), 401
    try:
        name     = request.form.get("name", "").strip()
        age      = request.form.get("age", "").strip()
        modality = request.form.get("modality", "").strip()

        if not name: return jsonify(error="name is required"), 400
        if modality not in ("Ultrasound", "Histopathology"):
            return jsonify(error="Invalid modality"), 400
        if "image" not in request.files:
            return jsonify(error="image is required"), 400

        model       = get_model(modality)
        rgb, x      = preprocess(request.files["image"])
        p           = forward_sigmoid(model, x)
        label       = "Malignant" if p >= 0.5 else "Benign"
        heat        = gradcam_heatmap(model, x)
        over        = overlay(rgb, heat)
        gradcam_b64 = to_b64_png(over)
        orig_b64    = to_b64_png(rgb)
        shap_b64    = shap_explanation(model, x, rgb)

        rec = Record(
            user_id    = session["user_id"],
            name       = name,
            age        = age,
            modality   = modality,
            prediction = label,
            prob       = round(p * 100, 2),
            accuracy   = round(MODEL_ACCURACY[modality] * 100, 1),
            gradcam    = gradcam_b64,
            shap_img   = shap_b64,
            orig_img   = orig_b64
        )
        db.session.add(rec)
        db.session.commit()

        return jsonify({
            "patient":               {"name": name, "age": age, "modality": modality},
            "prediction":            label,
            "malignant_probability": round(p, 6),
            "model_accuracy":        float(MODEL_ACCURACY[modality]),
            "gradcam_overlay_b64":   gradcam_b64,
            "shap_b64":              shap_b64
        })
    except Exception as e:
        return jsonify(error=str(e)), 500

# ── admin routes ──────────────────────────────────────────────────────────────
ADMIN_USER = "admin"
ADMIN_PASS = hash_pw("admin123")   # change in production

@app.get("/admin/login")
def admin_login():
    return render_template("admin_login.html")

@app.post("/admin/login")
def admin_do_login():
    if request.form.get("username") == ADMIN_USER and \
       hash_pw(request.form.get("password","")) == ADMIN_PASS:
        session["is_admin"] = True
        return redirect(url_for("admin_dashboard"))
    return render_template("admin_login.html", error="Invalid admin credentials.")

@app.get("/admin/logout")
def admin_logout():
    session.pop("is_admin", None)
    return redirect(url_for("admin_login"))

@app.get("/admin")
def admin_dashboard():
    if not session.get("is_admin") and session.get("role") != "admin":
        return redirect(url_for("login"))
    uid = session.get("user_id")
    users   = User.query.all()
    records = Record.query.order_by(Record.created_at.desc()).all()
    total   = len(records)
    mal     = sum(1 for r in records if r.prediction == "Malignant")
    us_c    = sum(1 for r in records if r.modality == "Ultrasound")
    hs_c    = sum(1 for r in records if r.modality == "Histopathology")
    return render_template("admin.html",
        users=users, records=records[:50],
        total=total, mal=mal, benign=total-mal,
        us_count=us_c, hs_count=hs_c, user_count=len(users))

@app.post("/admin/delete_user/<int:uid>")
def admin_delete_user(uid):
    if not session.get("is_admin") and session.get("role") != "admin":
        return redirect(url_for("login"))
    user = User.query.get(uid)
    if user and user.role != "admin":   # protect admin from self-delete
        db.session.delete(user)
        db.session.commit()
    return redirect(url_for("admin_dashboard"))

# ── profile route ─────────────────────────────────────────────────────────────
@app.get("/profile")
def profile():
    if "user_id" not in session:
        return redirect(url_for("login"))
    user = User.query.get(session["user_id"])
    return render_template("profile.html", user=user, username=session["username"])

@app.post("/profile")
def update_profile():
    if "user_id" not in session:
        return redirect(url_for("login"))
    user  = User.query.get(session["user_id"])
    uname = request.form.get("username", "").strip()
    phone = request.form.get("phone", "").strip()
    pw    = request.form.get("password", "")
    pw2   = request.form.get("password2", "")

    if not uname:
        return render_template("profile.html", user=user, username=session["username"], error="Username cannot be empty.")
    existing = User.query.filter_by(username=uname).first()
    if existing and existing.id != user.id:
        return render_template("profile.html", user=user, username=session["username"], error="Username already taken.")
    if pw and pw != pw2:
        return render_template("profile.html", user=user, username=session["username"], error="Passwords do not match.")

    user.username = uname
    user.phone    = phone
    if pw:
        user.password = hash_pw(pw)
    db.session.commit()
    session["username"] = uname
    return render_template("profile.html", user=user, username=uname, success="Profile updated successfully.")

# ── export history CSV ────────────────────────────────────────────────────────
@app.get("/history/export")
def export_history():
    if "user_id" not in session:
        return redirect(url_for("login"))
    import csv
    records = Record.query.filter_by(user_id=session["user_id"])\
                          .order_by(Record.created_at.desc()).all()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["#", "Patient Name", "Age", "Modality", "Prediction",
                     "Malignant Probability (%)", "Model Accuracy (%)", "Date"])
    for i, r in enumerate(records, 1):
        writer.writerow([i, r.name, r.age, r.modality, r.prediction,
                         r.prob, r.accuracy, r.created_at.strftime("%d/%m/%Y %H:%M")])
    buf.seek(0)
    return send_file(
        io.BytesIO(buf.getvalue().encode("utf-8")),
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"history_{session['username']}_{datetime.now().strftime('%Y%m%d')}.csv"
    )
@app.errorhandler(404)
def not_found(e):
    return render_template("404.html"), 404

@app.errorhandler(500)
def server_error(e):
    return render_template("404.html", code=500, message="Internal server error."), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
