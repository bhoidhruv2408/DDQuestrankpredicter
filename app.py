"""
DDQuest – DDCET College Predictor AI — Flask Backend
Routes:
  GET  /                → Home page
  POST /predict-rank    → Predict rank from marks
  POST /predict-college → Predict colleges from rank
  GET  /analytics       → Analytics page
  GET  /admin           → Admin panel
  POST /upload          → Upload new dataset
  POST /retrain         → Retrain model
  GET  /api/cutoff-data → Returns cutoff data as JSON (for charts)
"""

import os, pickle, json
import pandas as pd
import numpy as np
from flask import (Flask, render_template, request,
                   jsonify, redirect, url_for, flash)
from werkzeug.utils import secure_filename

# ── App setup ──────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "ddquest_secret_2024"

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR    = os.path.join(BASE_DIR, "model")
DATA_DIR     = os.path.join(BASE_DIR, "dataset")
UPLOAD_DIR   = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

CURRENT_YEAR = 2024

# ── Load model & encoder ───────────────────────────────────────────────────
def load_model():
    with open(os.path.join(MODEL_DIR, "rank_model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
        le = pickle.load(f)
    return model, le

rank_model, label_encoder = None, None  # Always initialise to None first
try:
    rank_model, label_encoder = load_model()
    MODEL_LOADED = True
except Exception as e:
    MODEL_LOADED = False
    print(f"[WARN] Model not loaded: {e}")

# ── Load cutoff data ───────────────────────────────────────────────────────
def load_cutoff():
    return pd.read_csv(os.path.join(DATA_DIR, "ddcet_cutoff.csv"))

# ── Rank prediction helper ─────────────────────────────────────────────────
def predict_rank(marks: float, category: str, year: int = CURRENT_YEAR):
    """Returns (best_rank, avg_rank, worst_rank)"""
    if not MODEL_LOADED:
        # fallback linear approximation
        base = max(1, int(17000 - marks * 85))
        return max(1, base - 200), base, base + 300

    known = list(label_encoder.classes_)
    if category not in known:
        category = "OP"  # default fallback

    cat_enc = label_encoder.transform([category])[0]
    X       = pd.DataFrame([[year, marks, cat_enc]],
                           columns=["year", "marks", "category_enc"])
    avg_rank = int(rank_model.predict(X)[0])

    # Derive best/worst with small perturbations
    X_best  = pd.DataFrame([[year, marks + 1.5, cat_enc]],
                           columns=["year", "marks", "category_enc"])
    X_worst = pd.DataFrame([[year, marks - 2.0, cat_enc]],
                           columns=["year", "marks", "category_enc"])

    best_rank  = max(1, int(rank_model.predict(X_best)[0]))
    worst_rank = int(rank_model.predict(X_worst)[0])

    return min(best_rank, avg_rank), avg_rank, max(avg_rank, worst_rank)

# ── Marks→Rank conversion helper ──────────────────────────────────────────
def marks_to_rank_approx(marks: float, category: str = "OP") -> int:
    """
    Convert marks (0-200) to predicted rank using the ML model.
    The cutoff CSV closing_rank/opening_rank columns store MARKS values (0-200),
    so we convert them to estimated rank numbers for comparison with student rank.
    """
    if not MODEL_LOADED:
        return max(1, int(17000 - marks * 85))
    known = list(label_encoder.classes_)
    cat = category if category in known else "OP"
    cat_enc = label_encoder.transform([cat])[0]
    X = pd.DataFrame([[CURRENT_YEAR, marks, cat_enc]],
                     columns=["year", "marks", "category_enc"])
    return max(1, int(rank_model.predict(X)[0]))


def predict_colleges(rank: int, category: str,
                     branch: str = None, city: str = None,
                     college_type: str = None):
    """
    Returns dict with safe / target / dream college lists.

    The cutoff CSV opening_rank/closing_rank columns contain MARKS (0-200),
    not rank numbers. We convert them to estimated ranks using the ML model
    so we can compare against the student's predicted rank.

    Higher marks = lower (better) rank number.
    Eligible if student rank <= closing_rank_est (rank derived from closing marks).

    Category fallback chain: exact → OP
    """
    df = load_cutoff()
    df = df[df["year"] == CURRENT_YEAR].copy()

    # Filter by category (try exact first, then OP)
    cat_df = df[df["category"] == category]
    if cat_df.empty:
        cat_df = df[df["category"] == "OP"]

    # Optional filters
    if branch and branch.lower() != "all":
        mask = cat_df["branch"].str.contains(branch, case=False, na=False)
        if mask.any():
            cat_df = cat_df[mask]

    if city and city.lower() != "all":
        mask = cat_df["city"].str.contains(city, case=False, na=False)
        if mask.any():
            cat_df = cat_df[mask]

    if college_type and college_type.lower() != "all":
        mask = cat_df["college_type"].str.contains(college_type, case=False, na=False)
        if mask.any():
            cat_df = cat_df[mask]

    results = {"safe": [], "target": [], "dream": []}

    for _, row in cat_df.iterrows():
        # closing_rank & opening_rank here are MARKS (0-200)
        closing_marks = float(row["closing_rank"])
        opening_marks = float(row["opening_rank"])

        # Convert marks → estimated rank using model
        closing_rank_est = marks_to_rank_approx(closing_marks, row["category"])
        opening_rank_est = marks_to_rank_approx(opening_marks, row["category"])

        # Guard against zero division
        if closing_rank_est <= 0:
            continue

        # Higher rank number = worse. Student eligible if rank <= closing_rank_est.
        # Safe:   rank is comfortably better (lower number) than closing
        # Target: rank is near closing ±15%
        # Dream:  rank is slightly worse than closing (up to 35% higher number)
        if rank <= int(closing_rank_est * 0.80):
            chance  = min(98, int(90 + (closing_rank_est - rank) / closing_rank_est * 10))
            bucket  = "safe"
        elif rank <= int(closing_rank_est * 1.15):
            gap     = abs(closing_rank_est - rank)
            chance  = max(38, int(72 - gap / closing_rank_est * 50))
            bucket  = "target"
        elif rank <= int(closing_rank_est * 1.40):
            chance  = max(12, int(38 - (rank - closing_rank_est) / closing_rank_est * 40))
            bucket  = "dream"
        else:
            continue

        results[bucket].append({
            "college_name"  : row["college_name"],
            "branch"        : row["branch"],
            "city"          : row["city"],
            "college_type"  : row["college_type"],
            "opening_rank"  : int(opening_rank_est),
            "closing_rank"  : int(closing_rank_est),
            "closing_marks" : round(closing_marks, 1),
            "chance"        : chance,
            "category"      : row["category"]
        })

    # Sort each bucket by closing_rank ascending (lower rank = easier to get in)
    for k in results:
        results[k].sort(key=lambda x: x["closing_rank"])
        results[k] = results[k][:15]   # cap at 15 per bucket

    return results

# ════════════════════════════════════════════════════════════════════════════
# ROUTES
# ════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict-rank", methods=["POST"])
def predict_rank_route():
    """Accept form data, return prediction page"""
    try:
        marks    = float(request.form.get("marks", 0))
        category = request.form.get("category", "OP").upper().strip()
        branch   = request.form.get("branch", "all")
        city     = request.form.get("city", "all")
        col_type = request.form.get("college_type", "all")

        # Validate marks range
        if not (0 <= marks <= 200):
            flash("Marks must be between 0 and 200.", "error")
            return redirect(url_for("index"))

        best, avg, worst = predict_rank(marks, category)

        colleges = predict_colleges(avg, category, branch, city, col_type)

        total_colleges = (len(colleges["safe"]) +
                          len(colleges["target"]) +
                          len(colleges["dream"]))

        return render_template(
            "result.html",
            marks       = marks,
            category    = category,
            branch      = branch,
            city        = city,
            col_type    = col_type,
            best_rank   = best,
            avg_rank    = avg,
            worst_rank  = worst,
            colleges    = colleges,
            total       = total_colleges
        )
    except ValueError:
        flash("Invalid marks value. Please enter a valid number.", "error")
        return redirect(url_for("index"))
    except Exception as e:
        flash(f"Prediction error: {str(e)}", "error")
        return redirect(url_for("index"))


@app.route("/predict-college", methods=["POST"])
def predict_college_route():
    """Accept JSON, return college list as JSON (for AJAX use)"""
    data = request.get_json() or {}
    try:
        rank = int(data.get("rank", 1000))
    except (ValueError, TypeError):
        rank = 1000
    category = str(data.get("category", "OP")).upper().strip()
    branch   = data.get("branch", "all")
    city     = data.get("city", "all")
    col_type = data.get("college_type", "all")

    try:
        colleges = predict_colleges(rank, category, branch, city, col_type)
        return jsonify({"status": "ok", "colleges": colleges})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/analytics")
def analytics():
    try:
        df = pd.read_csv(os.path.join(DATA_DIR, "marks_vs_rank.csv"))
        cutoff_df = load_cutoff()

        # Marks vs rank scatter for chart (sample up to 120 OP points per year)
        scatter_data = {}
        for yr in df["year"].unique():
            sub = df[(df["year"] == yr) & (df["category"] == "OP")]
            n   = min(120, len(sub))
            if n > 0:
                sample = sub.sample(n, random_state=1)
                scatter_data[int(yr)] = sample[["marks", "rank"]].values.tolist()

        # Category distribution
        cat_counts = df[df["year"] == CURRENT_YEAR]["category"].value_counts().to_dict()

        # Top branches by number of seats (cutoff entries)
        branch_counts = (cutoff_df[cutoff_df["year"] == CURRENT_YEAR]["branch"]
                         .value_counts().head(10).to_dict())

        # Gov vs Private
        type_counts = (cutoff_df[cutoff_df["year"] == CURRENT_YEAR]["college_type"]
                       .value_counts().to_dict())

        # City distribution
        city_counts = (cutoff_df[cutoff_df["year"] == CURRENT_YEAR]["city"]
                       .value_counts().head(8).to_dict())

        return render_template(
            "analytics.html",
            scatter_data  = json.dumps(scatter_data),
            cat_counts    = json.dumps(cat_counts),
            branch_counts = json.dumps(branch_counts),
            type_counts   = json.dumps(type_counts),
            city_counts   = json.dumps(city_counts)
        )
    except Exception as e:
        flash(f"Analytics error: {str(e)}", "error")
        return redirect(url_for("index"))


@app.route("/admin")
def admin():
    try:
        df      = pd.read_csv(os.path.join(DATA_DIR, "marks_vs_rank.csv"))
        cutoff  = load_cutoff()
        stats = {
            "rank_rows"    : len(df),
            "cutoff_rows"  : len(cutoff),
            "years"        : sorted(df["year"].unique().tolist(), reverse=True),
            "categories"   : sorted(df["category"].unique().tolist()),
            "colleges"     : cutoff["college_name"].nunique(),
            "model_loaded" : MODEL_LOADED
        }
    except Exception as e:
        flash(f"Admin load error: {str(e)}", "error")
        stats = {
            "rank_rows": 0, "cutoff_rows": 0, "years": [],
            "categories": [], "colleges": 0, "model_loaded": MODEL_LOADED
        }
    return render_template("admin.html", stats=stats)


@app.route("/upload", methods=["POST"])
def upload():
    file_type = request.form.get("file_type", "rank")
    f = request.files.get("file")
    if not f or f.filename == "":
        flash("No file selected.", "error")
        return redirect(url_for("admin"))

    fname = secure_filename(f.filename)
    if not fname.lower().endswith(".csv"):
        flash("Only CSV files are accepted.", "error")
        return redirect(url_for("admin"))

    dest      = ("marks_vs_rank.csv" if file_type == "rank" else "ddcet_cutoff.csv")
    save_path = os.path.join(DATA_DIR, dest)

    try:
        f.save(save_path)
        # Validate the uploaded CSV has required columns
        test_df  = pd.read_csv(save_path, nrows=2)
        required = (["year", "marks", "category", "rank"]
                    if file_type == "rank"
                    else ["year", "college_name", "branch", "category",
                          "opening_rank", "closing_rank", "city", "college_type"])
        missing = [c for c in required if c not in test_df.columns]
        if missing:
            flash(f"❌ Missing required columns: {', '.join(missing)}", "error")
            return redirect(url_for("admin"))
        flash(f"✅ {dest} updated successfully!", "success")
    except Exception as e:
        flash(f"❌ Upload failed: {e}", "error")

    return redirect(url_for("admin"))


@app.route("/retrain", methods=["POST"])
def retrain():
    import subprocess
    try:
        result = subprocess.run(
            ["python", os.path.join(BASE_DIR, "train_models.py")],
            capture_output=True, text=True, timeout=120
        )
        if result.returncode != 0:
            flash(f"❌ Training script error:\n{result.stderr}", "error")
            return redirect(url_for("admin"))

        global rank_model, label_encoder, MODEL_LOADED
        rank_model, label_encoder = load_model()
        MODEL_LOADED = True
        flash("✅ Model retrained successfully!\n" + result.stdout, "success")
    except subprocess.TimeoutExpired:
        flash("❌ Retraining timed out (>120s). Try with a smaller dataset.", "error")
    except Exception as e:
        flash(f"❌ Retraining failed: {e}", "error")
    return redirect(url_for("admin"))


@app.route("/api/cutoff-data")
def api_cutoff():
    try:
        cutoff = load_cutoff()
        return jsonify(cutoff.to_dict(orient="records"))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Run ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
