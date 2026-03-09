from flask import Flask, render_template, request, send_file
import joblib
import pandas as pd
import sqlite3
import io
from collections import Counter
import statistics

# PDF
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import inch

app = Flask(__name__)
model = joblib.load("model.pkl")

# Load Government Emission Dataset
emission_df = pd.read_csv("government_emission_factors.csv")

# ==========================
# DATABASE SETUP
# ==========================
def init_db():
    conn = sqlite3.connect("commute_data.db")
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS submissions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            mode TEXT,
            distance REAL,
            trips INTEGER,
            travel_time REAL,
            eco_score REAL,
            gmi REAL,
            category TEXT,
            annual_emission REAL
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ==========================
# HOME
# ==========================
@app.route("/")
def home():
    return render_template("index.html")

# ==========================
# PREDICT
# ==========================
@app.route("/predict", methods=["POST"])
def predict():

    mode = request.form["mode"]
    distance = float(request.form["distance"])
    trips = int(request.form["trips"])
    travel_time = float(request.form["travel_time"])

    input_data = pd.DataFrame([{
        "Mode": mode,
        "Distance": distance,
        "Trips_per_Week": trips,
        "Travel_Time": travel_time
    }])

    eco_score = round(model.predict(input_data)[0], 2)

    factor_row = emission_df[emission_df["Mode"] == mode]

    if not factor_row.empty:
        emission_factor = float(factor_row["Emission_Factor_kg_per_km"].values[0])
        source_name = str(factor_row["Source"].values[0])
    else:
        emission_factor = 0.15
        source_name = "Default Emission Factor"

    annual_emission = round(distance * emission_factor * trips * 52, 2)

    mrt_row = emission_df[emission_df["Mode"] == "MRT_LRTOnly"]

    if not mrt_row.empty:
        mrt_factor = float(mrt_row["Emission_Factor_kg_per_km"].values[0])
    else:
        mrt_factor = 0.05

    mrt_annual = round(distance * mrt_factor * trips * 52, 2)
    reduction = round(max(0, annual_emission - mrt_annual), 2)
    trees_needed = round(annual_emission / 21, 1)

    MAX_EMISSION = 3000

    emission_score = 100 - ((annual_emission / MAX_EMISSION) * 100)
    emission_score = max(0, min(100, emission_score))

    efficiency_score = max(0, min(100, (distance / (travel_time + 1)) * 5))

    gmi = round(
        (0.5 * eco_score) +
        (0.3 * emission_score) +
        (0.2 * efficiency_score),
        2
    )

    gmi = max(0, min(100, gmi))

    if gmi >= 75:
        category = "Sustainable Commuter"
    elif gmi >= 50:
        category = "Moderate Environmental Impact"
    else:
        category = "High Carbon Impact"

    if gmi >= 75:
        recommendation = (
            "Excellent sustainability performance. "
            "Your commuting pattern strongly aligns with green mobility goals."
        )
    elif gmi >= 50:
        recommendation = (
            "Moderate environmental impact detected. "
            "Switching to MRT or public transport can significantly improve sustainability."
        )
    else:
        recommendation = (
            "High carbon impact identified. "
            "Consider adopting public transport, carpooling, or hybrid commuting."
        )

    national_avg = 1100
    diff = round(annual_emission - national_avg, 2)

    if diff > 0:
        policy_message = (
            f"You emit {diff} kg more CO₂ annually than "
            f"the national urban commuter benchmark."
        )
    else:
        policy_message = (
            f"You emit {abs(diff)} kg less CO₂ annually than "
            f"the national urban commuter benchmark."
        )

    conn = sqlite3.connect("commute_data.db")
    c = conn.cursor()
    c.execute("""
        INSERT INTO submissions 
        (mode, distance, trips, travel_time, eco_score, gmi, category, annual_emission)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (mode, distance, trips, travel_time, eco_score, gmi, category, annual_emission))
    conn.commit()
    conn.close()

    return render_template(
        "result.html",
        eco_score=eco_score,
        gmi=gmi,
        category=category,
        annual_emission=annual_emission,
        mrt_annual=mrt_annual,
        reduction=reduction,
        trees_needed=trees_needed,
        recommendation=recommendation,
        policy_message=policy_message,
        source_name=source_name,
        national_avg=national_avg
    )

# ==========================
# PDF
# ==========================
@app.route("/download_report", methods=["POST"])
def download_report():

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer)
    elements = []
    styles = getSampleStyleSheet()

    elements.append(Paragraph("Government-Aligned Sustainability Report", styles["Heading1"]))
    elements.append(Spacer(1, 0.3 * inch))

    data = [
        ["Eco Score", request.form["eco_score"]],
        ["Green Mobility Index", request.form["gmi"]],
        ["Annual CO₂ (kg)", request.form["annual_emission"]],
        ["Trees Required", request.form["trees_needed"]],
    ]

    table = Table(data)
    table.setStyle(TableStyle([
        ('GRID', (0,0), (-1,-1), 1, colors.grey)
    ]))

    elements.append(table)
    doc.build(elements)
    buffer.seek(0)

    return send_file(
        buffer,
        as_attachment=True,
        download_name="Sustainability_Report.pdf",
        mimetype="application/pdf"
    )

# ==========================
# ADMIN PAGE (UPDATED WITH ANALYTICS)
# ==========================
@app.route("/admin")
def admin():

    conn = sqlite3.connect("commute_data.db")
    conn.row_factory = sqlite3.Row
    c = conn.cursor()

    c.execute("SELECT * FROM submissions ORDER BY id DESC")
    records = c.fetchall()

    total_records = len(records)

    eco_scores = [row["eco_score"] for row in records]
    co2_values = [row["annual_emission"] for row in records]
    categories = [row["category"] for row in records]
    modes = [row["mode"] for row in records]

    avg_eco = round(statistics.mean(eco_scores), 2) if eco_scores else 0
    avg_co2 = round(statistics.mean(co2_values), 2) if co2_values else 0

    category_counts = Counter(categories)
    mode_counts = Counter(modes)

    top_category = category_counts.most_common(1)[0][0] if category_counts else "N/A"

    conn.close()

    return render_template(
        "admin.html",
        records=records,
        total_records=total_records,
        avg_eco=avg_eco,
        avg_co2=avg_co2,
        category_counts=dict(category_counts),
        mode_counts=dict(mode_counts),
        top_category=top_category
    )

if __name__ == "__main__":
    app.run(debug=True)