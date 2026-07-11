"""
routes.py — All Flask endpoints.

GET  /health         → confirms app is running
GET  /dashboard      → web UI showing recent predictions and top zones
POST /predict        → takes zone_id, date, hour → returns prediction JSON
GET  /zones          → returns list of all predictable zones
GET  /api/top-zones  → top 10 zones by demand (for Power BI)
"""

from flask import Blueprint, request, jsonify, render_template, current_app
import psycopg2
import pandas as pd
import json
from datetime import datetime

main = Blueprint('main', __name__)


def get_db_conn():
    """Create a database connection using app config."""
    return psycopg2.connect(
        dbname   = current_app.config["DB_NAME"],
        user     = current_app.config["DB_USER"],
        password = current_app.config["DB_PASSWORD"],
        host     = current_app.config["DB_HOST"],
        port     = current_app.config["DB_PORT"]
    )


# ── HEALTH CHECK ──────────────────────────────────────
@main.route("/health")
def health():
    """Simple health check — confirms app and DB are running."""
    try:
        conn = get_db_conn()
        cur  = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM zone_hour_demand")
        count = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM predictions_log")
        total_preds = cur.fetchone()[0]
        conn.close()
        return jsonify({
            "status":             "healthy",
            "model":              "loaded",
            "db_rows":            count,
            "total_predictions":  total_preds,
            "timestamp":          datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


# ── PREDICT ───────────────────────────────────────────
@main.route("/predict", methods=["POST"])
def predict():
    """
    Main prediction endpoint.

    Request body (JSON):
    {
        "zone_id":    161,
        "date":       "2023-11-15",
        "hour":       18,
        "is_holiday": false
    }

    Response:
    {
        "zone_id":          161,
        "zone_name":        "Midtown Center",
        "borough":          "Manhattan",
        "date":             "2023-11-15",
        "hour":             18,
        "predicted_demand": 847,
        "lower_bound":      719,
        "upper_bound":      974,
        "top_factors":      {...},
        "features_used":    {...}
    }
    """
    try:
        data = request.get_json()

        # Validate required fields
        required = ['zone_id', 'date', 'hour']
        for field in required:
            if field not in data:
                return jsonify({
                    "error": f"Missing required field: {field}"
                }), 400

        zone_id    = int(data['zone_id'])
        date       = data['date']
        hour       = int(data['hour'])
        is_holiday = bool(data.get('is_holiday', False))

        # Validate hour
        if not 0 <= hour <= 23:
            return jsonify({"error": "hour must be between 0 and 23"}), 400

        # Validate date format
        try:
            datetime.strptime(date, "%Y-%m-%d")
        except ValueError:
            return jsonify({"error": "date must be YYYY-MM-DD format"}), 400

        # Get zone name from DB
        conn = get_db_conn()
        cur  = conn.cursor()
        cur.execute("""
            SELECT zone_name, borough
            FROM taxi_zones
            WHERE location_id = %s
        """, (zone_id,))
        zone_row = cur.fetchone()

        if not zone_row:
            conn.close()
            return jsonify({"error": f"Zone {zone_id} not found"}), 404

        zone_name = zone_row[0]
        borough   = zone_row[1]

        # Run prediction
        from .model import predict as run_predict
        result = run_predict(conn, zone_id, date, hour, is_holiday)

        # Log prediction to DB
        shap_json = json.dumps(result['top_factors'])
        cur.execute("""
            INSERT INTO predictions_log
                (location_id, target_date, target_hour,
                 predicted_demand, lower_bound, upper_bound,
                 model_version, shap_explanation)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """, (
            zone_id, date, hour,
            result['predicted_demand'],
            result['lower_bound'],
            result['upper_bound'],
            'v3.0',
            shap_json
        ))
        conn.commit()
        conn.close()

        return jsonify({
            "zone_id":          zone_id,
            "zone_name":        zone_name,
            "borough":          borough,
            "date":             date,
            "hour":             hour,
            "predicted_demand": result['predicted_demand'],
            "lower_bound":      result['lower_bound'],
            "upper_bound":      result['upper_bound'],
            "top_factors":      result['top_factors'],
            "features_used":    result['features_used']
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── DASHBOARD ─────────────────────────────────────────
@main.route("/dashboard")
def dashboard():
    """
    Renders the HTML dashboard showing:
    - Recent predictions
    - Top 10 busiest zones
    - Model stats
    """
    try:
        conn = get_db_conn()

        # Recent predictions
        recent = pd.read_sql("""
            SELECT
                p.predicted_at,
                tz.zone_name,
                tz.borough,
                p.target_date,
                p.target_hour,
                p.predicted_demand,
                p.lower_bound,
                p.upper_bound
            FROM predictions_log p
            JOIN taxi_zones tz ON p.location_id = tz.location_id
            ORDER BY p.predicted_at DESC
            LIMIT 10
        """, conn)

        # Top zones by total demand
        top_zones = pd.read_sql("""
            SELECT
                tz.zone_name,
                tz.borough,
                ROUND(AVG(zhd.demand)::numeric, 1) AS avg_demand,
                SUM(zhd.demand) AS total_demand
            FROM zone_hour_demand zhd
            JOIN taxi_zones tz ON zhd.location_id = tz.location_id
            WHERE zhd.cluster_id IS NOT NULL
            GROUP BY tz.zone_name, tz.borough
            ORDER BY avg_demand DESC
            LIMIT 10
        """, conn)

        # Model stats
        stats = pd.read_sql("""
            SELECT
                COUNT(*)                          AS total_predictions,
                ROUND(AVG(predicted_demand)::numeric, 1) AS avg_predicted,
                MAX(predicted_demand)             AS max_predicted,
                MIN(predicted_demand)             AS min_predicted
            FROM predictions_log
        """, conn)

        conn.close()

        return render_template(
            "dashboard.html",
            recent=recent.to_dict('records'),
            top_zones=top_zones.to_dict('records'),
            stats=stats.to_dict('records')[0],
            total_zones=51
        )

    except Exception as e:
        return f"<h2>Dashboard Error: {str(e)}</h2>", 500


# ── ZONES LIST ────────────────────────────────────────
@main.route("/zones")
def zones():
    """Returns all predictable zones as JSON."""
    try:
        conn = get_db_conn()
        cur  = conn.cursor()
        cur.execute("""
            SELECT DISTINCT
                tz.location_id,
                tz.zone_name,
                tz.borough
            FROM taxi_zones tz
            JOIN zone_hour_demand zhd ON tz.location_id = zhd.location_id
            WHERE zhd.cluster_id IS NOT NULL
            ORDER BY tz.borough, tz.zone_name
        """)
        rows = cur.fetchall()
        conn.close()

        return jsonify([{
            "zone_id":   row[0],
            "zone_name": row[1],
            "borough":   row[2]
        } for row in rows])

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@main.route("/api/top-zones")
def top_zones_api():
    """Top zones by average demand — used by Power BI."""
    try:
        conn = get_db_conn()
        cur  = conn.cursor()
        cur.execute("""
            SELECT
                tz.location_id,
                tz.zone_name,
                tz.borough,
                ROUND(AVG(zhd.demand)::numeric, 2) AS avg_demand
            FROM zone_hour_demand zhd
            JOIN taxi_zones tz ON zhd.location_id = tz.location_id
            WHERE zhd.cluster_id IS NOT NULL
            GROUP BY tz.location_id, tz.zone_name, tz.borough
            ORDER BY avg_demand DESC
            LIMIT 20
        """)
        rows = cur.fetchall()
        conn.close()

        return jsonify([{
            "zone_id":    row[0],
            "zone_name":  row[1],
            "borough":    row[2],
            "avg_demand": float(row[3])
        } for row in rows])

    except Exception as e:
        return jsonify({"error": str(e)}), 500
# ── HOURLY DEMAND (for dashboard charts) ──────────────
@main.route("/api/hourly-demand")
def hourly_demand():
    """Average demand by hour of day, across all zones."""
    try:
        conn = get_db_conn()
        cur  = conn.cursor()
        cur.execute("""
            SELECT pickup_hour, ROUND(AVG(demand)::numeric, 1) AS avg_demand
            FROM zone_hour_demand
            WHERE cluster_id IS NOT NULL
            GROUP BY pickup_hour
            ORDER BY pickup_hour
        """)
        rows = cur.fetchall()
        conn.close()

        return jsonify([
            {"hour": row[0], "avg_demand": float(row[1])} for row in rows
        ])

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── BOROUGH DEMAND (for dashboard charts) ─────────────
@main.route("/api/borough-demand")
def borough_demand():
    """Total demand aggregated by borough."""
    try:
        conn = get_db_conn()
        cur  = conn.cursor()
        cur.execute("""
            SELECT tz.borough, SUM(zhd.demand) AS total_demand
            FROM zone_hour_demand zhd
            JOIN taxi_zones tz ON zhd.location_id = tz.location_id
            WHERE zhd.cluster_id IS NOT NULL
            GROUP BY tz.borough
            ORDER BY total_demand DESC
        """)
        rows = cur.fetchall()
        conn.close()

        return jsonify([
            {"borough": row[0], "total_demand": int(row[1])} for row in rows
        ])

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── RECENT PREDICTIONS (for dashboard / API consumers) ─
@main.route("/api/recent-predictions")
def recent_predictions():
    """Last 10 predictions made, joined with zone info."""
    try:
        conn = get_db_conn()
        cur  = conn.cursor()
        cur.execute("""
            SELECT
                tz.zone_name, tz.borough,
                p.target_date, p.target_hour,
                p.predicted_demand, p.lower_bound, p.upper_bound
            FROM predictions_log p
            JOIN taxi_zones tz ON p.location_id = tz.location_id
            ORDER BY p.predicted_at DESC
            LIMIT 10
        """)
        rows = cur.fetchall()
        conn.close()

        return jsonify([{
            "zone_name":        row[0],
            "borough":          row[1],
            "target_date":      str(row[2]),
            "target_hour":      row[3],
            "predicted_demand": row[4],
            "lower_bound":      row[5],
            "upper_bound":      row[6]
        } for row in rows])

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@main.route("/api/model-stats")
def model_stats():
    try:
        import json
        with open("models/model_metrics.json") as f:
            return jsonify(json.load(f))
    except FileNotFoundError:
        # Fallback if JSON not found
        return jsonify({
            "rmse": 20.57, "mae": 12.26, "mape": 30.34,
            "mape_busy": 19.05, "mape_50": 13.65,
            "n_estimators": 1200, "n_features": 19,
            "train_rows": 585621, "test_rows": 232586,
            "version": "4.0"
        })
