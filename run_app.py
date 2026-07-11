"""
run_app.py — Starts the Flask development server.

Run from project root:
    python3 run_app.py

Then open in browser:
    http://localhost:5000/dashboard
    http://localhost:5000/health
    http://localhost:5000/zones
"""

from app import create_app

app = create_app()

if __name__ == "__main__":
    print("\n" + "="*50)
    print("  NYC TAXI DEMAND FORECASTING — FLASK APP")
    print("="*50)
    print("\n  Endpoints:")
    print("  GET  http://localhost:5000/health")
    print("  GET  http://localhost:5000/dashboard")
    print("  GET  http://localhost:5000/zones")
    print("  POST http://localhost:5000/predict")
    print("  GET  http://localhost:5000/api/top-zones")
    print("\n" + "="*50 + "\n")

    app.run(debug=True, port=5000)