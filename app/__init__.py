from flask import Flask
from dotenv import load_dotenv
import os

load_dotenv()

def create_app():
    app = Flask(__name__, template_folder="templates")

    app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "nyc-taxi-secret")
    app.config["DB_NAME"]     = os.getenv("DB_NAME", "nyc_taxi_db")
    app.config["DB_USER"]     = os.getenv("DB_USER", "taxi_user")
    app.config["DB_PASSWORD"] = os.getenv("DB_PASSWORD", "")
    app.config["DB_HOST"]     = os.getenv("DB_HOST", "localhost")
    app.config["DB_PORT"]     = os.getenv("DB_PORT", "5432")

    from .routes import main
    app.register_blueprint(main)

    return app