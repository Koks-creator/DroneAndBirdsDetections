import sys
from pathlib import Path
import logging
import os
sys.path.append(str(Path(__file__).resolve().parent.parent))
from dotenv import load_dotenv
from flask import Flask

from drone_system import DroneDetection
from config import Config

load_dotenv()

def setup_logging(app: Flask) -> None:
    """Configure logging for the application"""
    log_dir = os.path.dirname(Config.WEB_APP_LOG_FILE)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
        
    file_handler = logging.FileHandler(Config.WEB_APP_LOG_FILE)
    file_handler.setLevel(Config.WEB_APP_LOG_LEVEL)
    
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - Line: %(lineno)s - %(message)s"
    )
    file_handler.setFormatter(formatter)
    
    app.logger.addHandler(file_handler)
    app.logger.setLevel(Config.WEB_APP_LOG_LEVEL)
    app.logger.propagate = False  # Prevent duplicate logs

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY")
setup_logging(app)
app.logger.info("Starting web app")
drone_detection = DroneDetection()

from webapp import routes