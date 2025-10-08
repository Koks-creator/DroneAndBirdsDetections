from pathlib import Path
from typing import Union
import logging
import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    ROOT_PATH: str = Path(__file__).resolve().parent
    CLI_LOG_LEVEL: int = logging.INFO
    FILE_LOG_LEVEL: int = logging.INFO

    # Folders
    RAW_DATA_PATH: Union[str, os.PathLike, Path] = fr"{ROOT_PATH}/RawData"
    CLEANED_DATA_PATH: Union[str, os.PathLike, Path] = fr"{ROOT_PATH}/DataCleaned"
    TRAIN_IMAGES_FOLDER: Union[str, os.PathLike, Path] = fr"{ROOT_PATH}/train_data/images/train"
    VAL_IMAGES_FOLDER: Union[str, os.PathLike, Path] = fr"{ROOT_PATH}/train_data/images/val"
    TRAIN_LABELS_FOLDER: Union[str, os.PathLike, Path] = fr"{ROOT_PATH}/train_data/labels/train"
    VAL_LABELS_FOLDER: Union[str, os.PathLike, Path] = fr"{ROOT_PATH}/train_data/labels/val"
    TEST_DATA_FOLDER: Union[str, os.PathLike, Path] = fr"{ROOT_PATH}/TestData"
    VIDEOS_FOLDER: Union[str, os.PathLike, Path] =  fr"{ROOT_PATH}/Videos"
    MODELS_PATH: Union[str, os.PathLike, Path] = fr"{ROOT_PATH}/models"

    # Model
    CLASSES_PATH: Union[str, os.PathLike, Path] = fr"{MODELS_PATH}/classes.txt"
    MODEL_PATH: Union[str, Path] = f"{MODELS_PATH}/drones_birds_small.pt"
    DEVICE: str = "cpu"

    # Regular model params
    IOU: float = .2
    CONF_THRESH: float = .2
    AUGMENT: bool = True
    AGNOSTIC_NMS: bool = True

    # Prediction model
    PREDICTION_MODEL_PATH: Union[str, Path] = f"{MODELS_PATH}/direction_prediction_model.h5"
    SEQUENCE_LENGTH: int = 10
    PREDICT_STEPS: int = 5

    # Sahi model params
    USE_SAHI: bool = False
    SAHI_CONF_THRESH: float = .2
    SAHI_SLICE_HEIGHT: int = 480
    SAHI_SLICE_WIDTH: int = 480
    SAHI_OVERLAP_HEIGHT_RATIO: float = 0.2
    SAHI_OVERLAP_WIDTH_RATIO: float = 0.2

    # Main system
    TRACK: bool = True
    DRAW_TRACK: bool = True
    MIN_DET_FRAMES: int = 6
    SORT_MAX_AGE: int = 50
    SORT_MIN_HITS: int = 1
    SORT_IOU_THRESHOLD: float = .3
    FONT_SIZE: float = 1.4
    FONT_THICK: int = 2
    BBOX_THICK: int = 2
    DEBUG: bool = True
    FRAME_BATCH_SIZE: int = 4
    USE_KALMAN: bool = False
    ACTIVE_DET_THR: int = 2
    INACTIVE_DET_THR: int = 2

    # Dataset filtering
    MIN_HEIGHT: int = 150
    MIN_WIDTH: int = 150
    MAX_HEIGHT: int = 4000
    MAX_WIDTH: int = 4000
    ALLOWED_EXTENSIONS: tuple = (".jpg", ".png", ".jpeg")

    # Web
    WEB_APP_VIDEO_EXTENSIONS: tuple = (".mp4", ".avi", ".mov", ".mkv", ".webm")
    WEB_APP_MODEL_EXTENSIONS: str = ".pt"
    WEB_APP_LOG_FILE: Path = f"{ROOT_PATH}/webapp/logs.log"
    WEB_APP_PORT: int = 8000
    WEB_APP_HOST: str = "127.0.0.1"
    WEB_APP_DEBUG: bool = True
    WEB_APP_LOG_LEVEL: int = logging.DEBUG


