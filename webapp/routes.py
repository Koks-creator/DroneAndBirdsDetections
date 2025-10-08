import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import os
from typing import Union, List
from collections import defaultdict
from glob import glob
import cv2
from flask import render_template, request, session, Response, jsonify

from webapp import app, drone_detection
from sort_tracker import KalmanBoxTracker
from config import Config


# Configuration
VIDEOS_FOLDER = Path(Config.VIDEOS_FOLDER)
MODELS_FOLDER = Path(Config.MODELS_PATH)
ALLOWED_VIDEO_EXTENSIONS = Config.WEB_APP_VIDEO_EXTENSIONS
ALLOWED_MODEL_EXTENSIONS = Config.WEB_APP_MODEL_EXTENSIONS

# global var to track current video stream. but this shit not gonna work for many users of course :P
current_video_stream = None

@app.route("/")
@app.route("/home")
def home():
    """Video selection and streaming page"""
    videos = get_available_videos()
    models = get_available_models()
    selected_video = request.args.get("video", None)
    
    # Get current model name from Config or session
    current_model = session.get("current_model", Config.MODEL_PATH)
   
    #default values from Config
    default_params = {
        "conf": Config.CONF_THRESH,
        "iou": Config.IOU,
        "batch_size": Config.FRAME_BATCH_SIZE,
        "use_sahi": Config.USE_SAHI,
        "use_kalman": Config.USE_KALMAN,
        "augment": Config.AUGMENT,
        "sahi_conf": Config.SAHI_CONF_THRESH,
        "sahi_slice_height": Config.SAHI_SLICE_HEIGHT,
        "sahi_slice_width": Config.SAHI_SLICE_WIDTH,
        "sahi_overlap_height_ratio": Config.SAHI_OVERLAP_HEIGHT_RATIO,
        "sahi_overlap_width_ratio": Config.SAHI_OVERLAP_WIDTH_RATIO,
    }
    
    return render_template("read_webcam.html", 
                         title="Drone Detection Stream", 
                         videos=videos,
                         models=models,
                         current_model=current_model,
                         selected_video=selected_video,
                         default_params=default_params)

@app.route("/api/videos")
def api_get_videos():
    """API endpoint to get available videos"""
    videos = get_available_videos()
    return jsonify(videos)

@app.route("/api/models")
def api_get_models():
    """API endpoint to get available models"""
    models = get_available_models()
    return jsonify(models)

@app.route("/api/change_model", methods=["POST"])
def change_model():
    """Change the YOLO model"""
    try:
        data = request.get_json()
        model_name = data.get("model")
        
        if not model_name:
            return jsonify({"status": "error", "message": "No model specified"}), 400
        
        model_path = MODELS_FOLDER / model_name
        
        if not model_path.exists():
            return jsonify({"status": "error", "message": f"Model not found: {model_name}"}), 404
        
        # Change the model in drone_detection
        drone_detection.change_model(model_path)
        # Store in session
        session["current_model"] = model_name
        
        return jsonify({"status": "success", "message": f"Model changed to {model_name}"})
        
    except Exception as e:
        app.logger.error(f"Error changing model: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/webcam/stream/")
@app.route("/webcam/stream/<video_name>")
def get_webcam_output(video_name=None):
    """Stream video with drone detection with configurable parameters"""
    global current_video_stream
    
    if not video_name:
        video_name = request.args.get("video", None)
    
    if not video_name:
        return "No video selected", 400
    
    video_path = VIDEOS_FOLDER / video_name
    
    if not video_path.exists():
        return f"Video not found: {video_name}", 404
    
    # Check if model needs to be changed
    requested_model = request.args.get("model", None)
    if requested_model and requested_model != session.get("current_model"):
        model_path = MODELS_FOLDER / requested_model
        if model_path.exists():
            drone_detection.change_model(model_path)
            session["current_model"] = requested_model
            app.logger.debug(f"Model changed to {requested_model} for streaming")
    
    # Get parameters from URL query string
    try:
        conf = float(request.args.get("conf", 0.2))
        iou = float(request.args.get("iou", 0.2))
        batch_size = int(request.args.get("batch_size", 4))
        use_sahi = request.args.get("use_sahi", "false").lower() == "true"
        augment = request.args.get("augment", "true").lower() == "true"
        
        # SAHI parameters
        sahi_conf = float(request.args.get("sahi_conf", 0.2))
        sahi_slice_height = int(request.args.get("sahi_slice_height", 256))
        sahi_slice_width = int(request.args.get("sahi_slice_width", 256))
        sahi_overlap_height_ratio = float(request.args.get("sahi_overlap_height_ratio", 0.2))
        sahi_overlap_width_ratio = float(request.args.get("sahi_overlap_width_ratio", 0.2))
        
    except ValueError as e:
        app.logger.error(f"Invalid parameter value: {e}", exc_info=True)
        return f"Invalid parameter value: {e}", 400
    
    # Store parameters in session for display
    session["DetectionParams"] = {
        "conf": conf,
        "iou": iou,
        "batch_size": batch_size,
        "use_sahi": use_sahi,
        "augment": augment,
        "model": session.get("current_model", "unknown")
    }
    
    session["CurrentVideo"] = video_name
    
    # start video
    try:
        app.logger.debug(f"Starting detection with model: {session.get('current_mode')}, conf={conf}, iou={iou}, batch_size={batch_size}, use_sahi={use_sahi}")
        # reload this shit ass sort
        KalmanBoxTracker.count = 0

        # there is some issue, when I use regular yolo, then in next stream switcch to sahi but CPU usage is way too high,
        # sahi's CPU usage is quite low, when regular yolo likes to eat CPU, when starting with sahi everything is fine,
        # bug sahi -> yolo -> sahi, cpu usage is as "yolo level" :ppppppppppppppppppppppp i chuj jebać, to nikt tego nawet nie odpali

        # drone_detection.sorttr = Sort( max_age=Config.SORT_MAX_AGE, min_hits=Config.SORT_MIN_HITS, iou_threshold=Config.SORT_IOU_THRESHOLD )
        webcam_stream = drone_detection.run_web(
            video_input=str(video_path),
            batch_size=batch_size,
            use_sahi=use_sahi,
            conf=conf,
            iou=iou,
            augment=augment,
            sahi_conf=sahi_conf,
            sahi_slice_height=sahi_slice_height,
            sahi_slice_width=sahi_slice_width,
            sahi_overlap_height_ratio=sahi_overlap_height_ratio,
            sahi_overlap_width_ratio=sahi_overlap_width_ratio,
            objects_data=defaultdict(dict),
            active_det_thr=Config.ACTIVE_DET_THR,
            inactive_det_thr=Config.INACTIVE_DET_THR
        )
        
        # Check if stream is valid
        first_frame = next(webcam_stream, None)
        if first_frame == "VideoNotFound":
            return "Failed to load video", 500
        
        # Create generator that yields first frame and then continues
        def generate():
            if first_frame:
                yield first_frame
            for frame in webcam_stream:
                yield frame
        
        current_video_stream = generate()
        return Response(current_video_stream, mimetype="multipart/x-mixed-replace; boundary=frame")
        
    except Exception as e:
        app.logger.error(f"Error streaming video: {e}", exc_info=True)
        return f"Error streaming video: {str(e)}", 500

@app.route("/webcam/stop", methods=["GET", "POST"])
def stop_stream():
    """Stop current video stream - supports both GET and POST"""
    global current_video_stream
    
    # Handle both GET and POST requests
    if request.method == "POST":
        # Can be from sendBeacon or AJAX
        try:
            data = request.get_json(silent=True) or {}
            force_stop = data.get("force", False)
            app.logger.debug(f"POST stop request received, force={force_stop}")
        except Exception as e:
            app.logger.debug(f"POST stop request received, but failed to step {e}", exc_info=True)
            force_stop = False
    else:
        force_stop = False
    
    # Stop the stream
    current_video_stream = None
    
    # Reset SORT tracker ID counter
    try:
        from sort_tracker import KalmanBoxTracker
        KalmanBoxTracker.count = 0
        app.logger.debug("SORT ID counter reset on stop")
    except Exception as e:
        app.logger.error(f"Could not reset SORT counter: {e}", exc_info=True)
    
    # Clear session
    current_video = session.get("CurrentVideo", None)
    if current_video is not None:
        session.pop("CurrentVideo", None)
        session.pop("DetectionParams", None)
    
    app.logger.debug(f"Stream stopped {'(forced)' if force_stop else ''}")
    
    return jsonify({"status": "stopped", "forced": force_stop})

@app.route("/api/params")
def get_current_params():
    """Get current detection parameters"""
    params = session.get("DetectionParams", {})
    return jsonify(params)

def get_available_videos() -> List[dict]:
    """Get list of available videos from the folder"""
    videos = []
    if VIDEOS_FOLDER.exists():
        for video_file in VIDEOS_FOLDER.iterdir():
            if video_file.suffix.lower() in ALLOWED_VIDEO_EXTENSIONS:
                videos.append({
                    "name": video_file.name,
                    "size": format_file_size(video_file.stat().st_size),
                    "duration": get_video_duration(video_file),
                    "path": str(video_file)
                })
    else:
        app.logger.error(f"{VIDEOS_FOLDER} doesn't exist")
    return videos

def get_available_models() -> List[dict]:
    """Get list of available YOLO models from the folder"""
    models = []
    if os.path.exists(MODELS_FOLDER):
        for model_path in glob(f"{MODELS_FOLDER}/*{ALLOWED_MODEL_EXTENSIONS}"):
            model_name = os.path.split(model_path)[-1]
            models.append({
                "name": model_name,
            })
    else:
        app.logger.error(f"{MODELS_FOLDER} doesn't exist")
    return models

def format_file_size(size_bytes: float) -> str:
    """Format file size to human readable format"""
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} TB"

def get_video_duration(video_path: Union[str, Path]) -> str:
    """Get video duration (optional)"""
    try:
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration = frame_count / fps if fps > 0 else 0
        cap.release()
        
        # Format duration as MM:SS
        minutes = int(duration // 60)
        seconds = int(duration % 60)
        return f"{minutes:02d}:{seconds:02d}"
    except Exception as e:
        app.logger.error(f"Error when getting video duration {e}", exc_info=True)
        return "N/A"
