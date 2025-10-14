# Drone and birds detection
Drone and birds detection with direction prediction, setting unique ids and web panel.

[![video](https://img.youtube.com/vi/WX9MCkwye4c/0.jpg)](https://www.youtube.com/watch?v=WX9MCkwye4c)

## Setup
  - install python 3.11+ (version I use)
  - ```pip install -r requirements.txt```

## Packages
```
filterpy==1.4.5
numpy==1.26.0
opencv_contrib_python==4.10.0.84
opencv_python==4.9.0.80
opencv_python_headless==4.9.0.80
Pillow==11.3.0
python-dotenv==1.1.1
Requests==2.32.3
sahi==0.11.22
tqdm==4.65.0
ultralytics==8.3.89
```

## Project Structure
```
├───DatasetPrepTools/
│   ├───class_counts.py
│   ├───dataset_cleaner.py
│   ├───move_files.py
│   ├───get_data.py
│   └───setup_dataset_folder.py
├───models/
├───TestData/
├───train_data/
│   ├───images/
│   │   ├───train/
│   │   └───val/
│   └───labels/
│       ├───train/
│       └───val/
├───Videos/
├───webapp/
│   ├───__init__.py
│   ├───.env
│   ├───logs.log
│   ├───routes.py
│   ├───run.py
│   ├───static/
│   └───templates/
│       ├───layout.html
│       └───read_webcam.html
├───models/
│   ├───classes.txt
│   ├───direction_prediction_model.h5
│   ├───drones_birds_medium.pt
│   ├───drones_birds_nano.pt
│   └───drones_birds_small.pt
│ 
├───config.py
├───custom_decorators.py
├───custom_logger.py
├───drone_system.py
├───kalman_filter.py
├───logs.log
├───sort_tracker.py
├───requirements.txt
└───yolo_detector.py
```

## Configuration

### Main parameters:
 - `TRACK` - bool, track objects or not
 - `DRAW_TRACK` - bool, draw tracking
 - `SORT_MAX_AGE` - int, max age of tracked object - for example if set to 5 object will be lost if not seen for 5 frames
 - `SORT_MIN_HITS`- int, how many times object has to be seen in order to be tracked
 - `SORT_IOU_THRESHOLD` - int, Intersection Over Union (IoU) threshold - it's used to "recognize" if it's the same object, for example if set to 0.3 boxes have to align in 30% in order to tell if it's the same object.
 - `FONT_SIZE` - int
 - `FONT_THICK` - int
 - `BBOX_THICK` - int
 - `DEBUG` - bool
 - `USE_KALMAN` - bool - use kalman filter or model for predicting directions
 - `FRAME_BATCH_SIZE` - int, how many frames to process at once
 - `ACTIVE_DET_THR` - int - how many seconds we need to wait until object is considered detection (it has to be derected for at least X seconds)
 - `INACTIVE_DET_THR` - int - same logic but in reverse, if object was not detected for X seconds then delete it

 ### Model
 - `CLASSES_PATH` - Path 
 - `MODEL_PATH` - Path
 - `DEVICE` - str

### Regular
 - `IOU` - float, Intersection Over Union (IoU) threshold for Non-Maximum Suppression (NMS). Lower values result in fewer detections by eliminating overlapping boxes, useful for reducing duplicates
 - `CONF_THRESH` - float, detection confidence threshold (0-1.0)
 - `AUGMENT` - bool, enables test-time augmentation (TTA) for predictions, potentially improving detection robustness at the cost of inference speed
 - `AGNOSTIC_NMS` - bool, enables class-agnostic Non-Maximum Suppression (NMS), which merges overlapping boxes of different classes. Useful in multi-class detection scenarios where class overlap is common.

### Sahi
 - `USE_SAHI` - bool
 - `SAHI_CONF_THRESH` - float
 - `SAHI_SLICE_HEIGHT` - int
 - `SAHI_SLICE_WIDTH` - int
 - `SAHI_OVERLAP_HEIGHT_RATIO` - float
 - `SAHI_OVERLAP_WIDTH_RATIO` -  float

### Direction prediction model
 - `PREDICTION_MODEL_PATH` - Union[str, Path]
 - `SEQUENCE_LENGTH` - int - length of input for the model (model was trained for 10)
 - `PREDICT_STEPS` - int - how many point model will predict (model was trained for 5)

### Web
 - `WEB_APP_VIDEO_EXTENSIONS` - tuple 
 - `WEB_APP_MODEL_EXTENSIONS` - str
 - `WEB_APP_LOG_FILE` - Path
 - `WEB_APP_PORT` - int
 - `WEB_APP_HOST` - str
 - `WEB_APP_DEBUG` - bool
 - `WEB_APP_LOG_LEVEL` - int

### Other
 - `CLI_LOG_LEVEL` - int
 - `FILE_LOG_LEVEL` - int

### <u>***yolo_detector.py***</u>
Detector for yolov11, for both regular and sahi version.

| Attribute | Type | Default | Description |
|-----------|------|---------|-------------|
| `model_path` | `str` | - | Path to the YOLOv11 model weights file (required) |
| `classes_path` | `str` | - | Path to model classes (required) |
| `device` | `str` |  `"cpu"` | Device ("cpu", "cuda:0") |

### **Methods:**
`detect` - detection function that processes an image and returns detection results.

#### **Parameters:**
 - `images`: `List[np.array]` - List of numpy images.
 - `conf`: `float` - Detection confidence threshold (0-1.0).
 - `iou`: `float` - Intersection Over Union (IoU) threshold for Non-Maximum Suppression (NMS). Lower values result in fewer detections by eliminating overlapping boxes, useful for reducing duplicates.
 - `augment`: `bool` - Enables test-time augmentation (TTA) for predictions, potentially improving detection robustness at the cost of inference speed.
 - `agnostic_nms`: `float` - Enables class-agnostic Non-Maximum Suppression (NMS), which merges overlapping boxes of different classes. Useful in multi-class detection scenarios where class overlap is common.

#### **Returns:**
  - `List[tuple]` - return list of tuples, each tuple contains pair of detection data and image with drawn detections.

<br>
<hr>

`detect_with_sahi` - detection function that processes an image and returns detection results BUT with **SAHI** (Slicing Aided Hyper Inference - https://docs.ultralytics.com/guides/sahi-tiled-inference/), which helps a lot in detecting really small objects.

#### **Parameters:**
 - `images`: `List[np.ndarray]` - List of numpy images.
 - `conf`: `float` - Confidence threshold.
 - `slice_height`, `slice_width`: `int` - The larger the better detection of smaller objects but longer processing time.
 - `overlap_height_ratio`, `overlap_width_ratio`: `int` - Slice overlay.

#### **Returns:**
 - `List[tuple]` - return list of tuples, each tuple contains pair of detection data and image with drawn detections.

<br>
<hr>

`yield_data` - Method for yielding detection data from `detect` method.
#### **Parameters:**
 - `bbox`: `Boxes` - Detection data from `detect`.
#### **Returns:**
 - `Generator` - processed detection data into: `cls_id, class_name, conf,  (x1, y1, x2, y2)`

 <br>
<hr>

`yield_sahi_data` - Method for yielding detection data from `detect_with_sahi` method.
#### **Parameters:**
 - `sahi_result`: `PredictionResult` - Detection data from `detect_with_sahi`.
#### **Returns:**
- `Generator` - processed detection data into: `cls_id, class_name, conf, (x1, y1, x2, y2)`

### **Basic usage:**
```python
yolo_predictor = YoloDetector(
        model_path=model_path,
        classes_path=classes_path
)
image = cv2.imread(image_path)
res, res_img = yolo_predictor.detect(images=[image])[0]
#res, res_img = self.yolo_detector.detect_with_sahi(images=[frame])[0]

detection_res_gen = self.yolo_detector.yield_data(bbox=res)
# detection_res_gen = self.yolo_detector.yield_sahi_data(sahi_result=res)
for detection in detection_res_gen:
    class_id, _, conf, x1, y1, x2, y2 = *detection[:3], *detection[3]
cv2.imshow("res", res_img)
cv2.waitKey(0)
```

## System
Main functionality sits in **drone_system.py** file, which uses few other modules:
 - **config.py** - managing configuration
 - **sort_tracker.py** - providing SORT algorithm for tracking detection object.
 - **yolo_detector.py** - YOLO detector
 - **custom_decorators.py** - providing extra functionality, mostly for logging
 - **custom_logger.py** - providing logger
 - **kalman_filter.py** - predicting direction

### <u>***main.py***</u>

#### **Attributes:**
| Attribute | Type | Default | Description |
|-----------|------|---------|-------------|
| `model_path` | `str` | value from `Config.MODEL_PATH` | Path to the YOLOv11 model.
| `classes_path` | `str` | value from `Config.CLASSES_PATH` | Path to the classes path.
| `device` | `str` | value from `Config.DEVICE` | Device.
| `sort_max_age` | `int` | value from `Config.SORT_MIN_HITS` | Max age of tracked object - for example if set to 5 object will be lost if not seen for 5 frames.
| `sort_min_hits` | `int` |  value from `Config.SORT_MIN_HITS`| How many times obejct has to be seen in order to be tracked. 
| `sort_iou_threshold` | `int` | value from `Config.SORT_IOU_THRESHOLD` |Intersection Over Union (IoU) threshold - it's used to "recognize" if it's the same object, for example if set to 0.3 boxes have to align in 30% in order to tell if it's the same object.
| `prediction_model_path` | `Path` | value from `Config.PREDICTION_MODEL_PATH` | path to direction predicting model
| `sequence_length` | `int` | value from `Config.SEQUENCE_LENGTH` | length of input for the model (model was trained for 10)
| `use_kalman` | `bool` | value from `Config.USE_KALMAN` | use kalman filter or direction predicting model
| `class_colors` | `dict` | {"drone": (0, 200, 0), "bird": (100, 0, 255)} | colors for classes

#### **Extra classes:**

**`FrameDetectionData`**
Stores predictions data:
 - original_frame: np.ndarray
 - detection_frame: np.ndarray
 - detections_data: Generator - generator with detections (x1, y1, x2, y2, conf, class_id)

#### **Methods:**

**`process_frame`** - method for processing multiple frames - making detections and tracking.

#### **Parameters:**
 - `frames`: ` List[np.ndarray]`
 - `use_sahi`: `bool`
 - `conf`: `float` - Confidence threshold for regular YOLO models.
 - `iou`: `float` - IOU for regular YOLO models.
 - `augment`: `bool` - Augment for regular YOLO models.
 - `sahi_conf`: `float` - Confidence threshold for sahi
 - `sahi_slice_height`: `int`
 - `sahi_slice_width`: `int`
 - `sahi_overlap_height_ratio`: `float`
 - `sahi_overlap_height_ratio`: `float`

#### **Returns:**
 - List[FrameDetectionData]

<br>
<hr>

**`set_object_ids`** - sets object ids using SORT alg.

#### **Parameters:**
 - `detections`: `List[FrameDetectionData]` - output from `process_frame`

#### **Returns:**
 - List[np.ndarray] - detections extended by obj_id ->  x1, y1, x2, y2, conf, obj_id, class_id

<br>
<hr>

**`set_objects_data`** - sets more information about detected objects:
 - **ObjId**
 - **ClassName**
 - **LastSeen**
 - **LastCenterPoints**
 - **Active**
 - **FirstSeen**
 - **Bbox**
 - **Conf**
 - **CenterPoint**
 - **Kalman**

#### **Parameters:**
 - `total_track_data`: `np.ndarray`
 - `objects_data`: `defaultdict[dict]`
 - `active_det_thr`: `int`
 - `inactive_det_thr`: `int`

#### **Returns:**
 - defaultdict[dict] - final form of detections, gruped by obj id

<br>
<hr>

**`run`** - main function

#### **Parameters:**
 - `video_input`: `Union[int, Path, str]`
 - `batch_size`: `int`
 - `use_sahi`: `bool`
 - `conf`: `float`
 - `augment`: `bool`
 - `sahi_conf`: `float`
 - `sahi_slice_height`: `int`
 - `sahi_slice_width`: `int`
 - `sahi_overlap_height_ratio`: `float`
 - `sahi_overlap_width_ratio`: `float`
 - `active_det_thr`: `int`
 - `inactive_det_thr`: `int`

#### **Returns:**
 - None

<br>
<hr>

**`run_web`** - main function but for web

#### **Parameters:** - same as above

#### **Returns:**
 - Generator[bytes, None, None]

<br>
<hr>

**`change_model`** - used in web for changing YOLO model
#### **Parameters:**
 - `model_path`: `Path`

#### **Returns:**
 - None

<br>
<hr>

**`normalize_points`** - converting coords to floats divided by dimensions of the frame so direction predicting model can digest it.

#### **Parameters:**
 - `points`: `list`
 - `frame_width`: `int`
 - `frame_height`: `int`

#### **Returns:**
 - `np.ndarray`

<br>
<hr>

**`denormalize_points`** - converting direction predicting model's results to coords

#### **Parameters:**
 - `prediction`: `np.ndarray`
 - `frame_width`: `int`
 - `frame_height`: `int`

#### **Returns:**
 - `list`

<br>
<hr>

**`get_center`** - gets center of the bbox

#### **Parameters:**
 - `bbox`: `Tuple[int, int, int, int]`

#### **Returns:**
 - `Tuple[int, int]`

<br>
<hr>

**`draw_bbox`**

#### **Parameters:**
 - `frame`: `np.ndarray`
 - `x1`: `int`
 - `x2`: `int`
 - `y1`: `int`
 - `y2`: `int`
 - `class_name`: `str`
 - `obj_id`: `int`

#### **Returns:**
 - `None`


### <u>***custom_logger.py***</u>
Logger and shieet

### <u>***custom_decorators.py***</u>
I just realised I didn't use it in this project, ayy lmao

## Web app
Web panel for easy testing with different videos and configurations.


#### **Routes:**
 - `home`
 - `api_get_videos`
 - `api_get_models`
 - `change_model`
 - `get_webcam_output`
 - `stop_stream`
 - `get_current_params`

#### **Other functions:**
 - `get_available_videos`
 - `get_available_models`
 - `format_file_size`
 - `get_video_duration`
 
