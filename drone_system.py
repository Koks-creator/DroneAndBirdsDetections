from dataclasses import dataclass, field
from time import time
from collections import defaultdict, deque
from typing import List, Generator, Tuple, Union
from pathlib import Path
import numpy as np
import cv2
from tensorflow import keras

from config import Config
from yolo_detector import YoloDetector
from sort_tracker import Sort
from kalman_filter import KalmanFilter2D
from custom_logger import CustomLogger

logger = CustomLogger(logger_name="DroneSystem",
                      logger_log_level=Config.CLI_LOG_LEVEL,
                      file_handler_log_level=Config.FILE_LOG_LEVEL
                      ).create_logger()

@dataclass(frozen=True)
class FrameDetectionData:
    original_frame: np.ndarray
    detection_frame: np.ndarray
    detections_data: Generator


@dataclass
class DroneDetection:
    model_path: Path = Config.MODEL_PATH
    classes_path: Path = Config.CLASSES_PATH
    device: str =  Config.DEVICE # "cpu", "cuda:0"
    sort_max_age: int = Config.SORT_MAX_AGE
    sort_min_hits: int = Config.SORT_MIN_HITS
    sort_iou_threshold: float = Config.SORT_IOU_THRESHOLD
    prediction_model_path: Path = Config.PREDICTION_MODEL_PATH
    sequence_length: int = Config.SEQUENCE_LENGTH
    use_kalman: bool = Config.USE_KALMAN
    class_colors: dict = field(default_factory=lambda: {"drone": (0, 200, 0), "bird": (100, 0, 255)})
    debug: bool = Config.DEBUG

    def __post_init__(self) -> None:
        logger.info("Initializing: \n" \
        f"{self.model_path=}\n" \
        f"{self.classes_path=}\n" \
        f"{self.device=}\n" \
        f"{self.sort_max_age=}\n" \
        f"{self.sort_min_hits=}\n" \
        f"{self.sort_iou_threshold=}\n" \
        f"{self.prediction_model_path=}\n" \
        f"{self.sequence_length=}\n" \
        f"{self.use_kalman=}\n" \
        f"{self.class_colors=}\n" \
        f"{self.debug=}\n" 
        )

        self.yolo_detector = YoloDetector(
            model_path=self.model_path,
            classes_path=self.classes_path,
            device=self.device
        )
        logger.info("Yolo model loaded")

        self.sorttr = Sort(
            max_age=self.sort_max_age,
            min_hits=self.sort_min_hits,
            iou_threshold=self.sort_iou_threshold
        )
        logger.info("SORT algorithm loaded")

        if not self.use_kalman:
            self.prediction_model = keras.models.load_model(self.prediction_model_path, compile=False)
            logger.info("Prediction model loaded")
        else:
            self.prediction_model = None
            logger.info("Kalman filter will be used")

    def change_model(self, model_path: Path) -> None:
        self.yolo_detector = YoloDetector(
            model_path=model_path,
            classes_path=self.classes_path,
            device=self.device
        )
        logger.info(f"Yolo model changed to {model_path}")
    
    
    def normalize_points(self, points: list, frame_width: int, frame_height: int) -> np.ndarray:
        points_array = np.array(points, dtype=np.float32)
    
        points_array[:, 0] /= frame_width   # x -> [0, 1]
        points_array[:, 1] /= frame_height  # y -> [0, 1]

        # add batch size
        model_input = points_array.reshape(1, 10, 2)

        return model_input

    def denormalize_points(self, prediction: np.ndarray, frame_width: int, frame_height: int) -> list:
        prediction = prediction.squeeze()
        prediction[:, 0] = prediction[:, 0] * frame_width
        prediction[:, 1] = prediction[:, 1] * frame_height
        prediction = prediction.astype(int).tolist()

        return prediction

    @staticmethod
    def get_center(bbox: Tuple[int, int, int, int]) -> Tuple[int, int]:
        return bbox[0] + (abs(bbox[2]-bbox[0])//2), bbox[1] + (abs(bbox[3]-bbox[1])//2)
    
    def draw_bbox(self, frame: np.ndarray, x1: int, y1: int, x2: int, y2: int, class_name: str, obj_id: int) -> None:
        cv2.rectangle(frame, (x1, y1), (x2, y2), self.class_colors[class_name], 2, 1)
        cv2.putText(frame, f"{class_name} ID: {obj_id}", (x1, y1-15), cv2.FONT_HERSHEY_PLAIN, 1.4, self.class_colors[class_name], 2)

    def detect_on_frame(self, 
                        frames=List[np.ndarray], 
                        use_sahi: bool = False, 
                        conf: float = .2, 
                        iou: float = .2, 
                        augment: bool = True, 
                        sahi_conf: float = 0.2, 
                        sahi_slice_height: int = 256, 
                        sahi_slice_width: int = 256, 
                        sahi_overlap_height_ratio: float = 0.2, 
                        sahi_overlap_width_ratio: float = 0.2
        ) -> List[FrameDetectionData]:

        if use_sahi:
            res = self.yolo_detector.detect_with_sahi(
                images=frames,
                conf=sahi_conf, 
                slice_height=sahi_slice_height, 
                slice_width=sahi_slice_width, 
                overlap_height_ratio=sahi_overlap_height_ratio,
                overlap_width_ratio=sahi_overlap_width_ratio
            )
            detection_results, detection_frames = map(list, zip(*res)) if res else ([], [])
            detection_generators = [self.yolo_detector.yield_sahi_data(sahi_result=detection_res) for detection_res in detection_results]
        else:
            res = self.yolo_detector.detect(images=frames, conf=conf, iou=iou, augment=augment)
            detection_results, detection_frames = map(list, zip(*res)) if res else ([], [])
            detection_generators = [self.yolo_detector.yield_data(bbox=detection_res) for detection_res in detection_results]
        
        result = []
        for detection_generator, detection_frame, frame in zip(detection_generators, detection_frames, frames):
            result.append(
                FrameDetectionData(
                    original_frame=frame,
                    detection_frame=detection_frame,
                    detections_data=detection_generator
                )
            )

        return result
    
    def set_object_ids(self, detections: List[FrameDetectionData]) -> List[np.ndarray]:
        total_track_data = []
        for detection_obj in detections:
            detection_gen = detection_obj.detections_data
            track_data = []
            for detection in detection_gen:
                class_id, _, conf, x1, y1, x2, y2 = *detection[:3], *detection[3]
                track_data.append([x1, y1, x2, y2, conf, class_id])
            
            updated_tracks = self.sorttr.update(track_data).astype(float)
            total_track_data.append(updated_tracks)
        
        return total_track_data

    def set_objects_data(self, total_track_data: np.ndarray, 
                         objects_data: defaultdict[dict], 
                         active_det_thr: int, 
                         inactive_det_thr: int
                         ) -> defaultdict[dict]:
        
        for object_track_data in total_track_data:
            for track_data in object_track_data:
                x1, y1, x2, y2, conf, obj_id, class_id = track_data
                conf = round(track_data[-3], 1)
                x1, y1, x2, y2, obj_id, class_id = int(x1), int(y1), int(x2), int(y2), int(obj_id), int(class_id)
                class_name = self.yolo_detector.classes_list[class_id]

                object_name = f"{class_name}-{obj_id}"
                if object_name not in list(objects_data.keys()):
                    if self.use_kalman:
                        objects_data[object_name]["Kalman"] = KalmanFilter2D(dt=1.0)
                    objects_data[object_name]["ObjId"] = obj_id
                    objects_data[object_name]["ClassName"] = class_name
                    objects_data[object_name]["LastSeen"] = time()
                    objects_data[object_name]["LastCenterPoints"] = deque(maxlen=10)
                    objects_data[object_name]["Active"] = False
                    objects_data[object_name]["FirstSeen"] = time()

                center_point = self.get_center(bbox=(x1, y1, x2, y2))
                objects_data[object_name]["Bbox"] = (x1, y1, x2, y2)
                objects_data[object_name]["Conf"] = conf
                objects_data[object_name]["CenterPoint"] = center_point
                objects_data[object_name]["LastSeen"] = time()
                objects_data[object_name]["LastCenterPoints"].append(center_point)

                # to make sure it's not some random ass kurwa prediction but sth that has been detected for more than 2 sec
                if time() - objects_data[object_name]["FirstSeen"] >= active_det_thr:
                    objects_data[object_name]["Active"] = True
        
        keys_to_remove = [obj_id for obj_id, data in objects_data.items() if time() - data["LastSeen"] >= inactive_det_thr]
        for key in keys_to_remove:
            del objects_data[key]
        return objects_data

    def run(self, 
            video_input: Union[int, Path, str], 
            batch_size: int = 4, 
            use_sahi: bool = False, 
            conf: float = .2, iou: float = .2, 
            augment: bool = True, 
            sahi_conf: float = 0.2, 
            sahi_slice_height: int = 256, 
            sahi_slice_width: int = 256, 
            sahi_overlap_height_ratio: float = 0.2, 
            sahi_overlap_width_ratio: float = 0.2,
            active_det_thr: int = 2, 
            inactive_det_thr: int = 2
        ):
        
        objects_data = defaultdict(dict)
        cap = cv2.VideoCapture(video_input)

        while cap.isOpened():
            batch_frames = []

            for _ in range(batch_size):
                success, frame = cap.read()
                if not success:
                    break
                batch_frames.append(frame)

            if not batch_frames:
                break
            last_frame = batch_frames[-1]
            h, w, _ = last_frame.shape

            batch_start = time()
            detections = self.detect_on_frame(
                frames=batch_frames,
                use_sahi=use_sahi, 
                conf=conf,
                iou=iou, 
                augment=augment,
                sahi_conf=sahi_conf,
                sahi_slice_height=sahi_slice_height, 
                sahi_slice_width=sahi_slice_width,
                sahi_overlap_height_ratio=sahi_overlap_height_ratio, 
                sahi_overlap_width_ratio=sahi_overlap_width_ratio
            )
            total_track_data = self.set_object_ids(detections=detections)
            objects_data = self.set_objects_data(total_track_data=total_track_data, 
                                                 objects_data=objects_data,
                                                 active_det_thr=active_det_thr, 
                                                 inactive_det_thr=inactive_det_thr)
 
            for object_data in objects_data.values():
                x1, y1, x2, y2 = object_data["Bbox"]
                obj_id = object_data["ObjId"]
                last_cp_list = object_data["LastCenterPoints"]
                class_name = object_data["ClassName"]
                active_object = object_data["Active"]

                if active_object:
                    if len(last_cp_list) == self.sequence_length:
                        final_p1 = None
                        final_p2 = None
                        
                        if not self.use_kalman:
                            normalized_points = self.normalize_points(points=last_cp_list, frame_height=h, frame_width=w)
                            prediction = self.prediction_model.predict(normalized_points)
                            denormalized_points = self.denormalize_points(prediction=prediction, frame_height=h, frame_width=w)
                            final_p1 = last_cp_list[-1]
                            final_p2 = denormalized_points[-1]
                        else:
                            kalman_filter = object_data["Kalman"]
                            for cp in last_cp_list:
                                kalman_filter.predict()
                                updated_state = kalman_filter.update(cp)
                                
                                x_est, y_est, vx_est, vy_est = updated_state.flatten()
                                final_p2 = (int(x_est + 50 * vx_est), int(y_est + 5 * vy_est))
                                final_p1 = cp

                        # cv2.circle(frame, cp, 3, (200, 0, 0), -1)
                        # cv2.circle(frame, (int(x_est), int(y_est)), 3, (200, 0, 0), -1)
                        # cv2.circle(frame, end_pt, 3, (200, 0, 0), -1)
                        cv2.arrowedLine(
                            last_frame,
                            final_p1,
                            final_p2,
                            (0, 255, 0),
                            thickness=2,
                            line_type=cv2.LINE_AA,
                            tipLength=0.3
                        )
                    self.draw_bbox(last_frame, x1, y1, x2, y2, class_name, obj_id)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 0, 0), 2, 1)
                    cv2.putText(frame, f"{class_name} ID: {obj_id}", (x1, y1-15), cv2.FONT_HERSHEY_PLAIN, 1.4, (100, 0, 255), 2)

                batch_end = time()
                batch_time = batch_end - batch_start
                batch_fps = len(batch_frames) / batch_time if batch_time > 0 else 0
                if self.debug:
                    cv2.putText(last_frame, f"Direct prediction: {'Kalman' if self.use_kalman else 'Model'}", (10, 50), cv2.FONT_HERSHEY_PLAIN, 1.4, (100, 50, 255), 2)
                cv2.putText(last_frame, f"Batch FPS: {int(batch_fps)}", (10, 25), cv2.FONT_HERSHEY_PLAIN, 1.4, (100, 0, 255), 2)
            
            cv2.imshow("res", last_frame)
            cv2.imshow("res2", detections[-1].detection_frame)
            key = cv2.waitKey(1)
            if key == 27:
                break

    def run_web(self, 
            video_input: Union[int, Path, str], 
            batch_size: int = 4, 
            use_sahi: bool = False, 
            conf: float = .2, iou: float = .2, 
            augment: bool = True, 
            sahi_conf: float = 0.2, 
            sahi_slice_height: int = 256, 
            sahi_slice_width: int = 256, 
            sahi_overlap_height_ratio: float = 0.2, 
            sahi_overlap_width_ratio: float = 0.2,
            objects_data: defaultdict[dict] = defaultdict(dict),
            active_det_thr: int = 2, 
            inactive_det_thr: int = 2
        ):

        logger.info("SORT algorithm reloaded")
        cap = cv2.VideoCapture(video_input)
        while cap.isOpened():
            batch_frames = []

            for _ in range(batch_size):
                success, frame = cap.read()
                if not success:
                    break
                batch_frames.append(frame)

            if not batch_frames:
                break
            last_frame = batch_frames[-1]
            h, w, _ = last_frame.shape
            
            batch_start = time()
            detections = self.detect_on_frame(
                frames=batch_frames,
                use_sahi=use_sahi, 
                conf=conf,
                iou=iou, 
                augment=augment,
                sahi_conf=sahi_conf,
                sahi_slice_height=sahi_slice_height, 
                sahi_slice_width=sahi_slice_width,
                sahi_overlap_height_ratio=sahi_overlap_height_ratio, 
                sahi_overlap_width_ratio=sahi_overlap_width_ratio
            )
            total_track_data = self.set_object_ids(detections=detections)
            objects_data = self.set_objects_data(total_track_data=total_track_data,
                                                 objects_data=objects_data,
                                                 active_det_thr=active_det_thr, 
                                                 inactive_det_thr=inactive_det_thr)

            batch_end = time()
            batch_time = batch_end - batch_start
            batch_fps = len(batch_frames) / batch_time if batch_time > 0 else 0
        
            
            for object_data in objects_data.values():
                x1, y1, x2, y2 = object_data["Bbox"]
                obj_id = object_data["ObjId"]
                last_cp_list = object_data["LastCenterPoints"]
                class_name = object_data["ClassName"]
                active_object = object_data["Active"]

                if active_object:
                    if len(last_cp_list) == self.sequence_length:
                        final_p1 = None
                        final_p2 = None
                        
                        if not self.use_kalman:
                            normalized_points = self.normalize_points(points=last_cp_list, frame_height=h, frame_width=w)
                            prediction = self.prediction_model.predict(normalized_points)
                            denormalized_points = self.denormalize_points(prediction=prediction, frame_height=h, frame_width=w)
                            final_p1 = last_cp_list[-1]
                            final_p2 = denormalized_points[-1]
                        else:
                            kalman_filter = object_data["Kalman"]
                            for cp in last_cp_list:
                                kalman_filter.predict()
                                updated_state = kalman_filter.update(cp)
                                
                                x_est, y_est, vx_est, vy_est = updated_state.flatten()
                                final_p2 = (int(x_est + 50 * vx_est), int(y_est + 5 * vy_est))
                                final_p1 = cp

                        # cv2.circle(frame, cp, 3, (200, 0, 0), -1)
                        # cv2.circle(frame, (int(x_est), int(y_est)), 3, (200, 0, 0), -1)
                        # cv2.circle(frame, end_pt, 3, (200, 0, 0), -1)
                        cv2.arrowedLine(
                            last_frame,
                            final_p1,
                            final_p2,
                            (0, 255, 0),
                            thickness=2,
                            line_type=cv2.LINE_AA,
                            tipLength=0.3
                        )
                    self.draw_bbox(last_frame, x1, y1, x2, y2, class_name, obj_id)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 0, 0), 2, 1)
                    cv2.putText(frame, f"{class_name} ID: {obj_id}", (x1, y1-15), cv2.FONT_HERSHEY_PLAIN, 1.4, (100, 0, 255), 2)

            cv2.putText(last_frame, f"Batch FPS: {int(batch_fps)}", (10, 25), cv2.FONT_HERSHEY_PLAIN, 1.4, (100, 0, 255), 2)
            # cv2.imshow("res", last_frame)
            # cv2.imshow("res2", detections[-1].detection_frame)

            ret, buffer = cv2.imencode('.jpg', last_frame)
            frame_data = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_data + b'\r\n')


if __name__ == "__main__":
    drone_detection = DroneDetection()
    # drone_detection.run(
    #     video_input=rf"{Config.VIDEOS_FOLDER}\4462861-hd_1280_720_25fps.mp4",
    #     use_sahi=Config.USE_SAHI, 
    #     conf=Config.CONF_THRESH,
    #     iou=Config.IOU, 
    #     augment=Config.AUGMENT,
    #     sahi_conf=Config.SAHI_CONF_THRESH,
    #     sahi_slice_height=Config.SAHI_SLICE_HEIGHT, 
    #     sahi_slice_width=Config.SAHI_SLICE_HEIGHT,
    #     sahi_overlap_height_ratio=Config.SAHI_OVERLAP_HEIGHT_RATIO, 
    #     sahi_overlap_width_ratio=Config.SAHI_OVERLAP_WIDTH_RATIO,
    #     active_det_thr=Config.ACTIVE_DET_THR,
    #     inactive_det_thr=Config.INACTIVE_DET_THR
    # )
    img = cv2.imread(f"{Config.TEST_DATA_FOLDER}/video18_1266.JPEG")
    frame_det_data = drone_detection.detect_on_frame(
        frames=[img],
        use_sahi=Config.USE_SAHI, 
        conf=Config.CONF_THRESH,
        iou=Config.IOU, 
        augment=Config.AUGMENT,
        sahi_conf=Config.SAHI_CONF_THRESH,
        sahi_slice_height=Config.SAHI_SLICE_HEIGHT, 
        sahi_slice_width=Config.SAHI_SLICE_HEIGHT,
        sahi_overlap_height_ratio=Config.SAHI_OVERLAP_HEIGHT_RATIO, 
        sahi_overlap_width_ratio=Config.SAHI_OVERLAP_WIDTH_RATIO,
    )[0]

    cv2.imshow("res", frame_det_data.detection_frame)
    cv2.waitKey(0)
