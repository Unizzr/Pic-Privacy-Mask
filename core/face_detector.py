import os
import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Union
from enum import Enum

from .utils import get_logger


logger = get_logger(__name__)


class DetectionStrictness(Enum):
    LOOSE = "loose"
    BALANCED = "balanced"
    STRICT = "strict"


class DetectionMode(Enum):
    FACE_ONLY = "face_only"
    TEXT_ONLY = "text_only"
    BOTH = "both"


class FaceDetector:
    MIN_SENSITIVITY = 0
    MAX_SENSITIVITY = 100
    DEFAULT_SENSITIVITY = 50
    
    def __init__(self, strictness: DetectionStrictness = DetectionStrictness.BALANCED,
                 sensitivity: int = None):
        self.strictness = strictness
        
        if sensitivity is None:
            self.sensitivity = self._strictness_to_sensitivity(strictness)
        else:
            self.sensitivity = max(self.MIN_SENSITIVITY, min(self.MAX_SENSITIVITY, sensitivity))
        
        self.face_cascade = None
        self.face_cascade_alt = None
        self._load_cascades()
        
        logger.info(f"人脸检测器初始化完成，灵敏度: {self.sensitivity}")
    
    def _strictness_to_sensitivity(self, strictness: DetectionStrictness) -> int:
        mapping = {
            DetectionStrictness.LOOSE: 80,
            DetectionStrictness.BALANCED: 50,
            DetectionStrictness.STRICT: 20
        }
        return mapping.get(strictness, 50)
    
    def _sensitivity_to_params(self, sensitivity: int) -> Dict:
        norm = (sensitivity - self.MIN_SENSITIVITY) / (self.MAX_SENSITIVITY - self.MIN_SENSITIVITY)
        
        params = {
            'scale_factor': 1.15 - norm * 0.12,
            'min_neighbors': int(8 - norm * 6),
            'min_size': int(40 - norm * 25),
        }
        
        params['min_neighbors'] = max(2, min(8, params['min_neighbors']))
        params['min_size'] = max(15, params['min_size'])
        
        return params
    
    def _load_cascades(self):
        default_xml = 'haarcascade_frontalface_default.xml'
        alt_xml = 'haarcascade_frontalface_alt.xml'
        
        default_path = cv2.data.haarcascades + default_xml
        alt_path = cv2.data.haarcascades + alt_xml
        
        if os.path.exists(default_path):
            self.face_cascade = cv2.CascadeClassifier(default_path)
            logger.info(f"加载级联分类器成功: {default_xml}")
        else:
            logger.warning(f"级联分类器文件不存在: {default_path}")
        
        if os.path.exists(alt_path):
            self.face_cascade_alt = cv2.CascadeClassifier(alt_path)
            logger.info(f"加载级联分类器成功: {alt_xml}")
        else:
            logger.warning(f"级联分类器文件不存在: {alt_path}")
        
        if self.face_cascade is None and self.face_cascade_alt is None:
            logger.error("没有成功加载任何人脸检测器")
    
    def set_strictness(self, strictness: DetectionStrictness):
        self.strictness = strictness
        self.sensitivity = self._strictness_to_sensitivity(strictness)
        logger.info(f"检测严格度已设置为: {strictness.value}, 灵敏度: {self.sensitivity}")
    
    def set_sensitivity(self, sensitivity: int):
        self.sensitivity = max(self.MIN_SENSITIVITY, min(self.MAX_SENSITIVITY, sensitivity))
        logger.info(f"检测灵敏度已设置为: {self.sensitivity}")
    
    def get_sensitivity(self) -> int:
        return self.sensitivity
    
    def _non_max_suppression(self, boxes: List[Tuple], overlap_thresh: float = 0.3) -> List[Tuple]:
        if len(boxes) == 0:
            return []
        
        boxes_array = np.array(boxes, dtype=np.float32)
        pick = []
        
        x1 = boxes_array[:, 0]
        y1 = boxes_array[:, 1]
        x2 = boxes_array[:, 0] + boxes_array[:, 2]
        y2 = boxes_array[:, 1] + boxes_array[:, 3]
        area = (x2 - x1 + 1) * (y2 - y1 + 1)
        
        idxs = np.argsort(y2)
        
        while len(idxs) > 0:
            last = len(idxs) - 1
            i = idxs[last]
            pick.append(i)
            
            xx1 = np.maximum(x1[i], x1[idxs[:last]])
            yy1 = np.maximum(y1[i], y1[idxs[:last]])
            xx2 = np.minimum(x2[i], x2[idxs[:last]])
            yy2 = np.minimum(y2[i], y2[idxs[:last]])
            
            w = np.maximum(0, xx2 - xx1 + 1)
            h = np.maximum(0, yy2 - yy1 + 1)
            
            overlap = (w * h) / area[idxs[:last]]
            
            idxs = np.delete(idxs, np.concatenate(([last], np.where(overlap > overlap_thresh)[0])))
        
        result = []
        for i in pick:
            box = boxes_array[i]
            result.append((int(box[0]), int(box[1]), int(box[2]), int(box[3])))
        
        return result
    
    def detect_faces(self, image_array: np.ndarray,
                     scale_factor: Optional[float] = None,
                     min_neighbors: Optional[int] = None,
                     min_size: Optional[Tuple[int, int]] = None,
                     strictness: Optional[DetectionStrictness] = None,
                     sensitivity: Optional[int] = None) -> List[Tuple[int, int, int, int]]:
        try:
            if sensitivity is not None:
                params = self._sensitivity_to_params(sensitivity)
            elif strictness is not None:
                params = self._sensitivity_to_params(self._strictness_to_sensitivity(strictness))
                self.strictness = strictness
            else:
                params = self._sensitivity_to_params(self.sensitivity)
            
            if scale_factor is not None:
                params['scale_factor'] = scale_factor
            if min_neighbors is not None:
                params['min_neighbors'] = min_neighbors
            if min_size is not None:
                params['min_size'] = min_size[0] if isinstance(min_size, tuple) else min_size
            
            cascade = self.face_cascade if self.face_cascade is not None else self.face_cascade_alt
            if cascade is None:
                logger.error("没有可用的人脸检测器")
                return []
            
            if len(image_array.shape) == 3:
                gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
            else:
                gray = image_array
            
            min_size_val = (params['min_size'], params['min_size'])
            
            faces = cascade.detectMultiScale(
                gray,
                scaleFactor=params['scale_factor'],
                minNeighbors=params['min_neighbors'],
                minSize=min_size_val
            )
            
            if len(faces) == 0:
                logger.info("未检测到任何人脸")
                return []
            
            faces_list = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]
            
            faces_list = self._non_max_suppression(faces_list, overlap_thresh=0.3)
            
            logger.info(f"检测到 {len(faces_list)} 个人脸")
            return faces_list
            
        except Exception as e:
            logger.error(f"人脸检测失败: {str(e)}", exc_info=True)
            return []
    
    def detect_faces_and_eyes(self, image_array: np.ndarray,
                               face_params: Optional[dict] = None,
                               eye_params: Optional[dict] = None) -> dict:
        try:
            face_params = face_params or {}
            
            faces = self.detect_faces(image_array, **face_params)
            
            logger.info(f"人脸检测完成: {len(faces)} 个人脸")
            return {
                'faces': faces,
                'eyes': [],
                'all_regions': faces
            }
            
        except Exception as e:
            logger.error(f"人脸检测失败: {str(e)}", exc_info=True)
            return {'faces': [], 'eyes': [], 'all_regions': []}
    
    def is_available(self) -> bool:
        return self.face_cascade is not None or self.face_cascade_alt is not None
