import os
import cv2
import numpy as np
from typing import List, Tuple, Optional

from .utils import get_logger


logger = get_logger(__name__)


class FaceDetector:
    def __init__(self):
        self.face_cascade = None
        self.eye_cascade = None
        self._load_cascades()
    
    def _load_cascades(self):
        try:
            face_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            eye_cascade_path = cv2.data.haarcascades + 'haarcascade_eye.xml'
            
            if os.path.exists(face_cascade_path):
                self.face_cascade = cv2.CascadeClassifier(face_cascade_path)
                logger.info(f"人脸检测器加载成功: {face_cascade_path}")
            else:
                logger.warning(f"人脸级联分类器文件不存在: {face_cascade_path}")
            
            if os.path.exists(eye_cascade_path):
                self.eye_cascade = cv2.CascadeClassifier(eye_cascade_path)
                logger.info(f"眼睛检测器加载成功: {eye_cascade_path}")
            else:
                logger.warning(f"眼睛级联分类器文件不存在: {eye_cascade_path}")
                
        except Exception as e:
            logger.error(f"加载级联分类器失败: {str(e)}", exc_info=True)
    
    def detect_faces(self, image_array: np.ndarray, 
                     scale_factor: float = 1.1,
                     min_neighbors: int = 5,
                     min_size: Tuple[int, int] = (30, 30)) -> List[Tuple[int, int, int, int]]:
        try:
            if self.face_cascade is None:
                logger.error("人脸检测器未加载")
                return []
            
            if len(image_array.shape) == 3:
                gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
            else:
                gray = image_array
            
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=scale_factor,
                minNeighbors=min_neighbors,
                minSize=min_size
            )
            
            result = []
            for (x, y, w, h) in faces:
                result.append((int(x), int(y), int(w), int(h)))
            
            logger.info(f"检测到 {len(result)} 个人脸")
            return result
            
        except Exception as e:
            logger.error(f"人脸检测失败: {str(e)}", exc_info=True)
            return []
    
    def detect_eyes(self, image_array: np.ndarray,
                    scale_factor: float = 1.1,
                    min_neighbors: int = 3,
                    min_size: Tuple[int, int] = (10, 10)) -> List[Tuple[int, int, int, int]]:
        try:
            if self.eye_cascade is None:
                logger.error("眼睛检测器未加载")
                return []
            
            if len(image_array.shape) == 3:
                gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
            else:
                gray = image_array
            
            eyes = self.eye_cascade.detectMultiScale(
                gray,
                scaleFactor=scale_factor,
                minNeighbors=min_neighbors,
                minSize=min_size
            )
            
            result = []
            for (x, y, w, h) in eyes:
                result.append((int(x), int(y), int(w), int(h)))
            
            logger.info(f"检测到 {len(result)} 个眼睛")
            return result
            
        except Exception as e:
            logger.error(f"眼睛检测失败: {str(e)}", exc_info=True)
            return []
    
    def detect_faces_and_eyes(self, image_array: np.ndarray,
                               face_params: Optional[dict] = None,
                               eye_params: Optional[dict] = None) -> dict:
        try:
            face_params = face_params or {}
            eye_params = eye_params or {}
            
            faces = self.detect_faces(image_array, **face_params)
            all_eyes = []
            
            for (x, y, w, h) in faces:
                face_roi = image_array[y:y+h, x:x+w]
                eyes = self.detect_eyes(face_roi, **eye_params)
                
                for (ex, ey, ew, eh) in eyes:
                    all_eyes.append((x + ex, y + ey, ew, eh))
            
            return {
                'faces': faces,
                'eyes': all_eyes,
                'all_regions': faces + all_eyes
            }
            
        except Exception as e:
            logger.error(f"人脸和眼睛检测失败: {str(e)}", exc_info=True)
            return {'faces': [], 'eyes': [], 'all_regions': []}
    
    def is_available(self) -> bool:
        return self.face_cascade is not None
