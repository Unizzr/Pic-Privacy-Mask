import os
import cv2
import numpy as np
from typing import List, Tuple, Optional

from .utils import get_logger


logger = get_logger(__name__)


class FaceDetector:
    def __init__(self):
        self.face_cascade = None
        self.face_cascade_alt2 = None
        self.eye_cascade = None
        self.profile_cascade = None
        self._load_cascades()
    
    def _load_cascades(self):
        try:
            face_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            face_alt2_path = cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml'
            eye_cascade_path = cv2.data.haarcascades + 'haarcascade_eye.xml'
            profile_cascade_path = cv2.data.haarcascades + 'haarcascade_profileface.xml'
            
            if os.path.exists(face_cascade_path):
                self.face_cascade = cv2.CascadeClassifier(face_cascade_path)
                logger.info(f"人脸检测器加载成功: {face_cascade_path}")
            else:
                logger.warning(f"人脸级联分类器文件不存在: {face_cascade_path}")
            
            if os.path.exists(face_alt2_path):
                self.face_cascade_alt2 = cv2.CascadeClassifier(face_alt2_path)
                logger.info(f"备用人脸检测器加载成功: {face_alt2_path}")
            
            if os.path.exists(eye_cascade_path):
                self.eye_cascade = cv2.CascadeClassifier(eye_cascade_path)
                logger.info(f"眼睛检测器加载成功: {eye_cascade_path}")
            else:
                logger.warning(f"眼睛级联分类器文件不存在: {eye_cascade_path}")
            
            if os.path.exists(profile_cascade_path):
                self.profile_cascade = cv2.CascadeClassifier(profile_cascade_path)
                logger.info(f"侧面人脸检测器加载成功: {profile_cascade_path}")
                
        except Exception as e:
            logger.error(f"加载级联分类器失败: {str(e)}", exc_info=True)
    
    def _validate_face_by_aspect_ratio(self, x: int, y: int, w: int, h: int, 
                                         min_ratio: float = 0.6, max_ratio: float = 1.5) -> bool:
        ratio = w / h
        return min_ratio <= ratio <= max_ratio
    
    def _validate_face_by_eyes(self, face_roi: np.ndarray, min_eyes: int = 1) -> bool:
        if self.eye_cascade is None:
            return True
        
        try:
            if len(face_roi.shape) == 3:
                gray_roi = cv2.cvtColor(face_roi, cv2.COLOR_RGB2GRAY)
            else:
                gray_roi = face_roi
            
            eyes = self.eye_cascade.detectMultiScale(
                gray_roi,
                scaleFactor=1.1,
                minNeighbors=3,
                minSize=(int(face_roi.shape[1] * 0.08), int(face_roi.shape[0] * 0.08))
            )
            
            valid_eyes = []
            face_height = face_roi.shape[0]
            face_width = face_roi.shape[1]
            
            for (ex, ey, ew, eh) in eyes:
                eye_center_y = ey + eh / 2
                if eye_center_y < face_height * 0.6:
                    valid_eyes.append((ex, ey, ew, eh))
            
            return len(valid_eyes) >= min_eyes
            
        except Exception as e:
            logger.warning(f"眼睛验证失败: {str(e)}")
            return True
    
    def _non_max_suppression(self, boxes: List[Tuple[int, int, int, int]], 
                              overlap_thresh: float = 0.3) -> List[Tuple[int, int, int, int]]:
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
        
        return [tuple(map(int, boxes_array[i])) for i in pick]
    
    def _detect_faces_with_cascade(self, gray: np.ndarray, cascade, 
                                    scale_factor: float = 1.1,
                                    min_neighbors: int = 8,
                                    min_size: Tuple[int, int] = (60, 60),
                                    max_size: Optional[Tuple[int, int]] = None) -> List[Tuple[int, int, int, int]]:
        try:
            if cascade is None:
                return []
            
            detect_kwargs = {
                'scaleFactor': scale_factor,
                'minNeighbors': min_neighbors,
                'minSize': min_size
            }
            
            if max_size:
                detect_kwargs['maxSize'] = max_size
            
            faces = cascade.detectMultiScale(gray, **detect_kwargs)
            
            result = []
            for (x, y, w, h) in faces:
                result.append((int(x), int(y), int(w), int(h)))
            
            return result
            
        except Exception as e:
            logger.error(f"人脸检测失败: {str(e)}", exc_info=True)
            return []
    
    def detect_faces(self, image_array: np.ndarray, 
                     scale_factor: float = 1.05,
                     min_neighbors: int = 8,
                     min_size: Tuple[int, int] = (60, 60),
                     validate: bool = True) -> List[Tuple[int, int, int, int]]:
        try:
            if self.face_cascade is None:
                logger.error("人脸检测器未加载")
                return []
            
            if len(image_array.shape) == 3:
                gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
            else:
                gray = image_array
            
            img_h, img_w = gray.shape[:2]
            max_size = (int(img_w * 0.9), int(img_h * 0.9))
            
            all_faces = []
            
            faces_default = self._detect_faces_with_cascade(
                gray, self.face_cascade,
                scale_factor=scale_factor,
                min_neighbors=min_neighbors,
                min_size=min_size,
                max_size=max_size
            )
            all_faces.extend(faces_default)
            
            if self.face_cascade_alt2:
                faces_alt2 = self._detect_faces_with_cascade(
                    gray, self.face_cascade_alt2,
                    scale_factor=scale_factor,
                    min_neighbors=min_neighbors,
                    min_size=min_size,
                    max_size=max_size
                )
                all_faces.extend(faces_alt2)
            
            if self.profile_cascade:
                faces_profile = self._detect_faces_with_cascade(
                    gray, self.profile_cascade,
                    scale_factor=scale_factor,
                    min_neighbors=min_neighbors,
                    min_size=min_size,
                    max_size=max_size
                )
                all_faces.extend(faces_profile)
            
            if not all_faces:
                logger.info("未检测到人脸")
                return []
            
            all_faces = self._non_max_suppression(all_faces, overlap_thresh=0.3)
            
            if validate:
                validated_faces = []
                for (x, y, w, h) in all_faces:
                    if not self._validate_face_by_aspect_ratio(x, y, w, h):
                        logger.info(f"过滤宽高比异常的检测框: ({x}, {y}) {w}x{h}")
                        continue
                    
                    face_roi = image_array[y:y+h, x:x+w]
                    if not self._validate_face_by_eyes(face_roi, min_eyes=1):
                        logger.info(f"过滤无眼睛验证的检测框: ({x}, {y}) {w}x{h}")
                        continue
                    
                    validated_faces.append((x, y, w, h))
                
                all_faces = validated_faces
            
            all_faces = self._non_max_suppression(all_faces, overlap_thresh=0.1)
            
            logger.info(f"检测到 {len(all_faces)} 个有效人脸")
            return all_faces
            
        except Exception as e:
            logger.error(f"人脸检测失败: {str(e)}", exc_info=True)
            return []
    
    def detect_eyes(self, image_array: np.ndarray,
                    scale_factor: float = 1.1,
                    min_neighbors: int = 5,
                    min_size: Tuple[int, int] = (15, 15)) -> List[Tuple[int, int, int, int]]:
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
                
                face_eye_params = {
                    'scale_factor': 1.05,
                    'min_neighbors': 5,
                    'min_size': (int(w * 0.1), int(h * 0.1))
                }
                face_eye_params.update(eye_params)
                
                eyes = self.detect_eyes(face_roi, **face_eye_params)
                
                for (ex, ey, ew, eh) in eyes:
                    eye_y_ratio = (ey + eh/2) / h
                    if eye_y_ratio < 0.6:
                        all_eyes.append((x + ex, y + ey, ew, eh))
            
            valid_eyes = []
            for eye in all_eyes:
                ex, ey, ew, eh = eye
                is_valid = True
                for (fx, fy, fw, fh) in faces:
                    if fx <= ex and fx + fw >= ex + ew and fy <= ey and fy + fh >= ey + eh:
                        break
                else:
                    is_valid = False
                
                if is_valid:
                    valid_eyes.append(eye)
            
            all_regions = []
            for face in faces:
                all_regions.append(face)
            
            logger.info(f"人脸检测完成: {len(faces)} 个人脸, {len(valid_eyes)} 个眼睛")
            return {
                'faces': faces,
                'eyes': valid_eyes,
                'all_regions': all_regions
            }
            
        except Exception as e:
            logger.error(f"人脸和眼睛检测失败: {str(e)}", exc_info=True)
            return {'faces': [], 'eyes': [], 'all_regions': []}
    
    def is_available(self) -> bool:
        return self.face_cascade is not None
