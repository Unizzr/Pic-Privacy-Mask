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
        
        self.face_cascade_default = None
        self.face_cascade_alt = None
        self.face_cascade_alt2 = None
        self.face_cascade_profile = None
        self.eye_cascade = None
        self.eye_tree_eyeglasses = None
        
        self._load_cascades()
        
        self._base_configs = {
            DetectionStrictness.LOOSE: {
                'scale_factor': 1.03,
                'min_neighbors': 2,
                'min_size': (15, 15),
                'aspect_ratio_min': 0.3,
                'aspect_ratio_max': 2.5,
                'require_eyes': False,
                'min_eyes': 0,
                'overlap_thresh': 0.6,
                'use_skin_filter': False,
                'use_edge_filter': False,
                'multi_scale': True
            },
            DetectionStrictness.BALANCED: {
                'scale_factor': 1.08,
                'min_neighbors': 4,
                'min_size': (25, 25),
                'aspect_ratio_min': 0.5,
                'aspect_ratio_max': 1.8,
                'require_eyes': False,
                'min_eyes': 0,
                'overlap_thresh': 0.4,
                'use_skin_filter': True,
                'use_edge_filter': True,
                'multi_scale': True
            },
            DetectionStrictness.STRICT: {
                'scale_factor': 1.12,
                'min_neighbors': 6,
                'min_size': (35, 35),
                'aspect_ratio_min': 0.6,
                'aspect_ratio_max': 1.5,
                'require_eyes': True,
                'min_eyes': 1,
                'overlap_thresh': 0.3,
                'use_skin_filter': True,
                'use_edge_filter': True,
                'multi_scale': False
            }
        }
        
        logger.info(f"人脸检测器初始化完成，灵敏度: {self.sensitivity}")
    
    def _strictness_to_sensitivity(self, strictness: DetectionStrictness) -> int:
        mapping = {
            DetectionStrictness.LOOSE: 80,
            DetectionStrictness.BALANCED: 50,
            DetectionStrictness.STRICT: 20
        }
        return mapping.get(strictness, 50)
    
    def _sensitivity_to_config(self, sensitivity: int) -> Dict:
        norm_sensitivity = (sensitivity - self.MIN_SENSITIVITY) / (self.MAX_SENSITIVITY - self.MIN_SENSITIVITY)
        
        config = {
            'scale_factor': 1.15 - norm_sensitivity * 0.12,
            'min_neighbors': int(8 - norm_sensitivity * 6),
            'min_size': (int(45 - norm_sensitivity * 30), int(45 - norm_sensitivity * 30)),
            'aspect_ratio_min': 0.6 - norm_sensitivity * 0.3,
            'aspect_ratio_max': 1.4 + norm_sensitivity * 1.1,
            'require_eyes': norm_sensitivity < 0.3,
            'min_eyes': 1 if norm_sensitivity < 0.3 else 0,
            'overlap_thresh': 0.25 + norm_sensitivity * 0.4,
            'use_skin_filter': norm_sensitivity < 0.7,
            'use_edge_filter': norm_sensitivity < 0.6,
            'multi_scale': norm_sensitivity > 0.3
        }
        
        config['min_neighbors'] = max(1, min(8, config['min_neighbors']))
        config['min_size'] = (max(10, config['min_size'][0]), max(10, config['min_size'][1]))
        
        return config
    
    def _load_cascades(self):
        cascade_files = {
            'face_default': 'haarcascade_frontalface_default.xml',
            'face_alt': 'haarcascade_frontalface_alt.xml',
            'face_alt2': 'haarcascade_frontalface_alt2.xml',
            'face_profile': 'haarcascade_profileface.xml',
            'eye': 'haarcascade_eye.xml',
            'eye_tree_eyeglasses': 'haarcascade_eye_tree_eyeglasses.xml'
        }
        
        loaded_count = 0
        
        for name, filename in cascade_files.items():
            path = cv2.data.haarcascades + filename
            if os.path.exists(path):
                cascade = cv2.CascadeClassifier(path)
                setattr(self, f'{name}_cascade' if 'face' not in name else name.replace('face_', 'face_cascade_'), cascade)
                logger.info(f"加载级联分类器成功: {filename}")
                loaded_count += 1
            else:
                logger.warning(f"级联分类器文件不存在: {path}")
        
        if loaded_count == 0:
            logger.error("没有成功加载任何级联分类器")
    
    def set_strictness(self, strictness: DetectionStrictness):
        self.strictness = strictness
        self.sensitivity = self._strictness_to_sensitivity(strictness)
        logger.info(f"检测严格度已设置为: {strictness.value}, 灵敏度: {self.sensitivity}")
    
    def set_sensitivity(self, sensitivity: int):
        self.sensitivity = max(self.MIN_SENSITIVITY, min(self.MAX_SENSITIVITY, sensitivity))
        logger.info(f"检测灵敏度已设置为: {self.sensitivity}")
    
    def get_sensitivity(self) -> int:
        return self.sensitivity
    
    def _get_config(self, sensitivity: int = None) -> Dict:
        if sensitivity is None:
            sensitivity = self.sensitivity
        return self._sensitivity_to_config(sensitivity)
    
    def _preprocess_image(self, gray: np.ndarray, sensitivity: int = None) -> np.ndarray:
        try:
            clahe_clip = 2.0 + (100 - (sensitivity or self.sensitivity)) / 50
            
            clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            return enhanced
        except Exception as e:
            logger.warning(f"图像预处理失败: {str(e)}")
            return gray
    
    def _skin_color_filter(self, image: np.ndarray, x: int, y: int, w: int, h: int) -> float:
        if len(image.shape) != 3:
            return 1.0
        
        try:
            roi = image[y:y+h, x:x+w]
            if roi.size == 0:
                return 0.0
            
            roi_ycrcb = cv2.cvtColor(roi, cv2.COLOR_RGB2YCrCb)
            
            y, cr, cb = cv2.split(roi_ycrcb)
            
            skin_mask = ((cr >= 133) & (cr <= 173) & 
                        (cb >= 77) & (cb <= 127))
            
            skin_ratio = np.sum(skin_mask) / skin_mask.size
            
            return skin_ratio
            
        except Exception as e:
            logger.warning(f"皮肤颜色过滤失败: {str(e)}")
            return 0.5
    
    def _edge_density_filter(self, gray: np.ndarray, x: int, y: int, w: int, h: int) -> float:
        try:
            roi = gray[y:y+h, x:x+w]
            if roi.size == 0:
                return 0.0
            
            edges = cv2.Sobel(roi, cv2.CV_64F, 1, 1, ksize=3)
            edges = np.abs(edges)
            
            edge_density = np.sum(edges > 50) / edges.size
            
            return edge_density
            
        except Exception as e:
            logger.warning(f"边缘密度过滤失败: {str(e)}")
            return 0.3
    
    def _validate_face_by_aspect_ratio(self, x: int, y: int, w: int, h: int,
                                         min_ratio: float = 0.5, max_ratio: float = 1.8) -> Tuple[bool, float]:
        ratio = w / h
        valid = min_ratio <= ratio <= max_ratio
        return valid, ratio
    
    def _detect_eyes_in_face(self, face_roi: np.ndarray, min_size_ratio: float = 0.08) -> int:
        eye_count = 0
        
        if self.eye_cascade is None and self.eye_tree_eyeglasses_cascade is None:
            return 0
        
        try:
            if len(face_roi.shape) == 3:
                gray_roi = cv2.cvtColor(face_roi, cv2.COLOR_RGB2GRAY)
            else:
                gray_roi = face_roi
            
            h, w = gray_roi.shape[:2]
            min_eye_size = (int(w * min_size_ratio), int(h * min_size_ratio))
            
            upper_face = gray_roi[:int(h * 0.6), :]
            
            if self.eye_cascade is not None:
                try:
                    eyes = self.eye_cascade.detectMultiScale(
                        upper_face,
                        scaleFactor=1.05,
                        minNeighbors=2,
                        minSize=min_eye_size
                    )
                    eye_count += len(eyes)
                except Exception:
                    pass
            
            if self.eye_tree_eyeglasses_cascade is not None and eye_count == 0:
                try:
                    eyes_glasses = self.eye_tree_eyeglasses_cascade.detectMultiScale(
                        upper_face,
                        scaleFactor=1.05,
                        minNeighbors=2,
                        minSize=min_eye_size
                    )
                    eye_count += len(eyes_glasses)
                except Exception:
                    pass
            
            return eye_count
            
        except Exception as e:
            logger.warning(f"眼睛检测失败: {str(e)}")
            return 0
    
    def _non_max_suppression(self, boxes: List[Tuple], 
                              overlap_thresh: float = 0.3,
                              use_confidence: bool = True) -> List[Tuple]:
        if len(boxes) == 0:
            return []
        
        if len(boxes[0]) == 4:
            boxes_with_conf = [(x, y, w, h, 1.0) for (x, y, w, h) in boxes]
        else:
            boxes_with_conf = boxes
        
        boxes_array = np.array(boxes_with_conf, dtype=np.float32)
        pick = []
        
        x1 = boxes_array[:, 0]
        y1 = boxes_array[:, 1]
        x2 = boxes_array[:, 0] + boxes_array[:, 2]
        y2 = boxes_array[:, 1] + boxes_array[:, 3]
        confidences = boxes_array[:, 4] if boxes_array.shape[1] > 4 else np.ones(len(boxes_array))
        area = (x2 - x1 + 1) * (y2 - y1 + 1)
        
        if use_confidence:
            idxs = np.argsort(confidences)
        else:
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
    
    def _detect_with_cascade(self, gray: np.ndarray, cascade,
                              scale_factor: float,
                              min_neighbors: int,
                              min_size: Tuple[int, int],
                              max_size: Optional[Tuple[int, int]] = None,
                              confidence_multiplier: float = 1.0) -> List[Tuple]:
        if cascade is None:
            return []
        
        try:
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
                confidence = min_neighbors * confidence_multiplier
                result.append((int(x), int(y), int(w), int(h), float(confidence)))
            
            return result
            
        except Exception as e:
            logger.error(f"级联检测失败: {str(e)}", exc_info=True)
            return []
    
    def _detect_at_multiple_scales(self, gray: np.ndarray, config: Dict,
                                    available_cascades: List, max_size: Tuple[int, int]) -> List[Tuple]:
        all_faces = []
        
        scales = [1.0, 0.8, 1.2] if config.get('multi_scale', False) else [1.0]
        
        for scale in scales:
            if scale != 1.0:
                new_size = (int(gray.shape[1] * scale), int(gray.shape[0] * scale))
                if min(new_size) < 50:
                    continue
                scaled_gray = cv2.resize(gray, new_size, interpolation=cv2.INTER_AREA)
            else:
                scaled_gray = gray
            
            for cascade, conf_mult, name in available_cascades:
                faces = self._detect_with_cascade(
                    scaled_gray, cascade,
                    scale_factor=config['scale_factor'],
                    min_neighbors=config['min_neighbors'],
                    min_size=(
                        max(10, int(config['min_size'][0] * scale)),
                        max(10, int(config['min_size'][1] * scale))
                    ),
                    max_size=(
                        int(max_size[0] * scale),
                        int(max_size[1] * scale)
                    ) if max_size else None,
                    confidence_multiplier=conf_mult * (1.0 if scale == 1.0 else 0.7)
                )
                
                if scale != 1.0:
                    faces = [
                        (int(x / scale), int(y / scale), int(w / scale), int(h / scale), conf)
                        for (x, y, w, h, conf) in faces
                    ]
                
                if faces:
                    logger.info(f"检测器 [{name}] 缩放 {scale:.1f}x 检测到 {len(faces)} 个人脸候选")
                    all_faces.extend(faces)
        
        return all_faces
    
    def detect_faces(self, image_array: np.ndarray,
                     scale_factor: Optional[float] = None,
                     min_neighbors: Optional[int] = None,
                     min_size: Optional[Tuple[int, int]] = None,
                     strictness: Optional[DetectionStrictness] = None,
                     sensitivity: Optional[int] = None) -> List[Tuple[int, int, int, int]]:
        try:
            if sensitivity is not None:
                config = self._sensitivity_to_config(sensitivity)
            elif strictness is not None:
                config = self._base_configs[strictness].copy()
                self.strictness = strictness
            else:
                config = self._get_config()
            
            if scale_factor is not None:
                config['scale_factor'] = scale_factor
            if min_neighbors is not None:
                config['min_neighbors'] = min_neighbors
            if min_size is not None:
                config['min_size'] = min_size
            
            available_cascades = []
            if self.face_cascade_default is not None:
                available_cascades.append((self.face_cascade_default, 1.0, "default"))
            if self.face_cascade_alt is not None:
                available_cascades.append((self.face_cascade_alt, 1.2, "alt"))
            if self.face_cascade_alt2 is not None:
                available_cascades.append((self.face_cascade_alt2, 1.1, "alt2"))
            if self.face_cascade_profile is not None:
                available_cascades.append((self.face_cascade_profile, 0.9, "profile"))
            
            if not available_cascades:
                logger.error("没有可用的人脸检测器")
                return []
            
            if len(image_array.shape) == 3:
                gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
            else:
                gray = image_array
            
            img_h, img_w = gray.shape[:2]
            max_size = (int(img_w * 0.95), int(img_h * 0.95))
            
            enhanced = self._preprocess_image(gray, sensitivity or self.sensitivity)
            
            all_faces = self._detect_at_multiple_scales(enhanced, config, available_cascades, max_size)
            
            if config.get('multi_scale', True):
                flipped = cv2.flip(enhanced, 1)
                for cascade, conf_mult, name in available_cascades:
                    if "profile" in name:
                        flipped_faces = self._detect_with_cascade(
                            flipped, cascade,
                            scale_factor=config['scale_factor'],
                            min_neighbors=config['min_neighbors'],
                            min_size=config['min_size'],
                            max_size=max_size,
                            confidence_multiplier=conf_mult * 0.8
                        )
                        
                        for (x, y, w, h, conf) in flipped_faces:
                            flipped_x = img_w - x - w
                            all_faces.append((flipped_x, y, w, h, conf))
            
            if not all_faces:
                logger.info("未检测到任何人脸候选")
                return []
            
            logger.info(f"总共检测到 {len(all_faces)} 个人脸候选")
            
            all_faces = self._non_max_suppression(all_faces, overlap_thresh=config['overlap_thresh'])
            
            validated_faces = []
            for (x, y, w, h) in all_faces:
                aspect_valid, ratio = self._validate_face_by_aspect_ratio(
                    x, y, w, h,
                    min_ratio=config['aspect_ratio_min'],
                    max_ratio=config['aspect_ratio_max']
                )
                
                if not aspect_valid:
                    logger.info(f"过滤宽高比异常的检测框: ({x}, {y}) {w}x{h}, 比例={ratio:.2f}")
                    continue
                
                if config.get('use_skin_filter', False):
                    skin_ratio = self._skin_color_filter(image_array, x, y, w, h)
                    if skin_ratio < 0.1:
                        logger.info(f"过滤皮肤颜色不匹配的检测框: ({x}, {y}) {w}x{h}, 皮肤比例={skin_ratio:.2f}")
                        continue
                
                if config.get('use_edge_filter', False):
                    edge_density = self._edge_density_filter(gray, x, y, w, h)
                    if edge_density < 0.02:
                        logger.info(f"过滤边缘密度过低的检测框: ({x}, {y}) {w}x{h}, 边缘密度={edge_density:.3f}")
                        continue
                
                if config.get('require_eyes', False):
                    face_roi = image_array[y:y+h, x:x+w]
                    eye_count = self._detect_eyes_in_face(face_roi)
                    
                    min_eyes = config.get('min_eyes', 0)
                    if eye_count < min_eyes:
                        logger.info(f"过滤无足够眼睛的检测框: ({x}, {y}) {w}x{h}, 眼睛数={eye_count}")
                        continue
                
                validated_faces.append((x, y, w, h))
            
            validated_faces = self._non_max_suppression(
                validated_faces, 
                overlap_thresh=0.15,
                use_confidence=False
            )
            
            logger.info(f"最终验证通过 {len(validated_faces)} 个人脸")
            return validated_faces
            
        except Exception as e:
            logger.error(f"人脸检测失败: {str(e)}", exc_info=True)
            return []
    
    def detect_eyes(self, image_array: np.ndarray,
                    scale_factor: float = 1.05,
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
            
            eyes = []
            
            if self.eye_cascade is not None:
                eyes1 = self.eye_cascade.detectMultiScale(
                    gray,
                    scaleFactor=scale_factor,
                    minNeighbors=min_neighbors,
                    minSize=min_size
                )
                eyes.extend(eyes1)
            
            if self.eye_tree_eyeglasses_cascade is not None:
                eyes2 = self.eye_tree_eyeglasses_cascade.detectMultiScale(
                    gray,
                    scaleFactor=scale_factor,
                    minNeighbors=min_neighbors,
                    minSize=min_size
                )
                eyes.extend(eyes2)
            
            result = []
            seen = set()
            for (x, y, w, h) in eyes:
                key = (x, y, w, h)
                if key not in seen:
                    seen.add(key)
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
                    'min_neighbors': 3,
                    'min_size': (int(w * 0.08), int(h * 0.08))
                }
                face_eye_params.update(eye_params)
                
                eyes = self.detect_eyes(face_roi, **face_eye_params)
                
                for (ex, ey, ew, eh) in eyes:
                    eye_y_ratio = (ey + eh/2) / h
                    if eye_y_ratio < 0.65:
                        all_eyes.append((x + ex, y + ey, ew, eh))
            
            valid_eyes = []
            for eye in all_eyes:
                ex, ey, ew, eh = eye
                for (fx, fy, fw, fh) in faces:
                    if fx <= ex and fx + fw >= ex + ew and fy <= ey and fy + fh >= ey + eh:
                        valid_eyes.append(eye)
                        break
            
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
        return (self.face_cascade_default is not None or 
                self.face_cascade_alt is not None or 
                self.face_cascade_alt2 is not None)
