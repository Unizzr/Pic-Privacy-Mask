import os
import re
import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Union
from enum import Enum

from .utils import get_logger


logger = get_logger(__name__)


class TextPattern(Enum):
    ID_CARD = "id_card"
    PHONE = "phone"
    LICENSE_PLATE = "license_plate"
    ALL = "all"


class TextDetector:
    ID_CARD_PATTERN = re.compile(r'\b[1-9]\d{5}(18|19|20)\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])\d{3}[\dXx]\b')
    ID_CARD_PATTERN_SHORT = re.compile(r'\b[1-9]\d{7}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])\d{3}\b')
    
    PHONE_PATTERN = re.compile(r'\b1[3-9]\d{9}\b')
    
    LICENSE_PLATE_PATTERN = re.compile(
        r'\b[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼使领][A-Z][A-Z0-9]{5}[A-Z0-9挂学警港澳]?\b'
    )
    LICENSE_PLATE_PATTERN_NEW = re.compile(
        r'\b[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼][A-Z][A-Z0-9]{6}\b'
    )
    
    def __init__(self):
        self._use_tesseract = False
        self._pytesseract = None
        self._init_ocr_engine()
        
        self._pattern_configs = {
            TextPattern.ID_CARD: {
                'patterns': [self.ID_CARD_PATTERN, self.ID_CARD_PATTERN_SHORT],
                'padding': 10,
                'label': '身份证号'
            },
            TextPattern.PHONE: {
                'patterns': [self.PHONE_PATTERN],
                'padding': 8,
                'label': '手机号'
            },
            TextPattern.LICENSE_PLATE: {
                'patterns': [self.LICENSE_PLATE_PATTERN, self.LICENSE_PLATE_PATTERN_NEW],
                'padding': 10,
                'label': '车牌号'
            }
        }
        
        logger.info(f"文本检测器初始化完成，OCR引擎状态: {'Tesseract可用' if self._use_tesseract else '仅OpenCV预处理'}")
    
    def _init_ocr_engine(self):
        try:
            import pytesseract
            self._pytesseract = pytesseract
            self._use_tesseract = True
            logger.info("Tesseract OCR引擎加载成功")
        except ImportError:
            logger.warning("pytesseract未安装，将使用备选方案")
            self._use_tesseract = False
    
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        kernel = np.ones((1, 1), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        return binary
    
    def _match_patterns(self, text: str, patterns: List[re.Pattern]) -> List[Tuple[int, int, str]]:
        matches = []
        for pattern in patterns:
            for match in pattern.finditer(text):
                matches.append((match.start(), match.end(), match.group()))
        return matches
    
    def _detect_with_tesseract(self, image: np.ndarray, 
                                target_patterns: List[TextPattern] = None) -> List[Tuple[int, int, int, int, str, str]]:
        if not self._use_tesseract:
            return []
        
        try:
            preprocessed = self._preprocess_image(image)
            
            data = self._pytesseract.image_to_data(
                preprocessed, 
                lang='chi_sim+eng',
                output_type=self._pytesseract.Output.DICT
            )
            
            if target_patterns is None:
                target_patterns = [TextPattern.ALL]
            
            results = []
            n_boxes = len(data['level'])
            
            for i in range(n_boxes):
                if int(data['conf'][i]) < 0:
                    continue
                
                text = data['text'][i].strip()
                if not text:
                    continue
                
                x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
                
                matched_patterns = self._check_text_against_patterns(text, target_patterns)
                
                for pattern_type, matched_text in matched_patterns:
                    padding = self._pattern_configs.get(pattern_type, {}).get('padding', 5)
                    
                    x_padded = max(0, x - padding)
                    y_padded = max(0, y - padding)
                    w_padded = w + 2 * padding
                    h_padded = h + 2 * padding
                    
                    img_h, img_w = image.shape[:2]
                    x_padded = min(x_padded, img_w - 1)
                    y_padded = min(y_padded, img_h - 1)
                    w_padded = min(w_padded, img_w - x_padded)
                    h_padded = min(h_padded, img_h - y_padded)
                    
                    results.append((
                        x_padded, y_padded, w_padded, h_padded,
                        pattern_type.value,
                        matched_text
                    ))
            
            logger.info(f"Tesseract OCR检测到 {len(results)} 个敏感文本区域")
            return results
            
        except Exception as e:
            logger.error(f"Tesseract OCR检测失败: {str(e)}", exc_info=True)
            return []
    
    def _check_text_against_patterns(self, text: str, 
                                      target_patterns: List[TextPattern]) -> List[Tuple[TextPattern, str]]:
        matches = []
        
        if TextPattern.ALL in target_patterns:
            patterns_to_check = [TextPattern.ID_CARD, TextPattern.PHONE, TextPattern.LICENSE_PLATE]
        else:
            patterns_to_check = target_patterns
        
        for pattern_type in patterns_to_check:
            config = self._pattern_configs.get(pattern_type)
            if not config:
                continue
            
            for pattern in config['patterns']:
                found = pattern.findall(text)
                for match in found:
                    if isinstance(match, tuple):
                        match_text = ''.join(match)
                    else:
                        match_text = match
                    matches.append((pattern_type, match_text))
        
        return matches
    
    def _detect_with_contours(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        try:
            preprocessed = self._preprocess_image(image)
            
            contours, _ = cv2.findContours(
                preprocessed, 
                cv2.RETR_EXTERNAL, 
                cv2.CHAIN_APPROX_SIMPLE
            )
            
            candidate_regions = []
            img_h, img_w = image.shape[:2]
            
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                
                aspect_ratio = w / h if h > 0 else 0
                area = w * h
                
                if (area > 100 and 
                    0.1 < aspect_ratio < 10 and 
                    w > 10 and h > 5 and
                    h < img_h * 0.5 and w < img_w * 0.8):
                    candidate_regions.append((x, y, w, h))
            
            return candidate_regions
            
        except Exception as e:
            logger.error(f"轮廓检测失败: {str(e)}", exc_info=True)
            return []
    
    def detect_text_regions(self, image: np.ndarray,
                             patterns: Optional[List[TextPattern]] = None,
                             use_ocr: bool = True) -> List[Tuple[int, int, int, int, str, str]]:
        if patterns is None:
            patterns = [TextPattern.ALL]
        
        all_results = []
        
        if use_ocr and self._use_tesseract:
            ocr_results = self._detect_with_tesseract(image, patterns)
            all_results.extend(ocr_results)
        
        if not all_results:
            contour_regions = self._detect_with_contours(image)
            logger.info(f"轮廓检测找到 {len(contour_regions)} 个候选文本区域")
            
            for (x, y, w, h) in contour_regions:
                all_results.append((x, y, w, h, "text", "未知文本"))
        
        all_results = self._deduplicate_regions(all_results)
        
        logger.info(f"文本检测完成，共找到 {len(all_results)} 个区域")
        return all_results
    
    def _deduplicate_regions(self, regions: List[Tuple], 
                              overlap_thresh: float = 0.3) -> List[Tuple]:
        if len(regions) == 0:
            return []
        
        boxes = []
        for region in regions:
            if len(region) >= 4:
                x, y, w, h = region[:4]
                pattern = region[4] if len(region) > 4 else "text"
                text = region[5] if len(region) > 5 else ""
                boxes.append((x, y, w, h, pattern, text))
        
        if len(boxes) == 0:
            return []
        
        boxes_array = np.array([(b[0], b[1], b[2], b[3]) for b in boxes], dtype=np.float32)
        x1 = boxes_array[:, 0]
        y1 = boxes_array[:, 1]
        x2 = boxes_array[:, 0] + boxes_array[:, 2]
        y2 = boxes_array[:, 1] + boxes_array[:, 3]
        area = (x2 - x1 + 1) * (y2 - y1 + 1)
        
        idxs = np.argsort(area)[::-1]
        pick = []
        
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
            result.append(boxes[i])
        
        return result
    
    def detect_id_card(self, image: np.ndarray) -> List[Tuple[int, int, int, int, str, str]]:
        return self.detect_text_regions(image, [TextPattern.ID_CARD])
    
    def detect_phone(self, image: np.ndarray) -> List[Tuple[int, int, int, int, str, str]]:
        return self.detect_text_regions(image, [TextPattern.PHONE])
    
    def detect_license_plate(self, image: np.ndarray) -> List[Tuple[int, int, int, int, str, str]]:
        return self.detect_text_regions(image, [TextPattern.LICENSE_PLATE])
    
    def is_available(self) -> bool:
        return self._use_tesseract
    
    def get_pattern_label(self, pattern_value: str) -> str:
        try:
            pattern = TextPattern(pattern_value)
            return self._pattern_configs.get(pattern, {}).get('label', pattern_value)
        except ValueError:
            return pattern_value
