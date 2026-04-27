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
    ID_CARD_PATTERN = re.compile(r'[1-9]\d{5}(18|19|20)\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])\d{3}[\dXx]')
    ID_CARD_PATTERN_SHORT = re.compile(r'[1-9]\d{7}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])\d{3}')
    
    PHONE_PATTERN = re.compile(r'1[3-9]\d{9}')
    
    LICENSE_PLATE_PATTERN = re.compile(
        r'[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼使领][A-Z][A-Z0-9]{4,5}[A-Z0-9挂学警港澳]?'
    )
    LICENSE_PLATE_PATTERN_NEW = re.compile(
        r'[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼][A-Z][A-Z0-9]{6}'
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
        
        logger.info(f"文本检测器初始化完成，OCR引擎状态: {'Tesseract可用' if self._use_tesseract else '仅轮廓检测'}")
    
    def _init_ocr_engine(self):
        try:
            import pytesseract
            self._pytesseract = pytesseract
            self._use_tesseract = True
            logger.info("Tesseract OCR引擎加载成功")
        except ImportError:
            logger.warning("pytesseract未安装，文本检测将只能检测可能的文本区域")
            self._use_tesseract = False
    
    def _preprocess_for_ocr(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        height, width = gray.shape
        if height < 100 or width < 100:
            scale = max(2.0, 300.0 / min(height, width))
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        return binary
    
    def _preprocess_for_contour(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        return binary
    
    def _match_patterns_in_text(self, text: str, target_patterns: List[TextPattern]) -> List[Tuple[TextPattern, str]]:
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
    
    def _detect_with_tesseract(self, image: np.ndarray, 
                                target_patterns: List[TextPattern] = None) -> List[Tuple[int, int, int, int, str, str]]:
        if not self._use_tesseract:
            return []
        
        try:
            preprocessed = self._preprocess_for_ocr(image)
            
            data = self._pytesseract.image_to_data(
                preprocessed, 
                lang='chi_sim+eng',
                output_type=self._pytesseract.Output.DICT
            )
            
            if target_patterns is None:
                target_patterns = [TextPattern.ALL]
            
            results = []
            n_boxes = len(data['level'])
            
            orig_h, orig_w = image.shape[:2]
            proc_h, proc_w = preprocessed.shape[:2]
            scale_x = orig_w / proc_w if proc_w > 0 else 1.0
            scale_y = orig_h / proc_h if proc_h > 0 else 1.0
            
            for i in range(n_boxes):
                conf = int(data['conf'][i])
                if conf < 0 or conf > 100:
                    continue
                
                text = data['text'][i].strip()
                if not text or len(text) < 5:
                    continue
                
                x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
                
                matched = self._match_patterns_in_text(text, target_patterns)
                
                for pattern_type, matched_text in matched:
                    padding = self._pattern_configs.get(pattern_type, {}).get('padding', 5)
                    
                    x_orig = int(x * scale_x)
                    y_orig = int(y * scale_y)
                    w_orig = int(w * scale_x)
                    h_orig = int(h * scale_y)
                    
                    x_padded = max(0, x_orig - padding)
                    y_padded = max(0, y_orig - padding)
                    w_padded = w_orig + 2 * padding
                    h_padded = h_orig + 2 * padding
                    
                    w_padded = min(w_padded, orig_w - x_padded)
                    h_padded = min(h_padded, orig_h - y_padded)
                    
                    if w_padded > 0 and h_padded > 0:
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
    
    def _detect_with_contour_fast(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        try:
            preprocessed = self._preprocess_for_contour(image)
            
            contours, _ = cv2.findContours(
                preprocessed, 
                cv2.RETR_EXTERNAL, 
                cv2.CHAIN_APPROX_SIMPLE
            )
            
            candidate_regions = []
            img_h, img_w = image.shape[:2]
            min_area = max(200, int(img_w * img_h * 0.001))
            max_area = int(img_w * img_h * 0.3)
            
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                
                area = w * h
                
                if not (min_area < area < max_area):
                    continue
                
                aspect_ratio = w / h if h > 0 else 0
                if not (1.0 < aspect_ratio < 15.0):
                    continue
                
                if w < 30 or h < 10:
                    continue
                
                candidate_regions.append((x, y, w, h))
            
            return candidate_regions
            
        except Exception as e:
            logger.error(f"轮廓检测失败: {str(e)}", exc_info=True)
            return []
    
    def _merge_close_regions(self, regions: List[Tuple[int, int, int, int]], 
                              distance_threshold: int = 20) -> List[Tuple[int, int, int, int]]:
        if not regions:
            return []
        
        sorted_regions = sorted(regions, key=lambda r: (r[1], r[0]))
        
        merged = []
        current_group = [sorted_regions[0]]
        
        for region in sorted_regions[1:]:
            x, y, w, h = region
            last_x, last_y, last_w, last_h = current_group[-1]
            
            y_overlap = not (y + h < last_y or y > last_y + last_h)
            x_distance = x - (last_x + last_w)
            
            if y_overlap and x_distance < distance_threshold:
                current_group.append(region)
            else:
                if current_group:
                    min_x = min(r[0] for r in current_group)
                    min_y = min(r[1] for r in current_group)
                    max_x = max(r[0] + r[2] for r in current_group)
                    max_y = max(r[1] + r[3] for r in current_group)
                    merged.append((min_x, min_y, max_x - min_x, max_y - min_y))
                current_group = [region]
        
        if current_group:
            min_x = min(r[0] for r in current_group)
            min_y = min(r[1] for r in current_group)
            max_x = max(r[0] + r[2] for r in current_group)
            max_y = max(r[1] + r[3] for r in current_group)
            merged.append((min_x, min_y, max_x - min_x, max_y - min_y))
        
        return merged
    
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
            contour_regions = self._detect_with_contour_fast(image)
            merged_regions = self._merge_close_regions(contour_regions)
            logger.info(f"轮廓检测找到 {len(merged_regions)} 个候选文本区域")
            
            for (x, y, w, h) in merged_regions:
                all_results.append((x, y, w, h, "text_region", "文本区域"))
        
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
                pattern = region[4] if len(region) > 4 else "text_region"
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
    
    def has_ocr(self) -> bool:
        return self._use_tesseract
    
    def get_pattern_label(self, pattern_value: str) -> str:
        if pattern_value == "text_region":
            return "文本区域"
        try:
            pattern = TextPattern(pattern_value)
            return self._pattern_configs.get(pattern, {}).get('label', pattern_value)
        except ValueError:
            return pattern_value
