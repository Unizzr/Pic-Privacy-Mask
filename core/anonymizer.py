from enum import Enum
from typing import Tuple, Optional
import numpy as np
from PIL import Image, ImageFilter

from .utils import get_logger


logger = get_logger(__name__)


class AnonymizationMode(Enum):
    MOSAIC = "mosaic"
    BLUR = "blur"
    BLACKOUT = "blackout"


class Anonymizer:
    def __init__(self):
        self.default_mosaic_block_size: int = 10
        self.default_blur_radius: int = 10
        self.default_black_color: Tuple[int, int, int] = (0, 0, 0)
    
    def apply_mosaic(self, image_array: np.ndarray, 
                     x: int, y: int, width: int, height: int,
                     block_size: Optional[int] = None) -> np.ndarray:
        try:
            if block_size is None:
                block_size = self.default_mosaic_block_size
            
            if block_size <= 0:
                block_size = 1
            
            result = image_array.copy()
            roi = result[y:y+height, x:x+width]
            
            h, w = roi.shape[:2]
            if h == 0 or w == 0:
                return result
            
            new_h = (h + block_size - 1) // block_size
            new_w = (w + block_size - 1) // block_size
            
            small = np.zeros((new_h, new_w, 3), dtype=np.uint8)
            for i in range(new_h):
                for j in range(new_w):
                    y_start = i * block_size
                    y_end = min((i + 1) * block_size, h)
                    x_start = j * block_size
                    x_end = min((j + 1) * block_size, w)
                    
                    if y_end > y_start and x_end > x_start:
                        block = roi[y_start:y_end, x_start:x_end]
                        small[i, j] = np.mean(block, axis=(0, 1)).astype(np.uint8)
            
            mosaic_roi = np.repeat(np.repeat(small, block_size, axis=0), block_size, axis=1)
            mosaic_roi = mosaic_roi[:h, :w]
            
            result[y:y+height, x:x+width] = mosaic_roi
            logger.info(f"应用马赛克效果: 位置({x},{y}), 尺寸({width}x{height}), 块大小={block_size}")
            return result
            
        except Exception as e:
            logger.error(f"应用马赛克失败: {str(e)}", exc_info=True)
            return image_array
    
    def apply_blur(self, image_array: np.ndarray,
                   x: int, y: int, width: int, height: int,
                   blur_radius: Optional[int] = None) -> np.ndarray:
        try:
            if blur_radius is None:
                blur_radius = self.default_blur_radius
            
            if blur_radius <= 0:
                blur_radius = 1
            
            pil_image = Image.fromarray(image_array.astype(np.uint8))
            
            roi = pil_image.crop((x, y, x + width, y + height))
            
            blurred_roi = roi.filter(ImageFilter.GaussianBlur(radius=blur_radius))
            
            pil_image.paste(blurred_roi, (x, y))
            
            logger.info(f"应用模糊效果: 位置({x},{y}), 尺寸({width}x{height}), 模糊半径={blur_radius}")
            return np.array(pil_image)
            
        except Exception as e:
            logger.error(f"应用模糊失败: {str(e)}", exc_info=True)
            return image_array
    
    def apply_blackout(self, image_array: np.ndarray,
                       x: int, y: int, width: int, height: int,
                       color: Optional[Tuple[int, int, int]] = None) -> np.ndarray:
        try:
            if color is None:
                color = self.default_black_color
            
            result = image_array.copy()
            result[y:y+height, x:x+width] = color
            
            logger.info(f"应用涂黑效果: 位置({x},{y}), 尺寸({width}x{height}), 颜色={color}")
            return result
            
        except Exception as e:
            logger.error(f"应用涂黑失败: {str(e)}", exc_info=True)
            return image_array
    
    def anonymize_region(self, image_array: np.ndarray,
                         x: int, y: int, width: int, height: int,
                         mode: AnonymizationMode,
                         **kwargs) -> np.ndarray:
        try:
            h, w = image_array.shape[:2]
            
            x = max(0, min(x, w - 1))
            y = max(0, min(y, h - 1))
            width = max(1, min(width, w - x))
            height = max(1, min(height, h - y))
            
            if mode == AnonymizationMode.MOSAIC:
                return self.apply_mosaic(image_array, x, y, width, height,
                                         kwargs.get('block_size'))
            elif mode == AnonymizationMode.BLUR:
                return self.apply_blur(image_array, x, y, width, height,
                                       kwargs.get('blur_radius'))
            elif mode == AnonymizationMode.BLACKOUT:
                return self.apply_blackout(image_array, x, y, width, height,
                                          kwargs.get('color'))
            else:
                logger.warning(f"未知的脱敏模式: {mode}")
                return image_array
                
        except Exception as e:
            logger.error(f"脱敏区域处理失败: {str(e)}", exc_info=True)
            return image_array
    
    def anonymize_multiple_regions(self, image_array: np.ndarray,
                                   regions: list,
                                   mode: AnonymizationMode,
                                   **kwargs) -> np.ndarray:
        result = image_array.copy()
        for region in regions:
            if len(region) >= 4:
                x, y, width, height = region[:4]
                result = self.anonymize_region(result, x, y, width, height, mode, **kwargs)
        return result
