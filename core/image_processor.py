import os
from typing import Optional, Tuple
from PIL import Image, ImageTk
import numpy as np

from .utils import get_logger, is_image_file


logger = get_logger(__name__)


class ImageProcessor:
    def __init__(self):
        self.original_image: Optional[Image.Image] = None
        self.current_image: Optional[Image.Image] = None
        self.image_path: Optional[str] = None
        
    def load_image(self, image_path: str) -> bool:
        try:
            if not os.path.exists(image_path):
                logger.error(f"图片文件不存在: {image_path}")
                return False
            
            if not is_image_file(image_path):
                logger.error(f"不支持的图片格式: {image_path}")
                return False
            
            self.original_image = Image.open(image_path).convert('RGB')
            self.current_image = self.original_image.copy()
            self.image_path = image_path
            logger.info(f"成功加载图片: {image_path}")
            return True
            
        except Exception as e:
            logger.error(f"加载图片失败: {str(e)}", exc_info=True)
            return False
    
    def save_image(self, output_path: str) -> bool:
        try:
            if self.current_image is None:
                logger.error("没有可保存的图片")
                return False
            
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            format_map = {
                '.jpg': 'JPEG',
                '.jpeg': 'JPEG',
                '.png': 'PNG',
                '.bmp': 'BMP',
                '.gif': 'GIF',
                '.tiff': 'TIFF',
                '.webp': 'WEBP'
            }
            
            ext = os.path.splitext(output_path)[1].lower()
            save_format = format_map.get(ext, 'PNG')
            
            if save_format == 'JPEG' and self.current_image.mode == 'RGBA':
                self.current_image = self.current_image.convert('RGB')
            
            self.current_image.save(output_path, format=save_format)
            logger.info(f"图片已保存到: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"保存图片失败: {str(e)}", exc_info=True)
            return False
    
    def reset_image(self):
        if self.original_image is not None:
            self.current_image = self.original_image.copy()
            logger.info("图片已重置为原始状态")
    
    def get_image_size(self) -> Tuple[int, int]:
        if self.original_image is not None:
            return self.original_image.size
        return (0, 0)
    
    def to_numpy(self, image: Optional[Image.Image] = None) -> np.ndarray:
        target_image = image if image is not None else self.current_image
        if target_image is None:
            return np.array([])
        return np.array(target_image)
    
    def from_numpy(self, array: np.ndarray):
        if array.size > 0:
            self.current_image = Image.fromarray(array)
    
    def to_tk_photoimage(self, max_width: int = 800, max_height: int = 600) -> Optional[ImageTk.PhotoImage]:
        if self.current_image is None:
            return None
        
        width, height = self.current_image.size
        ratio = min(max_width / width, max_height / height, 1.0)
        
        if ratio < 1.0:
            new_width = int(width * ratio)
            new_height = int(height * ratio)
            resized_image = self.current_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        else:
            resized_image = self.current_image
        
        return ImageTk.PhotoImage(resized_image)
