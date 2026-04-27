import os
import tempfile
import numpy as np
from PIL import Image
from typing import Tuple, List, Optional


class TestImageGenerator:
    """测试图片生成器"""
    
    @staticmethod
    def create_test_image(size: Tuple[int, int] = (200, 200), 
                          color: Tuple[int, int, int] = (255, 255, 255),
                          format: str = 'PNG') -> Image.Image:
        """创建测试图片"""
        img = Image.new('RGB', size, color)
        
        if format in ['JPEG', 'JPG']:
            img = img.convert('RGB')
        
        return img
    
    @staticmethod
    def create_image_with_faces(size: Tuple[int, int] = (400, 400), 
                                 num_faces: int = 1) -> np.ndarray:
        """
        创建包含模拟人脸的图片（用于测试人脸检测）
        注意：这只是模拟，实际人脸检测需要真实的人脸图片
        """
        img = np.ones((size[1], size[0], 3), dtype=np.uint8) * 255
        
        face_size = 100
        spacing = 150
        
        for i in range(num_faces):
            x = 50 + i * spacing
            y = 50
            
            img[y:y+20, x:x+face_size] = [200, 150, 100]
            img[y+face_size-20:y+face_size, x:x+face_size] = [200, 150, 100]
            img[y:y+face_size, x:x+20] = [200, 150, 100]
            img[y:y+face_size, x+face_size-20:x+face_size] = [200, 150, 100]
            
            img[y+30:y+45, x+25:x+40] = [0, 0, 0]
            img[y+30:y+45, x+60:x+75] = [0, 0, 0]
            
            img[y+60:y+70, x+40:x+60] = [200, 100, 100]
        
        return img
    
    @staticmethod
    def save_test_image(image: Image.Image, path: str, format: str = None):
        """保存测试图片"""
        if format is None:
            ext = os.path.splitext(path)[1].lower()
            format_map = {
                '.jpg': 'JPEG',
                '.jpeg': 'JPEG',
                '.png': 'PNG',
                '.bmp': 'BMP',
                '.gif': 'GIF',
                '.tiff': 'TIFF',
                '.webp': 'WEBP'
            }
            format = format_map.get(ext, 'PNG')
        
        if format == 'JPEG' and image.mode == 'RGBA':
            image = image.convert('RGB')
        
        image.save(path, format=format)


class TestDirectoryManager:
    """测试目录管理器"""
    
    def __init__(self, base_dir: str = None):
        if base_dir is None:
            base_dir = tempfile.mkdtemp(prefix="pic_privacy_test_")
        self.base_dir = base_dir
        self.input_dir = os.path.join(base_dir, "input")
        self.output_dir = os.path.join(base_dir, "output")
        self.empty_dir = os.path.join(base_dir, "empty")
        
    def setup(self):
        """创建测试目录结构"""
        os.makedirs(self.input_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.empty_dir, exist_ok=True)
        return self
    
    def cleanup(self):
        """清理测试目录"""
        import shutil
        if os.path.exists(self.base_dir):
            shutil.rmtree(self.base_dir)
    
    def create_test_files(self, formats: List[str] = None, num_files: int = 3):
        """
        在输入目录创建测试文件
        formats: ['jpg', 'png', 'bmp', 'gif', 'tiff', 'webp']
        """
        if formats is None:
            formats = ['jpg', 'png', 'bmp']
        
        colors = [
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (255, 255, 0),
            (255, 0, 255),
            (0, 255, 255)
        ]
        
        for i in range(num_files):
            for fmt in formats:
                filename = f"test_image_{i+1}.{fmt}"
                filepath = os.path.join(self.input_dir, filename)
                
                color = colors[i % len(colors)]
                img = TestImageGenerator.create_test_image((200, 200), color)
                TestImageGenerator.save_test_image(img, filepath)
        
        return self.input_dir
    
    def create_invalid_files(self):
        """创建无效文件"""
        invalid_txt = os.path.join(self.input_dir, "not_an_image.txt")
        with open(invalid_txt, 'w') as f:
            f.write("This is not an image file")
        
        invalid_corrupted = os.path.join(self.input_dir, "corrupted.jpg")
        with open(invalid_corrupted, 'wb') as f:
            f.write(b"\x00\x00\x00\x00corrupted data")
        
        return [invalid_txt, invalid_corrupted]
