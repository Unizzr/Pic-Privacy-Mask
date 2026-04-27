import os
import tempfile
import unittest
import numpy as np
from PIL import Image

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.image_processor import ImageProcessor
from core.anonymizer import Anonymizer, AnonymizationMode
from core.utils import is_image_file, get_output_path
from tests.test_utils import TestImageGenerator, TestDirectoryManager


class TestImageProcessor(unittest.TestCase):
    """测试图片处理器"""
    
    def setUp(self):
        """测试前准备"""
        self.temp_dir = tempfile.mkdtemp(prefix="test_img_proc_")
        self.processor = ImageProcessor()
    
    def tearDown(self):
        """测试后清理"""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_load_valid_image(self):
        """测试加载有效图片"""
        img_path = os.path.join(self.temp_dir, "test.png")
        img = TestImageGenerator.create_test_image((100, 100), (255, 0, 0))
        TestImageGenerator.save_test_image(img, img_path)
        
        result = self.processor.load_image(img_path)
        
        self.assertTrue(result)
        self.assertIsNotNone(self.processor.original_image)
        self.assertIsNotNone(self.processor.current_image)
        self.assertEqual(self.processor.original_image.size, (100, 100))
        self.assertEqual(self.processor.image_path, img_path)
    
    def test_load_nonexistent_image(self):
        """测试加载不存在的图片"""
        result = self.processor.load_image(os.path.join(self.temp_dir, "nonexistent.png"))
        
        self.assertFalse(result)
        self.assertIsNone(self.processor.original_image)
    
    def test_load_unsupported_format(self):
        """测试加载不支持的格式"""
        txt_path = os.path.join(self.temp_dir, "test.txt")
        with open(txt_path, 'w') as f:
            f.write("Not an image")
        
        result = self.processor.load_image(txt_path)
        
        self.assertFalse(result)
    
    def test_save_image(self):
        """测试保存图片"""
        img_path = os.path.join(self.temp_dir, "original.png")
        img = TestImageGenerator.create_test_image((100, 100), (0, 255, 0))
        TestImageGenerator.save_test_image(img, img_path)
        
        self.processor.load_image(img_path)
        
        save_path = os.path.join(self.temp_dir, "saved.png")
        result = self.processor.save_image(save_path)
        
        self.assertTrue(result)
        self.assertTrue(os.path.exists(save_path))
        
        saved_img = Image.open(save_path)
        self.assertEqual(saved_img.size, (100, 100))
    
    def test_save_without_loaded_image(self):
        """测试未加载图片时保存"""
        save_path = os.path.join(self.temp_dir, "should_not_exist.png")
        result = self.processor.save_image(save_path)
        
        self.assertFalse(result)
        self.assertFalse(os.path.exists(save_path))
    
    def test_reset_image(self):
        """测试重置图片"""
        img_path = os.path.join(self.temp_dir, "test.png")
        img = TestImageGenerator.create_test_image((100, 100), (255, 0, 0))
        TestImageGenerator.save_test_image(img, img_path)
        
        self.processor.load_image(img_path)
        original_array = self.processor.to_numpy()
        
        modified_array = np.full((100, 100, 3), 0, dtype=np.uint8)
        self.processor.from_numpy(modified_array)
        
        self.processor.reset_image()
        
        reset_array = self.processor.to_numpy()
        np.testing.assert_array_equal(reset_array, original_array)
    
    def test_get_image_size(self):
        """测试获取图片尺寸"""
        img_path = os.path.join(self.temp_dir, "test.png")
        img = TestImageGenerator.create_test_image((200, 150), (0, 0, 255))
        TestImageGenerator.save_test_image(img, img_path)
        
        self.processor.load_image(img_path)
        
        size = self.processor.get_image_size()
        self.assertEqual(size, (200, 150))
    
    def test_get_size_without_image(self):
        """测试未加载图片时获取尺寸"""
        size = self.processor.get_image_size()
        self.assertEqual(size, (0, 0))


class TestImageFormats(unittest.TestCase):
    """测试不同图片格式"""
    
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_formats_")
        self.processor = ImageProcessor()
    
    def tearDown(self):
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def _test_format(self, extension, expected_format):
        """测试指定格式"""
        filename = f"test{extension}"
        img_path = os.path.join(self.temp_dir, filename)
        img = TestImageGenerator.create_test_image((100, 100), (100, 150, 200))
        
        if extension.lower() in ['.jpg', '.jpeg']:
            img = img.convert('RGB')
        
        img.save(img_path)
        
        result = self.processor.load_image(img_path)
        self.assertTrue(result, f"Failed to load {extension}")
        
        save_path = os.path.join(self.temp_dir, f"saved{extension}")
        save_result = self.processor.save_image(save_path)
        self.assertTrue(save_result, f"Failed to save {extension}")
        self.assertTrue(os.path.exists(save_path))
    
    def test_png_format(self):
        """测试 PNG 格式"""
        self._test_format('.png', 'PNG')
    
    def test_jpg_format(self):
        """测试 JPG 格式"""
        self._test_format('.jpg', 'JPEG')
    
    def test_jpeg_format(self):
        """测试 JPEG 格式"""
        self._test_format('.jpeg', 'JPEG')
    
    def test_bmp_format(self):
        """测试 BMP 格式"""
        self._test_format('.bmp', 'BMP')
    
    def test_gif_format(self):
        """测试 GIF 格式"""
        self._test_format('.gif', 'GIF')
    
    def test_tiff_format(self):
        """测试 TIFF 格式"""
        self._test_format('.tiff', 'TIFF')
    
    def test_webp_format(self):
        """测试 WebP 格式"""
        self._test_format('.webp', 'WEBP')
    
    def test_is_image_file_function(self):
        """测试 is_image_file 工具函数"""
        self.assertTrue(is_image_file('test.jpg'))
        self.assertTrue(is_image_file('test.JPEG'))
        self.assertTrue(is_image_file('test.png'))
        self.assertTrue(is_image_file('test.bmp'))
        self.assertTrue(is_image_file('test.gif'))
        self.assertTrue(is_image_file('test.tiff'))
        self.assertTrue(is_image_file('test.webp'))
        
        self.assertFalse(is_image_file('test.txt'))
        self.assertFalse(is_image_file('test.doc'))
        self.assertFalse(is_image_file('test.pdf'))
    
    def test_get_output_path(self):
        """测试获取输出路径"""
        import os
        
        expected_masked = os.path.join('path', 'to', 'image_masked.jpg')
        if os.name == 'nt':
            expected_masked = os.path.join('\\path', 'to', 'image_masked.jpg')
        else:
            expected_masked = os.path.join('/path', 'to', 'image_masked.jpg')
        
        input_path = os.path.join(os.sep, 'path', 'to', 'image.jpg')
        output_path = get_output_path(input_path)
        
        self.assertEqual(output_path, expected_masked)
        
        expected_processed = os.path.join(os.sep, 'path', 'to', 'image_processed.jpg')
        custom_suffix = get_output_path(input_path, '_processed')
        self.assertEqual(custom_suffix, expected_processed)


class TestAnonymizationModes(unittest.TestCase):
    """测试不同脱敏模式"""
    
    def setUp(self):
        self.anonymizer = Anonymizer()
        # 创建带有渐变图案的测试数组，确保马赛克处理后有明显变化
        self.test_array = np.zeros((100, 100, 3), dtype=np.uint8)
        for i in range(100):
            for j in range(100):
                # 创建平滑的渐变图案
                self.test_array[i, j] = [
                    (i * 255) // 99,      # 红色通道：垂直渐变
                    (j * 255) // 99,      # 绿色通道：水平渐变
                    ((i * j) % 256)        # 蓝色通道：对角线渐变
                ]
    
    def test_mosaic_mode(self):
        """测试马赛克模式"""
        result = self.anonymizer.apply_mosaic(
            self.test_array, 10, 10, 50, 50, block_size=10
        )
        
        self.assertEqual(result.shape, self.test_array.shape)
        
        roi_original = self.test_array[10:60, 10:60].copy()
        roi_result = result[10:60, 10:60]
        
        self.assertFalse(np.array_equal(roi_original, roi_result))
    
    def test_blur_mode(self):
        """测试模糊模式"""
        original_roi = self.test_array[10:60, 10:60].copy()
        
        result = self.anonymizer.apply_blur(
            self.test_array, 10, 10, 50, 50, blur_radius=5
        )
        
        self.assertEqual(result.shape, self.test_array.shape)
        
        roi_result = result[10:60, 10:60]
        self.assertFalse(np.array_equal(original_roi, roi_result))
    
    def test_blackout_mode(self):
        """测试涂黑模式"""
        result = self.anonymizer.apply_blackout(
            self.test_array, 10, 10, 50, 50, color=(0, 0, 0)
        )
        
        self.assertEqual(result.shape, self.test_array.shape)
        
        roi = result[10:60, 10:60]
        expected_color = np.array([0, 0, 0], dtype=np.uint8)
        
        for i in range(roi.shape[0]):
            for j in range(roi.shape[1]):
                np.testing.assert_array_equal(roi[i, j], expected_color)
    
    def test_anonymize_region_with_mosaic_mode(self):
        """测试 anonymize_region 方法 - 马赛克模式"""
        result = self.anonymizer.anonymize_region(
            self.test_array, 10, 10, 50, 50,
            AnonymizationMode.MOSAIC, block_size=10
        )
        self.assertEqual(result.shape, self.test_array.shape)
    
    def test_anonymize_region_with_blur_mode(self):
        """测试 anonymize_region 方法 - 模糊模式"""
        result = self.anonymizer.anonymize_region(
            self.test_array, 10, 10, 50, 50,
            AnonymizationMode.BLUR, blur_radius=5
        )
        self.assertEqual(result.shape, self.test_array.shape)
    
    def test_anonymize_region_with_blackout_mode(self):
        """测试 anonymize_region 方法 - 涂黑模式"""
        result = self.anonymizer.anonymize_region(
            self.test_array, 10, 10, 50, 50,
            AnonymizationMode.BLACKOUT, color=(0, 0, 0)
        )
        self.assertEqual(result.shape, self.test_array.shape)
    
    def test_anonymize_multiple_regions(self):
        """测试多区域脱敏"""
        regions = [
            (10, 10, 30, 30),
            (50, 50, 40, 40)
        ]
        
        result = self.anonymizer.anonymize_multiple_regions(
            self.test_array, regions, AnonymizationMode.MOSAIC
        )
        
        self.assertEqual(result.shape, self.test_array.shape)
        
        for x, y, w, h in regions:
            roi_original = self.test_array[y:y+h, x:x+w].copy()
            roi_result = result[y:y+h, x:x+w]
            self.assertFalse(np.array_equal(roi_original, roi_result))
    
    def test_invalid_region_clipping(self):
        """测试无效区域的裁剪"""
        result = self.anonymizer.anonymize_region(
            self.test_array, -10, -10, 200, 200,
            AnonymizationMode.BLACKOUT, color=(0, 0, 0)
        )
        
        self.assertEqual(result.shape, self.test_array.shape)
        
        roi = result[0:100, 0:100]
        expected_color = np.array([0, 0, 0], dtype=np.uint8)
        all_black = np.all(roi == expected_color)
        self.assertTrue(all_black)
    
    def test_invalid_mode_returns_original(self):
        """测试无效模式返回原图"""
        original = self.test_array.copy()
        
        class InvalidMode:
            value = "invalid"
        
        result = self.anonymizer.anonymize_region(
            self.test_array, 10, 10, 50, 50,
            InvalidMode()
        )
        
        np.testing.assert_array_equal(result, original)
    
    def test_mosaic_with_invalid_block_size(self):
        """测试马赛克无效块大小"""
        result = self.anonymizer.apply_mosaic(
            self.test_array, 10, 10, 50, 50, block_size=-5
        )
        self.assertEqual(result.shape, self.test_array.shape)
    
    def test_blur_with_invalid_radius(self):
        """测试模糊无效半径"""
        result = self.anonymizer.apply_blur(
            self.test_array, 10, 10, 50, 50, blur_radius=0
        )
        self.assertEqual(result.shape, self.test_array.shape)


if __name__ == '__main__':
    unittest.main(verbosity=2)
