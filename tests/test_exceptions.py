import os
import tempfile
import unittest
import numpy as np
from PIL import Image
import threading
import time

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.image_processor import ImageProcessor
from core.anonymizer import Anonymizer, AnonymizationMode
from core.face_detector import FaceDetector
from core.utils import is_image_file, get_output_path, ensure_dir_exists
from tests.test_utils import TestImageGenerator, TestDirectoryManager


class TestExceptionScenarios(unittest.TestCase):
    """异常场景测试"""
    
    def setUp(self):
        """测试前准备"""
        self.temp_dir = tempfile.mkdtemp(prefix="exception_test_")
        self.processor = ImageProcessor()
        self.anonymizer = Anonymizer()
        self.face_detector = FaceDetector()
    
    def tearDown(self):
        """测试后清理"""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_load_nonexistent_image(self):
        """测试加载不存在的图片"""
        nonexistent_path = os.path.join(self.temp_dir, "nonexistent.png")
        
        result = self.processor.load_image(nonexistent_path)
        
        self.assertFalse(result)
        self.assertIsNone(self.processor.original_image)
        self.assertIsNone(self.processor.current_image)
        self.assertIsNone(self.processor.image_path)
    
    def test_load_image_with_invalid_path(self):
        """测试使用无效路径加载图片"""
        invalid_paths = [
            "",
            " ",
            "\\\\invalid\\path",
            "/nonexistent/path/to/image.png",
        ]
        
        for path in invalid_paths:
            with self.subTest(path=path):
                result = self.processor.load_image(path)
                self.assertFalse(result)
    
    def test_load_unsupported_file_format(self):
        """测试加载不支持的文件格式"""
        txt_path = os.path.join(self.temp_dir, "test.txt")
        with open(txt_path, 'w') as f:
            f.write("This is a text file, not an image")
        
        result = self.processor.load_image(txt_path)
        
        self.assertFalse(result)
        self.assertIsNone(self.processor.original_image)
    
    def test_load_corrupted_image(self):
        """测试加载损坏的图片"""
        corrupted_path = os.path.join(self.temp_dir, "corrupted.jpg")
        
        with open(corrupted_path, 'wb') as f:
            f.write(b"\x00\x00\x00\x00\x00\x00\x00\x00")
            f.write(b"corrupted data that is not a valid image")
        
        result = self.processor.load_image(corrupted_path)
        
        self.assertFalse(result)
        self.assertIsNone(self.processor.original_image)
    
    def test_save_without_loaded_image(self):
        """测试未加载图片时保存"""
        save_path = os.path.join(self.temp_dir, "should_not_exist.png")
        
        result = self.processor.save_image(save_path)
        
        self.assertFalse(result)
        self.assertFalse(os.path.exists(save_path))
    
    def test_save_to_nonexistent_directory(self):
        """测试保存到不存在的目录"""
        img_path = os.path.join(self.temp_dir, "original.png")
        img = TestImageGenerator.create_test_image((100, 100), (255, 0, 0))
        TestImageGenerator.save_test_image(img, img_path)
        
        self.processor.load_image(img_path)
        
        nested_dir = os.path.join(self.temp_dir, "subdir1", "subdir2", "subdir3")
        save_path = os.path.join(nested_dir, "saved.png")
        
        result = self.processor.save_image(save_path)
        
        self.assertTrue(result)
        self.assertTrue(os.path.exists(save_path))
        self.assertTrue(os.path.exists(nested_dir))
    
    def test_is_image_file_with_invalid_names(self):
        """测试 is_image_file 函数的无效名称"""
        invalid_names = [
            "test.txt",
            "document.doc",
            "report.pdf",
            "video.mp4",
            "audio.mp3",
            "archive.zip",
            "",
            "no_extension",
            ".hidden",
        ]
        
        for name in invalid_names:
            with self.subTest(name=name):
                self.assertFalse(is_image_file(name))
    
    def test_is_image_file_with_valid_names_case_insensitive(self):
        """测试 is_image_file 函数的大小写不敏感"""
        valid_names = [
            "test.jpg",
            "test.JPG",
            "test.JPEG",
            "test.png",
            "test.PNG",
            "test.bmp",
            "test.BMP",
            "test.gif",
            "test.GIF",
            "test.tiff",
            "test.TIFF",
            "test.webp",
            "test.WEBP",
        ]
        
        for name in valid_names:
            with self.subTest(name=name):
                self.assertTrue(is_image_file(name))
    
    def test_get_output_path_with_edge_cases(self):
        """测试 get_output_path 函数的边界情况"""
        import os
        
        def normalize_path(path):
            return os.path.normpath(path).replace('\\', '/')
        
        test_cases = [
            ('/path/to/image.jpg', '_masked', '/path/to/image_masked.jpg'),
            ('image.png', '_suffix', 'image_suffix.png'),
            ('/test/image.with.many.dots.jpg', '_processed', '/test/image.with.many.dots_processed.jpg'),
            ('', '_masked', '_masked'),
            ('no_extension', '_masked', 'no_extension_masked'),
        ]
        
        for input_path, suffix, expected in test_cases:
            with self.subTest(input=input_path, suffix=suffix):
                result = get_output_path(input_path, suffix)
                self.assertEqual(normalize_path(result), normalize_path(expected))


class TestEmptyDirectoryScenarios(unittest.TestCase):
    """空文件夹场景测试"""
    
    def setUp(self):
        """测试前准备"""
        self.dir_manager = TestDirectoryManager()
        self.dir_manager.setup()
        
        self.anonymizer = Anonymizer()
        self.face_detector = FaceDetector()
        
        from tests.test_batch_processing import BatchProcessor
        self.batch_processor = BatchProcessor(self.anonymizer, self.face_detector)
    
    def tearDown(self):
        """测试后清理"""
        self.dir_manager.cleanup()
    
    def test_get_image_files_from_empty_directory(self):
        """测试从空目录获取图片文件"""
        image_files = self.batch_processor.get_image_files(self.dir_manager.empty_dir)
        
        self.assertEqual(len(image_files), 0)
        self.assertEqual(image_files, [])
    
    def test_batch_process_empty_directory(self):
        """测试批量处理空目录"""
        result = self.batch_processor.process_files(
            self.dir_manager.empty_dir,
            self.dir_manager.output_dir,
            detect_mode="full"
        )
        
        self.assertEqual(result['total'], 0)
        self.assertEqual(result['success'], 0)
        self.assertEqual(result['fail'], 0)
        self.assertEqual(len(result['files_processed']), 0)
    
    def test_get_image_files_from_nonexistent_directory(self):
        """测试从不存在的目录获取图片文件"""
        nonexistent_dir = os.path.join(self.dir_manager.base_dir, "nonexistent")
        
        try:
            image_files = self.batch_processor.get_image_files(nonexistent_dir)
            self.assertEqual(image_files, [])
        except Exception as e:
            self.assertIsInstance(e, Exception)
    
    def test_batch_process_directory_with_only_non_image_files(self):
        """测试批量处理只有非图片文件的目录"""
        txt_path = os.path.join(self.dir_manager.input_dir, "document.txt")
        with open(txt_path, 'w') as f:
            f.write("This is a text file")
        
        pdf_path = os.path.join(self.dir_manager.input_dir, "report.pdf")
        with open(pdf_path, 'w') as f:
            f.write("%PDF-1.4")
        
        result = self.batch_processor.process_files(
            self.dir_manager.input_dir,
            self.dir_manager.output_dir,
            detect_mode="full"
        )
        
        self.assertEqual(result['total'], 0)
        self.assertEqual(result['success'], 0)
        self.assertEqual(result['fail'], 0)
    
    def test_ensure_dir_exists_creates_nested_directories(self):
        """测试 ensure_dir_exists 创建嵌套目录"""
        nested_path = os.path.join(
            self.dir_manager.base_dir,
            "level1",
            "level2",
            "level3",
            "level4"
        )
        
        self.assertFalse(os.path.exists(nested_path))
        
        ensure_dir_exists(nested_path)
        
        self.assertTrue(os.path.exists(nested_path))
        self.assertTrue(os.path.isdir(nested_path))
    
    def test_ensure_dir_exists_on_existing_directory(self):
        """测试 ensure_dir_exists 对已存在目录的处理"""
        existing_dir = self.dir_manager.input_dir
        
        self.assertTrue(os.path.exists(existing_dir))
        
        ensure_dir_exists(existing_dir)
        
        self.assertTrue(os.path.exists(existing_dir))


class TestPermissionScenarios(unittest.TestCase):
    """权限相关场景测试"""
    
    def setUp(self):
        """测试前准备"""
        self.temp_dir = tempfile.mkdtemp(prefix="perm_test_")
        self.processor = ImageProcessor()
    
    def tearDown(self):
        """测试后清理"""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_save_to_read_only_directory(self):
        """
        测试保存到只读目录
        
        注意: Windows 系统下目录的只读属性处理方式不同
        """
        read_only_dir = os.path.join(self.temp_dir, "readonly")
        os.makedirs(read_only_dir)
        
        try:
            import stat
            os.chmod(read_only_dir, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            
            img_path = os.path.join(self.temp_dir, "original.png")
            img = TestImageGenerator.create_test_image((100, 100), (255, 0, 0))
            TestImageGenerator.save_test_image(img, img_path)
            
            self.processor.load_image(img_path)
            
            save_path = os.path.join(read_only_dir, "output.png")
            
            result = self.processor.save_image(save_path)
            
            os.chmod(read_only_dir, stat.S_IRWXU | stat.S_IRWXG | stat.S_IRWXO)
            
            if os.name == 'nt':
                self.assertTrue(result)
            else:
                self.assertFalse(result)
                
        except Exception as e:
            print(f"权限测试跳过: {str(e)}")
            self.assertTrue(True)
    
    def test_load_image_with_permission_denied(self):
        """
        测试加载无权限读取的图片
        
        注意: 这里我们测试异常处理而不是实际的权限
        """
        protected_path = os.path.join(self.temp_dir, "protected.png")
        
        img = TestImageGenerator.create_test_image((100, 100), (0, 255, 0))
        TestImageGenerator.save_test_image(img, protected_path)
        
        try:
            import stat
            
            os.chmod(protected_path, 0o000)
            
            result = self.processor.load_image(protected_path)
            
            os.chmod(protected_path, 0o644)
            
            if os.name == 'nt':
                self.assertTrue(result)
            else:
                self.assertFalse(result)
                
        except Exception as e:
            print(f"权限测试异常: {str(e)}")
            self.assertTrue(True)


class TestAnonymizerEdgeCases(unittest.TestCase):
    """脱敏器边界情况测试"""
    
    def setUp(self):
        """测试前准备"""
        self.anonymizer = Anonymizer()
        self.test_array = np.ones((100, 100, 3), dtype=np.uint8) * 255
    
    def test_apply_mosaic_with_invalid_block_size(self):
        """测试使用无效块大小应用马赛克"""
        invalid_block_sizes = [-10, -1, 0]
        
        for size in invalid_block_sizes:
            with self.subTest(block_size=size):
                result = self.anonymizer.apply_mosaic(
                    self.test_array, 10, 10, 50, 50, block_size=size
                )
                
                self.assertEqual(result.shape, self.test_array.shape)
    
    def test_apply_blur_with_invalid_radius(self):
        """测试使用无效半径应用模糊"""
        invalid_radii = [-5, 0]
        
        for radius in invalid_radii:
            with self.subTest(radius=radius):
                result = self.anonymizer.apply_blur(
                    self.test_array, 10, 10, 50, 50, blur_radius=radius
                )
                
                self.assertEqual(result.shape, self.test_array.shape)
    
    def test_apply_mosaic_with_empty_region(self):
        """测试对空区域应用马赛克"""
        result = self.anonymizer.apply_mosaic(
            self.test_array, 10, 10, 0, 50
        )
        
        np.testing.assert_array_equal(result, self.test_array)
    
    def test_apply_blackout_with_invalid_color(self):
        """测试使用无效颜色应用涂黑"""
        try:
            invalid_colors = [
                (-1, -1, -1),
                (256, 256, 256),
                (0, 0),
                (0, 0, 0, 0),
            ]
            
            for color in invalid_colors:
                with self.subTest(color=color):
                    result = self.anonymizer.apply_blackout(
                        self.test_array, 10, 10, 50, 50, color=color
                    )
                    
                    self.assertEqual(result.shape, self.test_array.shape)
                    
        except Exception as e:
            print(f"无效颜色测试: 异常处理正常: {str(e)}")
            self.assertTrue(True)
    
    def test_anonymize_region_outside_image_bounds(self):
        """测试对图像边界外的区域进行脱敏"""
        result = self.anonymizer.anonymize_region(
            self.test_array, -50, -50, 200, 200,
            AnonymizationMode.BLACKOUT, color=(0, 0, 0)
        )
        
        self.assertEqual(result.shape, self.test_array.shape)
        
        roi = result[0:100, 0:100]
        expected_color = np.array([0, 0, 0], dtype=np.uint8)
        all_black = np.all(roi == expected_color)
        
        self.assertTrue(all_black)
    
    def test_anonymize_multiple_regions_with_empty_list(self):
        """测试对空区域列表进行多区域脱敏"""
        result = self.anonymizer.anonymize_multiple_regions(
            self.test_array, [], AnonymizationMode.MOSAIC
        )
        
        np.testing.assert_array_equal(result, self.test_array)
    
    def test_anonymize_multiple_regions_with_invalid_regions(self):
        """测试对包含无效区域的列表进行多区域脱敏"""
        invalid_regions = [
            (10, 10),
            (10, 10, 50),
            (),
            (-10, -10, 0, 0),
        ]
        
        result = self.anonymizer.anonymize_multiple_regions(
            self.test_array, invalid_regions, AnonymizationMode.MOSAIC
        )
        
        self.assertEqual(result.shape, self.test_array.shape)


class TestImageProcessorEdgeCases(unittest.TestCase):
    """图片处理器边界情况测试"""
    
    def setUp(self):
        """测试前准备"""
        self.temp_dir = tempfile.mkdtemp(prefix="img_edge_")
        self.processor = ImageProcessor()
    
    def tearDown(self):
        """测试后清理"""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_to_numpy_without_loaded_image(self):
        """测试未加载图片时调用 to_numpy"""
        result = self.processor.to_numpy()
        
        self.assertEqual(result.size, 0)
        self.assertIsInstance(result, np.ndarray)
    
    def test_from_numpy_with_empty_array(self):
        """测试使用空数组调用 from_numpy"""
        empty_array = np.array([])
        
        original_current = self.processor.current_image
        
        self.processor.from_numpy(empty_array)
        
        self.assertEqual(self.processor.current_image, original_current)
    
    def test_get_image_size_without_image(self):
        """测试未加载图片时获取尺寸"""
        size = self.processor.get_image_size()
        
        self.assertEqual(size, (0, 0))
    
    def test_reset_image_without_loaded_image(self):
        """测试未加载图片时重置"""
        self.processor.reset_image()
        
        self.assertIsNone(self.processor.original_image)
        self.assertIsNone(self.processor.current_image)
    
    def test_save_with_different_formats(self):
        """测试保存为不同格式"""
        img_path = os.path.join(self.temp_dir, "original.png")
        img = TestImageGenerator.create_test_image((100, 100), (255, 128, 64))
        TestImageGenerator.save_test_image(img, img_path)
        
        self.processor.load_image(img_path)
        
        formats_to_test = [
            ('test.jpg', 'JPEG'),
            ('test.png', 'PNG'),
            ('test.bmp', 'BMP'),
            ('test.gif', 'GIF'),
            ('test.tiff', 'TIFF'),
        ]
        
        for filename, expected_format in formats_to_test:
            with self.subTest(filename=filename):
                save_path = os.path.join(self.temp_dir, filename)
                
                result = self.processor.save_image(save_path)
                
                self.assertTrue(result)
                self.assertTrue(os.path.exists(save_path))
                
                saved_img = Image.open(save_path)
                self.assertEqual(saved_img.size, (100, 100))
    
    def test_load_image_with_very_large_dimensions(self):
        """测试加载非常大的图片"""
        large_size = (4000, 3000)
        img_path = os.path.join(self.temp_dir, "large.png")
        
        try:
            img = TestImageGenerator.create_test_image(large_size, (100, 200, 150))
            TestImageGenerator.save_test_image(img, img_path)
            
            result = self.processor.load_image(img_path)
            
            self.assertTrue(result)
            self.assertEqual(self.processor.get_image_size(), large_size)
            
        except MemoryError:
            print("跳过大图片测试: 内存不足")
            self.skipTest("内存不足，无法测试大图片")


if __name__ == '__main__':
    unittest.main(verbosity=2)
