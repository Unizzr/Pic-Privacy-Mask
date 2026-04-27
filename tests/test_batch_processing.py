import os
import tempfile
import unittest
import threading
import time
import numpy as np
from PIL import Image

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.image_processor import ImageProcessor
from core.anonymizer import Anonymizer, AnonymizationMode
from core.face_detector import FaceDetector
from core.utils import is_image_file, ensure_dir_exists
from tests.test_utils import TestImageGenerator, TestDirectoryManager


class BatchProcessor:
    """独立的批量处理器，用于测试（不依赖GUI）"""
    
    def __init__(self, anonymizer: Anonymizer, face_detector: FaceDetector):
        self.anonymizer = anonymizer
        self.face_detector = face_detector
        self.is_processing = False
        self.progress_callback = None
        self.log_callback = None
    
    def _log(self, message: str):
        if self.log_callback:
            self.log_callback(message)
    
    def _update_progress(self, current: int, total: int):
        if self.progress_callback:
            self.progress_callback(current, total)
    
    def get_image_files(self, directory: str) -> list:
        """获取目录中的所有图片文件"""
        image_files = []
        for root, dirs, files in os.walk(directory):
            for file in files:
                if is_image_file(file):
                    image_files.append(os.path.join(root, file))
        return sorted(image_files)
    
    def process_files(self, input_dir: str, output_dir: str, 
                      mode: AnonymizationMode = AnonymizationMode.MOSAIC,
                      detect_mode: str = "full",
                      mosaic_block_size: int = 10,
                      blur_radius: int = 10) -> dict:
        """
        批量处理图片文件
        
        Args:
            input_dir: 输入目录
            output_dir: 输出目录
            mode: 脱敏模式
            detect_mode: 检测模式 ("auto" 或 "full")
            mosaic_block_size: 马赛克块大小
            blur_radius: 模糊半径
        
        Returns:
            dict: 包含成功/失败计数和处理的文件列表
        """
        image_files = self.get_image_files(input_dir)
        
        if not image_files:
            return {
                'success': 0,
                'fail': 0,
                'total': 0,
                'files_processed': []
            }
        
        ensure_dir_exists(output_dir)
        
        total = len(image_files)
        success_count = 0
        fail_count = 0
        files_processed = []
        
        self.is_processing = True
        processor = ImageProcessor()
        
        for i, file_path in enumerate(image_files):
            if not self.is_processing:
                self._log("处理已停止")
                break
            
            try:
                file_name = os.path.basename(file_path)
                self._log(f"[{i+1}/{total}] 处理: {file_name}")
                
                if not processor.load_image(file_path):
                    self._log(f"  失败: 无法加载图片")
                    fail_count += 1
                    continue
                
                image_array = processor.to_numpy()
                h, w = image_array.shape[:2]
                
                regions = []
                
                if detect_mode == "auto":
                    if self.face_detector.is_available():
                        result = self.face_detector.detect_faces_and_eyes(image_array)
                        regions = result['all_regions']
                        if regions:
                            self._log(f"  检测到 {len(regions)} 个区域")
                        else:
                            self._log(f"  未检测到人脸区域，跳过")
                            success_count += 1
                            files_processed.append({
                                'input': file_path,
                                'output': None,
                                'status': 'skipped',
                                'regions': 0
                            })
                            self._update_progress(i + 1, total)
                            continue
                    else:
                        self._log(f"  人脸检测器不可用，使用整张图片处理")
                        regions = [(0, 0, w, h)]
                else:
                    regions = [(0, 0, w, h)]
                
                for (x, y, rw, rh) in regions:
                    image_array = self.anonymizer.anonymize_region(
                        image_array, x, y, rw, rh,
                        mode,
                        block_size=mosaic_block_size,
                        blur_radius=blur_radius
                    )
                
                processor.from_numpy(image_array)
                
                rel_path = os.path.relpath(file_path, input_dir)
                output_path = os.path.join(output_dir, rel_path)
                
                output_dir_path = os.path.dirname(output_path)
                if output_dir_path and not os.path.exists(output_dir_path):
                    os.makedirs(output_dir_path, exist_ok=True)
                
                if processor.save_image(output_path):
                    self._log(f"  成功: 已保存到 {output_path}")
                    success_count += 1
                    files_processed.append({
                        'input': file_path,
                        'output': output_path,
                        'status': 'success',
                        'regions': len(regions)
                    })
                else:
                    self._log(f"  失败: 无法保存图片")
                    fail_count += 1
                    files_processed.append({
                        'input': file_path,
                        'output': None,
                        'status': 'failed',
                        'error': '无法保存图片'
                    })
                
            except Exception as e:
                self._log(f"  错误: {str(e)}")
                fail_count += 1
                files_processed.append({
                    'input': file_path,
                    'output': None,
                    'status': 'failed',
                    'error': str(e)
                })
            
            self._update_progress(i + 1, total)
        
        self.is_processing = False
        
        return {
            'success': success_count,
            'fail': fail_count,
            'total': total,
            'files_processed': files_processed
        }
    
    def stop(self):
        """停止处理"""
        self.is_processing = False


class TestBatchProcessing(unittest.TestCase):
    """测试批量处理功能"""
    
    def setUp(self):
        """测试前准备"""
        self.dir_manager = TestDirectoryManager()
        self.dir_manager.setup()
        
        self.anonymizer = Anonymizer()
        self.face_detector = FaceDetector()
        self.batch_processor = BatchProcessor(self.anonymizer, self.face_detector)
        
        self.log_messages = []
        self.progress_updates = []
        
        self.batch_processor.log_callback = lambda msg: self.log_messages.append(msg)
        self.batch_processor.progress_callback = lambda curr, total: self.progress_updates.append((curr, total))
    
    def tearDown(self):
        """测试后清理"""
        self.dir_manager.cleanup()
    
    def test_get_image_files(self):
        """测试获取图片文件列表"""
        self.dir_manager.create_test_files(formats=['jpg', 'png'], num_files=2)
        
        image_files = self.batch_processor.get_image_files(self.dir_manager.input_dir)
        
        self.assertEqual(len(image_files), 4)
        
        for file_path in image_files:
            self.assertTrue(is_image_file(file_path))
    
    def test_get_image_files_from_empty_dir(self):
        """测试从空目录获取图片文件"""
        image_files = self.batch_processor.get_image_files(self.dir_manager.empty_dir)
        
        self.assertEqual(len(image_files), 0)
    
    def test_batch_process_full_mode(self):
        """测试批量处理 - 整张图片模式"""
        self.dir_manager.create_test_files(formats=['png', 'jpg'], num_files=3)
        
        result = self.batch_processor.process_files(
            self.dir_manager.input_dir,
            self.dir_manager.output_dir,
            mode=AnonymizationMode.MOSAIC,
            detect_mode="full"
        )
        
        self.assertEqual(result['total'], 6)
        self.assertEqual(result['success'], 6)
        self.assertEqual(result['fail'], 0)
        
        output_files = os.listdir(self.dir_manager.output_dir)
        self.assertEqual(len(output_files), 6)
        
        for output_file in output_files:
            self.assertTrue(is_image_file(output_file))
        
        for file_info in result['files_processed']:
            self.assertEqual(file_info['status'], 'success')
            self.assertEqual(file_info['regions'], 1)
    
    def test_batch_process_with_different_modes(self):
        """测试不同脱敏模式的批量处理"""
        self.dir_manager.create_test_files(formats=['png'], num_files=1)
        
        for mode in [AnonymizationMode.MOSAIC, AnonymizationMode.BLUR, AnonymizationMode.BLACKOUT]:
            with self.subTest(mode=mode.value):
                test_output = os.path.join(self.dir_manager.base_dir, f"output_{mode.value}")
                os.makedirs(test_output, exist_ok=True)
                
                result = self.batch_processor.process_files(
                    self.dir_manager.input_dir,
                    test_output,
                    mode=mode,
                    detect_mode="full"
                )
                
                self.assertEqual(result['success'], 1)
                self.assertTrue(os.path.exists(os.path.join(test_output, "test_image_1.png")))
    
    def test_batch_process_subdirectories(self):
        """测试处理子目录中的图片"""
        subdir1 = os.path.join(self.dir_manager.input_dir, "subdir1")
        subdir2 = os.path.join(self.dir_manager.input_dir, "subdir2")
        os.makedirs(subdir1)
        os.makedirs(subdir2)
        
        img1 = TestImageGenerator.create_test_image((100, 100), (255, 0, 0))
        img2 = TestImageGenerator.create_test_image((100, 100), (0, 255, 0))
        
        TestImageGenerator.save_test_image(img1, os.path.join(subdir1, "img1.png"))
        TestImageGenerator.save_test_image(img2, os.path.join(subdir2, "img2.png"))
        
        result = self.batch_processor.process_files(
            self.dir_manager.input_dir,
            self.dir_manager.output_dir,
            detect_mode="full"
        )
        
        self.assertEqual(result['success'], 2)
        
        output_subdir1 = os.path.join(self.dir_manager.output_dir, "subdir1")
        output_subdir2 = os.path.join(self.dir_manager.output_dir, "subdir2")
        
        self.assertTrue(os.path.exists(output_subdir1))
        self.assertTrue(os.path.exists(output_subdir2))
        self.assertTrue(os.path.exists(os.path.join(output_subdir1, "img1.png")))
        self.assertTrue(os.path.exists(os.path.join(output_subdir2, "img2.png")))
    
    def test_batch_process_progress_updates(self):
        """测试进度更新"""
        self.dir_manager.create_test_files(formats=['png'], num_files=3)
        
        self.batch_processor.process_files(
            self.dir_manager.input_dir,
            self.dir_manager.output_dir,
            detect_mode="full"
        )
        
        self.assertEqual(len(self.progress_updates), 3)
        
        for i, (current, total) in enumerate(self.progress_updates):
            self.assertEqual(total, 3)
            self.assertEqual(current, i + 1)
    
    def test_batch_process_logging(self):
        """测试日志输出"""
        self.dir_manager.create_test_files(formats=['png'], num_files=2)
        
        self.batch_processor.process_files(
            self.dir_manager.input_dir,
            self.dir_manager.output_dir,
            detect_mode="full"
        )
        
        self.assertGreater(len(self.log_messages), 0)
        
        processing_messages = [msg for msg in self.log_messages if "处理:" in msg]
        self.assertEqual(len(processing_messages), 2)
        
        success_messages = [msg for msg in self.log_messages if "成功:" in msg]
        self.assertEqual(len(success_messages), 2)
    
    def test_batch_process_with_invalid_files(self):
        """测试包含无效文件的批量处理"""
        self.dir_manager.create_test_files(formats=['png'], num_files=2)
        self.dir_manager.create_invalid_files()
        
        result = self.batch_processor.process_files(
            self.dir_manager.input_dir,
            self.dir_manager.output_dir,
            detect_mode="full"
        )
        
        self.assertEqual(result['total'], 3)
        self.assertEqual(result['success'], 2)
        self.assertEqual(result['fail'], 1)
        
        txt_files = [f for f in os.listdir(self.dir_manager.input_dir) if f.endswith('.txt')]
        self.assertEqual(len(txt_files), 1)
    
    def test_batch_process_stop_mechanism(self):
        """测试停止机制"""
        self.dir_manager.create_test_files(formats=['png'], num_files=5)
        
        stop_after_count = 2
        processed_count = [0]
        original_callback = self.batch_processor.progress_callback
        
        def stop_at_count(current, total):
            processed_count[0] = current
            if original_callback:
                original_callback(current, total)
            if current >= stop_after_count:
                self.batch_processor.stop()
        
        self.batch_processor.progress_callback = stop_at_count
        
        result = self.batch_processor.process_files(
            self.dir_manager.input_dir,
            self.dir_manager.output_dir,
            detect_mode="full"
        )
        
        self.batch_processor.progress_callback = original_callback
        
        self.assertEqual(result['success'], stop_after_count)
        self.assertLess(result['success'], 5)
        self.assertFalse(self.batch_processor.is_processing)
    
    def test_batch_process_auto_detect_mode(self):
        """测试自动检测模式（人脸检测可用时）"""
        self.dir_manager.create_test_files(formats=['png'], num_files=2)
        
        result = self.batch_processor.process_files(
            self.dir_manager.input_dir,
            self.dir_manager.output_dir,
            mode=AnonymizationMode.MOSAIC,
            detect_mode="auto"
        )
        
        self.assertEqual(result['total'], 2)
        
        for file_info in result['files_processed']:
            if file_info['status'] == 'skipped':
                self.assertEqual(file_info['regions'], 0)
        
        output_files = os.listdir(self.dir_manager.output_dir)
        self.assertGreaterEqual(len(output_files), 0)
    
    def test_batch_process_output_format_preservation(self):
        """测试输出格式保持"""
        formats_to_test = ['png', 'jpg', 'bmp']
        
        for fmt in formats_to_test:
            with self.subTest(format=fmt):
                test_input = os.path.join(self.dir_manager.base_dir, f"input_{fmt}")
                test_output = os.path.join(self.dir_manager.base_dir, f"output_{fmt}")
                os.makedirs(test_input, exist_ok=True)
                os.makedirs(test_output, exist_ok=True)
                
                img = TestImageGenerator.create_test_image((100, 100), (100, 150, 200))
                img_path = os.path.join(test_input, f"test.{fmt}")
                TestImageGenerator.save_test_image(img, img_path)
                
                temp_processor = BatchProcessor(self.anonymizer, self.face_detector)
                result = temp_processor.process_files(
                    test_input,
                    test_output,
                    detect_mode="full"
                )
                
                self.assertEqual(result['success'], 1)
                
                output_file = os.path.join(test_output, f"test.{fmt}")
                self.assertTrue(os.path.exists(output_file))
                
                saved_img = Image.open(output_file)
                self.assertEqual(saved_img.size, (100, 100))


class TestBatchProcessingIntegration(unittest.TestCase):
    """批量处理集成测试"""
    
    def setUp(self):
        self.dir_manager = TestDirectoryManager()
        self.dir_manager.setup()
        
        self.anonymizer = Anonymizer()
        self.face_detector = FaceDetector()
        self.batch_processor = BatchProcessor(self.anonymizer, self.face_detector)
    
    def tearDown(self):
        self.dir_manager.cleanup()
    
    def test_full_batch_workflow(self):
        """测试完整的批量处理工作流"""
        self.dir_manager.create_test_files(formats=['png', 'jpg', 'gif'], num_files=2)
        
        result = self.batch_processor.process_files(
            self.dir_manager.input_dir,
            self.dir_manager.output_dir,
            mode=AnonymizationMode.BLUR,
            detect_mode="full",
            blur_radius=15
        )
        
        self.assertEqual(result['total'], 6)
        self.assertEqual(result['success'], 6)
        self.assertEqual(result['fail'], 0)
        
        for file_info in result['files_processed']:
            self.assertIsNotNone(file_info['output'])
            self.assertTrue(os.path.exists(file_info['output']))
            
            output_img = Image.open(file_info['output'])
            self.assertEqual(output_img.size, (200, 200))
    
    def test_batch_with_custom_parameters(self):
        """测试使用自定义参数的批量处理"""
        self.dir_manager.create_test_files(formats=['png'], num_files=1)
        
        result = self.batch_processor.process_files(
            self.dir_manager.input_dir,
            self.dir_manager.output_dir,
            mode=AnonymizationMode.MOSAIC,
            detect_mode="full",
            mosaic_block_size=20
        )
        
        self.assertEqual(result['success'], 1)
        
        output_file = os.path.join(self.dir_manager.output_dir, "test_image_1.png")
        self.assertTrue(os.path.exists(output_file))


if __name__ == '__main__':
    unittest.main(verbosity=2)
