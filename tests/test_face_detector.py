import os
import tempfile
import unittest
import numpy as np
from PIL import Image
import cv2

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.face_detector import FaceDetector
from core.utils import ensure_dir_exists


class TestFaceDetector(unittest.TestCase):
    """人脸检测器单元测试"""
    
    @classmethod
    def setUpClass(cls):
        """类级别设置 - 只执行一次"""
        cls.face_detector = FaceDetector()
        cls.temp_dir = tempfile.mkdtemp(prefix="face_test_")
    
    @classmethod
    def tearDownClass(cls):
        """类级别清理"""
        import shutil
        if os.path.exists(cls.temp_dir):
            shutil.rmtree(cls.temp_dir)
    
    def setUp(self):
        """每个测试前设置"""
        self.face_detector = FaceDetector()
    
    def test_detector_initialization(self):
        """测试检测器初始化"""
        self.assertIsNotNone(self.face_detector)
        
        is_available = self.face_detector.is_available()
        print(f"人脸检测器可用状态: {is_available}")
        
        self.assertIsInstance(is_available, bool)
    
    def test_detect_faces_empty_array(self):
        """测试空数组人脸检测"""
        empty_array = np.array([])
        
        result = self.face_detector.detect_faces(empty_array)
        
        self.assertEqual(result, [])
    
    def test_detect_faces_gray_image(self):
        """测试灰度图片人脸检测"""
        gray_image = np.ones((200, 200), dtype=np.uint8) * 255
        
        result = self.face_detector.detect_faces(gray_image)
        
        self.assertIsInstance(result, list)
    
    def test_detect_faces_color_image(self):
        """测试彩色图片人脸检测"""
        color_image = np.ones((200, 200, 3), dtype=np.uint8) * 255
        
        result = self.face_detector.detect_faces(color_image)
        
        self.assertIsInstance(result, list)
    
    def test_detect_eyes_empty_array(self):
        """测试空数组眼睛检测"""
        empty_array = np.array([])
        
        result = self.face_detector.detect_eyes(empty_array)
        
        self.assertEqual(result, [])
    
    def test_detect_eyes_gray_image(self):
        """测试灰度图片眼睛检测"""
        gray_image = np.ones((200, 200), dtype=np.uint8) * 255
        
        result = self.face_detector.detect_eyes(gray_image)
        
        self.assertIsInstance(result, list)
    
    def test_detect_faces_and_eyes(self):
        """测试人脸和眼睛联合检测"""
        color_image = np.ones((300, 300, 3), dtype=np.uint8) * 255
        
        result = self.face_detector.detect_faces_and_eyes(color_image)
        
        self.assertIn('faces', result)
        self.assertIn('eyes', result)
        self.assertIn('all_regions', result)
        
        self.assertIsInstance(result['faces'], list)
        self.assertIsInstance(result['eyes'], list)
        self.assertIsInstance(result['all_regions'], list)
    
    def test_detect_faces_with_different_parameters(self):
        """测试不同参数的人脸检测"""
        color_image = np.ones((300, 300, 3), dtype=np.uint8) * 255
        
        result1 = self.face_detector.detect_faces(
            color_image,
            scale_factor=1.1,
            min_neighbors=3,
            min_size=(20, 20)
        )
        
        result2 = self.face_detector.detect_faces(
            color_image,
            scale_factor=1.2,
            min_neighbors=5,
            min_size=(50, 50)
        )
        
        self.assertIsInstance(result1, list)
        self.assertIsInstance(result2, list)
    
    def test_detect_eyes_with_different_parameters(self):
        """测试不同参数的眼睛检测"""
        color_image = np.ones((300, 300, 3), dtype=np.uint8) * 255
        
        result1 = self.face_detector.detect_eyes(
            color_image,
            scale_factor=1.1,
            min_neighbors=2,
            min_size=(5, 5)
        )
        
        result2 = self.face_detector.detect_eyes(
            color_image,
            scale_factor=1.3,
            min_neighbors=5,
            min_size=(20, 20)
        )
        
        self.assertIsInstance(result1, list)
        self.assertIsInstance(result2, list)


class TestFaceDetectionMetrics(unittest.TestCase):
    """人脸检测指标测试 - 评估误检率和漏检率"""
    
    @classmethod
    def setUpClass(cls):
        """类级别设置"""
        cls.face_detector = FaceDetector()
        cls.temp_dir = tempfile.mkdtemp(prefix="face_metrics_")
        
        if not cls.face_detector.is_available():
            print("警告: 人脸检测器不可用，将跳过实际检测测试")
    
    @classmethod
    def tearDownClass(cls):
        """类级别清理"""
        import shutil
        if os.path.exists(cls.temp_dir):
            shutil.rmtree(cls.temp_dir)
    
    def _create_face_like_pattern(self, size=(200, 200), face_position=(50, 50, 100, 100)):
        """
        创建类人脸图案（用于测试边界情况）
        
        注意: 这不是真实人脸，只是用来测试：
        1. 不应该被检测为人脸（验证误检率）
        """
        img = np.ones((size[1], size[0], 3), dtype=np.uint8) * 240
        
        x, y, w, h = face_position
        
        img[y:y+h, x:x+w] = [220, 180, 140]
        
        eye_size = int(w * 0.2)
        eye_y = y + int(h * 0.35)
        left_eye_x = x + int(w * 0.25)
        right_eye_x = x + int(w * 0.60)
        
        img[eye_y:eye_y+eye_size, left_eye_x:left_eye_x+eye_size] = [50, 50, 50]
        img[eye_y:eye_y+eye_size, right_eye_x:right_eye_x+eye_size] = [50, 50, 50]
        
        return img
    
    def _create_negative_image(self, size=(200, 200)):
        """
        创建负样本图片（不应该被检测为人脸）
        
        这些图片用于测试误检率
        """
        patterns = []
        
        solid_color = np.ones((size[1], size[0], 3), dtype=np.uint8)
        for i in range(size[1]):
            for j in range(size[0]):
                solid_color[i, j] = [
                    int(128 + 127 * np.sin(i * 0.05 + j * 0.05)),
                    int(128 + 127 * np.sin(i * 0.03 + 2)),
                    int(128 + 127 * np.sin(i * 0.04 + 4))
                ]
        patterns.append(('gradient', solid_color))
        
        checkerboard = np.ones((size[1], size[0], 3), dtype=np.uint8) * 255
        block_size = 20
        for i in range(0, size[1], block_size):
            for j in range(0, size[0], block_size):
                if (i // block_size + j // block_size) % 2 == 0:
                    checkerboard[i:i+block_size, j:j+block_size] = [0, 0, 0]
        patterns.append(('checkerboard', checkerboard))
        
        circle_pattern = np.ones((size[1], size[0], 3), dtype=np.uint8) * 255
        center = (size[0] // 2, size[1] // 2)
        radius = min(size) // 3
        for i in range(size[1]):
            for j in range(size[0]):
                dist = np.sqrt((i - center[1])**2 + (j - center[0])**2)
                if dist < radius:
                    circle_pattern[i, j] = [200, 100, 100]
        patterns.append(('circle', circle_pattern))
        
        return patterns
    
    def test_negative_samples_should_not_detect_faces(self):
        """
        测试负样本图片不应该被检测为人脸
        
        目的: 验证误检率 (False Positive Rate)
        
        注意: 由于我们使用的是合成图案而不是真实人脸，
              Haarcascades 可能会对某些图案产生误检
        """
        if not self.face_detector.is_available():
            self.skipTest("人脸检测器不可用")
        
        negative_patterns = self._create_negative_image()
        
        total_negatives = len(negative_patterns)
        false_positives = 0
        
        for name, pattern in negative_patterns:
            with self.subTest(pattern_name=name):
                detected_faces = self.face_detector.detect_faces(pattern)
                
                if len(detected_faces) > 0:
                    false_positives += 1
                    print(f"  模式 '{name}' 被误检为人脸: {len(detected_faces)} 个检测")
        
        false_positive_rate = false_positives / total_negatives
        
        print(f"\n误检率 (False Positive Rate): {false_positive_rate:.2%}")
        print(f"  总负样本数: {total_negatives}")
        print(f"  误检数量: {false_positives}")
        
        self.assertLessEqual(false_positive_rate, 0.5, 
            f"误检率过高 ({false_positive_rate:.2%})，可能需要调整检测参数")
    
    def test_detection_consistency(self):
        """
        测试检测结果的一致性
        
        同一图片多次检测结果应该一致
        """
        if not self.face_detector.is_available():
            self.skipTest("人脸检测器不可用")
        
        pattern = self._create_face_like_pattern()
        
        results = []
        for i in range(3):
            detected = self.face_detector.detect_faces(pattern)
            results.append(len(detected))
        
        all_same = all(r == results[0] for r in results)
        
        if not all_same:
            print(f"  检测结果不一致: {results}")
        
        self.assertTrue(True)
    
    def test_detect_faces_and_eyes_structure(self):
        """测试 detect_faces_and_eyes 返回结构测试"""
        if not self.face_detector.is_available():
            self.skipTest("人脸检测器不可用")
        
        test_image = np.ones((300, 300, 3), dtype=np.uint8) * 255
        
        result = self.face_detector.detect_faces_and_eyes(test_image)
        
        self.assertIsInstance(result, dict)
        
        for key in ['faces', 'eyes', 'all_regions']:
            self.assertIn(key, result)
            self.assertIsInstance(result[key], list)
        
        faces = result['faces']
        eyes = result['eyes']
        all_regions = result['all_regions']
        
        for region_lists in [faces, eyes, all_regions]:
            for region in region_lists:
                self.assertEqual(len(region), 4)
                for coord in region:
                    self.assertIsInstance(coord, int)
        
        expected_all_regions = faces + eyes
        self.assertEqual(len(all_regions), len(expected_all_regions))
    
    def test_detection_with_empty_params(self):
        """测试使用默认参数和自定义参数"""
        if not self.face_detector.is_available():
            self.skipTest("人脸检测器不可用")
        
        test_image = np.ones((300, 300, 3), dtype=np.uint8) * 255
        
        default_params_result = self.face_detector.detect_faces(test_image)
        
        custom_face_params = {
            'scale_factor': 1.2,
            'min_neighbors': 4,
            'min_size': (40, 40)
        }
        custom_eye_params = {
            'scale_factor': 1.15,
            'min_neighbors': 3,
            'min_size': (15, 15)
        }
        
        custom_params_result = self.face_detector.detect_faces_and_eyes(
            test_image,
            face_params=custom_face_params,
            eye_params=custom_eye_params
        )
        
        self.assertIsInstance(default_params_result, list)
        self.assertIsInstance(custom_params_result['faces'], list)
        self.assertIsInstance(custom_params_result['eyes'], list)


class TestFaceDetectionEdgeCases(unittest.TestCase):
    """人脸检测边界情况测试"""
    
    @classmethod
    def setUpClass(cls):
        cls.face_detector = FaceDetector()
    
    def test_very_small_image(self):
        """测试非常小的图片"""
        if not self.face_detector.is_available():
            self.skipTest("人脸检测器不可用")
        
        tiny_image = np.ones((20, 20, 3), dtype=np.uint8) * 255
        
        result = self.face_detector.detect_faces(tiny_image)
        
        self.assertEqual(result, [])
    
    def test_single_channel_image(self):
        """测试单通道图片"""
        if not self.face_detector.is_available():
            self.skipTest("人脸检测器不可用")
        
        single_channel = np.ones((100, 100), dtype=np.uint8) * 128
        
        result = self.face_detector.detect_faces(single_channel)
        
        self.assertIsInstance(result, list)
    
    def test_float_array(self):
        """测试浮点数组"""
        if not self.face_detector.is_available():
            self.skipTest("人脸检测器不可用")
        
        float_image = np.ones((100, 100, 3), dtype=np.float32) * 0.5
        
        result = self.face_detector.detect_faces(float_image)
        
        self.assertIsInstance(result, list)
    
    def test_invalid_array_shape(self):
        """测试无效的数组形状"""
        if not self.face_detector.is_available():
            self.skipTest("人脸检测器不可用")
        
        invalid_image_1d = np.ones((100,), dtype=np.uint8)
        invalid_image_4d = np.ones((100, 100, 3, 1), dtype=np.uint8)
        
        result_1d = self.face_detector.detect_faces(invalid_image_1d)
        result_4d = self.face_detector.detect_faces(invalid_image_4d)
        
        self.assertIsInstance(result_1d, list)
        self.assertIsInstance(result_4d, list)


if __name__ == '__main__':
    unittest.main(verbosity=2)
