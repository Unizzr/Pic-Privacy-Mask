import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from typing import Optional, List, Tuple, Dict, Any
import numpy as np

from core.image_processor import ImageProcessor
from core.anonymizer import Anonymizer, AnonymizationMode
from core.face_detector import FaceDetector, DetectionStrictness, DetectionMode
from core.text_detector import TextDetector, TextPattern
from core.utils import get_logger, get_output_path, is_image_file

from .image_canvas import ImageCanvas
from .batch_dialog import BatchDialog


logger = get_logger(__name__)


class MainWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("图片隐私保护工具 v2.0")
        self.root.geometry("1280x850")
        self.root.minsize(1000, 700)
        
        self.image_processor = ImageProcessor()
        self.anonymizer = Anonymizer()
        self.face_detector = FaceDetector()
        self.text_detector = TextDetector()
        
        self.current_mode = AnonymizationMode.MOSAIC
        self.mosaic_block_size = 10
        self.blur_radius = 10
        
        self.detection_mode = DetectionMode.BOTH
        self.detection_sensitivity = FaceDetector.DEFAULT_SENSITIVITY
        
        self.detect_id_card = True
        self.detect_phone = True
        self.detect_license_plate = True
        
        self.detected_face_regions: List[Tuple[int, int, int, int]] = []
        self.detected_text_regions: List[Tuple[int, int, int, int, str, str]] = []
        
        self._setup_ui()
        self._setup_menu()
        self._bind_events()
        
        logger.info("主窗口初始化完成 (v2.0)")
    
    def _setup_ui(self):
        self.main_paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        self.main_paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.left_frame = ttk.Frame(self.main_paned, width=900)
        self.main_paned.add(self.left_frame, weight=3)
        
        self.canvas_frame = ttk.LabelFrame(self.left_frame, text="图片预览 (支持区域微调：拖拽移动、边角缩放、Delete键删除)")
        self.canvas_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.image_canvas = ImageCanvas(self.canvas_frame)
        self.image_canvas.pack(fill=tk.BOTH, expand=True)
        
        self.right_frame = ttk.Frame(self.main_paned, width=380)
        self.main_paned.add(self.right_frame, weight=1)
        
        self._create_detection_panel()
        self._create_anonymization_panel()
        self._create_action_panel()
        self._create_info_panel()
        self._create_status_bar()
    
    def _create_detection_panel(self):
        detect_frame = ttk.LabelFrame(self.right_frame, text="检测设置")
        detect_frame.pack(fill=tk.X, padx=5, pady=5)
        
        mode_label = ttk.Label(detect_frame, text="检测模式:")
        mode_label.pack(anchor=tk.W, padx=10, pady=(5, 2))
        
        self.detection_mode_var = tk.StringVar(value="both")
        modes = [
            ("仅检测人脸", "face_only"),
            ("仅检测文本", "text_only"),
            ("同时检测", "both")
        ]
        
        for text, value in modes:
            rb = ttk.Radiobutton(
                detect_frame, text=text, 
                variable=self.detection_mode_var, 
                value=value,
                command=self._on_detection_mode_change
            )
            rb.pack(anchor=tk.W, padx=20, pady=1)
        
        sensitivity_frame = ttk.Frame(detect_frame)
        sensitivity_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(sensitivity_frame, text="检测灵敏度:").pack(anchor=tk.W)
        
        self.sensitivity_scale = ttk.Scale(
            sensitivity_frame, 
            from_=FaceDetector.MIN_SENSITIVITY, 
            to=FaceDetector.MAX_SENSITIVITY,
            orient=tk.HORIZONTAL,
            value=self.detection_sensitivity,
            command=self._on_sensitivity_change
        )
        self.sensitivity_scale.pack(fill=tk.X, pady=3)
        
        sensitivity_info = ttk.Frame(sensitivity_frame)
        sensitivity_info.pack(fill=tk.X)
        
        ttk.Label(sensitivity_info, text="严格", foreground='blue').pack(side=tk.LEFT)
        self.sensitivity_label = ttk.Label(
            sensitivity_info, 
            text=f"当前: {self.detection_sensitivity} (平衡)",
            foreground='green'
        )
        self.sensitivity_label.pack(side=tk.LEFT, expand=True)
        ttk.Label(sensitivity_info, text="宽松", foreground='red').pack(side=tk.RIGHT)
        
        text_pattern_frame = ttk.LabelFrame(detect_frame, text="文本检测类型 (可多选)")
        text_pattern_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.id_card_var = tk.BooleanVar(value=True)
        self.phone_var = tk.BooleanVar(value=True)
        self.license_plate_var = tk.BooleanVar(value=True)
        
        ttk.Checkbutton(
            text_pattern_frame, text="身份证号",
            variable=self.id_card_var,
            command=self._on_text_pattern_change
        ).pack(anchor=tk.W, padx=10, pady=2)
        
        ttk.Checkbutton(
            text_pattern_frame, text="手机号",
            variable=self.phone_var,
            command=self._on_text_pattern_change
        ).pack(anchor=tk.W, padx=10, pady=2)
        
        ttk.Checkbutton(
            text_pattern_frame, text="车牌号",
            variable=self.license_plate_var,
            command=self._on_text_pattern_change
        ).pack(anchor=tk.W, padx=10, pady=2)
        
        ocr_status = "OCR引擎: 已就绪" if self.text_detector.is_available() else "OCR引擎: 未安装 (使用轮廓检测)"
        ocr_label = ttk.Label(
            text_pattern_frame, 
            text=ocr_status,
            foreground='green' if self.text_detector.is_available() else 'orange',
            font=('Arial', 8)
        )
        ocr_label.pack(anchor=tk.W, padx=10, pady=(5, 0))
    
    def _create_anonymization_panel(self):
        mode_frame = ttk.LabelFrame(self.right_frame, text="脱敏模式")
        mode_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.mode_var = tk.StringVar(value="mosaic")
        
        ttk.Radiobutton(mode_frame, text="马赛克", variable=self.mode_var, 
                       value="mosaic", command=self._on_mode_change).pack(anchor=tk.W, padx=10, pady=3)
        ttk.Radiobutton(mode_frame, text="模糊", variable=self.mode_var, 
                       value="blur", command=self._on_mode_change).pack(anchor=tk.W, padx=10, pady=3)
        ttk.Radiobutton(mode_frame, text="涂黑", variable=self.mode_var, 
                       value="blackout", command=self._on_mode_change).pack(anchor=tk.W, padx=10, pady=3)
        
        params_frame = ttk.LabelFrame(self.right_frame, text="参数设置")
        params_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(params_frame, text="马赛克粒度:").pack(anchor=tk.W, padx=10, pady=(5, 0))
        self.mosaic_scale = ttk.Scale(params_frame, from_=2, to=50, orient=tk.HORIZONTAL,
                                       value=self.mosaic_block_size, command=self._on_mosaic_change)
        self.mosaic_scale.pack(fill=tk.X, padx=10, pady=5)
        self.mosaic_label = ttk.Label(params_frame, text=f"当前: {self.mosaic_block_size}")
        self.mosaic_label.pack(anchor=tk.W, padx=10, pady=(0, 5))
        
        ttk.Label(params_frame, text="模糊强度:").pack(anchor=tk.W, padx=10, pady=(5, 0))
        self.blur_scale = ttk.Scale(params_frame, from_=1, to=30, orient=tk.HORIZONTAL,
                                    value=self.blur_radius, command=self._on_blur_change)
        self.blur_scale.pack(fill=tk.X, padx=10, pady=5)
        self.blur_label = ttk.Label(params_frame, text=f"当前: {self.blur_radius}")
        self.blur_label.pack(anchor=tk.W, padx=10, pady=(0, 5))
    
    def _create_action_panel(self):
        action_frame = ttk.LabelFrame(self.right_frame, text="操作")
        action_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.detect_btn = ttk.Button(action_frame, text="自动检测", command=self._auto_detect)
        self.detect_btn.pack(fill=tk.X, padx=10, pady=3)
        
        self.detect_face_btn = ttk.Button(action_frame, text="仅检测人脸", command=self._detect_faces_only)
        self.detect_face_btn.pack(fill=tk.X, padx=10, pady=3)
        
        self.detect_text_btn = ttk.Button(action_frame, text="仅检测文本", command=self._detect_text_only)
        self.detect_text_btn.pack(fill=tk.X, padx=10, pady=3)
        
        btn_separator = ttk.Separator(action_frame, orient=tk.HORIZONTAL)
        btn_separator.pack(fill=tk.X, padx=10, pady=5)
        
        self.apply_region_btn = ttk.Button(action_frame, text="应用到选中区域", command=self._apply_to_selected)
        self.apply_region_btn.pack(fill=tk.X, padx=10, pady=3)
        
        self.apply_all_btn = ttk.Button(action_frame, text="应用到所有检测区域", command=self._apply_to_all_detected)
        self.apply_all_btn.pack(fill=tk.X, padx=10, pady=3)
        
        btn_separator2 = ttk.Separator(action_frame, orient=tk.HORIZONTAL)
        btn_separator2.pack(fill=tk.X, padx=10, pady=5)
        
        self.reset_btn = ttk.Button(action_frame, text="重置图片", command=self._reset_image)
        self.reset_btn.pack(fill=tk.X, padx=10, pady=3)
        
        self.save_btn = ttk.Button(action_frame, text="保存图片", command=self._save_image)
        self.save_btn.pack(fill=tk.X, padx=10, pady=3)
    
    def _create_info_panel(self):
        info_frame = ttk.LabelFrame(self.right_frame, text="检测信息")
        info_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.info_text = tk.Text(info_frame, wrap=tk.WORD, height=10, state=tk.DISABLED)
        self.info_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        tip_label = ttk.Label(
            info_frame, 
            text="提示: 选中区域后可拖拽移动、边角缩放，按Delete键删除",
            foreground='gray',
            font=('Arial', 8)
        )
        tip_label.pack(anchor=tk.W, padx=5, pady=2)
    
    def _create_status_bar(self):
        self.status_var = tk.StringVar(value="就绪 - 请打开图片开始处理")
        self.status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)
    
    def _setup_menu(self):
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="文件", menu=file_menu)
        file_menu.add_command(label="打开图片", command=self._open_image, accelerator="Ctrl+O")
        file_menu.add_command(label="保存图片", command=self._save_image, accelerator="Ctrl+S")
        file_menu.add_separator()
        file_menu.add_command(label="批量处理", command=self._open_batch_dialog)
        file_menu.add_separator()
        file_menu.add_command(label="退出", command=self.root.quit)
        
        edit_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="编辑", menu=edit_menu)
        edit_menu.add_command(label="重置图片", command=self._reset_image)
        edit_menu.add_separator()
        edit_menu.add_command(label="清除选中区域", command=self._clear_selections)
        edit_menu.add_command(label="清除检测区域", command=self._clear_detected_regions)
        edit_menu.add_command(label="清除所有区域", command=self._clear_all_regions)
        
        detect_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="检测", menu=detect_menu)
        detect_menu.add_command(label="自动检测", command=self._auto_detect)
        detect_menu.add_separator()
        detect_menu.add_command(label="仅检测人脸", command=self._detect_faces_only)
        detect_menu.add_command(label="仅检测文本", command=self._detect_text_only)
        
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="帮助", menu=help_menu)
        help_menu.add_command(label="使用说明", command=self._show_help)
        help_menu.add_command(label="关于", command=self._show_about)
    
    def _bind_events(self):
        self.root.bind("<Control-o>", lambda e: self._open_image())
        self.root.bind("<Control-s>", lambda e: self._save_image())
        self.root.bind("<F5>", lambda e: self._auto_detect())
    
    def _on_detection_mode_change(self):
        mode_map = {
            "face_only": DetectionMode.FACE_ONLY,
            "text_only": DetectionMode.TEXT_ONLY,
            "both": DetectionMode.BOTH
        }
        self.detection_mode = mode_map.get(self.detection_mode_var.get(), DetectionMode.BOTH)
        logger.info(f"检测模式已切换为: {self.detection_mode.value}")
    
    def _on_sensitivity_change(self, value):
        self.detection_sensitivity = int(float(value))
        self.face_detector.set_sensitivity(self.detection_sensitivity)
        
        if self.detection_sensitivity < 30:
            level_text = "严格"
            level_color = 'blue'
        elif self.detection_sensitivity > 70:
            level_text = "宽松"
            level_color = 'red'
        else:
            level_text = "平衡"
            level_color = 'green'
        
        self.sensitivity_label.config(
            text=f"当前: {self.detection_sensitivity} ({level_text})",
            foreground=level_color
        )
    
    def _on_text_pattern_change(self):
        self.detect_id_card = self.id_card_var.get()
        self.detect_phone = self.phone_var.get()
        self.detect_license_plate = self.license_plate_var.get()
        logger.info(f"文本检测模式: 身份证={self.detect_id_card}, 手机号={self.detect_phone}, 车牌={self.detect_license_plate}")
    
    def _on_mode_change(self):
        mode_map = {
            "mosaic": AnonymizationMode.MOSAIC,
            "blur": AnonymizationMode.BLUR,
            "blackout": AnonymizationMode.BLACKOUT
        }
        self.current_mode = mode_map.get(self.mode_var.get(), AnonymizationMode.MOSAIC)
        logger.info(f"脱敏模式已切换为: {self.current_mode.value}")
    
    def _on_mosaic_change(self, value):
        self.mosaic_block_size = int(float(value))
        self.mosaic_label.config(text=f"当前: {self.mosaic_block_size}")
    
    def _on_blur_change(self, value):
        self.blur_radius = int(float(value))
        self.blur_label.config(text=f"当前: {self.blur_radius}")
    
    def _open_image(self):
        filetypes = [
            ("图片文件", "*.jpg *.jpeg *.png *.bmp *.gif *.tiff *.webp"),
            ("所有文件", "*.*")
        ]
        
        file_path = filedialog.askopenfilename(
            title="选择图片文件",
            filetypes=filetypes
        )
        
        if file_path:
            if self.image_processor.load_image(file_path):
                self.image_canvas.clear_all()
                self.image_canvas.set_image(self.image_processor.current_image)
                self.detected_face_regions = []
                self.detected_text_regions = []
                self._update_status(f"已加载: {os.path.basename(file_path)}")
                self._update_info(
                    "图片已加载\n\n"
                    "可用操作:\n"
                    "  • 鼠标拖动框选区域\n"
                    "  • 点击\"自动检测\"识别人脸和文本\n"
                    "  • 选中区域后可拖拽移动、边角缩放\n"
                    "  • 按Delete键删除选中区域"
                )
            else:
                messagebox.showerror("错误", f"无法加载图片: {file_path}")
    
    def _save_image(self):
        if self.image_processor.current_image is None:
            messagebox.showwarning("警告", "没有可保存的图片")
            return
        
        if self.image_processor.image_path:
            default_path = get_output_path(self.image_processor.image_path)
        else:
            default_path = ""
        
        filetypes = [
            ("PNG图片", "*.png"),
            ("JPEG图片", "*.jpg *.jpeg"),
            ("BMP图片", "*.bmp"),
            ("所有文件", "*.*")
        ]
        
        file_path = filedialog.asksaveasfilename(
            title="保存图片",
            defaultextension=".png",
            initialfile=os.path.basename(default_path) if default_path else "",
            initialdir=os.path.dirname(default_path) if default_path else "",
            filetypes=filetypes
        )
        
        if file_path:
            if self.image_processor.save_image(file_path):
                messagebox.showinfo("成功", f"图片已保存到: {file_path}")
                self._update_status(f"已保存: {os.path.basename(file_path)}")
            else:
                messagebox.showerror("错误", "保存图片失败")
    
    def _auto_detect(self):
        if self.image_processor.current_image is None:
            messagebox.showwarning("警告", "请先加载图片")
            return
        
        image_array = self.image_processor.to_numpy()
        
        detected_info = []
        
        if self.detection_mode in [DetectionMode.FACE_ONLY, DetectionMode.BOTH]:
            if not self.face_detector.is_available():
                messagebox.showwarning("警告", "人脸检测器不可用")
            else:
                self._detect_faces(image_array)
                detected_info.append(f"人脸: {len(self.detected_face_regions)} 个")
        
        if self.detection_mode in [DetectionMode.TEXT_ONLY, DetectionMode.BOTH]:
            self._detect_text(image_array)
            detected_info.append(f"文本: {len(self.detected_text_regions)} 个")
        
        if detected_info:
            info_msg = "检测完成: " + ", ".join(detected_info)
            self._update_status(info_msg)
            
            info_text = "检测结果:\n"
            if self.detected_face_regions:
                info_text += f"\n人脸区域 ({len(self.detected_face_regions)} 个):"
                for i, (x, y, w, h) in enumerate(self.detected_face_regions):
                    info_text += f"\n  {i+1}. ({x}, {y}) {w}x{h}"
            
            if self.detected_text_regions:
                info_text += f"\n\n文本区域 ({len(self.detected_text_regions)} 个):"
                for i, (x, y, w, h, pattern, text) in enumerate(self.detected_text_regions):
                    pattern_label = self.text_detector.get_pattern_label(pattern)
                    info_text += f"\n  {i+1}. [{pattern_label}] ({x}, {y}) {w}x{h}"
                    if text and len(text) <= 20:
                        info_text += f" - {text}"
            
            self._update_info(info_text)
        else:
            self._update_status("未检测到任何区域")
            self._update_info("未检测到任何人脸或文本敏感区域")
    
    def _detect_faces_only(self):
        if self.image_processor.current_image is None:
            messagebox.showwarning("警告", "请先加载图片")
            return
        
        if not self.face_detector.is_available():
            messagebox.showwarning("警告", "人脸检测器不可用")
            return
        
        image_array = self.image_processor.to_numpy()
        self._detect_faces(image_array)
        
        self._update_status(f"人脸检测完成: {len(self.detected_face_regions)} 个")
        self._update_info(
            f"人脸检测结果:\n\n"
            f"检测到 {len(self.detected_face_regions)} 个人脸区域\n"
            f"灵敏度设置: {self.detection_sensitivity}"
        )
    
    def _detect_text_only(self):
        if self.image_processor.current_image is None:
            messagebox.showwarning("警告", "请先加载图片")
            return
        
        image_array = self.image_processor.to_numpy()
        self._detect_text(image_array)
        
        self._update_status(f"文本检测完成: {len(self.detected_text_regions)} 个")
        self._update_info(
            f"文本检测结果:\n\n"
            f"检测到 {len(self.detected_text_regions)} 个文本区域\n"
            f"检测类型: 身份证={self.detect_id_card}, 手机号={self.detect_phone}, 车牌={self.detect_license_plate}"
        )
    
    def _detect_faces(self, image_array: np.ndarray):
        result = self.face_detector.detect_faces_and_eyes(
            image_array,
            {'sensitivity': self.detection_sensitivity}
        )
        
        self.detected_face_regions = result['all_regions']
        
        metadata = []
        for i, _ in enumerate(self.detected_face_regions):
            metadata.append({'label': f"人脸{i+1}", 'pattern': 'face'})
        
        self.image_canvas.set_detected_regions(
            self.detected_face_regions,
            region_type="face",
            metadata=metadata
        )
        
        logger.info(f"人脸检测完成: {len(self.detected_face_regions)} 个区域")
    
    def _detect_text(self, image_array: np.ndarray):
        patterns = []
        
        if self.detect_id_card:
            patterns.append(TextPattern.ID_CARD)
        if self.detect_phone:
            patterns.append(TextPattern.PHONE)
        if self.detect_license_plate:
            patterns.append(TextPattern.LICENSE_PLATE)
        
        if not patterns:
            logger.warning("未选择任何文本检测类型")
            self.detected_text_regions = []
            return
        
        if len(patterns) == 3:
            patterns = [TextPattern.ALL]
        
        text_results = self.text_detector.detect_text_regions(
            image_array,
            patterns=patterns
        )
        
        self.detected_text_regions = text_results
        
        regions = [(x, y, w, h) for (x, y, w, h, pattern, text) in text_results]
        metadata = []
        
        for (x, y, w, h, pattern, text) in text_results:
            pattern_label = self.text_detector.get_pattern_label(pattern)
            metadata.append({
                'label': pattern_label,
                'pattern': pattern,
                'text': text
            })
        
        if regions:
            self.image_canvas.add_detected_regions(
                regions,
                region_type="text",
                metadata=metadata
            )
        
        logger.info(f"文本检测完成: {len(self.detected_text_regions)} 个区域")
    
    def _apply_to_selected(self):
        manual_regions = self.image_canvas.get_manual_regions()
        if not manual_regions:
            all_regions = self.image_canvas.get_all_regions()
            if not all_regions:
                messagebox.showwarning("警告", "没有可应用的区域，请先用鼠标框选或自动检测")
                return
            messagebox.showinfo("提示", "请先框选区域或使用自动检测功能")
            return
        
        self._apply_anonymization(manual_regions)
        self.image_canvas.clear_manual_regions()
    
    def _apply_to_clicked_regions(self):
        selected = self.image_canvas.get_selected_regions()
        if not selected:
            all_regions = self.image_canvas.get_all_regions()
            if not all_regions:
                messagebox.showwarning("警告", "没有可应用的区域，请先用鼠标框选或自动检测")
                return
            messagebox.showinfo("提示", "请先点击选择要应用的区域（选中后显示绿色控制点）")
            return
        
        self._apply_anonymization(selected)
        self.image_canvas.clear_selections()
    
    def _apply_to_all_detected(self):
        detected = self.image_canvas.get_detected_regions()
        if not detected:
            messagebox.showwarning("警告", "没有检测到任何区域，请先点击自动检测")
            return
        
        self._apply_anonymization(detected)
        self.image_canvas.clear_detected_regions()
        self.detected_face_regions = []
        self.detected_text_regions = []
    
    def _apply_anonymization(self, regions: List[Tuple[int, int, int, int]]):
        if self.image_processor.current_image is None:
            return
        
        try:
            image_array = self.image_processor.to_numpy()
            
            for (x, y, w, h) in regions:
                image_array = self.anonymizer.anonymize_region(
                    image_array, x, y, w, h,
                    self.current_mode,
                    block_size=self.mosaic_block_size,
                    blur_radius=self.blur_radius
                )
            
            self.image_processor.from_numpy(image_array)
            self.image_canvas.set_image(self.image_processor.current_image)
            
            mode_names = {
                AnonymizationMode.MOSAIC: "马赛克",
                AnonymizationMode.BLUR: "模糊",
                AnonymizationMode.BLACKOUT: "涂黑"
            }
            
            msg = f"已对 {len(regions)} 个区域应用{mode_names[self.current_mode]}效果"
            self._update_status(msg)
            self._update_info(msg)
            logger.info(msg)
            
        except Exception as e:
            logger.error(f"应用脱敏效果失败: {str(e)}", exc_info=True)
            messagebox.showerror("错误", f"应用效果失败: {str(e)}")
    
    def _reset_image(self):
        if self.image_processor.original_image is None:
            messagebox.showwarning("警告", "没有可重置的图片")
            return
        
        self.image_processor.reset_image()
        self.image_canvas.set_image(self.image_processor.current_image)
        self.image_canvas.clear_all()
        self.detected_face_regions = []
        self.detected_text_regions = []
        
        self._update_status("图片已重置")
        self._update_info("图片已重置为原始状态")
        logger.info("图片已重置")
    
    def _clear_selections(self):
        self.image_canvas.clear_manual_regions()
        self._update_status("已清除框选区域")
    
    def _clear_detected_regions(self):
        self.image_canvas.clear_detected_regions()
        self.detected_face_regions = []
        self.detected_text_regions = []
        self._update_status("已清除检测区域")
    
    def _clear_all_regions(self):
        self.image_canvas.clear_all()
        self.detected_face_regions = []
        self.detected_text_regions = []
        self._update_status("已清除所有区域")
    
    def _open_batch_dialog(self):
        dialog = BatchDialog(self.root, self.image_processor, self.anonymizer, self.face_detector, self.text_detector)
        self.root.wait_window(dialog)
    
    def _show_help(self):
        help_text = """
图片隐私保护工具 v2.0 - 使用说明

【功能介绍】
1. 手动框选脱敏：在图片上按住鼠标左键拖动框选区域
   - 选中区域后可拖拽移动位置
   - 选中区域后可通过8个边角控制点缩放大小
   - 按Delete或Backspace键删除选中区域

2. 自动检测脱敏：
   - 人脸检测：自动识别人脸区域
   - 文本检测：自动识别身份证号、手机号、车牌号
   - 支持三种检测模式：仅人脸、仅文本、同时检测

3. 检测灵敏度调节：
   - 数值越高，检测越宽松（可能增加误检）
   - 数值越低，检测越严格（可能增加漏检）
   - 建议使用中间值50（平衡模式）

4. 支持三种脱敏模式：
   - 马赛克：用方块模糊区域
   - 模糊：高斯模糊区域
   - 涂黑：用纯黑色覆盖区域

【操作步骤】
1. 点击"文件"->"打开图片"或按Ctrl+O加载图片
2. 选择检测模式和灵敏度
3. 选择要检测的文本类型（身份证/手机号/车牌）
4. 点击"自动检测"或手动框选区域
5. 对选中的区域进行微调（拖拽、缩放）
6. 选择脱敏模式并调整参数
7. 点击相应的应用按钮
8. 点击"文件"->"保存图片"或按Ctrl+S保存

【批量处理】
1. 点击"文件"->"批量处理"
2. 选择输入文件夹和输出文件夹
3. 设置检测模式和脱敏参数
4. 点击"开始处理"

【快捷键】
- Ctrl+O：打开图片
- Ctrl+S：保存图片
- F5：自动检测
- Delete/Backspace：删除选中区域
- Escape：取消选择

【支持格式】
输入：JPG, JPEG, PNG, BMP, GIF, TIFF, WebP
输出：PNG, JPEG, BMP

【关于OCR】
文本检测功能支持Tesseract OCR引擎。
如需更好的文本识别效果，请安装：
1. Tesseract OCR引擎
2. pytesseract Python包
   pip install pytesseract
        """
        messagebox.showinfo("使用说明", help_text)
    
    def _show_about(self):
        about_text = """
图片隐私保护工具 v2.0

功能：
- 手动框选脱敏（支持拖拽移动、边角缩放）
- 自动人脸检测（灵敏度可调）
- 自动文本检测（身份证号、手机号、车牌号）
- 三种检测模式：仅人脸、仅文本、同时检测
- 三种脱敏模式：马赛克、模糊、涂黑
- 单张编辑和批量处理
- 参数可自定义

技术栈：
- Python 3
- Tkinter (GUI)
- Pillow (图像处理)
- OpenCV (人脸检测)
- Tesseract OCR (可选，文本识别)

注意：处理后的图片会另存，不会修改原图。
        """
        messagebox.showinfo("关于", about_text)
    
    def _update_status(self, message: str):
        self.status_var.set(message)
    
    def _update_info(self, message: str):
        self.info_text.config(state=tk.NORMAL)
        self.info_text.delete(1.0, tk.END)
        self.info_text.insert(tk.END, message)
        self.info_text.config(state=tk.DISABLED)
