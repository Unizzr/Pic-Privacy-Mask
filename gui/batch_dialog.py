import os
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from typing import Optional, List
from pathlib import Path

from core.image_processor import ImageProcessor
from core.anonymizer import Anonymizer, AnonymizationMode
from core.face_detector import FaceDetector, DetectionMode
from core.text_detector import TextDetector, TextPattern
from core.utils import get_logger, is_image_file, get_output_path, ensure_dir_exists


logger = get_logger(__name__)


class BatchDialog(tk.Toplevel):
    def __init__(self, parent, image_processor: ImageProcessor, 
                 anonymizer: Anonymizer, face_detector: FaceDetector,
                 text_detector: Optional[TextDetector] = None):
        super().__init__(parent)
        
        self.image_processor = image_processor
        self.anonymizer = anonymizer
        self.face_detector = face_detector
        self.text_detector = text_detector if text_detector is not None else TextDetector()
        
        self.title("批量处理 (v2.0)")
        self.geometry("700x650")
        self.minsize(600, 550)
        self.transient(parent)
        self.grab_set()
        
        self.input_dir: Optional[str] = None
        self.output_dir: Optional[str] = None
        self.is_processing: bool = False
        self.processing_thread: Optional[threading.Thread] = None
        
        self.start_btn: Optional[ttk.Button] = None
        self.stop_btn: Optional[ttk.Button] = None
        self.close_btn: Optional[ttk.Button] = None
        
        self._setup_ui()
        self._center_window()
        
        self._init_button_states()
        
        logger.info("批量处理对话框已打开 (v2.0)")
    
    def _center_window(self):
        self.update_idletasks()
        width = self.winfo_width()
        height = self.winfo_height()
        x = (self.winfo_screenwidth() // 2) - (width // 2)
        y = (self.winfo_screenheight() // 2) - (height // 2)
        self.geometry(f'{width}x{height}+{x}+{y}')
    
    def _setup_ui(self):
        main_frame = ttk.Frame(self, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        dir_frame = ttk.LabelFrame(main_frame, text="文件夹设置", padding=10)
        dir_frame.pack(fill=tk.X, pady=(0, 10))
        
        input_row = ttk.Frame(dir_frame)
        input_row.pack(fill=tk.X, pady=5)
        
        ttk.Label(input_row, text="输入文件夹:", width=12).pack(side=tk.LEFT)
        self.input_var = tk.StringVar()
        self.input_entry = ttk.Entry(input_row, textvariable=self.input_var, state='readonly')
        self.input_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        ttk.Button(input_row, text="浏览...", command=self._browse_input_dir).pack(side=tk.LEFT)
        
        output_row = ttk.Frame(dir_frame)
        output_row.pack(fill=tk.X, pady=5)
        
        ttk.Label(output_row, text="输出文件夹:", width=12).pack(side=tk.LEFT)
        self.output_var = tk.StringVar()
        self.output_entry = ttk.Entry(output_row, textvariable=self.output_var, state='readonly')
        self.output_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        ttk.Button(output_row, text="浏览...", command=self._browse_output_dir).pack(side=tk.LEFT)
        
        detect_mode_frame = ttk.LabelFrame(main_frame, text="检测模式设置", padding=10)
        detect_mode_frame.pack(fill=tk.X, pady=(0, 10))
        
        detect_mode_row = ttk.Frame(detect_mode_frame)
        detect_mode_row.pack(fill=tk.X, pady=2)
        
        ttk.Label(detect_mode_row, text="检测模式:", width=12).pack(side=tk.LEFT)
        
        self.detect_mode_var = tk.StringVar(value="both")
        detect_modes = [
            ("仅检测人脸", "face_only"),
            ("仅检测文本", "text_only"),
            ("同时检测", "both")
        ]
        
        for text, value in detect_modes:
            rb = ttk.Radiobutton(
                detect_mode_row, text=text,
                variable=self.detect_mode_var,
                value=value
            )
            rb.pack(side=tk.LEFT, padx=10)
        
        sensitivity_row = ttk.Frame(detect_mode_frame)
        sensitivity_row.pack(fill=tk.X, pady=5)
        
        ttk.Label(sensitivity_row, text="检测灵敏度:", width=12).pack(side=tk.LEFT)
        
        self.sensitivity_var = tk.IntVar(value=50)
        sensitivity_scale = ttk.Scale(
            sensitivity_row,
            from_=0, to=100,
            orient=tk.HORIZONTAL,
            variable=self.sensitivity_var,
            command=self._on_sensitivity_change
        )
        sensitivity_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        
        self.sensitivity_label = ttk.Label(sensitivity_row, text="50 (平衡)", width=12)
        self.sensitivity_label.pack(side=tk.LEFT)
        
        text_pattern_frame = ttk.LabelFrame(detect_mode_frame, text="文本检测类型", padding=5)
        text_pattern_frame.pack(fill=tk.X, pady=(5, 0))
        
        self.detect_id_card_var = tk.BooleanVar(value=True)
        self.detect_phone_var = tk.BooleanVar(value=True)
        self.detect_license_plate_var = tk.BooleanVar(value=True)
        
        pattern_row = ttk.Frame(text_pattern_frame)
        pattern_row.pack(fill=tk.X)
        
        ttk.Checkbutton(
            pattern_row, text="身份证号",
            variable=self.detect_id_card_var
        ).pack(side=tk.LEFT, padx=10)
        
        ttk.Checkbutton(
            pattern_row, text="手机号",
            variable=self.detect_phone_var
        ).pack(side=tk.LEFT, padx=10)
        
        ttk.Checkbutton(
            pattern_row, text="车牌号",
            variable=self.detect_license_plate_var
        ).pack(side=tk.LEFT, padx=10)
        
        ocr_status = "OCR引擎: 已就绪" if self.text_detector.is_available() else "OCR引擎: 未安装 (使用轮廓检测)"
        ocr_label = ttk.Label(
            text_pattern_frame,
            text=ocr_status,
            foreground='green' if self.text_detector.is_available() else 'orange',
            font=('Arial', 8)
        )
        ocr_label.pack(anchor=tk.W, padx=10, pady=(2, 0))
        
        mode_frame = ttk.LabelFrame(main_frame, text="脱敏设置", padding=10)
        mode_frame.pack(fill=tk.X, pady=(0, 10))
        
        mode_row = ttk.Frame(mode_frame)
        mode_row.pack(fill=tk.X, pady=5)
        
        ttk.Label(mode_row, text="脱敏模式:", width=12).pack(side=tk.LEFT)
        self.mode_var = tk.StringVar(value="mosaic")
        mode_combo = ttk.Combobox(mode_row, textvariable=self.mode_var, 
                                   values=["mosaic", "blur", "blackout"], 
                                   state='readonly', width=15)
        mode_combo.pack(side=tk.LEFT, padx=5)
        mode_combo.bind('<<ComboboxSelected>>', self._on_mode_change)
        
        params_frame = ttk.Frame(mode_frame)
        params_frame.pack(fill=tk.X, pady=5)
        
        self.mosaic_frame = ttk.Frame(params_frame)
        self.mosaic_frame.pack(fill=tk.X)
        
        ttk.Label(self.mosaic_frame, text="马赛克粒度:", width=12).pack(side=tk.LEFT)
        self.mosaic_var = tk.IntVar(value=10)
        mosaic_scale = ttk.Scale(self.mosaic_frame, from_=2, to=50, orient=tk.HORIZONTAL,
                                  variable=self.mosaic_var, command=self._on_mosaic_change)
        mosaic_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        self.mosaic_label = ttk.Label(self.mosaic_frame, text="10", width=5)
        self.mosaic_label.pack(side=tk.LEFT)
        
        self.blur_frame = ttk.Frame(params_frame)
        
        ttk.Label(self.blur_frame, text="模糊强度:", width=12).pack(side=tk.LEFT)
        self.blur_var = tk.IntVar(value=10)
        blur_scale = ttk.Scale(self.blur_frame, from_=1, to=30, orient=tk.HORIZONTAL,
                               variable=self.blur_var, command=self._on_blur_change)
        blur_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        self.blur_label = ttk.Label(self.blur_frame, text="10", width=5)
        self.blur_label.pack(side=tk.LEFT)
        
        self.blackout_frame = ttk.Frame(params_frame)
        ttk.Label(self.blackout_frame, text="涂黑模式: 使用纯黑色覆盖区域", 
                  foreground='gray').pack(side=tk.LEFT)
        
        detect_legacy_frame = ttk.LabelFrame(main_frame, text="检测方式 (兼容旧版)", padding=10)
        detect_legacy_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.detect_var = tk.StringVar(value="auto")
        
        auto_radio = ttk.Radiobutton(detect_legacy_frame, text="自动检测 (人脸/文本)", 
                                      variable=self.detect_var, value="auto")
        auto_radio.pack(anchor=tk.W, pady=2)
        
        full_radio = ttk.Radiobutton(detect_legacy_frame, text="处理整张图片", 
                                      variable=self.detect_var, value="full")
        full_radio.pack(anchor=tk.W, pady=2)
        
        progress_frame = ttk.LabelFrame(main_frame, text="处理进度", padding=10)
        progress_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        self.progress_var = tk.DoubleVar(value=0)
        self.progress_bar = ttk.Progressbar(progress_frame, variable=self.progress_var, 
                                             maximum=100, mode='determinate')
        self.progress_bar.pack(fill=tk.X, pady=5)
        
        self.status_var = tk.StringVar(value="就绪 - 请先选择输入文件夹")
        status_label = ttk.Label(progress_frame, textvariable=self.status_var, 
                                  foreground='blue')
        status_label.pack(anchor=tk.W)
        
        self.log_text = tk.Text(progress_frame, height=6, state=tk.DISABLED)
        self.log_text.pack(fill=tk.BOTH, expand=True, pady=5)
        
        button_separator = ttk.Separator(main_frame, orient=tk.HORIZONTAL)
        button_separator.pack(fill=tk.X, pady=(0, 5))
        
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X)
        
        self.start_btn = ttk.Button(button_frame, text="开始处理", command=self._start_processing, width=12)
        self.start_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        self.stop_btn = ttk.Button(button_frame, text="停止", command=self._stop_processing, 
                                    state=tk.DISABLED, width=10)
        self.stop_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        self.close_btn = ttk.Button(button_frame, text="关闭", command=self._close, width=10)
        self.close_btn.pack(side=tk.RIGHT)
    
    def _init_button_states(self):
        if self.start_btn:
            self.start_btn.config(state=tk.DISABLED)
        if self.stop_btn:
            self.stop_btn.config(state=tk.DISABLED)
        if self.close_btn:
            self.close_btn.config(state=tk.NORMAL)
    
    def _update_buttons(self):
        if self.is_processing:
            if self.start_btn:
                self.start_btn.config(state=tk.DISABLED)
            if self.stop_btn:
                self.stop_btn.config(state=tk.NORMAL)
            if self.close_btn:
                self.close_btn.config(state=tk.DISABLED)
        else:
            if self.input_dir and self.output_dir:
                if self.start_btn:
                    self.start_btn.config(state=tk.NORMAL)
            else:
                if self.start_btn:
                    self.start_btn.config(state=tk.DISABLED)
            if self.stop_btn:
                self.stop_btn.config(state=tk.DISABLED)
            if self.close_btn:
                self.close_btn.config(state=tk.NORMAL)
    
    def _on_sensitivity_change(self, value):
        sensitivity = int(float(value))
        if sensitivity < 30:
            level = "严格"
        elif sensitivity > 70:
            level = "宽松"
        else:
            level = "平衡"
        self.sensitivity_label.config(text=f"{sensitivity} ({level})")
    
    def _on_mode_change(self, event=None):
        mode = self.mode_var.get()
        
        self.mosaic_frame.pack_forget()
        self.blur_frame.pack_forget()
        self.blackout_frame.pack_forget()
        
        if mode == "mosaic":
            self.mosaic_frame.pack(fill=tk.X)
        elif mode == "blur":
            self.blur_frame.pack(fill=tk.X)
        elif mode == "blackout":
            self.blackout_frame.pack(fill=tk.X)
    
    def _on_mosaic_change(self, value):
        self.mosaic_label.config(text=str(int(float(value))))
    
    def _on_blur_change(self, value):
        self.blur_label.config(text=str(int(float(value))))
    
    def _browse_input_dir(self):
        dir_path = filedialog.askdirectory(title="选择输入文件夹")
        if dir_path:
            self.input_dir = dir_path
            self.input_var.set(dir_path)
            
            default_output = os.path.join(dir_path, "output")
            self.output_dir = default_output
            self.output_var.set(default_output)
            
            image_files = self._get_image_files(dir_path)
            if image_files:
                self.status_var.set(f"已选择输入文件夹，发现 {len(image_files)} 个图片文件")
            else:
                self.status_var.set("已选择输入文件夹，但未找到图片文件")
            
            self._update_buttons()
            self._log(f"已选择输入文件夹: {dir_path}")
            if image_files:
                self._log(f"  发现 {len(image_files)} 个图片文件")
    
    def _browse_output_dir(self):
        dir_path = filedialog.askdirectory(title="选择输出文件夹")
        if dir_path:
            self.output_dir = dir_path
            self.output_var.set(dir_path)
            self.status_var.set(f"已选择输出文件夹: {dir_path}")
            self._update_buttons()
            self._log(f"已选择输出文件夹: {dir_path}")
    
    def _get_image_files(self, directory: str) -> List[str]:
        image_files = []
        for root, dirs, files in os.walk(directory):
            for file in files:
                if is_image_file(file):
                    image_files.append(os.path.join(root, file))
        return sorted(image_files)
    
    def _log(self, message: str):
        self.after(0, lambda: self._append_log(message))
    
    def _append_log(self, message: str):
        self.log_text.config(state=tk.NORMAL)
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)
    
    def _update_progress(self, current: int, total: int):
        if total > 0:
            progress = (current / total) * 100
            self.after(0, lambda: self.progress_var.set(progress))
            self.after(0, lambda: self.status_var.set(f"处理中: {current}/{total}"))
    
    def _start_processing(self):
        if not self.input_dir or not os.path.exists(self.input_dir):
            messagebox.showwarning("警告", "请先选择有效的输入文件夹")
            return
        
        if not self.output_dir:
            messagebox.showwarning("警告", "请选择输出文件夹")
            return
        
        image_files = self._get_image_files(self.input_dir)
        if not image_files:
            messagebox.showwarning("警告", "输入文件夹中没有找到图片文件")
            return
        
        ensure_dir_exists(self.output_dir)
        
        mode_map = {
            "mosaic": AnonymizationMode.MOSAIC,
            "blur": AnonymizationMode.BLUR,
            "blackout": AnonymizationMode.BLACKOUT
        }
        
        detect_mode_map = {
            "face_only": DetectionMode.FACE_ONLY,
            "text_only": DetectionMode.TEXT_ONLY,
            "both": DetectionMode.BOTH
        }
        
        self.processing_config = {
            'mode': mode_map[self.mode_var.get()],
            'mosaic_block_size': self.mosaic_var.get(),
            'blur_radius': self.blur_var.get(),
            'detect_mode': detect_mode_map.get(self.detect_mode_var.get(), DetectionMode.BOTH),
            'detect_legacy': self.detect_var.get(),
            'sensitivity': self.sensitivity_var.get(),
            'detect_id_card': self.detect_id_card_var.get(),
            'detect_phone': self.detect_phone_var.get(),
            'detect_license_plate': self.detect_license_plate_var.get()
        }
        
        self.is_processing = True
        self._update_buttons()
        
        self.progress_var.set(0)
        
        self.log_text.config(state=tk.NORMAL)
        self.log_text.delete(1.0, tk.END)
        self.log_text.config(state=tk.DISABLED)
        
        self._log("=" * 50)
        self._log("开始批量处理 (v2.0)")
        self._log(f"输入文件夹: {self.input_dir}")
        self._log(f"输出文件夹: {self.output_dir}")
        self._log(f"图片数量: {len(image_files)}")
        self._log(f"脱敏模式: {self.mode_var.get()}")
        self._log(f"检测模式: {self.detect_mode_var.get()}")
        self._log(f"检测灵敏度: {self.sensitivity_var.get()}")
        self._log("=" * 50)
        
        self.processing_thread = threading.Thread(
            target=self._process_files_thread,
            args=(image_files,),
            daemon=True
        )
        self.processing_thread.start()
        
        logger.info(f"开始批量处理，共 {len(image_files)} 个文件")
    
    def _process_files_thread(self, image_files: List[str]):
        total = len(image_files)
        success_count = 0
        fail_count = 0
        skip_count = 0
        
        processor = ImageProcessor()
        
        for i, file_path in enumerate(image_files):
            if not self.is_processing:
                self._log("")
                self._log("处理已被用户停止")
                break
            
            try:
                file_name = os.path.basename(file_path)
                self._log(f"")
                self._log(f"[{i+1}/{total}] 处理: {file_name}")
                
                if not processor.load_image(file_path):
                    self._log(f"  ✗ 失败: 无法加载图片")
                    fail_count += 1
                    continue
                
                image_array = processor.to_numpy()
                h, w = image_array.shape[:2]
                
                regions = []
                
                if self.processing_config['detect_legacy'] == "full":
                    regions = [(0, 0, w, h)]
                    self._log(f"  - 处理整张图片")
                else:
                    detect_mode = self.processing_config['detect_mode']
                    
                    if detect_mode in [DetectionMode.FACE_ONLY, DetectionMode.BOTH]:
                        if self.face_detector.is_available():
                            face_result = self.face_detector.detect_faces_and_eyes(
                                image_array,
                                {'sensitivity': self.processing_config['sensitivity']}
                            )
                            face_regions = face_result['all_regions']
                            regions.extend(face_regions)
                            if face_regions:
                                self._log(f"  ✓ 检测到 {len(face_regions)} 个人脸区域")
                    
                    if detect_mode in [DetectionMode.TEXT_ONLY, DetectionMode.BOTH]:
                        patterns = []
                        if self.processing_config['detect_id_card']:
                            patterns.append(TextPattern.ID_CARD)
                        if self.processing_config['detect_phone']:
                            patterns.append(TextPattern.PHONE)
                        if self.processing_config['detect_license_plate']:
                            patterns.append(TextPattern.LICENSE_PLATE)
                        
                        if patterns:
                            if len(patterns) == 3:
                                patterns = [TextPattern.ALL]
                            
                            text_results = self.text_detector.detect_text_regions(
                                image_array,
                                patterns=patterns
                            )
                            text_regions = [(x, y, w, h) for (x, y, w, h, pattern, text) in text_results]
                            regions.extend(text_regions)
                            if text_results:
                                self._log(f"  ✓ 检测到 {len(text_results)} 个文本区域")
                    
                    if not regions:
                        self._log(f"  - 未检测到任何区域，跳过此图片")
                        skip_count += 1
                        self._update_progress(i + 1, total)
                        continue
                
                for (x, y, rw, rh) in regions:
                    image_array = self.anonymizer.anonymize_region(
                        image_array, x, y, rw, rh,
                        self.processing_config['mode'],
                        block_size=self.processing_config['mosaic_block_size'],
                        blur_radius=self.processing_config['blur_radius']
                    )
                
                processor.from_numpy(image_array)
                
                rel_path = os.path.relpath(file_path, self.input_dir)
                output_path = os.path.join(self.output_dir, rel_path)
                
                output_dir = os.path.dirname(output_path)
                if output_dir and not os.path.exists(output_dir):
                    os.makedirs(output_dir, exist_ok=True)
                
                if processor.save_image(output_path):
                    self._log(f"  ✓ 成功保存到: {output_path}")
                    success_count += 1
                else:
                    self._log(f"  ✗ 失败: 无法保存图片")
                    fail_count += 1
                
            except Exception as e:
                self._log(f"  ✗ 错误: {str(e)}")
                logger.error(f"处理图片失败: {file_path}", exc_info=True)
                fail_count += 1
            
            self._update_progress(i + 1, total)
        
        self.is_processing = False
        self.after(0, lambda: self._on_processing_complete(success_count, fail_count, skip_count))
    
    def _on_processing_complete(self, success: int, fail: int, skip: int):
        self._update_buttons()
        
        self._log("")
        self._log("=" * 50)
        self._log("处理完成!")
        self._log(f"  成功: {success}")
        self._log(f"  失败: {fail}")
        self._log(f"  跳过: {skip}")
        self._log("=" * 50)
        
        self.status_var.set(f"完成: 成功 {success}, 失败 {fail}, 跳过 {skip}")
        self.progress_var.set(100)
        
        messagebox.showinfo(
            "处理完成", 
            f"批量处理已完成!\n\n成功: {success}\n失败: {fail}\n跳过: {skip}"
        )
        logger.info(f"批量处理完成: 成功 {success}, 失败 {fail}, 跳过 {skip}")
    
    def _stop_processing(self):
        self.is_processing = False
        self._log("")
        self._log("正在停止处理...")
        self.status_var.set("正在停止...")
        logger.info("用户请求停止处理")
    
    def _close(self):
        if self.is_processing:
            if not messagebox.askyesno("确认", "正在处理中，确定要关闭吗？"):
                return
            self.is_processing = False
        
        self.destroy()
        logger.info("批量处理对话框已关闭")
