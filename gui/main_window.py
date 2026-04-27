import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from typing import Optional, List, Tuple

from core.image_processor import ImageProcessor
from core.anonymizer import Anonymizer, AnonymizationMode
from core.face_detector import FaceDetector
from core.utils import get_logger, get_output_path, is_image_file

from .image_canvas import ImageCanvas
from .batch_dialog import BatchDialog


logger = get_logger(__name__)


class MainWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("图片隐私保护工具")
        self.root.geometry("1200x800")
        self.root.minsize(900, 600)
        
        self.image_processor = ImageProcessor()
        self.anonymizer = Anonymizer()
        self.face_detector = FaceDetector()
        
        self.current_mode = AnonymizationMode.MOSAIC
        self.mosaic_block_size = 10
        self.blur_radius = 10
        self.detected_regions: List[Tuple[int, int, int, int]] = []
        
        self._setup_ui()
        self._setup_menu()
        self._bind_events()
        
        logger.info("主窗口初始化完成")
    
    def _setup_ui(self):
        self.main_paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        self.main_paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.left_frame = ttk.Frame(self.main_paned, width=800)
        self.main_paned.add(self.left_frame, weight=3)
        
        self.canvas_frame = ttk.LabelFrame(self.left_frame, text="图片预览")
        self.canvas_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.image_canvas = ImageCanvas(self.canvas_frame)
        self.image_canvas.pack(fill=tk.BOTH, expand=True)
        
        self.right_frame = ttk.Frame(self.main_paned, width=350)
        self.main_paned.add(self.right_frame, weight=1)
        
        self._create_control_panel()
        self._create_status_bar()
    
    def _create_control_panel(self):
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
        
        action_frame = ttk.LabelFrame(self.right_frame, text="操作")
        action_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.detect_btn = ttk.Button(action_frame, text="自动检测人脸", command=self._auto_detect)
        self.detect_btn.pack(fill=tk.X, padx=10, pady=3)
        
        self.apply_region_btn = ttk.Button(action_frame, text="应用到选中区域", command=self._apply_to_selected)
        self.apply_region_btn.pack(fill=tk.X, padx=10, pady=3)
        
        self.apply_all_btn = ttk.Button(action_frame, text="应用到所有检测区域", command=self._apply_to_all_detected)
        self.apply_all_btn.pack(fill=tk.X, padx=10, pady=3)
        
        self.reset_btn = ttk.Button(action_frame, text="重置图片", command=self._reset_image)
        self.reset_btn.pack(fill=tk.X, padx=10, pady=3)
        
        self.save_btn = ttk.Button(action_frame, text="保存图片", command=self._save_image)
        self.save_btn.pack(fill=tk.X, padx=10, pady=3)
        
        info_frame = ttk.LabelFrame(self.right_frame, text="检测信息")
        info_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.info_text = tk.Text(info_frame, wrap=tk.WORD, height=10, state=tk.DISABLED)
        self.info_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
    
    def _create_status_bar(self):
        self.status_var = tk.StringVar(value="就绪")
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
        
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="帮助", menu=help_menu)
        help_menu.add_command(label="使用说明", command=self._show_help)
        help_menu.add_command(label="关于", command=self._show_about)
    
    def _bind_events(self):
        self.root.bind("<Control-o>", lambda e: self._open_image())
        self.root.bind("<Control-s>", lambda e: self._save_image())
    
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
                self.detected_regions = []
                self._update_status(f"已加载: {os.path.basename(file_path)}")
                self._update_info("图片已加载，可使用鼠标框选区域或点击自动检测人脸")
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
        
        if not self.face_detector.is_available():
            messagebox.showwarning("警告", "人脸检测器不可用")
            return
        
        image_array = self.image_processor.to_numpy()
        result = self.face_detector.detect_faces_and_eyes(image_array)
        
        self.detected_regions = result['all_regions']
        self.image_canvas.set_detected_regions(self.detected_regions)
        
        info_msg = f"检测到 {len(result['faces'])} 个人脸"
        if result['eyes']:
            info_msg += f"，{len(result['eyes'])} 个眼睛"
        
        self._update_status(info_msg)
        self._update_info(info_msg + "\n\n检测区域:\n" + 
                          "\n".join([f"  - 区域{i+1}: ({x}, {y}) {w}x{h}" 
                                    for i, (x, y, w, h) in enumerate(self.detected_regions)]))
        
        logger.info(info_msg)
    
    def _apply_to_selected(self):
        selected = self.image_canvas.get_selected_regions()
        if not selected:
            messagebox.showwarning("警告", "没有选中的区域，请先用鼠标框选")
            return
        
        self._apply_anonymization(selected)
        self.image_canvas.clear_selections()
    
    def _apply_to_all_detected(self):
        if not self.detected_regions:
            messagebox.showwarning("警告", "没有检测到任何区域，请先点击自动检测")
            return
        
        self._apply_anonymization(self.detected_regions)
        self.image_canvas.clear_detected_regions()
        self.detected_regions = []
    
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
        self.detected_regions = []
        
        self._update_status("图片已重置")
        self._update_info("图片已重置为原始状态")
        logger.info("图片已重置")
    
    def _clear_selections(self):
        self.image_canvas.clear_selections()
        self._update_status("已清除选中区域")
    
    def _open_batch_dialog(self):
        dialog = BatchDialog(self.root, self.image_processor, self.anonymizer, self.face_detector)
        self.root.wait_window(dialog)
    
    def _show_help(self):
        help_text = """
图片隐私保护工具 - 使用说明

【功能介绍】
1. 手动框选脱敏：在图片上按住鼠标左键拖动框选区域，然后点击"应用到选中区域"
2. 自动检测脱敏：点击"自动检测人脸"，系统自动识别人脸和眼睛区域，然后点击"应用到所有检测区域"
3. 支持三种脱敏模式：
   - 马赛克：用方块模糊区域
   - 模糊：高斯模糊区域
   - 涂黑：用纯黑色覆盖区域

【操作步骤】
1. 点击"文件"->"打开图片"或按Ctrl+O加载图片
2. 选择脱敏模式（马赛克/模糊/涂黑）
3. 调整参数：
   - 马赛克粒度：数值越大，方块越大
   - 模糊强度：数值越大，越模糊
4. 选择要脱敏的区域：
   - 方式一：鼠标拖动框选
   - 方式二：点击"自动检测人脸"
5. 点击相应的应用按钮
6. 点击"文件"->"保存图片"或按Ctrl+S保存处理后的图片

【批量处理】
1. 点击"文件"->"批量处理"
2. 选择输入文件夹
3. 选择输出文件夹（默认为输入文件夹下的output子目录）
4. 选择脱敏模式和参数
5. 选择检测方式（自动检测或整个图片）
6. 点击"开始处理"

【快捷键】
- Ctrl+O：打开图片
- Ctrl+S：保存图片

【支持格式】
输入：JPG, JPEG, PNG, BMP, GIF, TIFF, WebP
输出：PNG, JPEG, BMP
        """
        messagebox.showinfo("使用说明", help_text)
    
    def _show_about(self):
        about_text = """
图片隐私保护工具 v1.0

功能：
- 手动框选脱敏
- 自动人脸/眼睛检测
- 马赛克、模糊、涂黑三种模式
- 单张编辑和批量处理
- 参数可自定义

技术栈：
- Python 3
- Tkinter (GUI)
- Pillow (图像处理)
- OpenCV (人脸检测)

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
