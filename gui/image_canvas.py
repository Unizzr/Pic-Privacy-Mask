import tkinter as tk
from tkinter import ttk
from typing import Optional, List, Tuple
from PIL import Image, ImageTk

from core.utils import get_logger


logger = get_logger(__name__)


class ImageCanvas(tk.Canvas):
    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        
        self.original_image: Optional[Image.Image] = None
        self.display_image: Optional[ImageTk.PhotoImage] = None
        self.image_id: Optional[int] = None
        
        self.scale_factor: float = 1.0
        self.offset_x: int = 0
        self.offset_y: int = 0
        
        self.is_selecting: bool = False
        self.selection_start: Tuple[int, int] = (0, 0)
        self.current_selection: Optional[int] = None
        self.selected_regions: List[Tuple[int, int, int, int]] = []
        self.selection_rectangles: List[int] = []
        
        self.detected_regions: List[Tuple[int, int, int, int]] = []
        self.detected_rectangles: List[int] = []
        
        self._bind_events()
        self._configure_style()
    
    def _configure_style(self):
        self.config(
            bg='#f0f0f0',
            highlightthickness=0,
            cursor='crosshair'
        )
    
    def _bind_events(self):
        self.bind('<Configure>', self._on_resize)
        self.bind('<Button-1>', self._on_mouse_down)
        self.bind('<B1-Motion>', self._on_mouse_move)
        self.bind('<ButtonRelease-1>', self._on_mouse_up)
        self.bind('<MouseWheel>', self._on_mouse_wheel)
    
    def set_image(self, image: Image.Image):
        self.original_image = image
        self._update_display()
        logger.info("图片已设置到画布")
    
    def _update_display(self):
        if self.original_image is None:
            return
        
        canvas_width = self.winfo_width()
        canvas_height = self.winfo_height()
        
        if canvas_width <= 1 or canvas_height <= 1:
            self.after(100, self._update_display)
            return
        
        img_width, img_height = self.original_image.size
        
        scale_x = canvas_width / img_width
        scale_y = canvas_height / img_height
        self.scale_factor = min(scale_x, scale_y, 1.0)
        
        new_width = int(img_width * self.scale_factor)
        new_height = int(img_height * self.scale_factor)
        
        self.offset_x = (canvas_width - new_width) // 2
        self.offset_y = (canvas_height - new_height) // 2
        
        resized_image = self.original_image.resize(
            (new_width, new_height),
            Image.Resampling.LANCZOS
        )
        
        self.display_image = ImageTk.PhotoImage(resized_image)
        
        if self.image_id is not None:
            self.delete(self.image_id)
        
        self.image_id = self.create_image(
            self.offset_x, self.offset_y,
            anchor=tk.NW,
            image=self.display_image
        )
        
        self.tag_lower(self.image_id)
        
        self._redraw_regions()
    
    def _on_resize(self, event):
        if self.original_image is not None:
            self._update_display()
    
    def _screen_to_image(self, screen_x: int, screen_y: int) -> Tuple[int, int]:
        img_x = int((screen_x - self.offset_x) / self.scale_factor)
        img_y = int((screen_y - self.offset_y) / self.scale_factor)
        return (img_x, img_y)
    
    def _image_to_screen(self, img_x: int, img_y: int) -> Tuple[int, int]:
        screen_x = int(img_x * self.scale_factor + self.offset_x)
        screen_y = int(img_y * self.scale_factor + self.offset_y)
        return (screen_x, screen_y)
    
    def _is_on_image(self, screen_x: int, screen_y: int) -> bool:
        if self.original_image is None:
            return False
        
        img_width, img_height = self.original_image.size
        screen_w = int(img_width * self.scale_factor)
        screen_h = int(img_height * self.scale_factor)
        
        return (self.offset_x <= screen_x < self.offset_x + screen_w and
                self.offset_y <= screen_y < self.offset_y + screen_h)
    
    def _on_mouse_down(self, event):
        if not self._is_on_image(event.x, event.y):
            return
        
        self.is_selecting = True
        self.selection_start = (event.x, event.y)
        
        if self.current_selection is not None:
            self.delete(self.current_selection)
            self.current_selection = None
    
    def _on_mouse_move(self, event):
        if not self.is_selecting:
            return
        
        if not self._is_on_image(event.x, event.y):
            return
        
        x1, y1 = self.selection_start
        x2, y2 = event.x, event.y
        
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        
        if self.current_selection is not None:
            self.delete(self.current_selection)
        
        self.current_selection = self.create_rectangle(
            x1, y1, x2, y2,
            outline='#00ff00',
            width=2,
            dash=(5, 2)
        )
    
    def _on_mouse_up(self, event):
        if not self.is_selecting:
            return
        
        self.is_selecting = False
        
        if self.current_selection is None:
            return
        
        x1, y1 = self.selection_start
        x2, y2 = event.x, event.y
        
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        
        if x2 - x1 < 5 or y2 - y1 < 5:
            self.delete(self.current_selection)
            self.current_selection = None
            return
        
        img_x1, img_y1 = self._screen_to_image(x1, y1)
        img_x2, img_y2 = self._screen_to_image(x2, y2)
        
        img_width, img_height = self.original_image.size
        img_x1 = max(0, min(img_x1, img_width - 1))
        img_y1 = max(0, min(img_y1, img_height - 1))
        img_x2 = max(0, min(img_x2, img_width))
        img_y2 = max(0, min(img_y2, img_height))
        
        region = (img_x1, img_y1, img_x2 - img_x1, img_y2 - img_y1)
        
        self.selected_regions.append(region)
        
        self.delete(self.current_selection)
        self.current_selection = None
        
        self._redraw_regions()
        
        logger.info(f"添加选中区域: {region}")
    
    def _on_mouse_wheel(self, event):
        pass
    
    def set_detected_regions(self, regions: List[Tuple[int, int, int, int]]):
        self.detected_regions = regions
        self._redraw_regions()
        logger.info(f"设置检测区域: {len(regions)} 个")
    
    def _redraw_regions(self):
        for rect in self.selection_rectangles:
            self.delete(rect)
        self.selection_rectangles = []
        
        for rect in self.detected_rectangles:
            self.delete(rect)
        self.detected_rectangles = []
        
        for (x, y, w, h) in self.detected_regions:
            x1, y1 = self._image_to_screen(x, y)
            x2, y2 = self._image_to_screen(x + w, y + h)
            
            rect = self.create_rectangle(
                x1, y1, x2, y2,
                outline='#ff0000',
                width=2
            )
            self.detected_rectangles.append(rect)
            
            label = self.create_text(
                x1, y1 - 10,
                anchor=tk.W,
                text='检测区域',
                fill='#ff0000',
                font=('Arial', 9, 'bold')
            )
            self.detected_rectangles.append(label)
        
        for i, (x, y, w, h) in enumerate(self.selected_regions):
            x1, y1 = self._image_to_screen(x, y)
            x2, y2 = self._image_to_screen(x + w, y + h)
            
            rect = self.create_rectangle(
                x1, y1, x2, y2,
                outline='#00ff00',
                width=2,
                dash=(5, 2)
            )
            self.selection_rectangles.append(rect)
            
            label = self.create_text(
                x1, y1 - 10,
                anchor=tk.W,
                text=f'选中{i+1}',
                fill='#00ff00',
                font=('Arial', 9, 'bold')
            )
            self.selection_rectangles.append(label)
    
    def get_selected_regions(self) -> List[Tuple[int, int, int, int]]:
        return self.selected_regions.copy()
    
    def get_detected_regions(self) -> List[Tuple[int, int, int, int]]:
        return self.detected_regions.copy()
    
    def clear_selections(self):
        self.selected_regions = []
        for rect in self.selection_rectangles:
            self.delete(rect)
        self.selection_rectangles = []
        logger.info("已清除选中区域")
    
    def clear_detected_regions(self):
        self.detected_regions = []
        for rect in self.detected_rectangles:
            self.delete(rect)
        self.detected_rectangles = []
        logger.info("已清除检测区域")
    
    def clear_all(self):
        self.clear_selections()
        self.clear_detected_regions()
