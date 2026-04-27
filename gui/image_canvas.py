import tkinter as tk
from tkinter import ttk
from typing import Optional, List, Tuple, Dict, Any
from PIL import Image, ImageTk
import uuid

from core.utils import get_logger


logger = get_logger(__name__)


class HandleType:
    NONE = "none"
    MOVE = "move"
    NW = "nw"
    N = "n"
    NE = "ne"
    E = "e"
    SE = "se"
    S = "s"
    SW = "sw"
    W = "w"


class RegionItem:
    def __init__(self, x: int, y: int, width: int, height: int, 
                 region_type: str = "selected", label: str = "",
                 metadata: Dict = None):
        self.id = str(uuid.uuid4())[:8]
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.region_type = region_type
        self.label = label
        self.metadata = metadata or {}
        
        self.rect_id: Optional[int] = None
        self.label_id: Optional[int] = None
        self.handle_ids: List[int] = []
        
        self.is_selected: bool = False
        self.is_editable: bool = True
    
    @property
    def x2(self) -> int:
        return self.x + self.width
    
    @property
    def y2(self) -> int:
        return self.y + self.height
    
    def get_bounds(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.width, self.height)
    
    def set_bounds(self, x: int, y: int, width: int, height: int):
        self.x = x
        self.y = y
        self.width = max(1, width)
        self.height = max(1, height)
    
    def move_by(self, dx: int, dy: int):
        self.x += dx
        self.y += dy
    
    def resize_by_handle(self, handle: str, dx: int, dy: int,
                          min_width: int = 10, min_height: int = 10):
        if handle == HandleType.NW:
            new_x = self.x + dx
            new_y = self.y + dy
            new_w = self.width - dx
            new_h = self.height - dy
            if new_w >= min_width:
                self.x = new_x
                self.width = new_w
            if new_h >= min_height:
                self.y = new_y
                self.height = new_h
        
        elif handle == HandleType.N:
            new_y = self.y + dy
            new_h = self.height - dy
            if new_h >= min_height:
                self.y = new_y
                self.height = new_h
        
        elif handle == HandleType.NE:
            new_y = self.y + dy
            new_w = self.width + dx
            new_h = self.height - dy
            if new_w >= min_width:
                self.width = new_w
            if new_h >= min_height:
                self.y = new_y
                self.height = new_h
        
        elif handle == HandleType.E:
            new_w = self.width + dx
            if new_w >= min_width:
                self.width = new_w
        
        elif handle == HandleType.SE:
            new_w = self.width + dx
            new_h = self.height + dy
            if new_w >= min_width:
                self.width = new_w
            if new_h >= min_height:
                self.height = new_h
        
        elif handle == HandleType.S:
            new_h = self.height + dy
            if new_h >= min_height:
                self.height = new_h
        
        elif handle == HandleType.SW:
            new_x = self.x + dx
            new_w = self.width - dx
            new_h = self.height + dy
            if new_w >= min_width:
                self.x = new_x
                self.width = new_w
            if new_h >= min_height:
                self.height = new_h
        
        elif handle == HandleType.W:
            new_x = self.x + dx
            new_w = self.width - dx
            if new_w >= min_width:
                self.x = new_x
                self.width = new_w
        
        elif handle == HandleType.MOVE:
            self.move_by(dx, dy)


class ImageCanvas(tk.Canvas):
    HANDLE_SIZE = 6
    HANDLE_HALF = HANDLE_SIZE // 2
    
    COLOR_SELECTED = '#00ff00'
    COLOR_DETECTED_FACE = '#ff0000'
    COLOR_DETECTED_TEXT = '#0088ff'
    COLOR_HANDLE = '#ffffff'
    COLOR_HANDLE_BORDER = '#000000'
    
    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        
        self.original_image: Optional[Image.Image] = None
        self.display_image: Optional[ImageTk.PhotoImage] = None
        self.image_id: Optional[int] = None
        
        self.scale_factor: float = 1.0
        self.offset_x: int = 0
        self.offset_y: int = 0
        
        self.regions: Dict[str, RegionItem] = {}
        
        self.is_selecting: bool = False
        self.selection_start: Tuple[int, int] = (0, 0)
        self.temp_selection_id: Optional[int] = None
        
        self.current_handle: str = HandleType.NONE
        self.selected_region_id: Optional[str] = None
        self.drag_start_pos: Tuple[int, int] = (0, 0)
        self.drag_start_bounds: Optional[Tuple[int, int, int, int]] = None
        
        self._bind_events()
        self._configure_style()
        
        logger.info("ImageCanvas初始化完成，支持区域微调功能")
    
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
        self.bind('<Motion>', self._on_mouse_hover)
        self.bind('<Delete>', self._on_delete_key)
        self.bind('<BackSpace>', self._on_delete_key)
        self.bind('<Escape>', self._on_escape_key)
        self.bind('<Control-a>', self._on_select_all)
    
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
        
        self._redraw_all_regions()
    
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
    
    def _get_region_at_position(self, screen_x: int, screen_y: int) -> Tuple[Optional[str], str]:
        img_x, img_y = self._screen_to_image(screen_x, screen_y)
        
        for region_id, region in reversed(list(self.regions.items())):
            if not region.is_editable:
                continue
            
            sx, sy = self._image_to_screen(region.x, region.y)
            sx2, sy2 = self._image_to_screen(region.x2, region.y2)
            
            handle_positions = {
                HandleType.NW: (sx, sy),
                HandleType.N: ((sx + sx2) // 2, sy),
                HandleType.NE: (sx2, sy),
                HandleType.E: (sx2, (sy + sy2) // 2),
                HandleType.SE: (sx2, sy2),
                HandleType.S: ((sx + sx2) // 2, sy2),
                HandleType.SW: (sx, sy2),
                HandleType.W: (sx, (sy + sy2) // 2),
            }
            
            for handle_type, (hx, hy) in handle_positions.items():
                if (abs(screen_x - hx) <= self.HANDLE_SIZE and
                    abs(screen_y - hy) <= self.HANDLE_SIZE):
                    return region_id, handle_type
            
            if sx <= screen_x <= sx2 and sy <= screen_y <= sy2:
                return region_id, HandleType.MOVE
        
        return None, HandleType.NONE
    
    def _get_cursor_for_handle(self, handle: str) -> str:
        cursor_map = {
            HandleType.NW: 'top_left_corner',
            HandleType.N: 'top_side',
            HandleType.NE: 'top_right_corner',
            HandleType.E: 'right_side',
            HandleType.SE: 'bottom_right_corner',
            HandleType.S: 'bottom_side',
            HandleType.SW: 'bottom_left_corner',
            HandleType.W: 'left_side',
            HandleType.MOVE: 'fleur',
            HandleType.NONE: 'crosshair'
        }
        return cursor_map.get(handle, 'crosshair')
    
    def _on_mouse_hover(self, event):
        if self.is_selecting or self.current_handle != HandleType.NONE:
            return
        
        region_id, handle = self._get_region_at_position(event.x, event.y)
        cursor = self._get_cursor_for_handle(handle)
        self.config(cursor=cursor)
    
    def _on_mouse_down(self, event):
        if not self._is_on_image(event.x, event.y):
            self._deselect_all_regions()
            return
        
        region_id, handle = self._get_region_at_position(event.x, event.y)
        
        if handle != HandleType.NONE and region_id is not None:
            region = self.regions.get(region_id)
            if region and region.is_editable:
                self.selected_region_id = region_id
                self.current_handle = handle
                self.drag_start_pos = (event.x, event.y)
                self.drag_start_bounds = (region.x, region.y, region.width, region.height)
                self._select_region(region_id)
                return
        
        if region_id is not None:
            self._select_region(region_id)
            region = self.regions.get(region_id)
            if region and region.is_editable:
                self.current_handle = HandleType.MOVE
                self.drag_start_pos = (event.x, event.y)
                self.drag_start_bounds = (region.x, region.y, region.width, region.height)
            return
        
        self._deselect_all_regions()
        
        self.is_selecting = True
        self.selection_start = (event.x, event.y)
        
        if self.temp_selection_id is not None:
            self.delete(self.temp_selection_id)
        
        self.temp_selection_id = self.create_rectangle(
            event.x, event.y, event.x, event.y,
            outline=self.COLOR_SELECTED,
            width=2,
            dash=(5, 2)
        )
    
    def _on_mouse_move(self, event):
        if self.current_handle != HandleType.NONE and self.selected_region_id is not None:
            region = self.regions.get(self.selected_region_id)
            if region and self.drag_start_bounds is not None:
                dx_screen = event.x - self.drag_start_pos[0]
                dy_screen = event.y - self.drag_start_pos[1]
                
                dx = int(dx_screen / self.scale_factor)
                dy = int(dy_screen / self.scale_factor)
                
                orig_x, orig_y, orig_w, orig_h = self.drag_start_bounds
                
                region.x = orig_x
                region.y = orig_y
                region.width = orig_w
                region.height = orig_h
                
                region.resize_by_handle(self.current_handle, dx, dy)
                
                self._clamp_region_to_image(region)
                
                self._redraw_all_regions()
            return
        
        if self.is_selecting and self.temp_selection_id is not None:
            x1, y1 = self.selection_start
            x2, y2 = event.x, event.y
            
            x1, x2 = min(x1, x2), max(x1, x2)
            y1, y2 = min(y1, y2), max(y1, y2)
            
            self.coords(self.temp_selection_id, x1, y1, x2, y2)
    
    def _on_mouse_up(self, event):
        if self.current_handle != HandleType.NONE:
            self.current_handle = HandleType.NONE
            self.drag_start_bounds = None
            self.config(cursor='crosshair')
            self._on_region_modified()
            return
        
        if self.is_selecting:
            self.is_selecting = False
            
            if self.temp_selection_id is not None:
                x1, y1 = self.selection_start
                x2, y2 = event.x, event.y
                
                x1, x2 = min(x1, x2), max(x1, x2)
                y1, y2 = min(y1, y2), max(y1, y2)
                
                if x2 - x1 >= 5 and y2 - y1 >= 5:
                    img_x1, img_y1 = self._screen_to_image(x1, y1)
                    img_x2, img_y2 = self._screen_to_image(x2, y2)
                    
                    img_width, img_height = self.original_image.size if self.original_image else (0, 0)
                    img_x1 = max(0, min(img_x1, img_width - 1))
                    img_y1 = max(0, min(img_y1, img_height - 1))
                    img_x2 = max(0, min(img_x2, img_width))
                    img_y2 = max(0, min(img_y2, img_height))
                    
                    region = RegionItem(
                        img_x1, img_y1,
                        img_x2 - img_x1, img_y2 - img_y1,
                        region_type="selected",
                        label=f"选中{len(self._get_selected_regions()) + 1}"
                    )
                    self.regions[region.id] = region
                    self._select_region(region.id)
                    
                    logger.info(f"添加选中区域: {region.get_bounds()}")
                
                self.delete(self.temp_selection_id)
                self.temp_selection_id = None
            
            self._redraw_all_regions()
    
    def _clamp_region_to_image(self, region: RegionItem):
        if self.original_image is None:
            return
        
        img_width, img_height = self.original_image.size
        
        region.x = max(0, min(region.x, img_width - 1))
        region.y = max(0, min(region.y, img_height - 1))
        region.width = max(1, min(region.width, img_width - region.x))
        region.height = max(1, min(region.height, img_height - region.y))
    
    def _select_region(self, region_id: str):
        for rid, region in self.regions.items():
            region.is_selected = (rid == region_id)
        self.selected_region_id = region_id
        self._redraw_all_regions()
    
    def _deselect_all_regions(self):
        for region in self.regions.values():
            region.is_selected = False
        self.selected_region_id = None
        self._redraw_all_regions()
    
    def _get_selected_regions(self) -> List[RegionItem]:
        return [r for r in self.regions.values() if r.is_selected]
    
    def _on_delete_key(self, event):
        if self.selected_region_id is not None:
            region = self.regions.get(self.selected_region_id)
            if region and region.is_editable:
                del self.regions[self.selected_region_id]
                self.selected_region_id = None
                self._redraw_all_regions()
                self._on_region_modified()
                logger.info("已删除选中区域")
    
    def _on_escape_key(self, event):
        self._deselect_all_regions()
        if self.temp_selection_id is not None:
            self.delete(self.temp_selection_id)
            self.temp_selection_id = None
        self.is_selecting = False
        self.current_handle = HandleType.NONE
        self.config(cursor='crosshair')
    
    def _on_select_all(self, event):
        for region in self.regions.values():
            if region.is_editable:
                region.is_selected = True
        self._redraw_all_regions()
    
    def _on_region_modified(self):
        pass
    
    def _get_region_color(self, region: RegionItem) -> str:
        if region.is_selected:
            return self.COLOR_SELECTED
        if region.region_type == "face":
            return self.COLOR_DETECTED_FACE
        if region.region_type == "text":
            return self.COLOR_DETECTED_TEXT
        return self.COLOR_SELECTED
    
    def _get_region_label(self, region: RegionItem) -> str:
        if region.label:
            return region.label
        if region.region_type == "face":
            return "人脸"
        if region.region_type == "text":
            pattern = region.metadata.get('pattern', 'text')
            if pattern == 'id_card':
                return '身份证'
            elif pattern == 'phone':
                return '手机号'
            elif pattern == 'license_plate':
                return '车牌'
            return '文本'
        return "区域"
    
    def _redraw_all_regions(self):
        for region in self.regions.values():
            if region.rect_id is not None:
                self.delete(region.rect_id)
            if region.label_id is not None:
                self.delete(region.label_id)
            for handle_id in region.handle_ids:
                self.delete(handle_id)
            region.rect_id = None
            region.label_id = None
            region.handle_ids = []
        
        if self.original_image is None:
            return
        
        for region in self.regions.values():
            x1, y1 = self._image_to_screen(region.x, region.y)
            x2, y2 = self._image_to_screen(region.x2, region.y2)
            
            color = self._get_region_color(region)
            
            dash = (5, 2) if region.region_type == "selected" else None
            
            region.rect_id = self.create_rectangle(
                x1, y1, x2, y2,
                outline=color,
                width=2,
                dash=dash
            )
            
            label = self._get_region_label(region)
            region.label_id = self.create_text(
                x1, y1 - 10,
                anchor=tk.W,
                text=label,
                fill=color,
                font=('Arial', 9, 'bold')
            )
            
            if region.is_selected and region.is_editable:
                handle_positions = [
                    (x1, y1),
                    ((x1 + x2) // 2, y1),
                    (x2, y1),
                    (x2, (y1 + y2) // 2),
                    (x2, y2),
                    ((x1 + x2) // 2, y2),
                    (x1, y2),
                    (x1, (y1 + y2) // 2),
                ]
                
                for hx, hy in handle_positions:
                    handle_rect = self.create_rectangle(
                        hx - self.HANDLE_HALF, hy - self.HANDLE_HALF,
                        hx + self.HANDLE_HALF, hy + self.HANDLE_HALF,
                        fill=self.COLOR_HANDLE,
                        outline=self.COLOR_HANDLE_BORDER,
                        width=1
                    )
                    region.handle_ids.append(handle_rect)
    
    def set_detected_regions(self, regions: List[Tuple[int, int, int, int]], 
                              region_type: str = "face",
                              metadata: List[Dict] = None):
        for region_id in list(self.regions.keys()):
            region = self.regions[region_id]
            if region.region_type != "selected":
                del self.regions[region_id]
        
        if metadata is None:
            metadata = [{} for _ in regions]
        
        for i, (x, y, w, h) in enumerate(regions):
            meta = metadata[i] if i < len(metadata) else {}
            region = RegionItem(
                x, y, w, h,
                region_type=region_type,
                label=meta.get('label', f"检测{i+1}"),
                metadata=meta
            )
            self.regions[region.id] = region
        
        self._redraw_all_regions()
        logger.info(f"设置检测区域: {len(regions)} 个, 类型: {region_type}")
    
    def add_detected_regions(self, regions: List[Tuple[int, int, int, int]],
                              region_type: str = "text",
                              metadata: List[Dict] = None):
        if metadata is None:
            metadata = [{} for _ in regions]
        
        existing_count = len([r for r in self.regions.values() if r.region_type == region_type])
        
        for i, (x, y, w, h) in enumerate(regions):
            meta = metadata[i] if i < len(metadata) else {}
            region = RegionItem(
                x, y, w, h,
                region_type=region_type,
                label=meta.get('label', f"检测{existing_count + i + 1}"),
                metadata=meta
            )
            self.regions[region.id] = region
        
        self._redraw_all_regions()
        logger.info(f"添加检测区域: {len(regions)} 个, 类型: {region_type}")
    
    def get_selected_regions(self) -> List[Tuple[int, int, int, int]]:
        selected = [r for r in self.regions.values() if r.region_type == "selected"]
        return [r.get_bounds() for r in selected]
    
    def get_clicked_regions(self) -> List[Tuple[int, int, int, int]]:
        clicked = [r for r in self.regions.values() if r.is_selected]
        return [r.get_bounds() for r in clicked]
    
    def get_detected_regions(self) -> List[Tuple[int, int, int, int]]:
        detected = [r for r in self.regions.values() if r.region_type != "selected"]
        return [r.get_bounds() for r in detected]
    
    def get_all_regions(self) -> List[Tuple[int, int, int, int]]:
        return [r.get_bounds() for r in self.regions.values()]
    
    def get_regions_with_metadata(self) -> List[Dict]:
        result = []
        for region in self.regions.values():
            result.append({
                'id': region.id,
                'bounds': region.get_bounds(),
                'type': region.region_type,
                'label': region.label,
                'metadata': region.metadata,
                'is_selected': region.is_selected,
                'is_editable': region.is_editable
            })
        return result
    
    def clear_selections(self):
        for region_id in list(self.regions.keys()):
            region = self.regions[region_id]
            if region.region_type == "selected":
                del self.regions[region_id]
        self.selected_region_id = None
        self._redraw_all_regions()
        logger.info("已清除选中区域")
    
    def clear_clicked_state(self):
        for region in self.regions.values():
            region.is_selected = False
        self.selected_region_id = None
        self._redraw_all_regions()
        logger.info("已清除点击选中状态")
    
    def clear_detected_regions(self):
        for region_id in list(self.regions.keys()):
            region = self.regions[region_id]
            if region.region_type != "selected":
                del self.regions[region_id]
        self._redraw_all_regions()
        logger.info("已清除检测区域")
    
    def clear_all(self):
        self.regions.clear()
        self.selected_region_id = None
        self._redraw_all_regions()
