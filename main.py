import sys
import os
from tkinter import Tk, messagebox

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from gui.main_window import MainWindow
from core.utils import setup_logging, get_logger


def main():
    setup_logging()
    logger = get_logger(__name__)
    
    try:
        logger.info("启动图片隐私保护工具")
        root = Tk()
        app = MainWindow(root)
        root.mainloop()
    except Exception as e:
        logger.error(f"程序启动失败: {str(e)}", exc_info=True)
        messagebox.showerror("错误", f"程序启动失败: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
