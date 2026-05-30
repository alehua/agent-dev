import sys
from pathlib import Path

# 确保 pp_ocr 包可导入
sys.path.insert(0, str(Path(__file__).parent))

IMAGE_PATH = "./data/image.png"  # 替换为实际图片路径

try:
    from pp_ocr import OCRResult, PPOCRv5Loader, PPOCRv5Reader
except ImportError as e:
    print(f"[WARN] 无法导入 pp_ocr: {e}")
    print("[WARN] 请在 llama 虚拟环境下运行，并确保已安装 paddleocr")
    print("[WARN] 安装: pip install paddleocr")
    sys.exit(0)

# 检查图片是否存在
img = Path(IMAGE_PATH)

reader = PPOCRv5Reader(model_type="mobile", engine="paddle_static")
docs = reader.load_data(file=str(img), extra_info={"category": "demo"})
print(f"   返回 {len(docs)} 个 Document：")
for i, doc in enumerate(docs):
    print(f"   [{i}] text='{doc.text}'")
    print(f"       metadata={doc.metadata}")
print()