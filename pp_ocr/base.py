"""PP-OCRv5 base module."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

import numpy as np
from PIL import Image

from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import Document


@dataclass
class OCRResult:
    """单条 OCR 识别结果"""

    text: str
    confidence: float
    bbox: list[list[float]] = field(default_factory=list)  # [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
    detection_score: float = 0.0

    @property
    def rect(self) -> tuple[float, float, float, float]:
        """返回 (x_min, y_min, x_max, y_max) 格式的矩形框"""
        if not self.bbox:
            return (0, 0, 0, 0)
        xs = [p[0] for p in self.bbox]
        ys = [p[1] for p in self.bbox]
        return (min(xs), min(ys), max(xs), max(ys))

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "confidence": self.confidence,
            "bbox": self.bbox,
            "detection_score": self.detection_score,
        }


class PPOCRv5Loader:
    """
    PP-OCRv5 OCR 底层引擎。

    参数:
        model_type: 模型类型，"server"（高精度）或 "mobile"（轻量），默认 "server"。
        det_model_name: 检测模型名称，默认根据 model_type 自动选择。
        rec_model_name: 识别模型名称，默认根据 model_type 自动选择。
        lang: 语言，默认 "ch"（中文）。
        device: 推理设备，"cpu" 或 "gpu"，默认 "cpu"。
        det_limit_type: 检测图像限制类型，"min" 或 "max"，默认 "min"。
        det_limit_side_len: 检测图像限制边长，默认 736。
        use_doc_orientation_classify: 是否启用文档方向分类，默认 False。
        use_doc_unwarping: 是否启用文档矫正，默认 False。
        use_textline_orientation: 是否启用文本行方向分类，默认 False。
        engine: 推理引擎，"paddle_static" 或 "transformers"，默认 "paddle_static"。
    """

    _MODEL_MAP = {
        "server": {
            "det": "PP-OCRv5_server_det",
            "rec": "PP-OCRv5_server_rec",
        },
        "mobile": {
            "det": "PP-OCRv5_mobile_det",
            "rec": "PP-OCRv5_mobile_rec",
        },
    }

    def __init__(
        self,
        model_type: str = "server",
        det_model_name: Optional[str] = None,
        rec_model_name: Optional[str] = None,
        lang: str = "ch",
        device: str = "cpu",
        det_limit_type: str = "min",
        det_limit_side_len: int = 736,
        use_doc_orientation_classify: bool = False,
        use_doc_unwarping: bool = False,
        use_textline_orientation: bool = False,
        engine: str = "paddle_static",
    ):
        if model_type not in self._MODEL_MAP:
            raise ValueError(f"model_type 必须是 {list(self._MODEL_MAP.keys())}，实际为: {model_type}")

        self._model_type = model_type
        self._det_model_name = det_model_name or self._MODEL_MAP[model_type]["det"]
        self._rec_model_name = rec_model_name or self._MODEL_MAP[model_type]["rec"]
        self._lang = lang
        self._device = device
        self._det_limit_type = det_limit_type
        self._det_limit_side_len = det_limit_side_len
        self._use_doc_orientation_classify = use_doc_orientation_classify
        self._use_doc_unwarping = use_doc_unwarping
        self._use_textline_orientation = use_textline_orientation
        self._engine = engine

        # 延迟初始化，首次调用时加载模型
        self._pipeline: Optional[object] = None
        self._det_model: Optional[object] = None
        self._rec_model: Optional[object] = None

    @property
    def _ocr_pipeline(self):
        """获取完整 OCR 管线（检测 + 识别），首次访问时自动下载模型"""
        if self._pipeline is None:
            from paddleocr import PaddleOCR

            self._pipeline = PaddleOCR(
                text_detection_model_name=self._det_model_name,
                text_recognition_model_name=self._rec_model_name,
                lang=self._lang,
                device=self._device,
                text_det_limit_type=self._det_limit_type,
                text_det_limit_side_len=self._det_limit_side_len,
                use_doc_orientation_classify=self._use_doc_orientation_classify,
                use_doc_unwarping=self._use_doc_unwarping,
                use_textline_orientation=self._use_textline_orientation,
                engine=self._engine,
            )
        return self._pipeline

    @property
    def det_model(self):
        """获取文本检测模型"""
        if self._det_model is None:
            from paddleocr import TextDetection

            self._det_model = TextDetection(
                model_name=self._det_model_name,
                engine=self._engine,
            )
        return self._det_model

    @property
    def rec_model(self):
        """获取文本识别模型"""
        if self._rec_model is None:
            from paddleocr import TextRecognition

            self._rec_model = TextRecognition(
                model_name=self._rec_model_name,
                engine=self._engine,
            )
        return self._rec_model

    # ------------------------------------------------------------------
    # 完整 OCR 管线
    # ------------------------------------------------------------------

    def ocr(
        self,
        input_path: Union[str, Path, Image.Image, np.ndarray],
        save_path: Optional[str] = None,
    ) -> list[list[OCRResult]]:
        """
        对图像执行完整 OCR（检测 + 识别）。

        参数:
            input_path: 图像路径、PIL Image 或 numpy 数组。
            save_path: 结果保存路径，None 则不保存。

        返回:
            list[list[OCRResult]]：每页（图像为 1 页）的识别结果列表。
        """
        _input = self._resolve_input(input_path)
        raw_results = self._ocr_pipeline.predict(_input)

        output = []
        for page_res in raw_results:
            page_output = self._parse_results(page_res)
            output.append(page_output)

            if save_path:
                page_res.save_to_img(save_path)
                page_res.save_to_json(save_path)

        return output

    # ------------------------------------------------------------------
    # 文本检测
    # ------------------------------------------------------------------

    def detect(
        self,
        input_path: Union[str, Path, Image.Image, np.ndarray],
        batch_size: int = 1,
    ) -> list[dict]:
        """
        对图像执行文本检测，返回所有检测到的文本框。

        参数:
            input_path: 图像路径、PIL Image 或 numpy 数组。
            batch_size: 批处理大小。

        返回:
            list[dict]: 每条格式为 {"bbox": [...], "score": float}。
        """
        _input = self._resolve_input(input_path)
        raw_results = self.det_model.predict(_input, batch_size=batch_size)

        boxes = []
        for res in raw_results:
            data = self._result_to_dict(res)
            for item in data.get("boxes", []):
                boxes.append({
                    "bbox": item.get("coordinate", []),
                    "score": item.get("score", 0.0),
                })
        return boxes

    # ------------------------------------------------------------------
    # 文本识别
    # ------------------------------------------------------------------

    def recognize(
        self,
        input_path: Union[str, Path, Image.Image, np.ndarray],
        batch_size: int = 1,
    ) -> list[OCRResult]:
        """
        对裁剪好的文本行图像执行文本识别。

        参数:
            input_path: 图像路径、PIL Image 或 numpy 数组。
            batch_size: 批处理大小。

        返回:
            list[OCRResult]: 识别结果。
        """
        _input = self._resolve_input(input_path)
        raw_results = self.rec_model.predict(_input, batch_size=batch_size)

        results = []
        for res in raw_results:
            data = self._result_to_dict(res)
            text = data.get("rec_text", "")
            score = data.get("rec_score", 0.0)
            results.append(OCRResult(text=text, confidence=score))
        return results

    # ------------------------------------------------------------------
    # 内部工具方法
    # ------------------------------------------------------------------

    def _resolve_input(self, input_path: Union[str, Path, Image.Image, np.ndarray]) -> str:
        """将各种输入类型统一转为路径字符串。PIL/numpy 数组转临时文件。"""
        if isinstance(input_path, (str, Path)):
            return str(input_path)

        if isinstance(input_path, np.ndarray):
            img = Image.fromarray(input_path)
            tmp = Path("/tmp/_ppocr_tmp.png")
            img.save(tmp)
            return str(tmp)

        if isinstance(input_path, Image.Image):
            tmp = Path("/tmp/_ppocr_tmp.png")
            input_path.save(tmp)
            return str(tmp)

        raise TypeError(f"不支持的输入类型: {type(input_path)}")

    def _result_to_dict(self, result) -> dict:
        """将 paddleocr 结果对象转为 dict。"""
        try:
            data = result.json
            if isinstance(data, dict):
                return data
        except (AttributeError, TypeError):
            pass
        # 尝试作为方法调用
        try:
            data = result.json()
            if isinstance(data, dict):
                return data
        except (AttributeError, TypeError):
            pass
        try:
            raw = str(result)
            return json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            pass
        return {}

    def _parse_results(self, result) -> list[OCRResult]:
        """解析 paddleocr 结果对象为 OCRResult 列表。"""
        data = self._result_to_dict(result)
        if "res" in data:
            return self._parse_ocr_results(data["res"])
        return self._parse_ocr_results(data)

    def _parse_ocr_results(self, data: dict) -> list[OCRResult]:
        """解析 paddleocr v5 结果为 OCRResult 列表。

        PP-OCRv5 输出格式:
            rec_texts: [str, ...]
            rec_scores: [float, ...]
            rec_polys: [[[x,y],...], ...] 或 dt_polys
        """
        rec_texts = data.get("rec_texts", [])
        rec_scores = data.get("rec_scores", [])
        rec_polys = data.get("rec_polys", data.get("dt_polys", []))

        results = []
        for i, text in enumerate(rec_texts):
            if not text.strip():
                continue
            score = float(rec_scores[i]) if i < len(rec_scores) else 0.0
            bbox = []
            if i < len(rec_polys):
                poly = rec_polys[i]
                if hasattr(poly, "tolist"):
                    bbox = poly.tolist()
                else:
                    bbox = [[float(p[0]), float(p[1])] for p in poly]

            results.append(OCRResult(
                text=text.strip(),
                confidence=score,
                bbox=bbox,
                detection_score=0.0,
            ))
        return results

    # ------------------------------------------------------------------
    # 便捷方法：提取纯文本
    # ------------------------------------------------------------------

    def extract_text(
        self,
        input_path: Union[str, Path, Image.Image, np.ndarray],
    ) -> str:
        """提取图像中的所有文本，按检测位置从上到下拼接返回。"""
        all_results = self.ocr(input_path)
        if not all_results:
            return ""

        texts = []
        for page_results in all_results:
            sorted_results = sorted(page_results, key=lambda r: r.rect[1])
            for r in sorted_results:
                if r.text.strip():
                    texts.append(r.text.strip())

        return "\n".join(texts)

    def extract_text_with_positions(
        self,
        input_path: Union[str, Path, Image.Image, np.ndarray],
    ) -> list[dict]:
        """
        提取图像中的文本及其位置信息。

        返回:
            list[dict]: 每条含 text, confidence, bbox, x, y, width, height。
        """
        all_results = self.ocr(input_path)
        output = []
        for page_results in all_results:
            for r in sorted(page_results, key=lambda r: r.rect[1]):
                x, y, x_max, y_max = r.rect
                output.append({
                    "text": r.text,
                    "confidence": r.confidence,
                    "bbox": r.bbox,
                    "x": int(x),
                    "y": int(y),
                    "width": int(x_max - x),
                    "height": int(y_max - y),
                })
        return output


class PPOCRv5Reader(BaseReader):
    """
    PP-OCRv5 llama_index 加载器。

    将图像中的文字通过 PP-OCRv5 识别后，以 llama_index Document 格式返回。
    每个检测到的文本区域对应一个 Document。

    参数:
        model_type: 模型类型，"server" 或 "mobile"，默认 "server"。
        det_model_name: 检测模型名称。
        rec_model_name: 识别模型名称。
        lang: 语言，默认 "ch"。
        device: 推理设备，"cpu" 或 "gpu"，默认 "cpu"。
        det_limit_type: 检测图像限制类型，"min" 或 "max"，默认 "min"。
        det_limit_side_len: 检测图像限制边长，默认 736。
        use_doc_orientation_classify: 是否启用文档方向分类，默认 False。
        use_doc_unwarping: 是否启用文档矫正，默认 False。
        use_textline_orientation: 是否启用文本行方向分类，默认 False。
        engine: 推理引擎，"paddle_static" 或 "transformers"，默认 "paddle_static"。
    """

    def __init__(
        self,
        model_type: str = "server",
        det_model_name: Optional[str] = None,
        rec_model_name: Optional[str] = None,
        lang: str = "ch",
        device: str = "cpu",
        det_limit_type: str = "min",
        det_limit_side_len: int = 736,
        use_doc_orientation_classify: bool = False,
        use_doc_unwarping: bool = False,
        use_textline_orientation: bool = False,
        engine: str = "paddle_static",
    ):
        super().__init__()
        self._loader = PPOCRv5Loader(
            model_type=model_type,
            det_model_name=det_model_name,
            rec_model_name=rec_model_name,
            lang=lang,
            device=device,
            det_limit_type=det_limit_type,
            det_limit_side_len=det_limit_side_len,
            use_doc_orientation_classify=use_doc_orientation_classify,
            use_doc_unwarping=use_doc_unwarping,
            use_textline_orientation=use_textline_orientation,
            engine=engine,
        )

    def lazy_load_data(
        self,
        file: Union[str, Path],
        extra_info: Optional[Dict] = None,
    ) -> Iterable[Document]:
        """
        懒加载模式：逐区域返回 Document，适合大图分批处理。

        参数:
            file: 图像文件路径。
            extra_info: 附加元数据，会合并到每个 Document.metadata 中。

        Yields:
            Document: 每个文本区域对应一个 Document。
        """
        file = Path(file)
        if not file.exists():
            raise FileNotFoundError(f"文件不存在: {file}")

        results = self._loader.ocr(str(file))

        for page_idx, page_results in enumerate(results):
            for region_idx, r in enumerate(page_results):
                if not r.text.strip():
                    continue

                metadata = {
                    "source": str(file.absolute()),
                    "page": page_idx,
                    "region_index": region_idx,
                    "confidence": r.confidence,
                    "detection_score": r.detection_score,
                    "bbox": r.bbox,
                }
                if extra_info:
                    metadata.update(extra_info)

                yield Document(
                    text=r.text.strip(),
                    metadata=metadata,
                )

    def load_data(
        self,
        file: Union[str, Path],
        extra_info: Optional[Dict] = None,
    ) -> List[Document]:
        """加载图像中的全部文本，每个区域返回一个 Document。"""
        return list(self.lazy_load_data(file=file, extra_info=extra_info))