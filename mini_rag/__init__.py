"""mini-rag · 私有化 RAG 知识库问答系统。

一个带引用、可核对、可溯源的知识库问答引擎。核心逻辑仅依赖 Python 标准库，
PDF / Word 解析可选依赖 pymupdf / python-docx。
"""

__version__ = "1.0.0"

from .service import MiniRAG  # noqa: F401

__all__ = ["MiniRAG", "__version__"]
