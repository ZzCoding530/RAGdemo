"""全局配置：阈值与常量，均来源于《05_RAG知识库_项目总文档》。"""

from __future__ import annotations

# 文档入库
MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024  # 单个文件 ≤ 50MB
SUPPORTED_FORMATS = ("pdf", "docx", "md", "txt", "html")

# 切块
CHUNK_MIN_CHARS = 200   # 单块目标长度下限（字）
CHUNK_MAX_CHARS = 500   # 单块目标长度上限（字）
CHUNK_OVERLAP_CHARS = 40  # 块间重叠，避免语义断裂

# 检索
RRF_K = 60              # Reciprocal Rank Fusion 常数
TOP_N_RETRIEVAL = 20    # 融合后取 top-N 进入精排
TOP_N_GENERATION = 4    # 精排后进入生成的片段数

# 拒答
REFUSE_SCORE_THRESHOLD = 0.18  # 精排后 top1 分数低于阈值触发拒答
RECOMMEND_NUM = 3             # 拒答时推荐相近问题数量

# 生成
ANSWER_MAX_CHARS = 300  # 答案长度默认控制在 300 字内

# 文档状态流转
STATUS_UPLOADING = "上传中"
STATUS_PARSING = "解析中"
STATUS_PENDING_PUBLISH = "待发布"
STATUS_PUBLISHED = "已发布"
STATUS_PARSE_FAILED = "解析失败"

# 知识库内文档状态
KB_DOC_PUBLISHED = "published"
KB_DOC_UNPUBLISHED = "unpublished"
