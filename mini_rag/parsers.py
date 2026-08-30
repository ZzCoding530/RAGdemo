"""文档解析：将 PDF/Word/Markdown/TXT/HTML 解析为带标题层级的文本块。

解析失败（加密、扫描无文字层、超限）返回明确的失败原因，绝不让空文档入库。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser


class ParseError(Exception):
    """文档解析失败。"""


@dataclass
class Block:
    """一段标题 + 正文。heading 为完整标题路径。"""

    heading: str = ""
    body: str = ""
    page: int = 0


@dataclass
class ParseResult:
    full_text: str = ""
    blocks: list[Block] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# TXT / Markdown
# --------------------------------------------------------------------------- #
def _parse_markdown(text: str) -> ParseResult:
    heading_re = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)
    # 找所有标题位置
    matches = list(heading_re.finditer(text))
    blocks: list[Block] = []
    stack: list[tuple[int, str]] = []  # (level, title)

    def full_heading(level: int, title: str) -> str:
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        return " > ".join(t for _, t in stack)

    if not matches:
        return ParseResult(full_text=text, blocks=[Block(body=text)])

    # 标题之前的前置内容
    if matches[0].start() > 0:
        blocks.append(Block(body=text[: matches[0].start()]))

    for i, m in enumerate(matches):
        level = len(m.group(1))
        title = m.group(2).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        heading = full_heading(level, title)
        blocks.append(Block(heading=heading, body=text[start:end]))
    return ParseResult(full_text=text, blocks=blocks)


def _parse_txt(text: str) -> ParseResult:
    # 纯文本若带行级标题，尝试识别为标题边界
    blocks: list[Block] = []
    heading_re = re.compile(r"^(第[一二三四五六七八九十0-9]+[章节]|[0-9]+(\.[0-9]+)*)\s*[、.．\s].*$")
    lines = text.split("\n")
    buf: list[str] = []
    cur_heading = ""
    for line in lines:
        if heading_re.match(line.strip()) and len(line.strip()) <= 40:
            if buf or cur_heading:
                blocks.append(Block(heading=cur_heading, body="\n".join(buf)))
                buf = []
            cur_heading = line.strip()
        else:
            buf.append(line)
    if buf or cur_heading:
        blocks.append(Block(heading=cur_heading, body="\n".join(buf)))
    return ParseResult(full_text=text, blocks=blocks or [Block(body=text)])


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
class _HTMLBlockParser(HTMLParser):
    _HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}

    def __init__(self) -> None:
        super().__init__()
        self.blocks: list[Block] = []
        self._stack: list[tuple[int, str]] = []
        self._cur_heading = ""
        self._body: list[str] = []
        self._in_heading = False
        self._heading_buf: list[str] = []
        self._last_level = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._HEADINGS:
            self._in_heading = True
            self._heading_buf = []
            self._last_level = self._HEADINGS[tag]
        elif tag in ("p", "div", "br", "li", "tr"):
            self._body.append("\n")

    def handle_endtag(self, tag):
        if tag in self._HEADINGS and self._in_heading:
            title = "".join(self._heading_buf).strip()
            self._in_heading = False
            if self._body:
                self.blocks.append(Block(heading=self._cur_heading, body="".join(self._body)))
                self._body = []
            self._cur_heading = self._full_heading(self._last_level, title)
            self._heading_buf = []

    def handle_data(self, data):
        if self._in_heading:
            self._heading_buf.append(data)
        else:
            self._body.append(data)

    def _full_heading(self, level: int, title: str) -> str:
        while self._stack and self._stack[-1][0] >= level:
            self._stack.pop()
        self._stack.append((level, title))
        return " > ".join(t for _, t in self._stack)

    def finish(self) -> list[Block]:
        if self._body or self._cur_heading:
            self.blocks.append(Block(heading=self._cur_heading, body="".join(self._body)))
            self._body = []
        return self.blocks


def _parse_html(text: str) -> ParseResult:
    p = _HTMLBlockParser()
    p.feed(text)
    blocks = p.finish()
    full = re.sub(r"<[^>]+>", "", text)
    full = re.sub(r"\s+", " ", full)
    return ParseResult(full_text=full, blocks=blocks or [Block(body=full)])


# --------------------------------------------------------------------------- #
# PDF
# --------------------------------------------------------------------------- #
def _parse_pdf(data: bytes) -> ParseResult:
    try:
        import pymupdf  # type: ignore
    except ImportError as e:  # pragma: no cover
        raise ParseError("未安装 pymupdf，无法解析 PDF") from e

    if data.startswith(b"%PDF-") is False and b"%PDF-" not in data[:1024]:
        raise ParseError("文件不是有效的 PDF")

    doc = pymupdf.open(stream=data, filetype="pdf")
    if doc.needs_pass:
        raise ParseError("PDF 已加密，无法解析")
    if doc.page_count == 0:
        raise ParseError("PDF 无页面")

    blocks: list[Block] = []
    full_parts: list[str] = []
    for pno in range(doc.page_count):
        page = doc[pno]
        text = page.get_text("text")
        full_parts.append(text)
        # 直接基于文本行做轻量标题识别
        heading_re = re.compile(r"^(第[一二三四五六七八九十0-9]+[章节]|[0-9]+(\.[0-9]+)*)\s*[、.．\s]")
        for raw_line in text.split("\n"):
            line = raw_line.strip()
            if heading_re.match(line) and len(line) <= 40:
                blocks.append(Block(heading=line, page=pno + 1))
            elif line:
                if blocks and blocks[-1].page == pno + 1:
                    blocks[-1].body += line + "\n"
                else:
                    blocks.append(Block(page=pno + 1, body=line + "\n"))

    full = "\n".join(full_parts).strip()
    if not full:
        raise ParseError("PDF 无文字层（可能是扫描件），无法入库")
    doc.close()
    return ParseResult(full_text=full, blocks=blocks or [Block(body=full)])


# --------------------------------------------------------------------------- #
# Word (.docx)
# --------------------------------------------------------------------------- #
def _parse_docx(data: bytes) -> ParseResult:
    try:
        import docx  # type: ignore
    except ImportError as e:  # pragma: no cover
        raise ParseError("未安装 python-docx，无法解析 Word") from e

    from io import BytesIO
    document = docx.Document(BytesIO(data))
    blocks: list[Block] = []
    stack: list[tuple[int, str]] = []
    full_parts: list[str] = []

    def full_heading(level: int, title: str) -> str:
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        return " > ".join(t for _, t in stack)

    for para in document.paragraphs:
        style = (para.style.name or "").lower()
        text = para.text
        full_parts.append(text)
        m = re.match(r"heading\s*(\d)", style) or re.match(r"标题\s*(\d)", style)
        if m:
            level = int(m.group(1))
            blocks.append(Block(heading=full_heading(level, text.strip()), page=0))
        elif text.strip():
            if blocks:
                blocks[-1].body += text + "\n"
            else:
                blocks.append(Block(body=text + "\n"))

    full = "\n".join(full_parts).strip()
    if not full:
        raise ParseError("Word 文档无文字内容，无法入库")
    return ParseResult(full_text=full, blocks=blocks or [Block(body=full)])


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #
def parse_document(data: bytes | str, fmt: str) -> ParseResult:
    """按格式解析文档，失败抛 ParseError。data 可为 bytes 或 str。"""
    if isinstance(data, str):
        data = data.encode("utf-8")
    fmt = (fmt or "").lower().lstrip(".")
    if fmt not in ("pdf", "docx", "md", "txt", "html"):
        raise ParseError(f"不支持的格式：{fmt}")

    if fmt == "pdf":
        return _parse_pdf(data)
    if fmt == "docx":
        return _parse_docx(data)

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = data.decode("gbk")
        except UnicodeDecodeError as e:
            raise ParseError("文件编码无法识别") from e

    if fmt == "md":
        return _parse_markdown(text)
    if fmt == "html":
        return _parse_html(text)
    return _parse_txt(text)
