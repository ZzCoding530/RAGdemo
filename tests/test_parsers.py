"""文档解析测试：Markdown/TXT/HTML/PDF/Word。"""

import pytest

from mini_rag.parsers import ParseError, parse_document


def test_parse_markdown_headings():
    md = "# 标题\n\n## 小节\n\n正文内容。"
    r = parse_document(md.encode("utf-8"), "md")
    headings = [b.heading for b in r.blocks]
    assert "标题" in headings[0]
    assert any("小节" in h for h in headings)


def test_parse_txt():
    r = parse_document("第一章 总则\n这是正文。".encode("utf-8"), "txt")
    assert "总则" in r.full_text
    assert r.blocks


def test_parse_html():
    html = "<html><body><h1>标题</h1><p>正文段落</p></body></html>"
    r = parse_document(html.encode("utf-8"), "html")
    assert "正文段落" in r.full_text
    assert any("标题" in b.heading for b in r.blocks)


def test_parse_unsupported_format():
    with pytest.raises(ParseError):
        parse_document(b"x", "exe")


def test_parse_bad_encoding():
    # 无有效编码的二进制
    with pytest.raises(ParseError):
        parse_document(b"\xff\xfe\x00\x01\x02", "txt")


def test_parse_pdf():
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "第一章 差旅标准", fontname="china-s")
    page.insert_text((72, 100), "差旅报销标准为每人每天不超过500元。", fontname="china-s")
    data = doc.tobytes()
    doc.close()

    r = parse_document(data, "pdf")
    assert "差旅报销标准" in r.full_text


def test_parse_pdf_encrypted():
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "机密内容")
    data = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="pw", user_pw="pw")
    doc.close()
    with pytest.raises(ParseError):
        parse_document(data, "pdf")


def test_parse_docx():
    import docx as docx_mod

    d = docx_mod.Document()
    d.add_heading("第一章 请假制度", level=1)
    d.add_paragraph("员工请假需提前一天申请。")
    import io
    buf = io.BytesIO()
    d.save(buf)
    r = parse_document(buf.getvalue(), "docx")
    assert "请假制度" in r.full_text
    assert any("请假制度" in b.heading for b in r.blocks)
