# -*- coding: utf-8 -*-
"""
文档解析工具（阶段2）

支持格式：txt、md、pdf、docx、xlsx、xls
- docx / xlsx 内部图片直接忽略（仅提取段落文本与表格文本）
- 损坏 / 加密文件会捕获异常并抛出带清晰原因的错误信息
- 不支持的文件格式抛出 ValueError，由上层弹窗提示

该模块只负责文本提取与分块（切片），不涉及任何向量库 / 检索逻辑。
"""

import os
import logging
import zipfile

logger = logging.getLogger("gongwen_tool.doc_parser")

# 受支持的扩展名集合（统一小写）
SUPPORTED_EXTS = {".txt", ".md", ".pdf", ".docx", ".xlsx", ".xls"}


# ============================================================
# 图片检测（仅供提示：图片内容无法识别）
# ============================================================
def check_images(file_path: str) -> int:
    """
    检测文件内嵌图片的数量（用于提示"哪个文件中有图片无法识别"）。

    检测方式（按格式）：
    - docx：统计压缩包内 word/media/ 目录下的图片文件数
            （包含正文、表格、文本框等处的所有内嵌图片）
    - xlsx：统计压缩包内 xl/media/ 目录下的图片文件数
    - pdf ：逐页统计 page.images 中的图片数（pypdf）
    - 其他（txt/md/xls 等）：不做检测，返回 0

    返回:
        检测到的图片数量；解析失败返回 0（不影响主流程）
    """
    try:
        ext = os.path.splitext(file_path)[1].lower()

        # docx / xlsx：直接统计压缩包内的 media 资源（最可靠）
        if ext in (".docx", ".xlsx"):
            if ext == ".docx":
                media_prefix = "word/media/"
            else:
                media_prefix = "xl/media/"
            with zipfile.ZipFile(file_path) as zf:
                count = sum(
                    1 for n in zf.namelist()
                    if n.startswith(media_prefix) and not n.endswith("/")
                )
            return count

        # pdf：逐页统计图片资源
        if ext == ".pdf":
            from pypdf import PdfReader

            count = 0
            reader = PdfReader(file_path)
            for page in reader.pages:
                try:
                    count += len(page.images)
                except Exception:
                    continue
            return count
    except Exception as e:
        logger.warning("检测图片数量失败（%s）：%s", os.path.basename(file_path), e)
        return 0

    # 其他格式默认无图片检测
    return 0


# ============================================================
# 主入口：按扩展名分发解析
# ============================================================
def extract_text(file_path: str) -> str:
    """
    根据文件扩展名分发到对应解析器，返回提取的全部纯文本。

    参数:
        file_path: 文件路径

    返回:
        提取到的全部文本字符串

    异常:
        ValueError: 不支持的格式（上层应弹窗提示）
        RuntimeError: 文档损坏 / 加密等解析失败（消息内含原因）
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext not in SUPPORTED_EXTS:
        raise ValueError(
            f"不支持的文件格式：{ext}（支持：{', '.join(sorted(SUPPORTED_EXTS))}）"
        )

    logger.info("开始解析文档：%s（类型 %s）", os.path.basename(file_path), ext)

    # 分发到各格式专用解析函数
    if ext in (".txt", ".md"):
        text = _parse_text(file_path)
    elif ext == ".pdf":
        text = _parse_pdf(file_path)
    elif ext == ".docx":
        text = _parse_docx(file_path)
    elif ext == ".xlsx":
        text = _parse_xlsx(file_path)
    elif ext == ".xls":
        text = _parse_xls(file_path)
    else:  # 理论上不可达（前面已校验）
        raise ValueError(f"不支持的文件格式：{ext}")

    logger.info(
        "文档解析完成：%s，文本长度 %d 字符", os.path.basename(file_path), len(text)
    )
    return text


# ============================================================
# 各格式解析实现
# ============================================================
def _parse_text(file_path: str) -> str:
    """
    读取纯文本文件（txt / md）。

    编码兼容：依次尝试 UTF-8 -> GBK -> latin-1，
    覆盖 Windows 下常见的中文文档编码。
    """
    for encoding in ("utf-8", "gbk", "latin-1"):
        try:
            with open(file_path, "r", encoding=encoding) as f:
                return f.read()
        except UnicodeDecodeError:
            continue  # 当前编码解析失败，尝试下一种
    # 全部失败：使用 UTF-8 + 替换非法字符兜底
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def _parse_pdf(file_path: str) -> str:
    """使用 pypdf 提取 PDF 全部页面文本；检测加密 / 损坏。"""
    from pypdf import PdfReader

    try:
        reader = PdfReader(file_path)
    except Exception as e:
        raise RuntimeError(f"PDF 文件解析失败（可能已损坏）：{e}") from e

    # 加密 PDF：先尝试空密码解密，失败则报错
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as e:
            raise RuntimeError(f"PDF 文件已加密，无法读取文本：{e}") from e

    parts = []
    for page in reader.pages:
        try:
            text = page.extract_text() or ""
        except Exception as e:
            text = ""
            logger.warning("PDF 第 %s 页文本提取失败：%s", getattr(page, "page_number", "?"), e)
        parts.append(text)
    return "\n".join(parts)


def _parse_docx(file_path: str) -> str:
    """
    使用 python-docx 提取 docx 文本。

    仅提取段落与表格中的文字，内部图片自动忽略。
    """
    from docx import Document

    try:
        doc = Document(file_path)
    except Exception as e:
        raise RuntimeError(f"docx 文件解析失败（可能已损坏或加密）：{e}") from e

    parts = []
    # 段落文本
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text)
    # 表格文本（单元格以 | 分隔）
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            parts.append(" | ".join(cells))
    return "\n".join(parts)


def _parse_xlsx(file_path: str) -> str:
    """
    使用 openpyxl 提取 xlsx 文本（read_only 模式节省内存）。

    遍历所有工作表的单元格值，内部图片 / 图表自动忽略。
    """
    from openpyxl import load_workbook

    try:
        wb = load_workbook(file_path, read_only=True, data_only=True)
    except Exception as e:
        raise RuntimeError(f"xlsx 文件解析失败（可能已损坏或加密）：{e}") from e

    parts = []
    try:
        for ws in wb.worksheets:
            parts.append(f"[工作表] {ws.title}")
            for row in ws.iter_rows(values_only=True):
                vals = [str(v).strip() for v in row if v is not None and str(v).strip()]
                if vals:
                    parts.append(" | ".join(vals))
    finally:
        # read_only 模式必须关闭以释放文件句柄
        wb.close()
    return "\n".join(parts)


def _parse_xls(file_path: str) -> str:
    """
    使用 xlrd 提取旧版 .xls 工作簿文本。

    注意：xlrd 2.x 仅支持 .xls，不支持 .xlsx（xlsx 走 openpyxl）。
    """
    import xlrd

    try:
        book = xlrd.open_workbook(file_path)
    except Exception as e:
        raise RuntimeError(f"xls 文件解析失败（可能已损坏或加密）：{e}") from e

    parts = []
    for sheet in book.sheets():
        parts.append(f"[工作表] {sheet.name}")
        for r in range(sheet.nrows):
            vals = [str(sheet.cell_value(r, c)).strip() for c in range(sheet.ncols)]
            vals = [v for v in vals if v]
            if vals:
                parts.append(" | ".join(vals))
    return "\n".join(parts)


# ============================================================
# 文档切片
# ============================================================
def slice_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list:
    """
    将长文本切分为适合向量检索的文本块（chunk）。

    策略：
    - 优先按自然段落（换行分隔）合并，累积到接近 chunk_size 时成块
    - 单个段落超过 chunk_size 时按字符硬切（相邻块保留 overlap 重叠，避免语义断裂）
    - 返回的块均已去除首尾空白

    参数:
        text: 待切分的纯文本
        chunk_size: 单个块的目标字符数（默认 500）
        overlap: 相邻块之间保留的重叠字符数（默认 50）

    返回:
        文本块列表（空文本返回空列表）
    """
    if not text or not text.strip():
        return []

    # 按换行拆分为自然段落，去掉空白段
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks = []
    current = ""

    for para in paragraphs:
        # 单段落超长：先切出已累积部分，再硬切该段落（带重叠）
        if len(para) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            start = 0
            while start < len(para):
                end = start + chunk_size
                chunks.append(para[start:end])
                if end >= len(para):
                    break
                start += chunk_size - overlap  # 保留 overlap 的重叠区域
            continue

        # 累积段落，超出阈值则成块
        if current and len(current) + len(para) + 1 > chunk_size:
            chunks.append(current)
            # 从当前块尾部截取 overlap 字符作为下一块开头，避免上下文断裂
            current = current[-overlap:] if overlap > 0 else ""
        current = (current + "\n" + para).strip() if current else para

    if current:
        chunks.append(current)

    return [c.strip() for c in chunks if c.strip()]