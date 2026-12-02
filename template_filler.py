# -*- coding: utf-8 -*-
"""
模板填充主业务（阶段4）

流程：
1. 正则解析模板内 {{xxx}} 占位符（兼容 {{{{xxx}}}} 多层嵌套大括号，清洗后提取占位符名称）
2. 循环每个占位符，调用 RAG 检索参考文档获取相关片段，交由 LLM 生成填充内容
   （仅当未配置有效 LLM 账户时退化为直接使用检索片段，保证流程可跑通；
   已配置账户但调用失败（网络/鉴权/限流/服务端异常）向上抛出，由 UI 分类弹窗）
3. docx 模板：填充内容保留原段落 run 的字体、字号、文字颜色样式；
   段落缩进属于 paragraph_format，天然保留；表格只替换单元格文本，不动表格样式；
   不处理文本框、页眉页脚（python-docx 不触碰这些区域）
4. pdf / txt / md 模板：仅提取文本做填充，输出为纯文本 .txt，不还原原始排版
5. 导出命名：充电规划填充结果_YYYYMMDD.docx / .txt（YYYYMMDD 为执行当天日期）
6. 用户在【额外自定义要求】中标记的「xxx（待补充）」占位项：
   填充内容写入【待补充】，输出文档末尾自动追加【空缺内容汇总】板块，
   列出全部标记待补充 / 无资料可填的占位项
7. 业务异常统一映射为友好中文提示（文件占用 / 磁盘满 / 权限 / 无占位符 / LLM 分类），
   完整 Python 堆栈由上层控制台打印，绝不直接展示给普通用户

改动记录（fill_log）：
- run_fill 返回 (导出文件路径, fill_log)
- fill_log 记录每个占位符由 {{xxx}} → 填充内容的修改项，
  供页面「本次改动内容」展示框使用
"""

import errno
import logging
import os
import re
from datetime import datetime

import llm_client
from vector_store import DEFAULT_TOP_K

logger = logging.getLogger("gongwen_tool.template_filler")


class BizError(Exception):
    """
    业务校验异常（阶段4）。

    message 为面向用户的友好中文提示，可直接用于界面弹窗。
    """

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message

# 占位符正则：{{xxx}} 或 {{{{xxx}}}} 等多层嵌套大括号，贪婪捕获最内层内容
# {{+ 至少两层左括号；.+? 非贪婪捕获占位符名称；}}+ 至少两层右括号
PLACEHOLDER_RE = re.compile(r"\{\{+(.+?)\}\}+")

# 用户在额外要求中标记的待补充项：如「领导职务（待补充）」/「领导职务(待补充)」
PENDING_RE = re.compile(r"([^\s，,。；;()（）]+)[（(]待补充[）)]")

# 无资料可填时的统一标记（与 LLM 高严谨模式输出一致）
NO_DATA_MARK = "【无相关资料，无法填充】"

# 空缺内容汇总板块标题
PENDING_SECTION_TITLE = "【空缺内容汇总】"

# AI 生成声明标注：追加到输出文档末尾（合规提示，不参与内容填充）
AI_DISCLAIMER = "\n\n【声明】本内容由 AI 生成，仅供辅助参考，请谨慎核对后使用。"


def user_friendly_message(e: Exception) -> str:
    """
    将各类异常映射为面向用户的友好中文提示（阶段4）。

    规则：
    - BizError / LLMRequestError：直接使用其自带的中文消息
    - Windows 文件占用（winerror=32 共享冲突）→ 文件被其他程序占用
    - Windows 拒绝访问（winerror=5）/ 磁盘满（errno=ENOSPC）→ 磁盘空间不足或没有写入权限
    - 其他 OSError → 文件读写失败通用提示
    - 未知异常 → 通用提示（不把 Python 报错堆栈展示给普通用户）

    原始异常不在 UI 输出，完整堆栈由调用方 logger.exception 打印到控制台。
    """
    if isinstance(e, BizError):
        return e.message
    if isinstance(e, llm_client.LLMRequestError):
        return e.message
    if isinstance(e, ValueError):
        # 业务校验类错误（未上传模板 / 未上传主要资源 / 模板无占位符且无指令 /
        # 未配置模型账户 / 不支持格式 / 大模型内容解析失败等）均为面向用户的中文提示，
        # 直接展示具体原因（这类异常不携带 Python 堆栈信息，可安全显示）
        return str(e)

    if isinstance(e, OSError):
        # Windows 下文件被 Word 等程序占用（共享冲突）
        if getattr(e, "winerror", None) == 32:
            return "文件被其他程序占用，请关闭文档后重试"
        # Windows 拒绝访问 / 磁盘空间不足
        if getattr(e, "winerror", None) == 5 or e.errno == errno.ENOSPC:
            return "磁盘空间不足或者没有写入权限，请更换保存目录"
        return "文件读写失败，请检查文件是否被占用、磁盘空间或写入权限"

    # 其余异常统一给通用提示，避免暴露 Python 报错堆栈
    return "处理失败，请查看控制台日志"


# ============================================================
# 占位符解析
# ============================================================
def extract_placeholders(text: str) -> list:
    """
    解析文本中的全部占位符名称（去重、保序、清洗首尾空白）。

    兼容：
    - {{xxx}}
    - {{{{xxx}}}}（多层嵌套大括号）
    提取出的名称即为最内层的 xxx。
    """
    names = [m.strip() for m in PLACEHOLDER_RE.findall(text) if m.strip()]
    # dict.fromkeys 保序去重，避免同一占位符重复请求 LLM
    return list(dict.fromkeys(names))


def _replace_placeholders(text: str, fill_map: dict) -> str:
    """
    将文本中全部占位符替换为填充内容。

    fill_map: {占位符名称: 填充内容}
    未在 fill_map 中的占位符保留原文（异常兜底，不破坏模板）。
    """

    def _repl(m):
        name = m.group(1).strip()
        return fill_map.get(name, m.group(0))

    return PLACEHOLDER_RE.sub(_repl, text)


def _collect_pending_keywords(extra_requirements: str) -> list:
    """
    从额外自定义要求中提取「待补充」标记项的名称关键词。

    例如「领导职务（待补充）」→ 提取 [领导职务]。
    """
    if not extra_requirements:
        return []
    return [kw.strip() for kw in PENDING_RE.findall(extra_requirements) if kw.strip()]


# ============================================================
# 填充内容生成（RAG + LLM）
# ============================================================
def _generate_content(
    placeholder: str,
    store,
    account,
    system_prompt: str,
    temperature: float,
    pending_keywords: list,
) -> tuple:
    """
    为单个占位符生成填充内容。

    优先级：
    1. 占位符名命中用户「待补充」标记 → 直接返回【待补充】（不调 LLM）
    2. 有有效账户 → LLM 生成（RAG 片段作为参考资料；无片段时交由 LLM 处理）
    3. 无有效账户 → 退化为检索片段第一条，无片段则返回无资料标记

    异常（阶段4）：
    已配置有效账户时，LLM 调用产生的网络/鉴权/限流/服务端异常
    以 LLMRequestError 向上抛出（message 为友好中文），不静默吞掉。

    返回:
        (填充内容, 是否空缺)
    """
    # 1) 待补充标记优先
    if any(kw in placeholder for kw in pending_keywords):
        placeholder_content = "【待补充】"
        return placeholder_content, True

    # 2) RAG 检索参考片段（按 main > spec > secondary 优先级）
    # top_k 使用 vector_store 模块顶层常量 DEFAULT_TOP_K（加固点 3.1），
    # 便于集中调参，不在函数内写死。
    contexts = [doc for doc, _meta, _dist in store.query(placeholder, top_k=DEFAULT_TOP_K)]

    # 3) LLM 生成
    if account is not None:
        user_prompt = llm_client.build_user_prompt(placeholder, contexts)
        # 异常分类（LLMRequestError）与未知异常统一向上抛出：
        # 由上层调用方打印完整堆栈，并以友好中文提示弹窗，不静默吞掉
        content = llm_client.chat_complete(
            account, system_prompt, user_prompt, temperature
        )
        if content:
            return content, ("【待补充】" in content or NO_DATA_MARK in content)

    # 4) 退化分支（仅未配置有效 LLM 账户时）：直接使用检索片段
    if contexts:
        return contexts[0], False
    return NO_DATA_MARK, True


# ============================================================
# docx 填充（保留样式）
# ============================================================
def _fill_docx_paragraph(para, fill_map: dict):
    """
    填充 docx 段落内的占位符，尽可能保留原 run 样式。

    策略：
    - 若某个 run 内完整包含占位符 → 直接替换该 run 文本，该 run 的字体/字号/颜色不变
    - 若占位符跨多个 run 分裂 → 将整段替换后的文本写入第一个 run，
      其余 run 清空（样式以第一个 run 为准；段落缩进属 paragraph_format，天然保留）
    """
    if "{{" not in para.text:
        return

    # 情况1：优先逐 run 处理完整占位符
    handled = False
    for run in para.runs:
        if PLACEHOLDER_RE.search(run.text):
            run.text = PLACEHOLDER_RE.sub(
                lambda m: fill_map.get(m.group(1).strip(), m.group(0)), run.text
            )
            handled = True

    # 情况2：跨 run 占位符，整段替换到第一个 run
    if not handled and para.runs:
        new_text = _replace_placeholders(para.text, fill_map)
        para.runs[0].text = new_text
        for r in para.runs[1:]:
            r.text = ""


def _fill_docx(doc, fill_map: dict):
    """
    填充完整 docx 文档：正文段落 + 表格单元格文本。

    不处理：文本框、页眉页脚（需求明确不处理）。
    表格只改单元格文本，不增删行列，不改表格样式。
    """
    # 正文段落
    for para in doc.paragraphs:
        _fill_docx_paragraph(para, fill_map)

    # 表格单元格（遍历所有表格）
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    _fill_docx_paragraph(para, fill_map)


def _append_pending_section_docx(doc, pending_items: list):
    """
    在 docx 文档末尾追加【空缺内容汇总】板块。
    标题加粗，每项一行普通段落（沿用默认正文样式）。
    """
    if not pending_items:
        return
    doc.add_paragraph()  # 空行分隔
    title = doc.add_paragraph()
    title.add_run(PENDING_SECTION_TITLE).bold = True
    for i, item in enumerate(pending_items, 1):
        doc.add_paragraph(f"{i}. {item}")


# ============================================================
# 文本填充（pdf / txt / md）
# ============================================================
def _fill_text(template_path: str, fill_map: dict, output_path: str):
    """
    先提取模板纯文本，替换占位符后写为 txt 文件（UTF-8）。

    不还原原始排版格式，仅输出填充后的文本。
    """
    from doc_parser import extract_text

    text = extract_text(template_path)
    filled = _replace_placeholders(text, fill_map)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(filled)
    logger.info("文本类模板填充完成：%s", output_path)


def _append_pending_section_text(text: str, pending_items: list) -> str:
    """在纯文本末尾追加【空缺内容汇总】板块。"""
    if not pending_items:
        return text
    lines = [text, "", PENDING_SECTION_TITLE]
    lines.extend(f"{i}. {item}" for i, item in enumerate(pending_items, 1))
    return "\n".join(lines)


# ============================================================
# 主入口
# ============================================================
def run_fill(
    template_path: str,
    store,
    account,
    output_dir: str,
    temperature: float,
    extra_requirements: str,
    config_path: str,
) -> tuple:
    """
    执行模板填充主流程，返回 (导出文件路径, 改动记录 fill_log)。

    参数:
        template_path:      模板文件路径（docx / pdf / txt / md）
        store:              已构建好的内存向量库（含 main/spec/secondary 资料）
        account:            有效 LLM 账户配置（无有效配置传 None，退化用检索片段）
        output_dir:         导出目录（程序根目录）
        temperature:        采样温度，用于注入 LLM 约束提示
        extra_requirements: 额外自定义要求（全局最高优先级，末尾拼接）
        config_path:        llm_config.json 路径（暂保留，供后续阶段使用）

    返回:
        (output_path, fill_log)
        fill_log: 每项为 {"type":"mod", "old":"{{占位符}}", "new":填充内容,
                  "label":"填充占位符「xxx」"}，供页面改动展示框渲染。

    异常（阶段4）:
        BizError:           模板无占位符等业务校验失败（message 为友好中文）
        LLMRequestError:    已配置账户的 LLM 调用失败分类（message 为友好中文）
        OSError:            文件读取/导出失败（文件占用/磁盘满/权限）
        完整堆栈由上层 logger.exception 打印到控制台，UI 仅展示友好中文提示。
    """
    fill_log = []  # 改动记录：每个占位符填充一条修改项
    ext = os.path.splitext(template_path)[1].lower()

    # ---------- 1. 提取模板全文并解析占位符 ----------
    from doc_parser import extract_text

    template_text = extract_text(template_path)
    placeholders = extract_placeholders(template_text)
    # 阶段4：模板未检测到任何占位符 → 立即终止生成流程
    if not placeholders:
        raise BizError("模板文档未检测到{{xxx}}占位符，请检查模板")
    logger.info("模板解析完成：占位符 %d 个：%s", len(placeholders), placeholders)

    # ---------- 2. 系统提示词（含 temperature 约束 + 额外要求最高优先级） ----------
    system_prompt = llm_client.build_system_prompt(
        account, temperature, extra_requirements
    )

    # 待补充标记关键词（用户额外要求中写明「xxx（待补充）」）
    pending_keywords = _collect_pending_keywords(extra_requirements)

    # ---------- 3. 循环每个占位符：RAG 检索 → LLM 填充 ----------
    fill_map = {}        # {占位符: 填充内容}
    pending_items = []   # 空缺占位项（待补充 / 无资料）
    for placeholder in placeholders:
        content, is_pending = _generate_content(
            placeholder, store, account, system_prompt, temperature, pending_keywords
        )
        fill_map[placeholder] = content
        if is_pending:
            pending_items.append(f"{placeholder}：{content}")
        logger.info("占位符「%s」填充完成%s", placeholder, "（空缺）" if is_pending else "")

    # 填充记录：每个占位符由 {{xxx}} 被替换为填充内容 → 记一条修改项
    for placeholder in placeholders:
        content = fill_map.get(placeholder, "")
        fill_log.append(
            {
                "type": "mod",
                "old": "{{" + placeholder + "}}",
                "new": content,
                "label": f"填充占位符「{placeholder}」",
            }
        )

    # ---------- 4. 按模板类型填充并导出 ----------
    date_str = datetime.now().strftime("%Y%m%d")  # 执行当天日期
    base_name = f"充电规划填充结果_{date_str}"

    # 防覆盖：同名文件已存在时自动追加序号 _1/_2/...，避免覆盖上一版成果
    def _unique_path(directory: str, name: str, suffix: str) -> str:
        candidate = os.path.join(directory, name + suffix)
        if not os.path.exists(candidate):
            return candidate
        i = 1
        while True:
            candidate = os.path.join(directory, f"{name}_{i}{suffix}")
            if not os.path.exists(candidate):
                return candidate
            i += 1

    if ext == ".docx":
        from docx import Document
        from docx.shared import Pt, RGBColor

        doc = Document(template_path)
        _fill_docx(doc, fill_map)
        # 文档末尾附加空缺汇总板块（仅当存在空缺项）
        _append_pending_section_docx(doc, pending_items)
        # 末尾附加 AI 生成声明（合规提示，灰色小字呈现）
        disclaimer_para = doc.add_paragraph()
        disclaimer_run = disclaimer_para.add_run(AI_DISCLAIMER)
        disclaimer_run.font.size = Pt(9)
        disclaimer_run.font.color.rgb = RGBColor(0x99, 0x99, 0x99)
        output_path = _unique_path(output_dir, base_name, ".docx")
        doc.save(output_path)
        logger.info("docx 模板填充完成（保留段落样式，已防覆盖）：%s", output_path)
    else:
        # pdf / txt / md 统一走文本填充，导出为 .txt
        output_path = _unique_path(output_dir, base_name, ".txt")
        _fill_text(template_path, fill_map, output_path)
        with open(output_path, "r", encoding="utf-8") as f:
            full = f.read()
        if pending_items:
            full = _append_pending_section_text(full, pending_items)
            logger.info("已在文本末尾追加【空缺内容汇总】板块")
        # 末尾附加 AI 生成声明（合规提示，仅供辅助参考）
        full += AI_DISCLAIMER
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(full)
        logger.info("已追加 AI 生成声明标注")

    return output_path, fill_log