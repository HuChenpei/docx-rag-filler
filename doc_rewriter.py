# -*- coding: utf-8 -*-
"""
文档自由改写模块（方案B）

在已有完整文档（不需要 {{占位符}}）的基础上，用户用自然语言直接下指令：
- "在编制意义那段'……难以满足需求'后面补充一段发展问题分析"
- "把第三条措施改得更具体，参考主要资源"

改写范围：
- 正文顶层段落（有文字）
- 【单格大框表格】（1行1列，模板预留的正文填写区）内的段落
- 【多行多列数据表】（人员信息 / 成员 / 经费预算等）保持原样：结构、表格、数据一律不动

流程：
1. 读取待改写文档的【正文段落】（顶层 + 单格大框内），按顺序组织
2. 可选：把主要资源作为参考上下文
3. 构造系统提示词：要求按输入行数与段落输出【完整新版正文】，未修改段落原样保留
4. 调用 LLM 返回新版正文
5. 用“段落文本匹配”把 LLM 输出回填到原段落（保留 run 字体/字号/颜色），
   新增段落追加到末尾并复制相邻段落样式；导出防覆盖命名
"""

import logging
import os
from datetime import datetime

import llm_client
from vector_store import MemoryVectorStore

logger = logging.getLogger("gongwen_tool.doc_rewriter")

AI_DISCLAIMER = "\n\n【声明】本内容由 AI 生成，仅供辅助参考，请谨慎核对后使用。"


def build_rewrite_system_prompt(has_reference: bool) -> str:
    """
    构造「文档自由改写」系统提示词。
    """
    ref_tip = (
        "提供【参考资料】时：你的改写来源应优先参考参考资料中的相关内容；"
        "参考资料中找不到对应信息时，基于常识合理补充，不编造政策条文与具体数据。\n"
    ) if has_reference else "本次不附带参考资料，请基于文档自身内容与你的知识进行改写。\n"
    return (
        "你是一名专业的文档写作与改写助手。用户会提供【待改写文档正文】和【改写指令】。\n"
        "要求：\n"
        "1. 输出必须是与输入【段落数完全一致】的【完整新版正文】，一行对应一段，"
        "每行就是该段的完整文本，段与段之间用换行分隔；\n"
        "2. 未涉及的段落原样保留原文，只改指令要求的位置（如需在某句话后补充，"
        "就把补充内容接在该段文本末尾合并为一段）；\n"
        "3. 保留原文的文档结构、标题层级、专业表达与总体文风；\n"
        "4. 不要输出任何解释、不要重复指令、不要输出多余的前言后语；\n"
        "5. 不要输出文档中的【表格】内容、不要输出空行（表格保持原样，不改写、不删除、不重排）。\n"
        f"{ref_tip}"
    )


def build_rewrite_user_prompt(doc_text: str, instruction: str, ref_context: str = "") -> str:
    """
    构造改写用户提示词。
    """
    ref_block = f"\n【参考资料（相关片段，仅作改写依据，不要输出）】\n{ref_context}\n" if ref_context else ""
    return (
        "【待改写文档正文】\n"
        f"{doc_text}\n"
        f"{ref_block}"
        "\n【改写指令】\n"
        f"{instruction}"
    )


def _unique_path(directory: str, name: str, suffix: str) -> str:
    """防覆盖：同名文件自动追加 _1/_2… 序号。"""
    candidate = os.path.join(directory, name + suffix)
    if not os.path.exists(candidate):
        return candidate
    i = 1
    while True:
        candidate = os.path.join(directory, f"{name}_{i}{suffix}")
        if not os.path.exists(candidate):
            return candidate
        i += 1


def _is_single_cell_box(tbl) -> bool:
    """判断表格是否为单格大框（1 行 1 列），即模板预留的正文填写区。"""
    try:
        rows = tbl.rows
        if len(rows) != 1:
            return False
        # 去重列数（合并单元格会让 columns 重复计数）
        seen = set()
        for c in rows[0].cells:
            seen.add(id(c._tc))
        return len(seen) == 1
    except Exception:
        return False


def _collect_body_paragraphs(doc, min_cell_text: int = 10):
    """
    收集可改写的正文段落（按 body 顺序，保留文档内先后关系）。

    收集范围：
    - 顶层正文段落（w:p，有文字）
    - 单格大框表格（1x1，模板预留的正文填写区）内所有有文字段落
    - 多行多列表格中【文本较长的单元格】内的段落（如"编制意义 / 编制计划"
      等正文填写区往往以 表单+大文本框 方式排版，单元格内是整段正文，
      必须纳入改写范围，否则 LLM 看不到原有内容）

    不收集（保持原样）：
    - 表格中的短数据项单元格（负责人 / 成员 / 预算等，单元格文本 < min_cell_text）

    返回: list[Paragraph]
    """
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    result = []

    def _add_para(p):
        if p.text and p.text.strip():
            result.append(p)

    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            _add_para(Paragraph(child, doc))
        elif child.tag == qn("w:tbl"):
            t = Table(child, doc)
            if _is_single_cell_box(t):
                for p in t.rows[0].cells[0].paragraphs:
                    _add_para(p)
                continue
            seen_cells = set()
            for row in t.rows:
                for c in row.cells:
                    # 合并单元格去重（同一 _tc 只处理一次）
                    if id(c._tc) in seen_cells:
                        continue
                    seen_cells.add(id(c._tc))
                    cell_text = c.text.strip()
                    # 仅当单元格文本足够长才视为正文填写区，避免把
                    # 负责人 / 成员 / 预算等短数据项当正文收集
                    if len(cell_text) < min_cell_text:
                        continue
                    for p in c.paragraphs:
                        _add_para(p)
    return result


def _is_data_table(tbl) -> bool:
    """数据表（多行多列的结构化表：人员/成员/预算）→ True，保持原样。"""
    return not _is_single_cell_box(tbl)


def _extract_data_table_text(doc) -> str:
    """
    提取【多行多列数据表】内容为参考文本（仅作 LLM 改写依据，不参与覆盖）。

    单格大框（1x1）内的正文已作为正文段落参与改写，这里排除。
    """
    from docx.oxml.ns import qn
    from docx.table import Table

    parts = []
    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:tbl"):
            t = Table(child, doc)
            if _is_single_cell_box(t):
                continue
            for row in t.rows:
                cells = []
                seen = []
                for c in row.cells:
                    if id(c._tc) in seen:
                        continue
                    seen.append(id(c._tc))
                    cells.append(c.text.strip())
                line = " | ".join(cells)
                if line.strip("| "):
                    parts.append(line)
    return "\n".join(parts)


def _assign_text_to_runs(para, new_text: str):
    """
    把段落新文本写入原 run，尽可能保留每段内的字体 / 字号 / 颜色分布。

    策略：
    - 段落多 run 且均有原文本：按原 run 文字长度比例分配新文本，样式分布不被打乱
    - 段落单 run（或仅首个 run 有文字）：新文本全部写入首个 run，其余 run 清空
    """
    runs = para.runs
    if not runs:
        para.add_run(new_text)
        return

    meaningful = [r for r in runs if r.text and r.text.strip()]
    if len(meaningful) <= 1:
        # 简化情形：首 run 承载全部新文本，保留其样式；其余 run 清空
        para.runs[0].text = new_text
        for r in para.runs[1:]:
            r.text = ""
        return

    total_old = sum(len(r.text) for r in runs)
    if total_old <= 0:
        runs[0].text = new_text
        for r in runs[1:]:
            r.text = ""
        return

    new_len = len(new_text)
    cursor = 0
    for idx, run in enumerate(runs):
        if idx == len(runs) - 1:
            run.text = new_text[cursor:]
            continue
        old_len = len(run.text)
        cut = round(new_len * old_len / total_old)
        run.text = new_text[cursor:cursor + cut]
        cursor += cut


def _replace_paragraph_text(para, new_text: str):
    """替换段落文本并保留样式（含 run 级样式分布）。"""
    if new_text is None:
        return
    _assign_text_to_runs(para, new_text)


def _match_paragraph(para, new_lines: list):
    """
    用原文段落文本与 LLM 输出行做匹配，找到对应行号。

    策略（保守匹配，避免误替换）：
    - 完全相等（去除首尾空白）优先
    - 其次：LLM 行与原文长度相近且恰好包含原文（允许 LLM 对单段局部润色，
      但禁止把长句误匹配到短标题段）
      判定：LLM 行长度 <= 原文长度 × 1.8 + 20，防止跨段拼接

    返回: 匹配到的行下标；找不到返回 -1
    """
    old = para.text.strip()
    if not old:
        return -1
    # 1) 完全相等优先
    for i, ln in enumerate(new_lines):
        if ln.strip() == old:
            return i
    # 2) 保守包含匹配：仅当 LLM 行长度与原文接近时才允许
    old_len = len(old)
    for i, ln in enumerate(new_lines):
        s = ln.strip()
        if not s:
            continue
        # 长度阈值：LLM 行不能比原文长太多（防表格长句误匹配标题短段）
        if len(s) > old_len * 1.8 + 20:
            continue
        if s == old or s.startswith(old) or old.startswith(s):
            if len(s) >= 4 or old_len >= 4:
                return i
    return -1


def _contains_table_fragment(line: str, table_text: str) -> bool:
    """
    判断 LLM 某行是否包含数据表内容片段（如“开支科目 | 金 额 | 备注”“调研差旅费”等）。

    只要该行与数据表参考文本有较长的公共子串/关键词重合，就认为它引用了数据表内容，
    不应作为正文段落输出，避免数据表内容混入正文。
    """
    if not table_text or not line:
        return False
    for tline in table_text.splitlines():
        tline = (tline or "").strip()
        if not tline:
            continue
        cell0 = tline.split("|")[0].strip()
        if len(cell0) >= 4 and cell0 in line:
            return True
        if len(tline) >= 8 and tline in line:
            return True
    return False


def _export_docx_preserve_style(
    template_path: str,
    new_text: str,
    output_path: str,
    data_table_text: str = "",
):
    """
    以原 docx 为底稿导出改写结果，最大限度保留原文档格式与已填内容。

    关键点：
    - 用 Document(template_path) 打开原文档 → 页面设置 / 页眉页脚 / 样式表天然保留
    - 【多行多列数据表 / 空段 / 标题结构完全不动】；只对【有文字的正文段落
      （顶层 + 单格大框内）】做文本替换
    - 用“段落文本匹配”定位，避免 LLM 行数与原文段落数不一致导致的错位
    - 未匹配上的 LLM 新增行 → 追加到文档末尾，复制相邻段落格式与样式；
      包含数据表内容片段的新增行会被过滤丢弃
    """
    from docx import Document

    doc = Document(template_path)
    paras = _collect_body_paragraphs(doc)
    new_lines = [ln.rstrip() for ln in new_text.splitlines()]

    used = set()

    # 1) 先按原文段落顺序逐一用匹配定位替换（保证未修改段落也能安静落在自己位置）
    for para in paras:
        idx = _match_paragraph(para, new_lines)
        if idx is not None and idx >= 0 and idx not in used:
            used.add(idx)
            _replace_paragraph_text(para, new_lines[idx].strip())

    # 2) LLM 输出中未被匹配到的新增行 → 追加到文档末尾（复制前一段样式）
    last_para = paras[-1] if paras else None
    for idx, ln in enumerate(new_lines):
        if idx in used or not (ln and ln.strip()):
            continue
        if any(ln.strip() in (p.text or "").strip() for p in paras):
            continue
        if _contains_table_fragment(ln, data_table_text):
            logger.info("丢弃包含数据表内容的新增行（避免数据表内容混入正文）：%s", ln.strip()[:40])
            continue
        p = doc.add_paragraph()
        if last_para is not None:
            pf_src = last_para.paragraph_format
            pf_dst = p.paragraph_format
            for attr in (
                "alignment",
                "first_line_indent",
                "left_indent",
                "space_before",
                "space_after",
                "line_spacing",
            ):
                try:
                    setattr(pf_dst, attr, getattr(pf_src, attr))
                except Exception:
                    pass
            if last_para.runs:
                src_run = last_para.runs[0]
                run = p.add_run(ln.strip())
                run.bold = src_run.bold
                run.italic = src_run.italic
                run.underline = src_run.underline
                run.font.size = src_run.font.size
                try:
                    run.font.name = src_run.font.name
                except Exception:
                    pass
                try:
                    run.font.color.rgb = src_run.font.color.rgb
                except Exception:
                    pass
            else:
                p.add_run(ln.strip())
        else:
            p.add_run(ln.strip())

    doc.save(output_path)


def rewrite_document(
    file_path: str,
    instruction: str,
    account: dict,
    temperature: float,
    output_dir: str,
    reference_paths: list | None = None,
    store=None,
) -> tuple:
    """
    执行文档自由改写，返回新文档的完整路径与改动记录。

    参数:
        file_path:        待改写文档路径（docx/pdf/txt/md 等）
        instruction:      用户的自然语言改写指令
        account:          有效 LLM 账户（必须非 None）
        temperature:      采样温度
        output_dir:       输出目录
        reference_paths:  参考资料列表（可选，用于补充改写依据）
        store:            可选，外层已构建的内存向量库（含参考资料）；
                          传入后直接复用检索，避免重复创建 Chroma collection
                          导致 "Collection [task_docs] already exists" 冲突。

    返回:
        (改写后导出文件的完整路径, 改动记录 changes)
        changes 为逐行 diff 结构化列表（新增/删除/修改），供页面改动展示框渲染。

    异常:
        ValueError: 账户缺失 / 文档无内容 / 指令为空
    """
    if account is None:
        raise ValueError("自由改写功能需要配置有效的模型账户（API 密钥），请先在【模型账户设置】中填写并保存。")

    instruction = (instruction or "").strip()
    if not instruction:
        raise ValueError("请填写改写指令，例如：在编制意义段'……绿色出行需求'后面补充一段发展问题分析。")

    # 1) 读取待改写文档：正文段落（顶层 + 单格大框内）+ 数据表参考文本
    ext = os.path.splitext(file_path)[1].lower()
    doc_text = ""
    data_table_text = ""
    if ext == ".docx":
        from docx import Document

        doc = Document(file_path)
        paras = _collect_body_paragraphs(doc)
        doc_text = "\n".join(p.text.strip() for p in paras if p.text.strip())
        data_table_text = _extract_data_table_text(doc)
    else:
        from doc_parser import extract_text

        doc_text = extract_text(file_path) or ""

    if not doc_text or not doc_text.strip():
        raise ValueError("待改写文档读取后没有有效文本，请检查文件内容。")
    logger.info("读取待改写文档正文段落：%s（%d 字符）", os.path.basename(file_path), len(doc_text))
    # 防止提示词过大：截断超长文档
    if len(doc_text) > 30000:
        doc_text = doc_text[:30000]
        logger.warning("待改写文档超过 30000 字符，已截断前 30000 字符处理")

    # 2) 组装参考上下文：数据表内容（仅作提示告知，不参与改写）+ 用户上传的主要资源
    ref_context = ""
    ref_chunks = []
    if data_table_text and data_table_text.strip():
        ref_chunks.append(f"【文档中的数据表内容（保持原样，不要输出的内容）】\n{data_table_text[:3000]}")
    reference_paths = reference_paths or []
    if reference_paths:
        try:
            if store is not None:
                # 复用外层已构建的向量库（包含用户上传的参考资料）：
                # 直接按改写指令检索，避免重复创建 Chroma collection 冲突
                hits = store.query(instruction, top_k=8)
                if hits:
                    ref_chunks.append(
                        "\n".join(
                            (doc or "").strip() for doc, _, _ in hits if doc and doc.strip()
                        )
                    )
                    logger.info("复用外层向量库检索到相关片段 %d 条，已加入参考上下文", len(hits))
            else:
                with MemoryVectorStore() as inner_store:
                    total = 0
                    for ref in reference_paths:
                        total += inner_store.add_file(ref, source="main")
                    logger.info("参考资料已入库，共 %d 个切片", total)
                    if total > 0:
                        hits = inner_store.query(instruction, top_k=8)
                        if hits:
                            ref_chunks.append(
                                "\n".join(
                                    (doc or "").strip() for doc, _, _ in hits if doc and doc.strip()
                                )
                            )
                            logger.info("检索到相关片段 %d 条，已加入参考上下文", len(hits))
        except Exception as e:
            logger.warning("参考资料构建上下文失败（忽略）：%s", e)
    ref_context = "\n".join(ch for ch in ref_chunks if ch)

    # 3) 调用 LLM 改写（只要求输出正文段落文本）
    system_prompt = build_rewrite_system_prompt(has_reference=bool(ref_context))
    user_prompt = build_rewrite_user_prompt(doc_text, instruction, ref_context)
    logger.info("调用 LLM 改写：model=%s", account.get("model_name"))
    new_content = llm_client.chat_complete(account, system_prompt, user_prompt, temperature)
    if not new_content or not new_content.strip():
        raise ValueError("大模型未返回有效内容，本轮改写失败，请重试。")

    # 4) 确保 AI 声明标注存在
    if "本内容由 AI 生成" not in new_content:
        new_content = new_content.rstrip() + "\n" + AI_DISCLAIMER.strip() + "\n"

    # 5) 导出
    date_str = datetime.now().strftime("%Y%m%d")
    if ext == ".docx":
        base_name = f"文档改写结果_{date_str}"
        output_path = _unique_path(output_dir, base_name, ".docx")
        _export_docx_preserve_style(file_path, new_content, output_path, data_table_text)
    else:
        base_name = f"文档改写结果_{date_str}"
        output_path = _unique_path(output_dir, base_name, ".txt")
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(new_content)

    # 6) 计算改动记录（原正文 → 新正文，过滤 AI 声明行，供页面展示框使用）
    from utils import compute_changes

    clean_new = new_content.replace(AI_DISCLAIMER.strip(), "").replace(AI_DISCLAIMER, "")
    changes = compute_changes(doc_text, clean_new)

    logger.info("自由改写完成，已导出：%s", output_path)
    return output_path, changes
