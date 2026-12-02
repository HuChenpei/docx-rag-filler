# -*- coding: utf-8 -*-
"""
工具函数模块（附加优化 + 附加加固阶段）

从 main.py 中抽出的通用工具，减少主入口臃肿：
- 路径工具：get_base_dir / get_config_path（区分源码与 exe 打包环境）
- 文件对象工具：_get_filename / _get_file_path（兼容 Gradio 不同版本返回值）
- 日志工具：setup_logging（控制台 + 本地 log.txt 文件双输出）
- 系统工具：_show_message_box（tkinter 弹窗）/ check_write_permission（写入权限自检）
- UI 工具：build_result_html（统一成功 / 错误 / 信息提示样式）
- 日志脱敏（加固点 4.1）：_MaskingFilter 挂在文件 handler 上，
  所有写入 log.txt 的日志（含异常堆栈）都会过滤 api_key / 密钥等敏感信息，
  严禁把密钥落盘。

注意：本模块不修改任何业务逻辑，仅做整理抽取与安全加固。
"""

import difflib
import logging
import os
import re
import sys
from logging.handlers import RotatingFileHandler

# ============================================================
# 日志脱敏（加固点 4.1：密钥 / api_key 严禁写入日志）
# ============================================================
# 常见密钥字段名（按小写匹配，用于识别日志中的键值对，如 api_key="sk-xxx"）
SENSITIVE_FIELD_NAMES = (
    "api_key", "apikey", "api-key", "secret", "secret_key", "secret-key",
    "token", "access_token", "auth", "authorization", "password", "passwd",
)

# 常见的密钥前缀特征（用于脱敏裸密钥值，如 "sk-abc123" / "tok_abcdef"）
# 只匹配 sk- / tok_ 开头的长串，避免误伤路径 / UUID 等正常长串日志
API_KEY_PREFIX_PATTERN = re.compile(r"\b(?:sk-|tok_)[A-Za-z0-9_-]{6,}\b")

# 键值对脱敏：匹配 敏感字段名 + 可选引号/空格 + 赋值号 + 可选 Bearer 前缀 + 值
#（JSON / 普通日志均可命中）
# 例如：api_key: "sk-xxx" / api_key="sk-xxx"
#       "Authorization": "Bearer tok_xxx" / Authorization: Bearer tok_xxx
# 兼容 Bearer 前缀：避免把 "Bearer" 当值替换而让真正的 token 泄漏
_KEY_VALUE_PATTERN = re.compile(
    r"('{0}|\"{0}|\b{0}\b)\s*['\"]?\s*[:=]\s*['\"]?(?:Bearer\s+)?([^'\",\s}}]+)".format(
        "|".join(re.escape(k) for k in SENSITIVE_FIELD_NAMES)
    ),
    re.IGNORECASE,
)

# 脱敏替换值
MASK = "******"


def mask_sensitive_text(text: str) -> str:
    """
    对日志文本进行敏感信息脱敏（加固点 4.1）。

    处理两种形式：
    1. 键值对形式：api_key="sk-xxx" / "secret": "abc" / Authorization: Bearer xxx
       → 值替换为 ******
    2. 裸密钥值形式：sk- 开头长串 / 超长无空格字符串
       → 替换为 ******

    参数:
        text: 原始日志文本

    返回:
        脱敏后的日志文本（不修改原始字符串）
    """
    if not text:
        return text

    # 1) 键值对脱敏
    text = _KEY_VALUE_PATTERN.sub(lambda m: f"{m.group(1)}: {MASK}", text)

    # 2) 裸密钥值脱敏（针对值中没有字段名的场景，如单独打印的 sk-xxx）
    text = API_KEY_PREFIX_PATTERN.sub(MASK, text)

    return text


class _MaskingFilter(logging.Filter):
    """
    日志过滤器（仅用于文件 handler，保证写盘日志不含密钥）。

    挂在文件 RotatingFileHandler 上，所有进入 log.txt 的日志
    都在写盘前经过 mask_sensitive_text 脱敏。
    """

    def filter(self, record: logging.LogRecord) -> bool:
        # 只处理字符串类型的消息（异常堆栈会格式化进 exc_text，单独处理）
        if isinstance(record.msg, str):
            record.msg = mask_sensitive_text(record.msg)
        # 参数中可能携带敏感信息（formatter 拼接前脱敏）
        if record.args:
            try:
                record.args = tuple(
                    mask_sensitive_text(str(a)) if isinstance(a, str) else a
                    for a in record.args
                )
            except TypeError:
                pass
        # 异常堆栈文本：完整堆栈中若不慎输出密钥，同样脱敏
        if record.exc_text:
            record.exc_text = mask_sensitive_text(record.exc_text)
        return True

# ============================================================
# 路径工具
# ============================================================
def get_base_dir() -> str:
    """
    获取程序运行目录（关键打包路径逻辑）。

    区分两种运行环境：
    1. 源码运行（python main.py）：
       返回 main.py 所在目录，llm_config.json / log.txt / 生成结果都写在此处。
    2. exe 打包运行（PyInstaller --onefile）：
       返回 exe 所在目录（sys.frozen 为 True，sys.executable 指向 exe 本体）。
       保证 llm_config.json / log.txt / 生成结果文件与 exe 同级，方便用户查找。

    注意：PyInstaller 解压的临时目录在 sys._MEIPASS（向量模型资源内嵌时读取），
    与“程序工作目录”是两回事——前者只读模型资源，后者才是写入目录。
    """
    if getattr(sys, "frozen", False):
        # 已打包为 exe：所有用户数据文件（配置/日志/结果）放在 exe 同级目录
        return os.path.dirname(sys.executable)
    # 开发阶段：所有用户数据文件放在 main.py 同级目录
    return os.path.dirname(os.path.abspath(__file__))


def get_config_path() -> str:
    """返回 llm_config.json 的完整路径（位于程序运行目录）。"""
    return os.path.join(get_base_dir(), "llm_config.json")


def get_log_path() -> str:
    """返回 log.txt 日志文件完整路径（位于程序运行目录）。"""
    return os.path.join(get_base_dir(), "log.txt")


# ============================================================
# 文件对象工具（Gradio 上传组件返回值兼容）
# ============================================================
def _to_file_list(file_obj):
    """
    将 Gradio 文件上传组件返回值统一为文件路径列表。

    - None → []
    - 单个文件对象 / 字符串路径 → [路径]
    - 列表（file_count="multiple" 返回值）→ [路径, ...]
    """
    if file_obj is None:
        return []
    # 已是列表：逐个提取
    if isinstance(file_obj, (list, tuple)):
        return [_get_file_path(item) for item in file_obj]
    return [_get_file_path(file_obj)]


def _get_filename(file_obj) -> str:
    """
    从文件上传组件返回值中提取文件名，用于日志打印。

    Gradio 不同版本返回值可能是临时文件对象（有 .name 属性）
    或字符串路径，这里做兼容处理。
    """
    if file_obj is None:
        return "（未上传）"
    name = getattr(file_obj, "name", None)
    if name:
        return os.path.basename(str(name))
    return os.path.basename(str(file_obj))


def _get_file_path(file_obj) -> str | None:
    """
    从 Gradio 文件上传组件返回值中提取本地文件路径。

    返回 None 表示未上传文件。
    """
    if file_obj is None:
        return None
    name = getattr(file_obj, "name", None)
    return str(name) if name else str(file_obj)


# ============================================================
# 日志工具（控制台 + log.txt 文件）
# ============================================================
def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """
    初始化日志：控制台输出 + 写入本地 log.txt 文件。

    - 控制台：便于源码运行时直接观察流程
    - log.txt：程序同级目录（源码在 main.py 旁，exe 在 exe 旁），
      记录关键操作 / 异常堆栈，便于 exe（无控制台窗口）环境下排查问题。
    - 使用 RotatingFileHandler：单个日志文件最大 1MB，保留 3 个备份，
      避免长期使用 log.txt 无限膨胀。

    返回 "gongwen_tool" 命名空间的 logger。
    """
    log_path = get_log_path()
    try:
        # 文件日志：UTF-8 编码（Windows 下避免 GBK 中文乱码），追加写入
        file_handler = RotatingFileHandler(
            log_path,
            maxBytes=1024 * 1024,  # 1MB
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        # 【加固点 4.1】文件 handler 挂载敏感信息脱敏过滤器：
        # 所有写入 log.txt 的日志（含异常堆栈）都会过滤 api_key / 密钥等敏感内容，
        # 严禁把密钥落盘。
        file_handler.addFilter(_MaskingFilter())
        # 挂到 root logger，保证本项目所有 logger（gongwen_tool.*）都写文件
        root = logging.getLogger()
        root.addHandler(file_handler)
        logging.getLogger("gongwen_tool").info("日志已写入文件：%s", log_path)
    except Exception as e:
        # 日志文件写入失败（如目录无权限）不影响程序主体运行
        logging.getLogger("gongwen_tool").warning("log.txt 初始化失败：%s", e)

    return logging.getLogger("gongwen_tool")


# ============================================================
# 系统工具（弹窗 / 权限自检）
# ============================================================
def _show_message_box(message: str):
    """
    弹出系统消息框（exe 打包环境必备）。

    源码运行环境：控制台可能不可见，使用 tkinter 弹出窗口提示。
    exe 打包（--noconsole）环境：必须使用 tkinter 弹窗，否则用户看不到任何提示。
    若 tkinter 不可用（极少数精简环境），退化为打印日志。
    """
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()  # 隐藏主窗口，仅保留弹窗
        messagebox.showerror("文档模板填充工具", message)
        root.destroy()
    except Exception:
        logging.getLogger("gongwen_tool").error("弹出提示失败（tkinter 不可用）：%s", message)


def check_write_permission() -> bool:
    """
    检测程序运行目录是否可写（exe 环境权限自检）。

    llm_config.json / log.txt 与生成结果文件都会写到 get_base_dir()，
    若该目录无写入权限，后续必然失败，故启动时提前检测。

    检测方式：在目标目录创建并删除一个临时文件。
    """
    base_dir = get_base_dir()
    logger = logging.getLogger("gongwen_tool")
    try:
        probe = os.path.join(base_dir, f".write_test_{os.getpid()}.tmp")
        with open(probe, "w", encoding="utf-8") as f:
            f.write("ok")
        os.remove(probe)
        logger.info("程序运行目录写入权限正常：%s", base_dir)
        return True
    except Exception as e:
        logger.error("程序运行目录无写入权限：%s（%s）", base_dir, e)
        return False


# ============================================================
# UI 工具（统一提示样式）
# ============================================================
def build_result_html(message: str, kind: str = "success") -> str:
    """
    生成统一样式的提示卡片 HTML（美化提示弹窗）。

    kind 取值：
    - success：绿色背景，操作成功提示
    - error：  红色背景，失败/异常提示（友好的中文错误信息）
    - info：   蓝色背景，进行中/一般信息提示

    返回可直接赋值给 gr.HTML 的字符串。
    """
    styles = {
        "success": {
            "bg": "#e8f5e9",
            "border": "#4caf50",
            "color": "#1b5e20",
            "icon": "✅",
        },
        "error": {
            "bg": "#ffebee",
            "border": "#e53935",
            "color": "#b71c1c",
            "icon": "❌",
        },
        "info": {
            "bg": "#e3f2fd",
            "border": "#1e88e5",
            "color": "#0d47a1",
            "icon": "ℹ️",
        },
    }
    cfg = styles.get(kind, styles["info"])
    # 转义 HTML，避免异常消息中的特殊字符破坏样式（如 < > &）
    import html as html_lib

    safe_message = html_lib.escape(str(message))

    return f"""<div style="
        background-color:{cfg['bg']};
        border:1.5px solid {cfg['border']};
        color:{cfg['color']};
        font-size:15px;
        font-weight:bold;
        padding:12px 16px;
        border-radius:6px;
        margin-top:8px;
        white-space:pre-wrap;
    ">{cfg['icon']} {safe_message}</div>"""


# ============================================================
# 改动内容 diff 工具（生成 / 修订结果展示）
# ============================================================
def compute_changes(old_text: str, new_text: str, max_items: int = 80) -> list:
    """
    逐行对比两段文本，返回结构化改动列表（供页面展示）。

    返回元素:
      {"type": "add", "text": str}            新增行
      {"type": "del", "text": str}            删除行
      {"type": "mod", "old": str, "new": str, "label": str}  修改行（旧行 → 新行）
    """
    old_lines = [ln.rstrip("\r") for ln in (old_text or "").splitlines() if ln.strip()]
    new_lines = [ln.rstrip("\r") for ln in (new_text or "").splitlines() if ln.strip()]
    changes = []
    sm = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if tag == "insert":
            for ln in new_lines[j1:j2]:
                changes.append({"type": "add", "text": ln})
        elif tag == "delete":
            for ln in old_lines[i1:i2]:
                changes.append({"type": "del", "text": ln})
        else:  # replace：逐行配对为修改；行数不等时多余部分再细分
            olds = old_lines[i1:i2]
            news = new_lines[j1:j2]
            n = min(len(olds), len(news))
            for k in range(n):
                changes.append({"type": "mod", "old": olds[k], "new": news[k], "label": ""})
            for ln in olds[n:]:
                changes.append({"type": "del", "text": ln})
            for ln in news[n:]:
                changes.append({"type": "add", "text": ln})
    return changes[:max_items]


def build_diff_html(changes: list, max_height: int = 260) -> str:
    """
    将改动列表渲染为可滚动展示框 HTML。

    特性（满足用户要求）：
    - 固定 max-height + overflow-y:auto：内容多时上下滑动查看
    - white-space:pre-wrap + word-break:break-all：长文本在框内自动换行，不会溢出到框外
    - 新增（绿）/ 删除（红）/ 修改（黄，显示【修改前】→【修改后】标识）

    返回空字符串表示没有改动（组件不显示任何内容）。
    """
    if not changes:
        return ""
    import html as html_lib

    esc = html_lib.escape
    parts = ['<div style="max-height:{0}px;overflow-y:auto;border:1px solid #cfd8dc;'
             'border-radius:8px;padding:10px 14px;margin-top:8px;background:#fbfcfd;">'.format(max_height)]
    parts.append('<div style="font-size:14px;font-weight:bold;color:#17456f;margin-bottom:8px;">'
                 '📝 本次改动内容</div>')
    for ch in changes:
        t = ch.get("type")
        if t == "add":
            parts.append(
                '<div style="margin:6px 0;padding:7px 10px;border-radius:6px;'
                'background:#e8f5e9;border-left:4px solid #4caf50;">'
                '<div style="font-size:12px;font-weight:bold;color:#1b5e20;">➕ 新增：</div>'
                '<div style="font-size:13px;color:#333;line-height:1.5;white-space:pre-wrap;'
                'word-break:break-all;">{}</div></div>'.format(esc(ch.get("text", "")))
            )
        elif t == "del":
            parts.append(
                '<div style="margin:6px 0;padding:7px 10px;border-radius:6px;'
                'background:#ffebee;border-left:4px solid #e53935;">'
                '<div style="font-size:12px;font-weight:bold;color:#b71c1c;">➖ 删除：</div>'
                '<div style="font-size:13px;color:#333;line-height:1.5;white-space:pre-wrap;'
                'word-break:break-all;">{}</div></div>'.format(esc(ch.get("text", "")))
            )
        else:  # mod
            label = ch.get("label") or ""
            label_html = ''
            if label:
                label_html = ('<div style="font-size:12px;font-weight:bold;color:#e65100;">'
                              '✏️ 修改：{}</div>'.format(esc(label)))
            parts.append(
                '<div style="margin:6px 0;padding:7px 10px;border-radius:6px;'
                'background:#fff8e1;border-left:4px solid #f9a825;">'
                '{label}'
                '<div style="font-size:13px;color:#333;line-height:1.5;white-space:pre-wrap;'
                'word-break:break-all;"><span style="color:#b71c1c;">【修改前】</span>{old}</div>'
                '<div style="font-size:12px;font-weight:bold;color:#f9a825;margin:3px 0;">↓ 修改为</div>'
                '<div style="font-size:13px;color:#333;line-height:1.5;white-space:pre-wrap;'
                'word-break:break-all;"><span style="color:#1b5e20;">【修改后】</span>{new}</div>'
                '</div>'.format(label=label_html, old=esc(ch.get("old", "")), new=esc(ch.get("new", "")))
            )
    parts.append('</div>')
    return "".join(parts)
