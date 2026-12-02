# -*- coding: utf-8 -*-
"""
Windows 本地文档模板填充工具 —— 主程序入口

阶段状态：附加加固阶段（在阶段5 + 附加优化基础上加固，业务主流程不变）
- 新增本地日志文件 log.txt（与 llm_config.json 同目录，RotatingFileHandler 防膨胀）
- Gradio 结果提示统一使用 HTML 美化卡片（成功/错误/信息三种样式）
- 工具函数抽取至 utils.py（路径 / 日志脱敏 / 弹窗 / 权限自检 / 提示样式），减少本文件臃肿
- 关键打包路径逻辑在 utils.get_base_dir 中详细注释
- LangGraph 循环防护骨架（workflow.py）/ LLM 脏输出容错 / RAG 参数顶层常量
- log.txt 日志脱敏：api_key / 密钥等敏感信息严禁落盘

已跑通业务逻辑保持不变：
- 解析模板占位符 → RAG 检索（内存向量库，绝不落盘）→ LLM 填充 → 按模板类型导出
- UI 禁用 / loading / 恢复三阶段 generator，任意异常 UI 必定恢复
- LLM 异常分类、文件异常分类、联网搜索守卫等阶段4 能力
- exe 打包路径适配、模型内嵌、写入权限自检等阶段5 能力

基于 LangGraph 线性工作流重构将在后续阶段实施
"""

import os
import sys
import json
import logging

import gradio as gr

# ============================================================
# 业务模块导入
# ============================================================
# 阶段2：内存向量检索库（Chroma 内存模式 + all-MiniLM-L6-v2 向量化）
# 模块内部实现懒加载，本任务首次点击【开始生成】时才实际加载模型
from vector_store import MemoryVectorStore

# 阶段3：LLM 客户端 + 模板填充主业务
import llm_client
import template_filler

# 多次迭代修订模块（附加功能，不影响原有初次生成逻辑）
import reviser
from reviser import MAX_REVISE_ROUNDS

# 文档自由改写模块（方案B：无需占位符，自然语言直接改写整篇文档）
import doc_rewriter

# 附加优化阶段：通用工具函数（路径 / 日志 / 弹窗 / 权限自检 / 提示样式）
from utils import (
    get_base_dir,
    get_config_path,
    _get_filename,
    _get_file_path,
    _to_file_list,
    setup_logging,
    _show_message_box,
    check_write_permission,
    build_result_html,
    compute_changes,
    build_diff_html,
)

# ============================================================
# 日志配置
# ============================================================
# 控制台日志（源码运行可见）
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("gongwen_tool")

# ============================================================
# 常量定义
# ============================================================
# 注：配置文件路径已统一封装在 utils.get_config_path()
# （源码在 main.py 旁，exe 在 exe 同级），此处不再重复定义文件名常量。

# 加载动画徽标（CSS 转圈 + 文案）
LOADING_HTML = """
<div style="
    display:flex;
    align-items:center;
    gap:10px;
    color:#1565c0;
    font-size:16px;
    font-weight:bold;
    padding:10px 14px;
    background:#e3f2fd;
    border:1px solid #90caf9;
    border-radius:6px;
">
    <div style="
        width:22px;
        height:22px;
        border:3px solid #90caf9;
        border-top-color:#1565c0;
        border-radius:50%;
        animation:gongwen-spin 1s linear infinite;
    "></div>
    <span>正在读取文档、构建检索库，请稍候，请勿重复点击</span>
</div>
<style>
    @keyframes gongwen-spin { to { transform: rotate(360deg); } }
</style>
"""

# 上传组件 → metadata 标记的映射（检索优先级：main > spec > secondary）
SOURCE_MAP = {
    "main": "主要资源",
    "spec": "规范文件",
    "secondary": "次要资源",
}

# 联网搜索异常时的页面小字提示（阶段4：搜索失败不中断任务，仅展示小字提示）
SEARCH_TIP_HTML = """
<div style="color:#9e9e9e; font-size:12px; margin-top:4px;">
    联网搜索不可用，已跳过搜索，仅使用本地文档
</div>
"""

# ============================================================
# 界面全局美化 CSS（只影响外观，不改业务逻辑）
# ============================================================
CUSTOM_CSS = """
/* ---------- 页面整体 ---------- */
.gradio-container {
    max-width: 1150px !important;
    margin: 24px auto !important;
    border-radius: 18px;
    box-shadow: 0 12px 40px rgba(15, 42, 75, 0.16);
    overflow: hidden;
}
body {
    background: linear-gradient(150deg, #eef3f9 0%, #d7e3f0 50%, #eaf0f7 100%) !important;
    font-family: "Microsoft YaHei", "PingFang SC", "Microsoft JhengHei", sans-serif;
}

/* ---------- 顶部标题横幅 ---------- */
.app-title {
    text-align: center;
    padding: 26px 24px 20px;
    background: linear-gradient(135deg, #173a5e 0%, #2563a8 55%, #2f6fb5 100%);
    color: #fff;
    border-bottom: 4px solid #f2a93b;
}
.app-title h1 {
    margin: 0;
    font-size: 30px;
    font-weight: 700;
    letter-spacing: 2px;
}
.app-title p {
    margin: 10px 0 0;
    color: #d9e7f7;
    font-size: 14px;
    letter-spacing: 0.5px;
}

/* ---------- 安全提示横幅 ---------- */
.safety-banner {
    background: linear-gradient(90deg, #fff3f3 0%, #ffecec 100%);
    color: #b30000;
    font-weight: 600;
    font-size: 15px;
    padding: 12px 18px;
    border: 1px solid #f5b7b7;
    border-left: 6px solid #e04545;
    border-radius: 8px;
    margin: 16px 4px 4px;
}

/* ---------- 功能区块卡片 ---------- */
.card-block {
    background: #ffffff;
    border: 1px solid #e3eaf2;
    border-radius: 14px;
    padding: 12px 16px 14px;
    box-shadow: 0 3px 12px rgba(15, 42, 75, 0.06);
    margin: 6px 0;
}
.section-title {
    color: #17456f;
    font-weight: 700;
    font-size: 17px;
    padding-left: 10px;
    border-left: 5px solid #2f6fb5;
    margin: 6px 2px 10px;
}

/* ---------- 组件细节 ---------- */
.gr-button {
    border-radius: 10px !important;
    font-weight: 600 !important;
    letter-spacing: 0.5px;
    transition: transform 0.08s ease, box-shadow 0.15s ease;
}
.gr-button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(15, 42, 75, 0.18);
}
.gr-file, .gr-accordion, .gr-textbox, .gr-slider, .gr-dropdown {
    border-radius: 10px !important;
}
footer {
    opacity: 0.75;
}
"""

# 启动目录无写入权限时的弹窗提示（阶段5）
WRITE_PERMISSION_TIP = (
    "当前文件夹没有写入权限，无法保存 llm_config.json 和生成结果文件。\n"
    "请将程序（exe）移动到有写入权限的文件夹（例如桌面、D盘普通目录）后重新启动。"
)

# 常用 OpenAI 兼容模型（供界面快捷选择；使用者也可手动输入其他模型名）
# 注意：模型名随各服务商迭代会变化，若所选模型报错/不存在，
# 请以你申请 API 的那家服务商的最新文档为准，直接在输入框手动填写。
COMMON_MODELS = [
    "gpt-4o-mini",
    "gpt-4o",
    "deepseek-v4-flash",
    "deepseek-v4-pro",
    "qwen3.5-flash",
    "qwen3.5-plus",
    "glm-4.7-flash",
    "kimi-k3",
    "ernie-4.0-turbo-8k",
]

# 模型名 → 接口地址（OpenAI 兼容格式，选中下拉自动回填，方便小白用户）
# 注意：地址以各厂商官方文档为准，若所选模型无法连接，
# 请以你申请 API 的那家服务商的最新文档为准手动修改。
MODEL_BASE_URL_MAP = {
    "gpt-4o-mini": "https://api.openai.com/v1",
    "gpt-4o": "https://api.openai.com/v1",
    "deepseek-v4-flash": "https://api.deepseek.com",
    "deepseek-v4-pro": "https://api.deepseek.com",
    "qwen3.5-flash": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "qwen3.5-plus": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "glm-4.7-flash": "https://open.bigmodel.cn/api/paas/v4",
    "kimi-k3": "https://api.moonshot.cn/v1",
    "ernie-4.0-turbo-8k": "https://qianfan.baidubce.com/v2",
}

# ============================================================
# 多次修订模块级状态（Gradio 单进程内共享，供修订按钮读取）
# ============================================================
# latest_generated_content：当前最新一版文档内容（每修订一次更新为本轮输出）
latest_generated_content = ""
# revise_count：修订计数器，记录已执行的修订次数，初始值 0
revise_count = 0
# latest_output_path：初次生成的导出文件路径（修订时覆盖写回该文件）
latest_output_path = ""
# latest_generated_diff：初次生成/修订时积累的改动记录（供页面展示框渲染）
latest_generated_diff = []

# ============================================================
# 账户配置文件管理
# ============================================================
def build_default_config() -> dict:
    """
    构造默认空白账户配置模板。

    支持多账户（accounts 数组），每个账户包含：
    - alias        账户别名
    - api_key      LLM API 密钥
    - base_url     LLM API 地址
    - model_name   模型名称
    - serp_api_key 搜索 API 密钥
    - temperature  采样温度
    """
    return {
        "accounts": [
            {
                "alias": "",
                "api_key": "",
                "base_url": "",
                "model_name": "",
                "serp_api_key": "",
                "temperature": 0.3,
            }
        ]
    }


def ensure_config() -> str:
    """
    程序启动时检查 llm_config.json。

    处理逻辑：
    - 文件不存在：自动生成空白配置模板
    - 文件存在但内容损坏（空文件 / 非法 JSON）：备份原文件后重建空白模板
    - 文件正常：直接使用
    返回配置文件完整路径。
    """
    config_path = get_config_path()

    # 情况1：文件不存在，直接生成空白模板
    if not os.path.exists(config_path):
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(build_default_config(), f, ensure_ascii=False, indent=4)
        logger.info("未检测到配置文件，已自动生成空白模板：%s", config_path)
        return config_path

    # 情况2：文件存在但内容非法，备份后重建
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            json.load(f)
    except (json.JSONDecodeError, ValueError) as e:
        backup_path = config_path + ".bak"
        try:
            os.replace(config_path, backup_path)
            logger.warning("配置文件损坏（%s），原文件备份为：%s", e, backup_path)
        except OSError:
            logger.warning("配置文件损坏且备份失败，将直接覆盖重建")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(build_default_config(), f, ensure_ascii=False, indent=4)
        logger.info("已重建空白配置模板：%s", config_path)

    logger.info("账户配置文件就绪：%s", config_path)
    return config_path


# ============================================================
# UI 事件处理函数
# ============================================================
def clear_uploaded_file():
    """
    【清空文件】按钮回调。

    返回 None 即可将对应文件上传组件置空。
    """
    return None


def on_temperature_slider_change(value: float) -> str:
    """
    温度滑块变化时，同步更新文本输入框显示内容。

    保留 3 位小数便于与滑块步长（0.001）对应。
    """
    return f"{value:.3f}"


def on_temperature_text_change(value: str):
    """
    温度文本输入框变化时，同步更新滑块与文本框本身。

    校验逻辑：
    - 解析成功：钳制到 [0.01, 1.0] 范围，保留 3 位小数
    - 解析失败（非法输入）：回退为默认值 0.3

    返回 (滑块值, 文本框值) 两个输出，保证双方一致。
    """
    try:
        val = float(value)
    except (ValueError, TypeError):
        logger.warning("temperature 非法输入（%r），回退为默认 0.3", value)
        val = 0.3
    val = max(0.01, min(1.0, val))
    val = round(val, 3)
    return val, f"{val:.3f}"


def on_model_selected(model_name: str):
    """
    模型下拉选中时，自动回填【模型名称】和【接口地址】。

    通过 MODEL_BASE_URL_MAP 将常用模型对应的 OpenAI 兼容接口地址
    一并填入，小白用户不用手动查 base_url。

    返回 (模型名称, 接口地址) 两个输出：
    - 选中有映射：模型名 + 对应地址
    - 未选/无映射：模型名 + 空地址（用户手动填）
    """
    if not model_name:
        return "", ""
    base_url = MODEL_BASE_URL_MAP.get(model_name, "")
    return model_name, base_url


def get_account_banner() -> str:
    """
    顶部账户引导横幅（傻瓜式首配提示）。

    - 未配置有效账户：黄色醒目提示，引导用户展开【模型账户设置】填写自己的 API
    - 已配置有效账户：绿色就绪提示，可直接开始生成
    """
    account = llm_client.load_first_valid_account(get_config_path())
    if account is None:
        return build_result_html(
            "⚠️ 首次使用：请先展开上方【模型账户设置】，"
            "填写**你自己的** API 密钥 / 接口地址 / 模型名称，"
            "然后点击【保存账户配置】。\n"
            "（信息仅保存在本机配置文件，不会上传或外传）",
            "info",
        )
    return build_result_html(
        f"✅ 模型账户已配置（{account.get('model_name', '')}），可直接开始生成。",
        "success",
    )


def load_account_to_ui():
    """
    从 llm_config.json 读取第一个有效账户，回填到界面表单，并返回引导横幅。

    用于程序启动时预填账户设置面板；
    无账户/文件损坏时返回空值（界面显示空白，让用户自行填写）。
    """
    account = llm_client.load_first_valid_account(get_config_path())
    if account is None:
        return "", "", "", "", get_account_banner()
    return (
        account.get("api_key", ""),
        account.get("base_url", ""),
        account.get("model_name", ""),
        account.get("serp_api_key", ""),
        get_account_banner(),
    )


def save_account_from_ui(
    api_key: str,
    base_url: str,
    model_name: str,
    serp_api_key: str,
) -> str:
    """
    将界面填写的账户信息保存到 llm_config.json 第一个账户。

    校验：api_key / base_url / model_name 均必填（否则无法调用 LLM）。
    保存成功后返回友好提示 HTML（成功卡片）。

    注意：该函数不打印 / 记录 api_key 明文日志（日志脱敏策略）。
    """
    api_key = (api_key or "").strip()
    base_url = (base_url or "").strip()
    model_name = (model_name or "").strip()
    serp_api_key = (serp_api_key or "").strip()

    # 必填校验
    if not api_key or not base_url or not model_name:
        msg = (
            "请完整填写 API 密钥、接口地址、模型名称三项后保存；\n"
            "三项信息可在你的模型服务商控制台获取。"
        )
        return build_result_html(msg, "error")

    config_path = get_config_path()
    try:
        # 读取现有配置（不存在则使用默认模板）
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        else:
            cfg = build_default_config()

        accounts = cfg.setdefault("accounts", [])
        if not accounts:
            accounts.append(build_default_config()["accounts"][0])

        # 只更新第一个账户（本工具为单用户桌面工具，单账户够用）
        acc = accounts[0]
        acc["alias"] = acc.get("alias", "") or model_name
        acc["api_key"] = api_key
        acc["base_url"] = base_url
        acc["model_name"] = model_name
        acc["serp_api_key"] = serp_api_key

        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=4)

        logger.info(
            "账户配置已保存：alias=%s，model=%s，base_url=%s（密钥已脱敏，不写入日志）",
            acc.get("alias", ""), model_name, base_url,
        )
        return build_result_html("账户配置保存成功，可直接开始生成！", "success")
    except Exception as e:
        logger.exception("保存账户配置失败：%s", e)
        return build_result_html("保存账户配置失败，请检查权限或磁盘空间", "error")


def _process_resources(store, files_map: dict) -> dict:
    """
    将各资源文件解析、切片并写入内存向量库（打上 metadata 标记）。

    支持每类上传 0~N 个文件（多文件上传组件返回值统一为路径列表）。

    阶段4：全部上传的参考文档解析完毕后若无任何有效文本，
    抛出 BizError「上传文档读取后没有有效文本，请检查文件」，终止生成。

    参数:
        store:     内存向量库实例
        files_map: {标签: [文件路径, ...]}，标签 ∈ {main, spec, secondary}

    返回:
        {标签: 入库切片总数}，用于日志/结果提示
    """
    from template_filler import BizError

    # 检查是否至少上传了一份参考文档（任一标签下有不小于 1 个文件）
    if not any(paths for paths in files_map.values() if paths):
        # 未上传任何参考文档时，直接视为无有效文本（不理解为正常跳过）
        raise BizError("上传文档读取后没有有效文本，请检查文件")

    stats = {}
    for source, paths in files_map.items():
        label = SOURCE_MAP[source]
        paths = paths or []
        if not paths:
            logger.info("【%s】未上传文件，跳过", label)
            stats[source] = 0
            continue
        # 该类可能上传多个文件：逐个入库并累加切片数
        total = 0
        for path in paths:
            # doc_parser 内部已做格式校验与损坏/加密兜底，
            # 不支持格式抛 ValueError，损坏/加密抛 RuntimeError，向上传播统一处理
            total += store.add_file(path, source=source)
        stats[source] = total

    # 全部文档解析完毕但没有提取到任何有效文本块 → 终止流程
    if sum(stats.values()) == 0:
        raise BizError("上传文档读取后没有有效文本，请检查文件")
    return stats


def _read_doc_text(path: str) -> str:
    """
    读取生成的文档文件为纯文本，用于修订模块保存 latest_generated_content。

    - txt / md / pdf：走 doc_parser 统一提取
    - docx：走 python-docx 提取段落与表格文本（不含样式标记）
    读取失败返回空字符串（修订按钮会提示先生成文档）。
    """
    try:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".docx":
            from docx import Document

            doc = Document(path)
            parts = [p.text for p in doc.paragraphs if p.text.strip()]
            for table in doc.tables:
                for row in table.rows:
                    parts.append(" | ".join(c.text.strip() for c in row.cells))
            return "\n".join(parts)
        from doc_parser import extract_text

        return extract_text(path) or ""
    except Exception as e:
        logger.warning("读取生成文档失败：%s（%s）", path, e)
        return ""


def on_generate_click(
    template_file,
    main_resource,
    spec_file,
    secondary_resource,
    temperature,
    extra_requirements,
):
    """
    【开始生成】按钮回调（generator 渐进式输出）。

    流程：
    1. 立即禁用按钮 + 显示转圈 loading（防重复点击）
    2. 校验模板文件必须已上传
    3. 读取 llm_config.json 有效账户（无则退化用检索片段）
    4. 新建内存向量库 → 解析 3 类资源文件 → 切片入库存 metadata
    5. 联网搜索守卫（异常不中断任务，仅页面小字提示）
    6. 解析模板占位符 → 循环 RAG 检索 + LLM 填充 → 按模板类型导出
    7. 无论正常或异常，最终必然恢复按钮 + 隐藏 loading（UI 永不锁死）

    outputs = (generate_btn, loading_html, result_html, search_tip_html,
               download_file, generate_diff_html)
    """
    # 修订状态（初次生成成功时会更新，见下方 message 分支）
    global latest_generated_content, latest_output_path, revise_count, latest_generated_diff

    # 搜索小字提示：默认隐藏；仅当联网搜索异常时显示
    search_tip = gr.update(visible=False)
    # 生成结果下载组件：默认隐藏；仅生成成功时显示可下载文件列表
    download_files = gr.update(value=None, visible=False)
    # 本次改动展示框：默认显示空内容；生成成功/失败后按实际改动渲染
    gen_diff_html = ""

    # ---------- 第 1 步：禁用按钮 + 展示 loading + 蓝色信息卡片 ----------
    yield (
        gr.update(interactive=False),
        gr.update(visible=True),
        gr.update(
            value=build_result_html(
                "正在读取文档、构建检索库，请稍候，请勿重复点击……", "info"
            ),
            visible=True,
        ),
        search_tip,
        download_files,
        gen_diff_html,
    )

    try:
        # ---------- 第 2 步：前置校验（多文件上传） ----------
        # 模板 / 主要资源：必填 1~N；规范 / 次要：0~N
        template_paths = _to_file_list(template_file)
        main_paths = _to_file_list(main_resource)
        spec_paths = _to_file_list(spec_file)
        secondary_paths = _to_file_list(secondary_resource)

        if not template_paths:
            raise ValueError("请至少上传 1 个模板文件（docx / pdf / txt / md）")
        if not main_paths:
            raise ValueError("请至少上传 1 个主要资源文件")

        logger.info("=" * 60)
        logger.info("收到【开始生成】请求（优化阶段：RAG 检索 + LLM 填充 + 导出）")
        logger.info("模板文件（%d 个）：%s", len(template_paths), [os.path.basename(p) for p in template_paths])
        logger.info("主要资源（%d 个）：%s", len(main_paths), [os.path.basename(p) for p in main_paths])
        logger.info("规范文件（%d 个）：%s", len(spec_paths), [os.path.basename(p) for p in spec_paths])
        logger.info("次要资源（%d 个）：%s", len(secondary_paths), [os.path.basename(p) for p in secondary_paths])
        logger.info("temperature：%s", temperature)
        logger.info("额外自定义要求：%s", extra_requirements.strip() if extra_requirements else "（空）")

        # ---------- 第 3 步：读取 LLM 有效账户（无有效账户则退化用检索片段） ----------
        account = llm_client.load_first_valid_account(get_config_path())
        if account is not None:
            logger.info("使用 LLM 账户：%s（model=%s）", account.get("alias") or "默认", account.get("model_name"))
        else:
            logger.warning("未配置有效 LLM 账户，将退化为直接使用检索片段填充")

        # ---------- 第 4 步：构建内存向量库（任务结束自动销毁，不写磁盘） ----------
        files_map = {
            "main": main_paths,
            "spec": spec_paths,
            "secondary": secondary_paths,
        }

        with MemoryVectorStore() as store:
            stats = _process_resources(store, files_map)
            logger.info("向量库构建完成，共 %d 个文本块（按 main > spec > secondary 优先级检索）", store.count())
            for source, count in stats.items():
                logger.info("  - %s（%s）：入库 %d 个切片", SOURCE_MAP[source], source, count)

            # 检测上传文档中的内嵌图片（模板 + 全部参考资料），
            # 页面提示：图片内容无法识别提取，仅提取文字
            from doc_parser import check_images

            image_files = []
            for ref_path in template_paths + main_paths + spec_paths + secondary_paths:
                if check_images(ref_path) > 0:
                    image_files.append(os.path.basename(ref_path))
                    logger.info("文档含图片（图片内容无法识别，仅提取文字）：%s", os.path.basename(ref_path))

            # ---------- 第 5.1 步：联网搜索守卫（SerpAPI） ----------
            # 搜索失败不中断整体任务：返回 None 时页面小字提示已跳过搜索
            if account is not None:
                search_result = llm_client.safe_web_search(
                    account, extra_requirements.strip() or "充电基础设施规划"
                )
                if search_result is None:
                    # 搜索异常：显示小字提示，任务继续
                    search_tip = gr.update(visible=True)
                    logger.warning("联网搜索不可用，已跳过搜索，仅使用本地文档")

            # ---------- 第 5.2 步：循环每个模板执行填充（RAG 检索 + LLM 生成 + 导出） ----------
            # 智能双模式：
            #   A. 模板含 {{占位符}} → 走传统"占位符填充"（run_fill）
            #   B. 模板无占位符（传的是整篇文档）→ 按【额外自定义要求】里的自然语言指令，
            #      由 AI 识别用户意图直接改写文档（参考上传资料）
            output_paths = []
            # 本次生成的全部改动记录（占位符填充 / 自由改写逐行 diff，多模板累加）
            diff_items = []
            for tpl in template_paths:
                logger.info("---- 开始处理模板：%s ----", os.path.basename(tpl))
                try:
                    out, fill_log = template_filler.run_fill(
                        template_path=tpl,
                        store=store,
                        account=account,
                        output_dir=get_base_dir(),
                        temperature=float(temperature),
                        extra_requirements=extra_requirements or "",
                        config_path=get_config_path(),
                    )
                    diff_items.extend(fill_log or [])
                except Exception as fill_err:
                    # 只有"模板无占位符"才自动切换到自由改写；其他错误照常抛出
                    err_msg = template_filler.user_friendly_message(fill_err)
                    if "占位符" not in err_msg:
                        raise
                    logger.info("模板无 {{占位符}}，切换为按额外要求自由改写：%s", os.path.basename(tpl))
                    instruction = (extra_requirements or "").strip()
                    if not instruction:
                        raise ValueError(
                            "模板中未找到 {{占位符}}。\n"
                            "两种处理方式：\n"
                            "1) 在【额外自定义要求】里填写要 AI 改哪里的自然语言指令，"
                            "工具会按你的意图直接改写整篇文档；\n"
                            "2) 或在模板中需要填充处添加 {{占位符}} 后进行传统填充。"
                        )
                    if account is None:
                        raise ValueError(
                            "模板无 {{占位符}}、需要按指令改写文档，"
                            "该模式必须配置有效的模型账户（API 密钥），"
                            "请先在【模型账户设置】中填写并保存。"
                        )
                    # 传入当前模板 + 全部参考资料，AI 按指令改写
                    # store 复用外层已构建的向量库（含用户上传的参考资料），
                    # 避免 doc_rewriter 内部重复创建 Chroma collection 冲突
                    out, rewrite_changes = doc_rewriter.rewrite_document(
                        file_path=tpl,
                        instruction=instruction,
                        account=account,
                        temperature=float(temperature),
                        output_dir=get_base_dir(),
                        reference_paths=main_paths + spec_paths + secondary_paths,
                        store=store,
                    )
                    diff_items.extend(rewrite_changes or [])
                output_paths.append(out)
                logger.info("该模板导出完成：%s", out)
            latest_generated_diff = diff_items
            gen_diff_html = build_diff_html(diff_items)
            logger.info("本次生成共记录 %d 条改动内容", len(diff_items))
            logger.info("=" * 60)
            logger.info("全部 %d 个模板导出完成", len(output_paths))

        # 初次生成成功后：记录最新一个模板的文档内容与导出路径，修订计数归 0
        # （点击【开始生成】= 全新生成，必须重置计数重新开始）
        latest_output_path = output_paths[-1] if output_paths else ""
        latest_generated_content = (
            _read_doc_text(latest_output_path) if latest_output_path else ""
        )
        revise_count = 0
        logger.info(
            "初次生成完成，已记录最新文档（%d 字符），修订计数已重置为 0",
            len(latest_generated_content),
        )

        # 结果提示：列出全部导出文件（支持多模板）
        if len(output_paths) == 1:
            message = f"生成完成！结果已导出：\n{output_paths[0]}"
        else:
            lines = "\n".join(f"{i + 1}. {p}" for i, p in enumerate(output_paths))
            message = f"生成完成！共导出 {len(output_paths)} 个文件：\n{lines}"
        # 图片提示：上传文档含内嵌图片时，明确告知用户图片内容无法识别提取（仅提取文字）
        if image_files:
            message += (
                "\n\n⚠️ 注意：以下文档中的图片内容无法识别提取，"
                "仅提取了文字；如需图片中的信息，请手动补充：\n"
                + "\n".join(f"  • {name}" for name in image_files)
            )
        result_html = build_result_html(message, "success")
        # DownloadButton 仅支持单个文件：下载最新一个生成结果；
        # 若多模板生成多个文件，其余文件路径已在结果卡片文本中列出
        download_files = gr.update(value=output_paths[-1] if output_paths else None, visible=True)
    except Exception as e:
        # 捕获一切异常（未上传模板 / 不支持格式 / 损坏加密 / LLM 失败 / 文件占用 / 磁盘满等），
        # 完整 Python 堆栈打印到控制台 + log.txt；UI 仅展示友好中文提示，不暴露堆栈。
        # 禁止让异常逃离 generator 导致 UI 永久锁死。
        logger.exception("生成流程出现异常：%s", e)
        friendly = template_filler.user_friendly_message(e)
        result_html = build_result_html(friendly, "error")
        # 失败时隐藏下载组件（不提供文件下载）
        download_files = gr.update(value=None, visible=False)
        # 失败时改动展示框：保持为空（不展示错误的"改动内容"）
        gen_diff_html = ""

    # ---------- 第 6 步：无论正常/异常，必定恢复按钮并隐藏 loading ----------
    # loading 必关、生成按钮必恢复、结果卡片（成功绿/错误红/信息蓝）必定显示
    # 注意：result_html 组件初始 visible=False，必须用 gr.update(value=..., visible=True)
    # 同时更新值与可见性，否则失败红卡不会显示（用户会误以为"没有反应"）
    yield (
        gr.update(interactive=True),
        gr.update(visible=False),
        gr.update(value=result_html, visible=True),
        search_tip,
        download_files,
        gen_diff_html,
    )


def on_revise_click(revise_requirement: str, temperature: float):
    """
    【基于当前结果继续修订】按钮回调（generator 渐进式输出）。

    流程：
    1. 立即禁用按钮 + 显示转圈 loading（防重复点击）
    2. 边界校验：
       - 未生成过文档（latest_generated_content 为空）→ 提示先生成文档
       - 修订轮次已达上限（revise_count >= MAX_REVISE_ROUNDS）→ 提示终止
       - 修订要求为空 → 提示填写
    3. 读取当前有效 LLM 账户（修订必须依赖 LLM）
       reviser.revise_document 内部会对 account 为 None 抛明确 ValueError
    4. 调用 reviser.revise_document：当前文档 + 本次意见 → LLM 改写 → 覆盖写回
    5. 更新状态：latest_generated_content = 新版本，revise_count + 1
    6. 无论成功/失败，最终恢复按钮 + 隐藏 loading（UI 永不锁死）

    outputs = (revise_btn, revise_loading_html, revise_msg_html, revise_download_file,
               revise_diff_html)
    """
    global latest_generated_content, latest_output_path, revise_count, latest_generated_diff

    # 修订下载组件：默认隐藏；仅修订成功时显示可下载的最新文件
    revise_download = gr.update(value=None, visible=False)
    # 修订改动展示框：成功显示本轮 diff，失败/校验错误显示为空
    revise_diff_content = ""

    # ---------- 第 1 步：禁用按钮 + 展示 loading（防重复点击） ----------
    yield (
        gr.update(interactive=False),
        gr.update(visible=True),
        build_result_html("正在执行文档修订，请稍候，请勿重复点击……", "info"),
        revise_download,
        revise_diff_content,
    )

    # ---------- 第 2 步：边界校验 ----------
    # 注意：revise_msg_html 初始 visible=False，必须用 gr.update(value=..., visible=True)
    # 同时更新值与可见性，否则红卡/成功卡不会显示（用户会误以为"没有反应"）
    if not latest_generated_content or not latest_output_path:
        yield (
            gr.update(interactive=True),
            gr.update(visible=False),
            gr.update(value=build_result_html("请先生成文档，再执行修订。", "error"), visible=True),
            revise_download,
            revise_diff_content,
        )
        return

    if revise_count >= MAX_REVISE_ROUNDS:
        yield (
            gr.update(interactive=True),
            gr.update(visible=False),
            gr.update(
                value=build_result_html(
                    f"已到达最大修订次数({MAX_REVISE_ROUNDS}次)，无法继续修订，"
                    "请重新执行完整生成流程。",
                    "error",
                ),
                visible=True,
            ),
            revise_download,
            revise_diff_content,
        )
        return

    if not revise_requirement or not revise_requirement.strip():
        yield (
            gr.update(interactive=True),
            gr.update(visible=False),
            gr.update(value=build_result_html("请填写本次修改意见，再点击【继续修订】。", "error"), visible=True),
            revise_download,
            revise_diff_content,
        )
        return

    try:
        # ---------- 读取有效 LLM 账户（无账户时修订无法进行） ----------
        account = llm_client.load_first_valid_account(get_config_path())

        # 记录本轮修订前的旧内容（用于计算 diff）
        old_content = latest_generated_content

        # ---------- 执行一轮修订（LLM 改写 + 覆盖写回同一输出文件） ----------
        new_content = reviser.revise_document(
            output_path=latest_output_path,
            content=latest_generated_content,
            revise_requirement=revise_requirement,
            account=account,
            temperature=float(temperature),
        )

        # ---------- 更新状态：新版本覆盖，修订计数 +1 ----------
        latest_generated_content = new_content
        revise_count += 1
        logger.info(
            "第 %d 轮修订完成，已覆盖导出：%s",
            revise_count,
            latest_output_path,
        )
        # 计算本轮修订 diff（旧内容 → 新内容），并写入全局（供下次修订基于最新内容）
        revise_changes = compute_changes(old_content, new_content)
        latest_generated_diff = revise_changes
        revise_diff_content = build_diff_html(revise_changes)
        logger.info("本轮修订共记录 %d 条改动内容", len(revise_changes))
        result_html = build_result_html(
            f"第 {revise_count} 轮修订完成！新版文档已覆盖导出：\n{latest_output_path}\n"
            "（请点击下方【生成结果】下载最新版文档）",
            "success",
        )
        revise_download = gr.update(value=latest_output_path, visible=True)
    except Exception as e:
        # 未知异常也会被映射为友好中文提示，不暴露堆栈
        logger.exception("修订流程出现异常：%s", e)
        result_html = build_result_html(template_filler.user_friendly_message(e), "error")
        revise_download = gr.update(value=None, visible=False)
        revise_diff_content = ""

    # ---------- 第 3 步：无论成功/失败，必定恢复按钮并隐藏 loading ----------
    # 结果卡片同样必须 visible=True，否则修订结果（成功/失败）不显示
    yield (
        gr.update(interactive=True),
        gr.update(visible=False),
        gr.update(value=result_html, visible=True),
        revise_download,
        revise_diff_content,
    )


# ============================================================
# Gradio 界面构建
# ============================================================
def build_ui():
    """
    构建 Gradio 页面 UI。

    布局：
    1. 顶部红色安全提示（禁止转发 llm_config.json）
    2. 4 个文件上传组件，每个旁边配【清空文件】按钮
    3. temperature：滑块 + 文本输入框双向联动（范围 0.01~1.0，步长 0.001，默认 0.3）
    4. 额外自定义要求多行输入框
    5. 【开始生成】按钮 + 转圈 loading + HTML 结果提示卡片 + 搜索小字提示
    """
    # 判断是否已配置有效账户（未配置时账户设置面板默认展开，引导首配）
    has_account = llm_client.load_first_valid_account(get_config_path()) is not None

    # 专业蓝主题（Soft 系列基础上微调主色调，仅影响外观）
    theme = gr.themes.Soft(
        primary_hue="blue",
        neutral_hue="slate",
        font=["Microsoft YaHei", "PingFang SC", "sans-serif"],
    )

    with gr.Blocks(title="文档模板填充工具", theme=theme, css=CUSTOM_CSS) as demo:
        # ---------------- 顶部标题横幅 ----------------
        gr.HTML(
            """
            <div class="app-title">
                <h1>📄 文档模板智能填充工具</h1>
                <p>上传模板与参考文档 · 一键生成 · 多轮修订 · 导出 Word / TXT</p>
            </div>
            """
        )

        # ---------------- 顶部安全提示 ----------------
        gr.HTML(
            """
            <div class="safety-banner">
                ⚠️ 安全提示：严禁转发、外泄 <b>llm_config.json</b> 文件，防止 API 密钥泄露！
            </div>
            """
        )

        # ---------------- 账户引导横幅（首次未配置时醒目提示） ----------------
        account_banner = gr.HTML(value=get_account_banner(), visible=True)

        # ---------------- 文件上传区（白色卡片，模板/主要资源必填 1~N；规范/次要 0~N） ----------------
        gr.HTML('<div class="section-title">📁 上传文档</div>')
        with gr.Column(elem_classes=["card-block"]):
            with gr.Row():
                template_file = gr.File(
                    label="模板文件（必填，可多选）",
                    file_count="multiple",
                    file_types=[".docx", ".pdf", ".txt", ".md"],
                )
                template_clear_btn = gr.Button("清空文件", size="sm")

            with gr.Row():
                main_resource = gr.File(
                    label="主要资源（必填，可多选）",
                    file_count="multiple",
                    file_types=[".docx", ".doc", ".pdf", ".txt", ".md", ".xlsx", ".xls"],
                )
                main_clear_btn = gr.Button("清空文件", size="sm")

            with gr.Row():
                spec_file = gr.File(
                    label="规范文件（可选，可多选）",
                    file_count="multiple",
                    file_types=[".docx", ".doc", ".pdf", ".txt", ".xlsx", ".xls"],
                )
                spec_clear_btn = gr.Button("清空文件", size="sm")

            with gr.Row():
                secondary_resource = gr.File(
                    label="次要资源（可选，可多选）",
                    file_count="multiple",
                    file_types=[".docx", ".doc", ".pdf", ".txt", ".md", ".xlsx", ".xls"],
                )
                secondary_clear_btn = gr.Button("清空文件", size="sm")

        # ---------------- 生成参数区（白色卡片） ----------------
        gr.HTML('<div class="section-title">⚙️ 生成参数</div>')
        with gr.Column(elem_classes=["card-block"]):
            with gr.Row():
                # temperature 滑块：范围 0.01~1.0，步长 0.001，默认 0.3
                temperature_slider = gr.Slider(
                    minimum=0.01,
                    maximum=1.0,
                    step=0.001,
                    value=0.3,
                    label="temperature",
                )
                # temperature 文本输入框：支持手动输入精确值
                temperature_text = gr.Textbox(
                    value="0.300",
                    label="temperature（手动输入）",
                    scale=1,
                )

            # 额外自定义要求：多行输入
            extra_requirements = gr.Textbox(
                label="额外自定义要求",
                placeholder="请输入对本次生成结果的额外要求（可选）……",
                lines=4,
            )

        # ---------------- 账户设置区（白色卡片，分发场景：使用者自行填入自己的 API） ----------------
        # 未配置账户时面板默认展开，引导新用户第一步先填自己的 API（傻瓜式首配）
        gr.HTML('<div class="section-title">🔑 模型账户设置</div>')
        with gr.Column(elem_classes=["card-block"]):
            with gr.Accordion("⚙️ 首次使用请展开设置您的 API", open=not has_account):
                gr.Markdown(
                    "在此填写**你自己的**大模型 API 信息，保存后即可开始生成。\n"
                    "三项信息可在你的模型服务商控制台获取；填写内容仅保存在本机 `llm_config.json`。"
                )
                api_key_box = gr.Textbox(
                    label="API 密钥（必填）",
                    placeholder="sk- 开头的密钥，例如 sk-xxxxxx",
                    type="password",
                )
                base_url_box = gr.Textbox(
                    label="接口地址（必填）",
                    placeholder="例如 https://api.deepseek.com/v1",
                )
                # 模型快捷选择下拉：另加一个手动输入框，下拉选中后回填
                model_dropdown = gr.Dropdown(
                    choices=COMMON_MODELS,
                    label="常用模型（快捷选择）",
                    allow_custom_value=False,
                )
                model_name_box = gr.Textbox(
                    label="模型名称（必填）",
                    placeholder="选择上方常用模型、或在此手动输入模型名",
                )
                serp_api_box = gr.Textbox(
                    label="SerpAPI 密钥（可选，联网搜索用）",
                    placeholder="留空则跳过联网搜索，仅使用本地文档",
                    type="password",
                )
                # SerpAPI 申请指引（跳转到官网控制台，仅一个官方入口）
                gr.HTML(
                    """
                    <div style="font-size:13px; color:#555; margin-top:2px;">
                        🔗 还没有 SerpAPI 密钥？前往官网注册获取
                        <a href="https://serpapi.com/" target="_blank" style="color:#1565c0; font-weight:600;">
                            serpapi.com
                        </a>
                        （官网唯一地址，注册后在控制台即可看到自己的 API Key）
                    </div>
                    """
                )
                with gr.Row():
                    save_account_btn = gr.Button("💾 保存账户配置", variant="primary")
                    account_msg_html = gr.HTML(visible=False)

        # ---------------- 操作区（生成 + 结果展示） ----------------
        gr.HTML('<div class="section-title">🚀 生成</div>')
        with gr.Column(elem_classes=["card-block"]):
            generate_btn = gr.Button("开始生成", variant="primary")
            # 转圈 loading 区：默认隐藏，点击生成时展示（CSS 动画 + 文案）
            loading_html = gr.HTML(LOADING_HTML, visible=False)
            # 结果提示：HTML 卡片（成功绿色 / 错误红色 / 信息蓝色）
            # 初始可见（空内容不占显示）——避免 generator 输出字符串时 visible 更新丢失
            result_html = gr.HTML(visible=True)
            # 联网搜索小字提示：默认隐藏；仅当搜索异常时展示
            search_tip_html = gr.HTML(SEARCH_TIP_HTML, visible=False)
            # 生成结果下载按钮：默认隐藏；生成成功时显示【点击下载】按钮，
            # 用户点击后才选择保存位置，不会自动下载到电脑
            download_file = gr.DownloadButton(
                label="⬇️ 点击下载生成结果",
                value=None,
                visible=False,
            )
            # 本次改动展示框：固定在生成按钮下方，可滚动查看，
            # 文字在框内自动换行不会溢出；生成成功后有内容时显示
            generate_diff_html = gr.HTML(visible=True)

        # ---------------- 多次修订区（基于当前结果继续迭代修改） ----------------
        gr.HTML('<div class="section-title">📝 多次修订</div>')
        with gr.Column(elem_classes=["card-block"]):
            gr.Markdown(
                f"⚠️ **文档修订最多可执行 {MAX_REVISE_ROUNDS} 轮**（超过后请重新执行完整生成流程）。"
            )
            revise_requirement = gr.Textbox(
                label="进一步修订要求",
                placeholder="例：把第一部分改得更简洁；补充关键数据说明……",
                lines=3,
            )
            with gr.Row():
                revise_btn = gr.Button("基于当前结果继续修订", variant="secondary")
            # 修订 loading 区：默认隐藏，点击修订时展示（转圈 + 请勿重复点击）
            revise_loading_html = gr.HTML(
                """<div style="
                    display:flex;align-items:center;gap:10px;color:#1565c0;
                    font-size:15px;font-weight:bold;padding:8px 12px;
                    background:#e3f2fd;border:1px solid #90caf9;border-radius:6px;
                ">
                    <div style="
                        width:20px;height:20px;border:3px solid #90caf9;
                        border-top-color:#1565c0;border-radius:50%;
                        animation:gongwen-spin 1s linear infinite;
                    "></div>
                    <span>正在执行文档修订，请稍候，请勿重复点击…</span>
                </div>""",
                visible=False,
            )
            # 修订结果提示区：初始可见（空内容不占显示），
            # 保证失败红卡/成功卡片在任何场景下都能显示
            revise_msg_html = gr.HTML(visible=True)
            # 修订结果下载按钮：默认隐藏；修订成功时显示【点击下载】按钮，
            # 用户点击后才选择保存位置，不会自动下载到电脑
            revise_download_file = gr.DownloadButton(
                label="⬇️ 点击下载修订结果",
                value=None,
                visible=False,
            )
            # 本次改动展示框：固定在修订按钮下方，可滚动查看，
            # 文字在框内自动换行不会溢出；修订成功后有内容时显示
            revise_diff_html = gr.HTML(visible=True)


        # ============ 事件绑定 ============
        # 清空按钮：将对应上传组件置空
        template_clear_btn.click(clear_uploaded_file, inputs=[], outputs=template_file)
        main_clear_btn.click(clear_uploaded_file, inputs=[], outputs=main_resource)
        spec_clear_btn.click(clear_uploaded_file, inputs=[], outputs=spec_file)
        secondary_clear_btn.click(clear_uploaded_file, inputs=[], outputs=secondary_resource)

        # 温度滑块 -> 文本框：滑块变化时同步文本框显示
        temperature_slider.change(
            on_temperature_slider_change,
            inputs=temperature_slider,
            outputs=temperature_text,
        )

        # 文本框 -> 滑块：文本框变化时校验并同步滑块（同时回写格式化文本）
        temperature_text.change(
            on_temperature_text_change,
            inputs=temperature_text,
            outputs=[temperature_slider, temperature_text],
        )

        # ---- 账户设置区事件 ----
        # 模型下拉选择 -> 自动回填【模型名称】+【接口地址】两个输入框
        # （小白用户选完模型后 base_url 自动带出，无需手动查）
        model_dropdown.change(
            on_model_selected,
            inputs=model_dropdown,
            outputs=[model_name_box, base_url_box],
        )
        # 保存账户：校验 + 写入 llm_config.json + 绿色/红色提示卡片
        save_account_btn.click(
            save_account_from_ui,
            inputs=[api_key_box, base_url_box, model_name_box, serp_api_box],
            outputs=account_msg_html,
        )
        # 页面加载时：把已有配置回填到表单（便于二次打开不用重填）
        demo.load(
            load_account_to_ui,
            inputs=[],
            outputs=[api_key_box, base_url_box, model_name_box, serp_api_box, account_banner],
        )

        # 开始生成按钮：generator 分 3 步输出
        #   第1次 yield：禁用按钮 + 显示 loading + 蓝色信息卡片
        #   第2次 yield：恢复按钮 + 隐藏 loading + 结果卡片（成功绿/错误红）+ 搜索小字提示
        # 中间业务中的任意异常都会被捕获（并映射为友好中文提示），保证 UI 必定恢复
        generate_btn.click(
            on_generate_click,
            inputs=[
                template_file,
                main_resource,
                spec_file,
                secondary_resource,
                temperature_slider,
                extra_requirements,
            ],
            outputs=[
                generate_btn,
                loading_html,
                result_html,
                search_tip_html,
                download_file,
                generate_diff_html,
            ],
        )

        # 多次修订按钮：generator 分 2 步输出
        #   第1次 yield：禁用按钮 + 显示修订 loading（防重复点击）
        #   第2次 yield：恢复按钮 + 隐藏 loading + 修订结果卡片 + 修订下载文件
        revise_btn.click(
            on_revise_click,
            inputs=[revise_requirement, temperature_slider],
            outputs=[
                revise_btn,
                revise_loading_html,
                revise_msg_html,
                revise_download_file,
                revise_diff_html,
            ],
        )

    return demo


# ============================================================
# 程序入口
# ============================================================
def main():
    """
    程序主入口。

    流程（含 exe 打包适配）：
    1. 初始化日志：控制台 + log.txt 文件双输出
    2. 检测程序运行目录写入权限：无权限 → 弹窗提示并退出，
       避免后续 llm_config.json / log.txt / 生成结果文件无法落盘
    3. 初始化账户配置文件（不存在则自动生成空白模板）
    4. 构建并启动 Gradio 界面
    """
    # ---------- 第 0 步：无控制台环境兜底（--windowed 打包的 exe） ----------
    # PyInstaller 使用 --windowed 时没有控制台窗口，sys.stdout / sys.stderr
    # 为 None。Gradio 启动时 uvicorn 初始化日志格式器会调用 isatty()，
    # 对 None 调用会抛 AttributeError: 'NoneType' object has no attribute
    # 'isatty'，导致 exe 启动即崩。
    # 这里把 None 的 stdout/stderr 替换为指向 os.devnull 的文件对象，
    # 让 uvicorn 拿到"非 None、可 isatty()"的输出对象；源码运行不受影响。
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    # ---------- 第 1 步：初始化日志（控制台 + log.txt） ----------
    setup_logging()

    # ---------- 第 2 步：目录写入权限自检（exe 首次启动等场景） ----------
    if not check_write_permission():
        _show_message_box(WRITE_PERMISSION_TIP)
        sys.exit(1)  # 无权限直接退出，不继续启动界面

    # ---------- 第 3 步：确保账户配置文件存在 ----------
    ensure_config()

    # ---------- 第 4 步：构建并启动界面（绑定本机地址，浏览器自动打开） ----------
    demo = build_ui()
    logger.info("程序启动完成，请在浏览器访问 http://127.0.0.1:7860")
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
    )


if __name__ == "__main__":
    main()