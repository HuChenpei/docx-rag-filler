# -*- coding: utf-8 -*-
"""
LLM 客户端（阶段4）

读取 llm_config.json 中第一个有效账户，调用 OpenAI 兼容的
/chat/completions 接口，为模板占位符生成填充内容。

实现要点：
- 使用 Python 标准库 urllib，避免新增第三方依赖（便于最终单 exe 打包）
- temperature 区间自动注入约束提示：
    <=0.2          高严谨模式：尽量引用原文，禁止编造；
                   无参考资料时输出【无相关资料，无法填充】
    0.2 < t < 0.7  允许归纳总结，禁止编造不存在的政策、数据
    >=0.7          允许适度润色创作，但禁止凭空编造条文
- 【额外自定义要求】拼接到系统提示词末尾，拥有全局最高优先级，覆盖全部默认规则
- 完整异常分类（阶段4）：
    断网 / 超时 / 连接失败 / 401 鉴权 / 429 限流 / 5xx 服务端异常，
    统一抛 LLMRequestError（message 为友好中文提示），原始异常进异常链
- safe_web_search 联网搜索守卫：任何异常不中断任务，返回 None 由 UI 小字提示
"""

import json
import logging
import re
import socket
import urllib.request
from urllib.error import HTTPError, URLError

logger = logging.getLogger("gongwen_tool.llm_client")


class LLMRequestError(Exception):
    """
    LLM 接口调用异常（阶段4）。

    message 为面向用户的友好中文提示，可直接用于界面弹窗；
    原始异常通过异常链保留，控制台由调用方 logger.exception 打印完整堆栈。
    """

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message

# temperature 三区间约束提示（注入系统提示词）
HIGH_STRICT_TIP = (
    "高严谨模式：必须尽量引用参考资料原文，禁止编造任何信息；"
    "若没有参考资料，请直接输出【无相关资料，无法填充】。"
)
MID_TIP = "允许对参考资料进行归纳总结，但禁止编造参考资料中不存在的政策、数据。"
CREATIVE_TIP = "允许适度润色与创作，但禁止凭空编造条文、政策或数据。"

# LLM 接口超时时间（秒）
REQUEST_TIMEOUT = 120

# ⚠️【重试副作用提醒】（加固点 2.2）
# 后续扩展业务时需要【人工区分】哪些操作禁止重试：
# - 可安全重试：纯读取 / 幂等操作（LLM 文本生成、RAG 检索、读取文件）
#   重复调用不会产生副作用，可放心重试。
# - 禁止重试：非幂等操作（下单、扣费、发消息、写数据库、创建外部资源等），
#   若此类操作失败后盲目重试，可能造成重复执行带来副作用。
# 本项目当前所有 LLM 调用均为“文本生成”，可安全重试；
# 若未来接入会产生副作用的接口，必须在调用处显式标记不可重试。


# ============================================================
# 配置读取
# ============================================================
def load_first_valid_account(config_path: str) -> dict | None:
    """
    读取 llm_config.json 中第一个有效账户。

    有效 = 同时具备 api_key / base_url / model_name。
    无有效配置返回 None（主流程将退化为直接使用 RAG 检索片段，保证流程可跑通）。
    """
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception as e:
        logger.warning("读取 llm_config.json 失败：%s", e)
        return None

    for acc in cfg.get("accounts", []):
        if acc.get("api_key") and acc.get("base_url") and acc.get("model_name"):
            return acc
    logger.warning("llm_config.json 中未找到有效账户（需同时配置 api_key/base_url/model_name）")
    return None


# ============================================================
# 提示词构造
# ============================================================
def build_system_prompt(account: dict, temperature: float, extra_requirements: str) -> str:
    """
    构造系统提示词。

    结构：
    1. 基础角色指令
    2. 根据 temperature 区间注入对应约束提示
    3. 【额外自定义要求】拼接到末尾，拥有全局最高优先级，覆盖全部默认规则
    """
    # 1) 基础角色指令
    base = (
        "你是一名专业的文档写作助手。请根据下面提供的【参考资料】，"
        "为模板占位符生成恰当的填充内容。"
        "输出只包含填充内容本身，不要解释、不要重复占位符名称、不要输出任何多余文字。"
    )

    # 2) temperature 区间约束
    if temperature <= 0.2:
        constraint = HIGH_STRICT_TIP
    elif temperature < 0.7:
        constraint = MID_TIP
    else:
        constraint = CREATIVE_TIP

    system = f"{base}\n{constraint}"

    # 3) 额外自定义要求：全局最高优先级，拼在末尾
    if extra_requirements and extra_requirements.strip():
        system += (
            "\n\n【用户的额外自定义要求（全局最高优先级，必须无条件遵守，覆盖以上全部默认规则）】\n"
            + extra_requirements.strip()
        )
    return system


def parse_llm_json_output(raw_text: str) -> dict:
    """
    解析 LLM 返回的 JSON（加固点 2.1：兼容脏输出）。

    大模型常见的脏输出场景：
    1. markdown 包裹：```json\n{...}\n``` 或 ```\n{...}\n```
    2. 前后多余说明文字：如「好的，结果如下：{...}」
    3. 截断残缺 JSON：如 {...  "key": "v  （末尾缺失，无法完整解析）

    容错策略（按优先级）：
    a) 直接 json.loads
    b) 剥离 markdown 代码块围栏（```json / ```）后解析
    c) 截取首个 { 到最后一个 } 的最长子串后解析
    d) 全部失败 → 抛出 ValueError（由上层统一兜底，不返回残缺数据）

    参数:
        raw_text: LLM 返回的原始文本

    返回:
        解析成功的 dict

    异常:
        ValueError: 无法从脏输出中还原出合法 JSON
    """
    # 情况 a：直接解析
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("LLM 返回内容为空，无法解析 JSON")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 情况 b：剥离 markdown 代码块围栏
    # 兼容 ```json ... ``` 与 ``` ... ``` 两种包裹
    md_pattern = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
    md_match = md_pattern.search(text)
    if md_match:
        candidate = md_match.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # 情况 c：截取首个 { 到最后一个 } 之间的子串（容忍前后多余文字 / 部分截断）
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # 情况 d：仍无法解析，抛出明确错误由上层处理
    # 注意：这里【不】返回截断的残缺 dict，避免下游拿到半截数据继续处理
    raise ValueError("LLM 返回的 JSON 无法解析（可能截断或格式异常）")


def build_user_prompt(placeholder: str, context_texts: list) -> str:
    """
    构造用户提示词：占位符名称 + 按优先级排列的参考资料。
    """
    parts = [f"占位符名称：{placeholder}"]
    if context_texts:
        parts.append("参考资料：")
        for i, ctx in enumerate(context_texts, 1):
            # 截断过长片段，避免提示词无限膨胀
            parts.append(f"[资料{i}] {ctx[:500]}")
    else:
        parts.append("参考资料：无")
    return "\n".join(parts)


# ============================================================
# 接口调用
# ============================================================
def _classify_llm_error(e: Exception) -> LLMRequestError:
    """
    将 urllib 调用产生的各类异常分类为 LLMRequestError（带友好中文提示）。

    分类规则（阶段4）：
    - HTTP 401          → API 密钥鉴权失败
    - HTTP 429          → 接口请求限流
    - HTTP >= 500       → 大模型服务端返回异常
    - 超时 / 连接失败   → 无法连接 LLM 接口（核对 base_url / 防火墙 / 代理）
    - 底层 ConnectionError → 本机网络异常（断网）
    原始异常通过 from e 保留在异常链中，供控制台打印完整堆栈。
    """
    # HTTP 状态码分类
    if isinstance(e, HTTPError):
        if e.code == 401:
            return LLMRequestError("API密钥鉴权失败，请检查api_key是否填写正确")
        if e.code == 429:
            return LLMRequestError("接口请求限流，请稍后重试")
        if e.code >= 500:
            return LLMRequestError("大模型服务端返回异常，请稍后重试")
        return LLMRequestError(
            f"无法连接LLM接口，请核对base_url、检查防火墙、代理设置（HTTP {e.code}）"
        )

    # 请求超时
    if isinstance(e, (TimeoutError, socket.timeout)):
        return LLMRequestError(
            "无法连接LLM接口，请核对base_url、检查防火墙、代理设置"
        )

    # urllib 网络错误：底层原因在 e.reason 中
    if isinstance(e, URLError):
        reason = getattr(e, "reason", None)
        # 本机断网：底层为连接类异常（连接被拒/重置/其他 socket 错误）
        if isinstance(reason, ConnectionError) or isinstance(reason, OSError):
            return LLMRequestError("本机网络异常，请检查电脑网络是否连通")
        return LLMRequestError(
            "无法连接LLM接口，请核对base_url、检查防火墙、代理设置"
        )

    # 其余未知网络异常统一归为连接失败
    return LLMRequestError("无法连接LLM接口，请核对base_url、检查防火墙、代理设置")


def chat_complete(account: dict, system_prompt: str, user_prompt: str, temperature: float) -> str:
    """
    调用 OpenAI 兼容的 /chat/completions 接口，返回模型生成文本。

    异常（阶段4）：
    调用过程中所有网络 / HTTP / JSON 解析异常都会被分类为
    LLMRequestError 抛出（message 为友好中文），由上层统一弹窗提示；
    控制台完整堆栈由上层 logger.exception 打印。

    参数:
        account:       有效账户配置（api_key / base_url / model_name）
        system_prompt: 系统提示词
        user_prompt:   用户提示词
        temperature:   采样温度（0.01~1.0）

    返回:
        模型生成的纯文本内容（已去除首尾空白）
    """
    base_url = account["base_url"].rstrip("/")
    # 兼容 base_url 已带 /chat/completions 的情况
    if base_url.endswith("/chat/completions"):
        url = base_url
    else:
        url = base_url + "/chat/completions"

    payload = {
        "model": account["model_name"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": float(temperature),
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {account['api_key']}",
        },
        method="POST",
    )

    logger.info(
        "调用 LLM：model=%s，temperature=%.3f", account["model_name"], float(temperature)
    )
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except json.JSONDecodeError as e:
        # 服务端返回内容不是合法 JSON，视为服务端异常
        raise LLMRequestError("大模型服务端返回异常，请稍后重试") from e
    except Exception as e:
        # 其余全部网络 / HTTP / 超时异常统一分类（含 401/429/5xx）
        raise _classify_llm_error(e) from e

    content = data["choices"][0]["message"]["content"]
    return (content or "").strip()


def safe_web_search(account: dict, query: str) -> list:
    """
    联网搜索守卫（SerpAPI，阶段4预留框架）。

    规则：
    - 未配置 serp_api_key：不发起搜索，返回空列表（视为正常跳过，不提示）
    - 搜索过程中任何异常：不中断整体任务，仅记录 warning，返回 None，
      由上层 UI 以页面小字提示「联网搜索不可用，已跳过搜索，仅使用本地文档」
    - 正常无结果时返回空列表

    注意：SerpAPI 实际搜索调用将在后续阶段接入，当前仅提供异常兜底框架。
    """
    if account is None or not account.get("serp_api_key"):
        return []
    try:
        # TODO 后续阶段：接入 SerpAPI 实际搜索调用
        logger.info("联网搜索：query=%s（SerpAPI 实际调用将在后续阶段接入）", query)
        return []
    except Exception as e:
        # 搜索失败不中断整体任务，交给 UI 小字提示
        logger.warning("联网搜索不可用，已跳过搜索，仅使用本地文档：%s", e)
        return None
