# -*- coding: utf-8 -*-
"""
内存向量检索库（阶段5）

基于 Chroma 的内存模式（Ephemeral）：每次生成任务新建独立向量库，
任务结束调用 close() 立即销毁，绝不写入磁盘。

向量化使用 sentence-transformers 的 all-MiniLM-L6-v2 模型，
模型本身做模块级懒加载单例（避免多次任务重复加载大模型）。

文档切片 metadata 标记：
- main       （主要资源）
- spec       （规范文件）
- secondary  （次要资源）

检索优先级：main > spec > secondary

阶段5 打包适配：
- 模型作为资源嵌入 exe（build.bat 通过 --add-data 打包 models/ 目录）
- _resolve_model_path 区分源码运行 / exe 打包环境，
  exe 内优先从 sys._MEIPASS 读取内嵌模型资源
"""

import logging
import os
import sys
import threading

# ============================================================
# HuggingFace 下载镜像配置（避免 huggingface.co 连接超时）
# ============================================================
# 必须在【导入 sentence_transformers 之前】设置环境变量，
# huggingface_hub 在导入/首次请求时会读取该变量决定下载端点。
# 仅在用户未显式设置时使用国内镜像，保证可自定义覆盖。
# ⚠️【正式打包 exe 交付提醒】
# 建议把 all-MiniLM-L6-v2 模型完整下载到本地目录（如 models/all-MiniLM-L6-v2），
# 打包时通过 build.bat 的 --add-data 内嵌进 exe（见 _resolve_model_path），
# 运行时代码会优先使用本地/内嵌路径，避免依赖外网下载模型。
if "HF_ENDPOINT" not in os.environ:
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

logger = logging.getLogger("gongwen_tool.vector_store")

# metadata 标记的检索优先级（越靠前越优先）
SOURCE_PRIORITY = ["main", "spec", "secondary"]

# ============================================================
# RAG 检索配置（加固点 3.1：顶层常量，便于使用者直接调参）
# ============================================================
DEFAULT_EMBED_MODEL = "BAAI/bge-small-zh-v1.5"   # 中文优化；英文基线用 sentence-transformers/all-MiniLM-L6-v2
DEFAULT_TOP_K = 5  # 每个类别（main/spec/secondary）默认检索条数
# 相似度阈值：None 表示不启用距离过滤（保持原行为）；
# 若需过滤低相关片段，可设为数值（如 1.2），仅返回距离 <= 阈值的片段。
SIMILARITY_THRESHOLD = None

# 线程锁：防止 Gradio 并发请求时重复初始化大模型
_model_lock = threading.Lock()
_model = None


def _resolve_model_path() -> str:
    """解析向量模型名 / 本地路径。

    升级说明（原版写死 all-MiniLM-L6-v2，是**英文模型**，中文语义很弱）：
        现在通过环境变量 EMBED_MODEL 切换，默认 bge-small-zh-v1.5（中文优化）。
        想跑英文基线做对比时：EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2

    优先级：
        1. PyInstaller 内嵌资源 sys._MEIPASS/models/<name>
        2. exe 同级 models/<name>
        3. 源码目录 models/<name>（离线，稳定）
        4. 直接用模型名，由 fastembed 从 HF 缓存加载（缺失时联网下载，受 HF_ENDPOINT 控制）
    """
    model_name = os.getenv("EMBED_MODEL", DEFAULT_EMBED_MODEL)
    short = model_name.split("/")[-1]

    base = os.path.dirname(os.path.abspath(__file__))

    # 1) exe 打包环境：内嵌资源
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        p = os.path.join(meipass, "models", short)
        if os.path.isdir(p):
            logger.info("使用内嵌模型目录：%s", p)
            return p

    # 2) exe 同级 models 目录
    exe_dir = os.path.dirname(os.path.abspath(sys.executable))
    p = os.path.join(exe_dir, "models", short)
    if os.path.isdir(p):
        logger.info("使用 exe 同级模型目录：%s", p)
        return p

    # 3) 源码目录 models/
    p = os.path.join(base, "models", short)
    if os.path.isdir(p):
        logger.info("使用项目本地模型目录：%s", p)
        return p

    # 4) 交给 fastembed 按名字加载
    logger.info("本地未找到 %s，使用模型名由 fastembed 加载", short)
    return model_name


class _FastEmbedAdapter:
    """把 fastembed 包装成 sentence-transformers 的调用习惯。

    原调用方写的是 model.encode([...]).tolist()，
    这里返回一个内有 .tolist() 的轻量对象，避免改动 MemoryVectorStore。
    """

    def __init__(self, model_path: str):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_path)
        logger.info("fastembed 模型已加载：%s", model_path)

    def encode(self, texts, normalize_embeddings=True):
        import numpy as np

        vecs = list(self._model.embed(list(texts)))
        arr = np.asarray(vecs, dtype="float32")
        if normalize_embeddings:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            arr = arr / norms
        return _Arr(arr)


class _Arr:
    """最小化的 ndarray 包装：只需要 .tolist()。"""

    def __init__(self, arr):
        self._arr = arr

    def tolist(self):
        return self._arr.tolist()

    def __len__(self):
        return len(self._arr)


def _get_model():
    """模块级懒加载单例。

    后端选择：
        EMBED_BACKEND=fastembed（默认）→ ONNX，无需 PyTorch
        EMBED_BACKEND=st              → 原来的 sentence-transformers
    """
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                model_path = _resolve_model_path()
                backend = os.getenv("EMBED_BACKEND", "fastembed").lower()

                if backend == "st":
                    from sentence_transformers import SentenceTransformer

                    logger.info("加载 sentence-transformers 模型：%s……", model_path)
                    _model = SentenceTransformer(model_path)
                else:
                    logger.info("加载 fastembed 模型：%s……", model_path)
                    _model = _FastEmbedAdapter(model_path)
                logger.info("向量模型加载完成")
    return _model


class MemoryVectorStore:
    """
    内存向量库封装（任务级生命周期）。

    用法：
        with MemoryVectorStore() as store:
            store.add_file("资料.docx", source="main")
            results = store.query("检索问题", top_k=5)
        # 离开 with 块即自动销毁向量库
    """

    def __init__(self):
        import chromadb

        # Chroma 默认 Client() 即内存模式（Ephemeral），不会持久化到磁盘
        self._client = chromadb.Client(
            chromadb.config.Settings(anonymized_telemetry=False)
        )
        self._collection = self._client.create_collection("task_docs")
        self._counter = 0  # 用于生成全局唯一的 chunk id
        logger.info("已创建内存向量库（本次任务专用，任务结束后销毁，不写入磁盘）")

    # ============================================================
    # 写入
    # ============================================================
    def add_file(self, file_path: str, source: str) -> int:
        """
        解析文件 → 切片 → 打上 metadata 标记 → 写入内存向量库。

        参数:
            file_path: 待解析的文件路径（txt/md/pdf/docx/xlsx/xls）
            source:   metadata 标记，取值 main / spec / secondary

        返回:
            写入的文本块（chunk）数量
        """
        if source not in SOURCE_PRIORITY:
            raise ValueError(
                f"非法的 metadata 标记：{source}（应为 {SOURCE_PRIORITY}）"
            )

        # 延迟导入 doc_parser，避免与主流程解耦
        from doc_parser import extract_text, slice_text, check_images

        # 0) 图片检测：若文档内嵌图片，明确提示"该文件中有图片无法识别"
        #    （图片内容不会参与解析/检索，仅提取文字；此处仅为告知用户）
        image_count = check_images(file_path)
        if image_count > 0:
            logger.warning(
                "文件 %s 中包含 %d 张图片，图片内容无法识别，已自动忽略，仅提取文字",
                os.path.basename(file_path),
                image_count,
            )

        # 1) 提取全文（不支持的格式会抛 ValueError，损坏/加密会抛 RuntimeError）
        text = extract_text(file_path)
        # 2) 切片
        chunks = slice_text(text)
        if not chunks:
            logger.warning("文件 %s 未提取到有效文本，跳过入库", file_path)
            return 0

        # 3) 计算向量（手动计算后交给 Chroma，绕开版本相关的 embedding 函数接口）
        model = _get_model()
        embeddings = model.encode(chunks).tolist()

        # 4) 组装 id 与 metadata，写入向量库
        ids = [f"{source}_{self._counter + i}" for i in range(len(chunks))]
        metadatas = [{"source": source} for _ in chunks]
        self._collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        self._counter += len(chunks)
        logger.info("文件 %s（%s）已入库，切片 %d 个", file_path, source, len(chunks))
        return len(chunks)

    def count(self) -> int:
        """返回向量库中的文本块总数。"""
        return self._collection.count()

    # ============================================================
    # 检索（main > spec > secondary 优先级）
    # ============================================================
    def query(self, query_text: str, top_k: int = DEFAULT_TOP_K) -> list:
        """
        按优先级 main > spec > secondary 检索。

        top_k / 相似度阈值读取模块顶层常量（加固点 3.1）：
        - DEFAULT_TOP_K：每个类别检索条数
        - SIMILARITY_THRESHOLD：距离阈值过滤（None 表示不过滤）

        实现方式：对每个类别单独查询 top_k 条，按优先级拼接结果并去重；
        同一类别内部按向量距离升序（相似度最高在前）。

        返回:
            [(文本, metadata, 距离), ...]
        """
        if self._collection.count() == 0:
            return []

        model = _get_model()
        q_emb = model.encode([query_text]).tolist()

        results = []
        seen = set()
        for source in SOURCE_PRIORITY:
            # 某类别数量不足 top_k 时 Chroma 会抛错，捕获后跳过继续下一类别
            try:
                res = self._collection.query(
                    query_embeddings=q_emb,
                    n_results=top_k,
                    where={"source": source},
                    include=["documents", "metadatas", "distances"],
                )
            except Exception as e:
                logger.warning("检索类别 %s 时出现异常（跳过）：%s", source, e)
                continue

            docs = (res.get("documents") or [[]])[0] or []
            metas = (res.get("metadatas") or [[]])[0] or []
            dists = (res.get("distances") or [[]])[0] or []

            for doc, meta, dist in zip(docs, metas, dists):
                # 相似度阈值过滤：启用且距离超过阈值时丢弃该片段
                if SIMILARITY_THRESHOLD is not None and dist > SIMILARITY_THRESHOLD:
                    continue
                if doc in seen:
                    continue
                seen.add(doc)
                results.append((doc, meta, dist))
        return results

    # ============================================================
    # 销毁
    # ============================================================
    def close(self):
        """销毁当前内存向量库，释放资源（内存模式不会产生任何磁盘文件）。"""
        try:
            if self._collection is not None:
                self._client.delete_collection(self._collection.name)
        except Exception as e:
            logger.warning("销毁向量库时出现异常（可忽略）：%s", e)
        finally:
            # 断开引用，便于 GC 立即回收内存
            self._collection = None
            self._client = None
            logger.info("内存向量库已销毁")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False