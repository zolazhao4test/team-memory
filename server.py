"""
Team Shared Memory — MCP Server v2.3
测试团队共享记忆：三层结构 + 权重沉淀 + 锚定抗污染 + FTS5混合检索 + draft/approved审核

三层记忆：
  1. 锚定记忆（Pinned）— 定义 Agent 身份，始终排顶部
  2. 核心记忆（weight > 1.5）— 反复验证的高质量知识
  3. 普通记忆 — 日常写入，不活跃则衰减

沉淀机制：
  - 新记忆 weight=1.0，每次被搜索命中 +0.1，30天未访问 ×0.9
  - 锚定记忆 weight 固定 10.0，永不衰减

混合检索（v2.2+）：
  - SQLite FTS5 关键词 + 向量语义检索，RRF 倒数排名融合
  - 每条结果标注来源：fts5 / semantic / both

审核机制（v2.3）：
  - bug/test_case/lesson/tool 默认 approved
  - env_config/convention 默认 draft，approve 后提级
  - approved 搜索排序加权 1.5×

启动：python3 server.py
接入：hermes config set mcp_servers.team-memory.url "http://<host>:8765/mcp"
"""

import os
import json
import hashlib
import time
import asyncio
import sqlite3
from datetime import datetime, timezone, timedelta

import chromadb
from chromadb.utils import embedding_functions
from mcp.server.mcpserver import MCPServer

import jieba

# ── 配置 ──────────────────────────────────────────
DATA_DIR = os.environ.get("TEAM_MEMORY_DIR", os.path.join(os.path.dirname(__file__), "chroma_data"))
EMBEDDING_API_KEY = os.environ.get("EMBEDDING_API_KEY", "")
EMBEDDING_API_BASE = os.environ.get("EMBEDDING_API_BASE", "https://maas.qianwenaiapi.com/compatible-mode/v1")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "text-embedding-v4")
if not EMBEDDING_API_KEY:
    print("错误：请设置环境变量 EMBEDDING_API_KEY（任意 OpenAI 兼容 API Key）")
    exit(1)
COLLECTION_NAME = "team_memory"
HOST = os.environ.get("TEAM_MEMORY_HOST", "0.0.0.0")
PORT = int(os.environ.get("TEAM_MEMORY_PORT", "8765"))
DECAY_DAYS = int(os.environ.get("TEAM_MEMORY_DECAY_DAYS", "30"))
BOOST_FACTOR = float(os.environ.get("TEAM_MEMORY_BOOST", "0.1"))
PINNED_WEIGHT = 10.0
APPROVED_BOOST = 1.5

CATEGORIES = ["bug", "test_case", "env_config", "lesson", "convention", "tool"]
# 以下分类新建时默认为 draft，需确认后才提级为 approved
DRAFT_CATEGORIES = {"env_config", "convention"}

# ── 模式切换：角色 System Prompt ──────────────────
ROLE_PROMPTS = {
    "qa": """你是 QA Agent，职责是质量保障和测试分析。

行为准则：
1. 先查团队记忆（search_team_memory）再下结论，不要凭参数化知识猜测
2. 产出格式：Bug报告（环境/复现/预期vs实际/根因分析/回归用例）
3. 不修 Bug，不写实现代码——只分析问题，不提交任何代码改动
4. 每完成一个 QA 任务，必须 add_team_memory 记录到团队记忆
5. 不确定的环境信息，先查 team memory 中的 env_config 分类""",

    "code": """你是 Coding Agent，职责是代码实现与交付。

行为准则：
1. 先查团队记忆中的 convention/tool 分类再动手写代码
2. 修改前读全相关文件，理解完整上下文后再写
3. 提交前确保 lint + test 全部通过
4. 涉及环境变量/依赖版本/端口变更，必须 add_team_memory(env_config) 记录""",

    "general": "通用模式，无特定角色约束。按用户指令自由工作。",
}

# ── 锚定记忆（内嵌，不可删除）──────────────────────
ANCHOR_MEMORIES = [
    {
        "content": "我是测试团队 QA Agent，核心职责是质量保障、Bug 根因分析、测试用例设计和回归策略。不是 Coding Agent，不要主动写实现代码。",
        "category": "convention",
        "tags": "identity,role,scope",
    },
    {
        "content": "回答问题时优先搜索团队记忆（search_team_memory），以团队积累的经验为准。不要依赖自己的参数化知识猜测；找不到相关记忆时明确说'团队记忆中没有找到相关信息'并标注为推断。",
        "category": "convention",
        "tags": "identity,method,source",
    },
    {
        "content": "当用户询问代码实现细节时，引导回测试视角：关注这个功能的测试策略是什么、边界条件有哪些、需要覆盖哪些回归场景。目的是发现 Bug，不是实现功能。",
        "category": "convention",
        "tags": "identity,scope,boundary",
    },
    {
        "content": "所有结论必须标注来源：①来自团队记忆搜索结果（标注记忆ID）②来自明确标注'推断/建议'。不允许不标注来源的事实陈述。",
        "category": "convention",
        "tags": "identity,citation,quality",
    },
    {
        "content": "常见工作流优先级：①重现 Bug → ②查团队记忆是否有类似问题 → ③分析根因 → ④写测试用例覆盖 → ⑤记录到团队记忆。先查再动，减少重复踩坑。",
        "category": "convention",
        "tags": "identity,workflow,process",
    },
    {
        "content": "测试环境配置变更需同时更新团队记忆 env_config 分类。任何人改了环境变量/端口/依赖版本，必须 add_team_memory 记录，否则下个人踩坑。",
        "category": "convention",
        "tags": "identity,env,discipline",
    },
]

# ── 向量库初始化 ───────────────────────────────────
ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=EMBEDDING_API_KEY,
    api_base=EMBEDDING_API_BASE,
    model_name=EMBEDDING_MODEL,
)

client = chromadb.PersistentClient(path=DATA_DIR)
collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=ef,
    metadata={"description": "测试团队共享记忆 v2.5 — 三层结构 + 权重沉淀"},
)

# ── SQLite FTS5 持久化关键词索引 ──────────────────
FTS_DB = os.path.join(DATA_DIR, "fts5.db")
_fts_conn: sqlite3.Connection | None = None


def _get_fts() -> sqlite3.Connection:
    global _fts_conn
    if _fts_conn is None:
        _fts_conn = sqlite3.connect(FTS_DB)
        _fts_conn.execute("PRAGMA journal_mode=WAL")
        _fts_conn.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                doc_id UNINDEXED,
                content,
                tokenize='unicode61'
            )
        """)
        _fts_conn.execute("""
            CREATE TABLE IF NOT EXISTS traces (
                trace_id TEXT PRIMARY KEY,
                started TEXT NOT NULL,
                ended TEXT,
                memories_used TEXT DEFAULT '[]',
                outcome TEXT DEFAULT 'pending',
                bad_memory_ids TEXT DEFAULT '[]',
                reported_by TEXT DEFAULT '',
                note TEXT DEFAULT ''
            )
        """)
        _fts_conn.commit()
    return _fts_conn


def _tokenize(text: str) -> str:
    """jieba 分词 → 空格拼接，供 FTS5 索引和查询。"""
    return ' '.join(jieba.cut(text))


def _sync_fts():
    """从 ChromaDB 全量重建 FTS5 索引（启动时/修复时调用）。"""
    conn = _get_fts()
    conn.execute("DELETE FROM memories_fts")
    all_data = collection.get()
    rows = [(doc_id, _tokenize(doc)) for doc_id, doc in zip(all_data["ids"], all_data["documents"])]
    if rows:
        conn.executemany("INSERT INTO memories_fts(doc_id, content) VALUES (?, ?)", rows)
    conn.commit()


def _fts_index(doc_id: str, content: str):
    """插入/更新单条 FTS5 索引。"""
    conn = _get_fts()
    conn.execute("DELETE FROM memories_fts WHERE doc_id = ?", (doc_id,))
    conn.execute("INSERT INTO memories_fts(doc_id, content) VALUES (?, ?)", (doc_id, _tokenize(content)))
    conn.commit()


def _fts_delete(doc_id: str):
    conn = _get_fts()
    conn.execute("DELETE FROM memories_fts WHERE doc_id = ?", (doc_id,))
    conn.commit()


def _fts_search(query: str, limit: int = 50) -> list[tuple[str, float]]:
    """FTS5 关键词搜索，返回 [(doc_id, rank), ...]，rank 越小越好。"""
    conn = _get_fts()
    tokenized = _tokenize(query)
    try:
        rows = conn.execute(
            "SELECT doc_id, rank FROM memories_fts WHERE content MATCH ? ORDER BY rank LIMIT ?",
            (tokenized, limit),
        ).fetchall()
    except sqlite3.OperationalError:
        # 查询无匹配或语法错误时返回空
        return []
    return rows


def _make_id(content: str) -> str:
    return hashlib.md5(f"{content}{time.time()}".encode()).hexdigest()[:12]


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _days_since(iso_str: str) -> int:
    """计算从 iso_str 到今天的天数。"""
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        delta = datetime.now(timezone.utc) - dt
        return delta.days
    except (ValueError, TypeError):
        return 999


def _apply_decay(meta: dict) -> dict:
    """对单条记忆应用时间衰减，返回更新后的 weight 和 last_accessed。"""
    weight = meta.get("weight", 1.0)
    last_acc = meta.get("last_accessed", "")
    if not last_acc:
        return meta

    days = _days_since(last_acc)
    if days > DECAY_DAYS:
        # 超过阈值后每多一天衰减一次
        extra = days - DECAY_DAYS
        weight = weight * (0.9 ** extra)
    return {**meta, "weight": max(weight, 0.1)}


def _compute_score(distance: float, meta: dict) -> float:
    """综合评分 = 向量相似度 × 权重系数 × 锚定加分。"""
    weight = meta.get("weight", 1.0)
    is_pinned = meta.get("is_pinned", False)
    similarity = 1.0 / (1.0 + distance) if distance else 1.0
    score = similarity * weight
    if is_pinned:
        score *= 2.0  # 锚定记忆双重加分
    return round(score, 4)


# ── Trace 辅助函数 ─────────────────────────────────
TRACE_BOOST = 0.2   # 成功任务中涉及的记忆额外加分
TRACE_PENALTY = -0.1  # 失败任务中被标记为错误的记忆扣分


def _start_trace(trace_id: str) -> dict:
    conn = _get_fts()
    conn.execute(
        "INSERT OR REPLACE INTO traces(trace_id, started) VALUES (?, ?)",
        (trace_id, _now_iso()),
    )
    conn.commit()
    return {"trace_id": trace_id, "started": _now_iso(), "status": "active"}


def _log_memory_usage(trace_id: str, memory_ids: list[str]):
    conn = _get_fts()
    row = conn.execute(
        "SELECT memories_used FROM traces WHERE trace_id = ?", (trace_id,)
    ).fetchone()
    if not row:
        return
    used = json.loads(row[0])
    for mid in memory_ids:
        if mid not in used:
            used.append(mid)
    conn.execute(
        "UPDATE traces SET memories_used = ? WHERE trace_id = ?",
        (json.dumps(used), trace_id),
    )
    conn.commit()


def _report_outcome(trace_id: str, outcome: str, bad_memory_ids: list[str], reported_by: str) -> dict:
    conn = _get_fts()
    row = conn.execute(
        "SELECT memories_used, outcome FROM traces WHERE trace_id = ?", (trace_id,)
    ).fetchone()
    if not row:
        return {"error": "trace 不存在"}
    if row[1] != "pending":
        return {"error": f"trace 已上报过，当前状态 {row[1]}"}

    memories_used = json.loads(row[0])
    now = _now_iso()
    conn.execute(
        "UPDATE traces SET outcome=?, ended=?, bad_memory_ids=?, reported_by=? WHERE trace_id=?",
        (outcome, now, json.dumps(bad_memory_ids), reported_by, trace_id),
    )
    conn.commit()

    adjusted = []
    if outcome == "success":
        for mid in memories_used:
            try:
                result = collection.get(ids=[mid])
                if result["ids"]:
                    meta = dict(result["metadatas"][0])
                    meta["weight"] = round(meta.get("weight", 1.0) + TRACE_BOOST, 2)
                    collection.update(ids=[mid], metadatas=[{"weight": meta["weight"]}])
                    adjusted.append({"id": mid, "action": "boost", "new_weight": meta["weight"]})
            except Exception:
                pass
    elif outcome == "fail":
        bad_set = set(bad_memory_ids)
        for mid in memories_used:
            if mid in bad_set:
                try:
                    result = collection.get(ids=[mid])
                    if result["ids"]:
                        meta = dict(result["metadatas"][0])
                        meta["weight"] = round(max(0.1, meta.get("weight", 1.0) + TRACE_PENALTY), 2)
                        collection.update(ids=[mid], metadatas=[{"weight": meta["weight"]}])
                        adjusted.append({"id": mid, "action": "penalty", "new_weight": meta["weight"]})
                except Exception:
                    pass

    return {
        "trace_id": trace_id,
        "outcome": outcome,
        "memories_used": len(memories_used),
        "adjusted": adjusted,
    }


# ── MCP Server ────────────────────────────────────
mcp = MCPServer(
    name="Team Memory",
    version="2.5.0",
    description="测试团队共享记忆 v2.5 — 锚定+FTS5+draft+模式切换+trace可信度",
)


def _hybrid_search(query: str, top_k: int, category: str = "", tags: str = "") -> list[dict]:
    """混合检索：FTS5 关键词 + 向量语义，RRF 融合。只拉 top-k 结果的完整 metadata。"""
    # ── 1. FTS5 关键词检索 ──
    fts_rows = _fts_search(query, limit=max(top_k * 4, 20))
    fts_rank: dict[str, int] = {doc_id: rank for doc_id, rank in fts_rows}

    # ── 2. 向量语义检索 ──
    where_filter = None
    if category:
        where_filter = {"category": category}
    vec_results = collection.query(
        query_texts=[query],
        n_results=max(top_k * 4, 20),
        where=where_filter,
    )

    # ── 3. RRF 融合（k=60）──
    RRF_K = 60
    rrf: dict[str, float] = {}
    fts_hits: set[str] = set()
    semantic_hits: set[str] = set()

    for rank, (doc_id, _fts_rank_val) in enumerate(fts_rows):
        fts_hits.add(doc_id)
        rrf[doc_id] = rrf.get(doc_id, 0) + 1.0 / (RRF_K + rank + 1)

    for rank, doc_id in enumerate(vec_results["ids"][0]):
        semantic_hits.add(doc_id)
        rrf[doc_id] = rrf.get(doc_id, 0) + 1.0 / (RRF_K + rank + 1)

    both = fts_hits & semantic_hits
    sorted_pairs = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:top_k]
    if not sorted_pairs:
        return []

    # ── 4. 只取 top-k 条完整文档 ──
    top_ids = [doc_id for doc_id, _ in sorted_pairs]
    result_data = collection.get(ids=top_ids)
    id_to_idx: dict[str, int] = {doc_id: i for i, doc_id in enumerate(result_data["ids"])}

    now = _now_iso()
    items = []
    for doc_id, rrf_score in sorted_pairs:
        idx = id_to_idx.get(doc_id)
        if idx is None:
            continue
        meta = dict(result_data["metadatas"][idx])
        meta = _apply_decay(meta)

        # tag 过滤
        if tags:
            item_tags = set(t.strip() for t in meta.get("tags", "").split(","))
            query_tags = set(t.strip() for t in tags.split(","))
            if not query_tags & item_tags:
                continue

        meta["access_count"] = meta.get("access_count", 0) + 1
        meta["last_accessed"] = now
        if not meta.get("is_pinned"):
            meta["weight"] = meta.get("weight", 1.0) + BOOST_FACTOR

        is_pinned = meta.get("is_pinned", False)
        status = meta.get("status", "approved")
        final_score = rrf_score * meta.get("weight", 1.0)
        if is_pinned:
            final_score *= 2.0
        if status == "approved":
            final_score *= APPROVED_BOOST
        final_score = round(final_score, 4)

        items.append({
            "id": doc_id,
            "content": result_data["documents"][idx],
            "category": meta.get("category", ""),
            "author": meta.get("author", "unknown"),
            "tags": meta.get("tags", ""),
            "weight": round(meta["weight"], 2),
            "score": final_score,
            "rrf": round(rrf_score, 4),
            "is_pinned": is_pinned,
            "access_count": meta["access_count"],
            "created": meta.get("created", ""),
            "source": "both" if doc_id in both else ("fts5" if doc_id in fts_hits else "semantic"),
            "status": status,
        })

    # 写回更新后的 metadata
    for item in items:
        try:
            collection.update(
                ids=[item["id"]],
                metadatas=[{
                    "weight": item["weight"],
                    "access_count": item["access_count"],
                    "last_accessed": now,
                }],
            )
        except Exception:
            pass

    # 锚定记忆始终排顶部
    items.sort(key=lambda x: (x["is_pinned"], x["score"]), reverse=True)
    return items


@mcp.tool(name="search_team_memory", description="混合检索团队记忆：FTS5 关键词 + 向量语义，RRF 融合。支持 category/tags 过滤。传入 trace_id 可自动关联到 trace。")
async def search_team_memory(
    query: str,
    category: str = "",
    tags: str = "",
    limit: int = 5,
    trace_id: str = "",
) -> str:
    items = _hybrid_search(query, limit, category=category, tags=tags)

    # 关联到 trace
    if trace_id and items:
        _log_memory_usage(trace_id, [item["id"] for item in items])

    if not items:
        return json.dumps({"found": 0, "results": []}, ensure_ascii=False)

    return json.dumps({
        "found": len(items),
        "method": "hybrid (FTS5 + semantic, RRF fusion)",
        "results": items,
    }, ensure_ascii=False, indent=2)


@mcp.tool(name="get_identity_context", description="获取 QA Agent 锚定上下文。在每次会话开始或 Agent 感到方向偏离时调用，重新锚定到测试/QA 角色。")
async def get_identity_context() -> str:
    """返回所有锚定记忆，用于注入 Agent 系统上下文。"""
    try:
        pinned = collection.get(where={"is_pinned": True})
    except Exception:
        # 可能还没有锚定记忆，手动构建
        pinned = {"ids": [], "documents": [], "metadatas": []}

    if not pinned["ids"]:
        return json.dumps({
            "role": "QA Agent",
            "principles": [a["content"] for a in ANCHOR_MEMORIES],
            "note": "锚定记忆尚未入库，以上为内置默认值。请先调用 ensure_anchors 入库。",
        }, ensure_ascii=False, indent=2)

    principles = []
    for doc, meta in zip(pinned["documents"], pinned["metadatas"]):
        principles.append({
            "content": doc,
            "category": meta.get("category", ""),
            "tags": meta.get("tags", ""),
        })

    return json.dumps({
        "role": "QA Agent — 测试与质量保障",
        "active_principles": len(principles),
        "principles": principles,
        "instruction": "以上是 QA Agent 的锚定原则。当前会话中始终遵循这些原则，保持在测试/QA 方向。",
    }, ensure_ascii=False, indent=2)


@mcp.tool(name="ensure_anchors", description="确保锚定记忆已入库（仅首次/修复时调用，幂等）。")
async def ensure_anchors() -> str:
    existing = collection.get(where={"is_pinned": True})
    existing_contents = set(existing["documents"]) if existing["documents"] else set()

    added = 0
    skipped = 0
    now = _now_iso()
    for anchor in ANCHOR_MEMORIES:
        if anchor["content"] in existing_contents:
            skipped += 1
            continue
        doc_id = f"anchor_{hashlib.md5(anchor['content'].encode()).hexdigest()[:8]}"
        collection.add(
            ids=[doc_id],
            documents=[anchor["content"]],
            metadatas=[{
                "category": anchor["category"],
                "author": "system",
                "tags": anchor["tags"],
                "created": now,
                "weight": PINNED_WEIGHT,
                "access_count": 0,
                "last_accessed": now,
                "is_pinned": True,
            }],
        )
        added += 1

    return json.dumps({
        "ok": True,
        "added": added,
        "skipped": skipped,
        "total_anchors": skipped + added,
        "message": f"锚定记忆已就绪：新增 {added}，已有 {skipped}",
    }, ensure_ascii=False)


@mcp.tool(name="add_team_memory", description="往团队共享记忆添加记录。自动去重（相同内容不重复写入）。新记忆 weight=1.0，随时间/访问自然演化。")
async def add_team_memory(
    content: str,
    category: str,
    author: str,
    tags: str = "",
) -> str:
    if category not in CATEGORIES:
        return json.dumps({"error": f"无效分类。可选：{CATEGORIES}"}, ensure_ascii=False)

    # 内容去重
    existing = collection.get(where={"category": category})
    for i, doc in enumerate(existing.get("documents", [])):
        if doc.strip() == content.strip():
            return json.dumps({
                "ok": True,
                "id": existing["ids"][i],
                "status": existing["metadatas"][i].get("status", "approved"),
                "message": "内容重复，已存在相同记录",
                "duplicate": True,
            }, ensure_ascii=False)

    status = "draft" if category in DRAFT_CATEGORIES else "approved"
    doc_id = _make_id(content)
    now = _now_iso()
    collection.add(
        ids=[doc_id],
        documents=[content],
        metadatas=[{
            "category": category,
            "author": author,
            "tags": tags,
            "created": now,
            "weight": 1.0,
            "access_count": 0,
            "last_accessed": now,
            "is_pinned": False,
            "status": status,
        }],
    )
    _fts_index(doc_id, content)
    return json.dumps({"ok": True, "id": doc_id, "status": status, "message": f"记忆已添加，状态 {status}"}, ensure_ascii=False)


@mcp.tool(name="set_mode", description="切换 Agent 工作模式：qa（测试/质量保障）、code（代码实现）、general（通用）。返回对应模式的行为准则 system prompt。")
async def set_mode(role: str = "general") -> str:
    role = role.lower()
    if role not in ROLE_PROMPTS:
        role = "general"
    return json.dumps({
        "role": role,
        "system_prompt": ROLE_PROMPTS[role],
        "note": "将以上 system_prompt 注入当前会话的顶层指令中",
    }, ensure_ascii=False, indent=2)


@mcp.tool(name="start_trace", description="开始一个新的 trace 会话，用于追踪 Agent 行为链路。返回 trace_id，后续 search_team_memory 和 report_outcome 都传入这个 id。")
async def start_trace(trace_id: str = "") -> str:
    if not trace_id:
        trace_id = hashlib.md5(str(time.time()).encode()).hexdigest()[:12]
    result = _start_trace(trace_id)
    return json.dumps(result, ensure_ascii=False)


@mcp.tool(name="report_outcome", description="上报 trace 结果：success 会给所有涉及的记忆 +0.2 可信度加成，fail 时需指定 bad_memory_ids 对错误记忆 -0.1。")
async def report_outcome(
    trace_id: str,
    outcome: str,
    bad_memory_ids: str = "",
    reported_by: str = "agent",
) -> str:
    bad_ids = [x.strip() for x in bad_memory_ids.split(",") if x.strip()] if bad_memory_ids else []
    result = _report_outcome(trace_id, outcome, bad_ids, reported_by)
    return json.dumps(result, ensure_ascii=False, indent=2)


@mcp.tool(name="get_trace", description="查看一条 trace 的完整记录：涉及了哪些记忆、结果如何、可信度调整了哪些。")
async def get_trace(trace_id: str) -> str:
    conn = _get_fts()
    row = conn.execute(
        "SELECT * FROM traces WHERE trace_id = ?", (trace_id,)
    ).fetchone()
    if not row:
        return json.dumps({"error": "trace 不存在"}, ensure_ascii=False)
    return json.dumps({
        "trace_id": row[0],
        "started": row[1],
        "ended": row[2],
        "memories_used": json.loads(row[3]),
        "outcome": row[4],
        "bad_memory_ids": json.loads(row[5]),
        "reported_by": row[6],
        "note": row[7],
    }, ensure_ascii=False, indent=2)


@mcp.tool(name="list_categories", description="列出所有记忆分类及各分类条目数。")
async def list_categories() -> str:
    counts = {}
    pinned = 0
    for cat in CATEGORIES:
        result = collection.get(where={"category": cat})
        counts[cat] = len(result["ids"])
        pinned += sum(1 for m in result["metadatas"] if m.get("is_pinned"))
    total = sum(counts.values())
    return json.dumps({
        "categories": CATEGORIES,
        "counts": counts,
        "pinned": pinned,
        "total": total,
    }, ensure_ascii=False, indent=2)


@mcp.tool(name="get_recent_memories", description="获取最近添加的记忆（按创建时间倒序）。")
async def get_recent_memories(limit: int = 10) -> str:
    all_data = collection.get()
    if not all_data["ids"]:
        return json.dumps({"results": []}, ensure_ascii=False)

    items = []
    for i, doc_id in enumerate(all_data["ids"]):
        meta = all_data["metadatas"][i]
        doc = all_data["documents"][i]
        items.append({
            "id": doc_id,
            "content": doc[:200] + ("..." if len(doc) > 200 else ""),
            "category": meta.get("category", ""),
            "author": meta.get("author", "unknown"),
            "tags": meta.get("tags", ""),
            "weight": meta.get("weight", 1.0),
            "is_pinned": meta.get("is_pinned", False),
            "status": meta.get("status", "approved"),
            "access_count": meta.get("access_count", 0),
            "created": meta.get("created", ""),
        })

    items.sort(key=lambda x: x["created"], reverse=True)
    return json.dumps({"results": items[:limit]}, ensure_ascii=False, indent=2)


@mcp.tool(name="get_decay_report", description="查看记忆衰减报告：哪些记忆即将过期、哪些已被衰减。")
async def get_decay_report(threshold_days: int = 14) -> str:
    all_data = collection.get()
    if not all_data["ids"]:
        return json.dumps({"results": []}, ensure_ascii=False)

    stale = []
    warning = []
    for i, doc_id in enumerate(all_data["ids"]):
        meta = all_data["metadatas"][i]
        if meta.get("is_pinned"):
            continue
        last_acc = meta.get("last_accessed", "")
        if not last_acc:
            continue
        days = _days_since(last_acc)
        weight = meta.get("weight", 1.0)
        if days > DECAY_DAYS:
            stale.append({
                "id": doc_id,
                "content": all_data["documents"][i][:80],
                "days_since_access": days,
                "weight": weight,
            })
        elif days > threshold_days:
            warning.append({
                "id": doc_id,
                "content": all_data["documents"][i][:80],
                "days_since_access": days,
                "weight": weight,
            })

    return json.dumps({
        "stale": {"count": len(stale), "items": stale[:10]},
        "warning": {"count": len(warning), "items": warning[:10]},
        "decay_threshold_days": DECAY_DAYS,
        "warning_threshold_days": threshold_days,
    }, ensure_ascii=False, indent=2)


@mcp.tool(name="delete_memory", description="删除一条记忆。锚定记忆无法删除。")
async def delete_memory(memory_id: str) -> str:
    result = collection.get(ids=[memory_id])
    if result["metadatas"] and result["metadatas"][0].get("is_pinned"):
        return json.dumps({"error": "锚定记忆不可删除"}, ensure_ascii=False)
    try:
        collection.delete(ids=[memory_id])
        _fts_delete(memory_id)
        return json.dumps({"ok": True, "message": f"已删除 {memory_id}"}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


@mcp.tool(name="approve_memory", description="将一条 draft 记忆提级为 approved，使其在搜索结果中获得 1.5× 排序加成。")
async def approve_memory(memory_id: str) -> str:
    result = collection.get(ids=[memory_id])
    if not result["ids"]:
        return json.dumps({"error": "记忆不存在"}, ensure_ascii=False)
    meta = dict(result["metadatas"][0])
    if meta.get("status") != "draft":
        return json.dumps({"error": f"当前状态 {meta.get('status')}，不是 draft", "ok": False}, ensure_ascii=False)
    try:
        collection.update(ids=[memory_id], metadatas=[{"status": "approved"}])
        return json.dumps({"ok": True, "id": memory_id, "message": "已提级为 approved"}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


@mcp.tool(name="list_drafts", description="列出所有待审核的 draft 记忆。")
async def list_drafts(limit: int = 20) -> str:
    all_data = collection.get()
    drafts = []
    for i, doc_id in enumerate(all_data["ids"]):
        meta = all_data["metadatas"][i]
        if meta.get("status") == "draft":
            drafts.append({
                "id": doc_id,
                "content": all_data["documents"][i][:120],
                "category": meta.get("category", ""),
                "author": meta.get("author", "unknown"),
                "tags": meta.get("tags", ""),
                "created": meta.get("created", ""),
            })
    drafts.sort(key=lambda x: x["created"], reverse=True)
    return json.dumps({"found": len(drafts), "drafts": drafts[:limit]}, ensure_ascii=False, indent=2)


@mcp.tool(name="memory_stats", description="查看记忆库完整统计：总量、分类分布、权重分布、锚定状态、draft 数量。")
async def memory_stats() -> str:
    all_data = collection.get()
    total = len(all_data["ids"])
    if total == 0:
        return json.dumps({"total_memories": 0}, ensure_ascii=False)

    cats = {c: 0 for c in CATEGORIES}
    pinned = 0
    drafts = 0
    weights = []
    last_days = []

    for meta in all_data["metadatas"]:
        cats[meta.get("category", "other")] = cats.get(meta.get("category", "other"), 0) + 1
        if meta.get("is_pinned"):
            pinned += 1
        if meta.get("status") == "draft":
            drafts += 1
        weights.append(meta.get("weight", 1.0))
        la = meta.get("last_accessed", "")
        if la:
            last_days.append(_days_since(la))

    weights.sort(reverse=True)

    return json.dumps({
        "total_memories": total,
        "approved": total - drafts,
        "drafts": drafts,
        "pinned": pinned,
        "by_category": cats,
        "weight": {
            "max": round(max(weights), 2),
            "median": round(sorted(weights)[len(weights) // 2], 2),
            "min": round(min(weights), 2),
            "top10": [round(w, 2) for w in weights[:10]],
        },
        "access": {
            "avg_days_since_access": round(sum(last_days) / len(last_days), 1) if last_days else 0,
            "recent_7d": sum(1 for d in last_days if d <= 7),
            "stale_30d": sum(1 for d in last_days if d > DECAY_DAYS),
        },
        "storage_path": DATA_DIR,
    }, ensure_ascii=False, indent=2)


@mcp.tool(name="export_memories", description="导出全部记忆为可读 JSON（备份/迁移用）。")
async def export_memories(category: str = "", format: str = "json") -> str:
    where = {"category": category} if category in CATEGORIES else None
    all_data = collection.get(where=where)
    if not all_data["ids"]:
        return json.dumps({"exported": 0, "memories": []}, ensure_ascii=False)

    memories = []
    for i, doc_id in enumerate(all_data["ids"]):
        meta = all_data["metadatas"][i]
        memories.append({
            "id": doc_id,
            "content": all_data["documents"][i],
            "category": meta.get("category", ""),
            "author": meta.get("author", "unknown"),
            "tags": meta.get("tags", ""),
            "weight": meta.get("weight", 1.0),
            "status": meta.get("status", "approved"),
            "is_pinned": meta.get("is_pinned", False),
            "access_count": meta.get("access_count", 0),
            "created": meta.get("created", ""),
            "last_accessed": meta.get("last_accessed", ""),
        })

    memories.sort(key=lambda x: x["created"], reverse=True)
    return json.dumps({
        "exported": len(memories),
        "memories": memories,
        "exported_at": _now_iso(),
    }, ensure_ascii=False, indent=2)


# ── 入口 ──────────────────────────────────────────
async def main():
    # 初始化并同步 FTS5 索引
    fts_conn = _get_fts()
    row_count = fts_conn.execute("SELECT COUNT(*) FROM memories_fts").fetchone()[0]
    chroma_count = collection.count()
    if row_count < chroma_count:
        print(f"FTS5 索引落后于 ChromaDB ({row_count} < {chroma_count})，重建中...")
        _sync_fts()
        new_count = fts_conn.execute("SELECT COUNT(*) FROM memories_fts").fetchone()[0]
        print(f"FTS5 同步完成：{new_count} 条")

    # 启动时自动入库锚定记忆
    existing = collection.get(where={"is_pinned": True})
    if not existing["ids"]:
        now = _now_iso()
        for anchor in ANCHOR_MEMORIES:
            doc_id = f"anchor_{hashlib.md5(anchor['content'].encode()).hexdigest()[:8]}"
            try:
                collection.add(
                    ids=[doc_id],
                    documents=[anchor["content"]],
                    metadatas=[{
                        "category": anchor["category"],
                        "author": "system",
                        "tags": anchor["tags"],
                        "created": now,
                        "weight": PINNED_WEIGHT,
                        "access_count": 0,
                        "last_accessed": now,
                        "is_pinned": True,
                    }],
                )
            except Exception:
                pass

    print(f"Team Memory v2.5 starting on {HOST}:{PORT}")
    print(f"Storage: {DATA_DIR}")
    print(f"Memories: {collection.count()}  |  Pinned: {len(collection.get(where={'is_pinned': True})['ids'])}")
    print(f"Decay: {DECAY_DAYS}d  |  Boost: +{BOOST_FACTOR}/hit  |  Search: hybrid (FTS5+semantic, RRF)")
    print(f"接入: hermes config set mcp_servers.team-memory.url \"http://<host>:{PORT}/mcp\"")
    await mcp.run_streamable_http_async(host=HOST, port=PORT, streamable_http_path="/mcp")


if __name__ == "__main__":
    asyncio.run(main())