# Team Memory — 测试团队共享记忆 MCP Server

基于 ChromaDB + SQLite FTS5 的团队共享记忆系统，专为 QA/测试团队设计。

## 快速开始

```bash
pip install chromadb jieba mcp
export EMBEDDING_API_KEY="your-api-key"
python3 server.py
```

## 接入 Agent

Team Memory 是标准 MCP Server，任何支持 MCP 的 Agent 都能接入。

### Hermes Agent

```bash
hermes config set mcp_servers.team-memory.url "http://localhost:8765/mcp"
hermes config set mcp_servers.team-memory.connect_timeout 30
```

### Claude Desktop

编辑 `~/Library/Application Support/Claude/claude_desktop_config.json`：

```json
{
  "mcpServers": {
    "team-memory": {
      "url": "http://localhost:8765/mcp"
    }
  }
}
```

### Cursor / VS Code（Copilot / Continue）

```json
{
  "mcpServers": {
    "team-memory": {
      "url": "http://localhost:8765/mcp"
    }
  }
}
```

### 通用 MCP 接入

只要 Agent 支持 MCP Streamable HTTP 协议，配一行 URL 即可：

```
http://<server-ip>:8765/mcp
```

## 16 个 MCP 工具

### 记忆 CRUD

| 工具 | 作用 |
|------|------|
| `add_team_memory` | 写入记忆（自动去重），draft/approved 自动判定 |
| `search_team_memory` | 混合检索（FTS5 + 向量 + RRF），支持 category/tags 过滤 + trace_id |
| `delete_memory` | 删除（锚定不可删） |
| `get_recent_memories` | 最近添加的记忆 |

### 锚定 & 模式

| 工具 | 作用 |
|------|------|
| `get_identity_context` | 获取 QA Agent 锚定原则 |
| `ensure_anchors` | 幂等入库 6 条 QA 锚定记忆 |
| `set_mode` | 切换 qa / code / general 模式 |

### 审核 & 衰减

| 工具 | 作用 |
|------|------|
| `approve_memory` | draft → approved 提级 |
| `list_drafts` | 列出待审核记忆 |
| `get_decay_report` | 衰减预警报告 |

### Trace 可信度

| 工具 | 作用 |
|------|------|
| `start_trace` | 开始追踪 Agent 任务 |
| `report_outcome` | 上报成功/失败，自动调整权重 |
| `get_trace` | 查看完整 trace |

### 统计

| 工具 | 作用 |
|------|------|
| `list_categories` | 分类及条目数 |
| `memory_stats` | 全量统计（含 draft/approved） |
| `export_memories` | 导出全部记忆为 JSON（备份/迁移） |

## 核心设计

### 三层记忆结构

```
锚定记忆（is_pinned=true, weight=10） — 定义 Agent 角色，永不衰减
核心记忆（weight > 1.5）              — 反复验证的高质量知识
普通记忆（weight ≤ 1.5）              — 日常写入，不活跃则衰减
```

### 权重沉淀

- 每次搜索命中：+0.1
- 30 天未访问：×0.9
- Trace 成功：+0.2（可信度）
- Trace 失败且标记为错误：-0.1

### 锚定记忆（6 条 QA 原则）

1. 我是 QA Agent，不是 Coding Agent
2. 优先搜索团队记忆，不要凭参数化知识猜测
3. 被问代码实现时引导回测试视角
4. 所有结论必须标注来源
5. 工作流：重现 → 查记忆 → 根因 → 写用例 → 记录
6. 环境变更必须同时更新记忆

### draft / approved 审核

- bug / test_case / lesson / tool：默认 approved
- env_config / convention：默认 draft，需 approve 后才能获得 1.5× 排序加成

### Trace 驱动的可信度闭环

```
开始任务 → start_trace
  ├─ search_team_memory(trace_id) → 自动记录用了哪些记忆
  └─ 任务结束 → report_outcome(outcome, bad_memory_ids)
       ├─ success: 所有涉及的记忆 +0.2
       └─ fail + 标记错误记忆: 被标记的 -0.1
```

## 配套

- **QA 工作流 Skill**：`hermes skill load qa-memory-capture`，每个 QA 任务收尾强制写记忆 + 回答前哨兵自检

## 环境变量

| 变量 | 默认 | 说明 |
|------|------|------|
| `EMBEDDING_API_KEY` | — | 任意 OpenAI 兼容 API Key（必填，用于 embedding） |
| `EMBEDDING_API_BASE` | `https://maas.qianwenaiapi.com/compatible-mode/v1` | Embedding API 地址 |
| `EMBEDDING_MODEL` | `text-embedding-v4` | Embedding 模型名 |
| `TEAM_MEMORY_DIR` | `./chroma_data` | 数据存储目录 |
| `TEAM_MEMORY_HOST` | `0.0.0.0` | 监听地址 |
| `TEAM_MEMORY_PORT` | `8765` | 监听端口 |
| `TEAM_MEMORY_DECAY_DAYS` | `30` | 衰减阈值（天） |
| `TEAM_MEMORY_BOOST` | `0.1` | 每次搜索命中加分 |

## 技术栈

- **向量存储**：ChromaDB + OpenAI 兼容 Embedding API（默认百炼 text-embedding-v4，可替换）
- **关键词检索**：SQLite FTS5 + jieba 中文分词
- **融合算法**：RRF（Reciprocal Rank Fusion, k=60）
- **协议**：MCP Streamable HTTP
- **语言**：Python 3.10+

## License

MIT