#!/bin/bash
# 测试团队共享记忆 MCP Server — 启动脚本
# 接入：hermes config set mcp_servers.team-memory.url "http://<本机IP>:8765/mcp"

cd "$(dirname "$0")"

export TEAM_MEMORY_DIR="${TEAM_MEMORY_DIR:-./chroma_data}"
export TEAM_MEMORY_PORT="${TEAM_MEMORY_PORT:-8765}"

if [ -z "$EMBEDDING_API_KEY" ]; then
  echo "错误：请设置环境变量 EMBEDDING_API_KEY（任意 OpenAI 兼容 API Key）"
  exit 1
fi

echo "=== Team Memory v2.5 ==="
echo "Storage: $TEAM_MEMORY_DIR"
echo "Port:    $TEAM_MEMORY_PORT"
echo ""

python3 server.py