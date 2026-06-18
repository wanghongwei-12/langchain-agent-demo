# LangChain.js Agent 渐进式入门 Demo

用 TypeScript 从零学习 AI Agent 核心概念，无需 Python。

## 前置条件

- Node.js >= 18（你已安装 v20.20.2 ✅）
- DeepSeek API Key（[获取地址](https://platform.deepseek.com/api_keys)），或用任何 OpenAI 兼容的 API

## 快速开始

```bash
# 1. 安装依赖
npm install

# 2. 配置 API Key（已配置好 DeepSeek Key）
cp .env.example .env  # 如需更换 Key

# 3. 运行 Demo
npm run demo:hello    # 01 — 最简 LLM 调用
npm run demo:tools    # 02 — Agent 工具调用
npm run demo:rag      # 03 — RAG 检索增强生成
```

## Demo 说明

| Demo | 文件 | 学什么 | 核心概念 |
|------|------|--------|----------|
| 01 | `01-hello-agent.ts` | LLM 基础调用 | ChatModel、Message、invoke vs stream |
| 02 | `02-agent-with-tools.ts` | Agent 工具调用 | Tool 定义、ReAct 模式、多步推理 |
| 03 | `03-rag-agent.ts` | 检索增强生成 | Chunking、Retrieval、知识库增强回答 |

## 项目结构

```
src/
├── 01-hello-agent.ts       # 最简 LLM 调用（流式 & 非流式）
├── 02-agent-with-tools.ts  # Agent + 工具（计算器 + 日期时间）
└── 03-rag-agent.ts         # RAG Agent（知识库检索 + 增强生成）

data/
└── knowledge.md             # RAG Demo 用的示例知识库
```

## 学习路径建议

1. 先跑 `demo:hello` — 理解 LangChain 怎么封装 LLM
2. 再跑 `demo:tools` — 理解 Agent 怎么用工具、ReAct 循环怎么工作
3. 最后跑 `demo:rag` — 理解 RAG 怎么把"检索 + 生成"结合起来
4. 然后修改代码里的 question，观察 Agent 行为变化
5. 最后尝试自己加一个新工具（比如 web search、JSON 解析等）

## 进阶方向

掌握这些基础后，可以深入：

- **LangGraph** — 自定义 Agent 工作流（条件分支、并行、循环）
- **Vector Store** — 接入真正的向量数据库（Chroma、Pinecone）
- **Multi-Agent** — 多个 Agent 协作完成复杂任务
- **Vercel AI SDK** — 更轻量的 JS AI 框架，适合快速开发

## 常见问题

**Q: 为什么用 DeepSeek？**
便宜、国内访问快、兼容 OpenAI 接口。想换别的模型只需改 `model` 和 `baseURL` 两个参数。

**Q: 需要学 Python 吗？**
入门阶段不需要。TypeScript + LangChain.js 足够理解所有 Agent 核心概念。Python 可以在深入 ML/AI 工程时再补。
