# LangChain.js 学习指南

> 一份面向 TypeScript/Node.js 开发者的 LangChain 中文学习路线图，配合 `~/www/langchain-agent-demo/` 的 Demo 代码食用。

---

## 目录

1. [LangChain 是什么](#1-langchain-是什么)
2. [整体架构 & 包结构](#2-整体架构--包结构)
3. [核心概念速查](#3-核心概念速查)
4. [学习路线图](#4-学习路线图)
5. [与 Demo 代码对照](#5-与-demo-代码对照)
6. [官方资源索引](#6-官方资源索引)
7. [常见误区 & 建议](#7-常见误区--建议)

---

## 1. LangChain 是什么

LangChain 是一个**构建 LLM 应用的开发框架**。它的核心价值不是"又一个 LLM SDK"，而是提供了一套**标准化的抽象层**，让你能像搭积木一样组合模型、工具、记忆、检索等组件。

### 核心设计哲学

| 理念 | 含义 |
|------|------|
| **Composability（可组合性）** | 所有组件实现统一的 `Runnable` 接口，可以像管道一样串联 |
| **Provider-agnostic（模型无关）** | 同一套代码，换模型只需改一个配置项（OpenAI → DeepSeek → Claude） |
| **LCEL（LangChain Expression Language）** | 用声明式语法描述调用链，而不是命令式写死逻辑 |

### LangChain 生态全景

```
┌─────────────────────────────────────────────────┐
│                 LangSmith（可观测性）              │
│         调试、监控、评估 LLM 应用的平台            │
├─────────────────────────────────────────────────┤
│  Deep Agents / LangGraph（高级 Agent 编排）      │
│  自定义工作流、多 Agent 协作、人机协同            │
├─────────────────────────────────────────────────┤
│          LangChain（基础框架）                    │
│  Models · Prompts · Chains · Tools · Memory     │
├─────────────────────────────────────────────────┤
│          LangChain Core（核心抽象）               │
│  Runnable · Messages · Callbacks · VectorStores │
└─────────────────────────────────────────────────┘
```

---

## 2. 整体架构 & 包结构

### NPM 包地图

| 包名 | 定位 | 你用到了吗 |
|------|------|-----------|
| `@langchain/core` | **基石** — Runnable 接口、消息类型、工具定义、回调系统 | ✅ Demo 里所有 Message、Tool、Schema 都来自它 |
| `@langchain/openai` | **模型适配器** — 封装 OpenAI 兼容的 LLM（你用它连 DeepSeek） | ✅ `ChatOpenAI` |
| `@langchain/anthropic` | **模型适配器** — 封装 Anthropic Claude | ❌ 一开始装了后来换掉了 |
| `@langchain/langgraph` | **Agent 引擎** — 自定义工作流、图编排、`createReactAgent` | ✅ Demo 02/03 的 Agent 核心 |
| `langchain` | **高级封装** — Chains、旧版 Agent、向量存储、文档加载器 | ❌ Demo 用 LangGraph 替代了旧版 Agent |
| `@langchain/community` | **社区集成** — 各种第三方工具、向量数据库、文档加载器 | ❌ 进阶时再用 |

### 依赖关系

```
@langchain/openai ──→ @langchain/core
@langchain/langgraph ──→ @langchain/core
langchain ──→ @langchain/core
```

**关键认知**：`@langchain/core` 是一切的基础。学 LangChain 本质上是学 `@langchain/core` 的抽象模型。

---

## 3. 核心概念速查

### 3.1 Runnable — 万物皆可 Run

这是 LangChain **最重要的设计**。所有组件（模型、Chain、Tool、Agent）都实现同一个接口：

```typescript
interface Runnable<Input, Output> {
  invoke(input: Input): Promise<Output>;        // 单次调用
  stream(input: Input): Promise<Iterable<Output>>; // 流式调用
  batch(inputs: Input[]): Promise<Output[]>;     // 批量调用
  pipe(other: Runnable): Runnable;               // 串联
}
```

**这意味着什么？** 你可以用 `.pipe()` 把模型、prompt 模板、输出解析器串成一条流水线，写出来像这样：

```typescript
const chain = promptTemplate.pipe(model).pipe(outputParser);
const result = await chain.invoke({ topic: "AI Agent" });
```

### 3.2 Message 类型体系

所有对话都建模为结构化的消息，不是裸字符串：

```
BaseMessage
├── HumanMessage       // 用户的输入
├── AIMessage          // 模型的回复
│   └── AIMessageChunk // 流式场景下的增量 token
├── SystemMessage      // 设定模型行为的系统指令
├── ToolMessage        // 工具调用返回的结果
└── FunctionMessage    // （旧版，已被 ToolMessage 取代）
```

**为什么重要？** Agent 的推理循环本质就是消息列表的增删改：用户发 `HumanMessage` → 模型决定调工具，生成 `AIMessage`（含 tool_calls） → 工具返回 `ToolMessage` → 模型基于观察生成最终 `AIMessage`。

### 3.3 Tool — 让 LLM 长出手和脚

Tool 的本质：**一个带描述的、有明确输入 schema 的函数**。

```typescript
const myTool = tool(
  async (input) => { /* 执行逻辑 */ },
  {
    name: "tool_name",            // 唯一标识
    description: "清晰的描述",     // 👈 这决定了模型什么时候会调用它
    schema: z.object({ ... }),    // Zod schema 定义输入
  }
);
```

**三个要素缺一不可**：
- `name` — 模型用它来指定"我要调哪个工具"
- `description` — 模型根据它判断"这个问题该不该用这个工具"
- `schema` — 模型知道"这个工具需要什么参数"

### 3.4 Agent — 自主决策的引擎

Agent = LLM + Tools + 推理循环

```
┌──────────────────────────────────────────┐
│              Agent 推理循环               │
│                                          │
│  用户提问 ──→ LLM 思考 ──→ 需要工具？     │
│                ↑            │            │
│                │            ↓ 是          │
│                │      调用工具             │
│                │            │            │
│                │            ↓            │
│                └──── 观察结果             │
│                          │               │
│                          ↓ 否            │
│                     生成最终回答          │
└──────────────────────────────────────────┘
```

目前 LangChain 推荐两种方式创建 Agent：
- **`createReactAgent`**（你用的）— 基于 LangGraph，开箱即用的 ReAct Agent
- **`createAgent`** — 更新的高层 API，默认使用 tool-calling

### 3.5 RAG — 打破 LLM 的知识边界

RAG 不是一个组件，而是一个**架构模式**：

```
索引阶段（离线）:
  文档 → 切块(Chunking) → 向量化(Embedding) → 存入向量数据库

查询阶段（在线）:
  用户问题 → 向量化 → 相似度搜索 → 取 Top-K 片段 → 拼入 Prompt → LLM 生成回答
```

Demo 03 用的是简化版（关键词匹配代替向量搜索），但流程是一样的。

---

## 4. 学习路线图

### 第一阶段：基础调用（1-2 天）

**目标**：会用 LangChain 调 LLM，理解消息模型。

- [ ] `ChatModel` 的创建和配置
- [ ] `HumanMessage` / `SystemMessage` / `AIMessage` 的区别
- [ ] `invoke()` vs `stream()` 的使用场景
- [ ] `PromptTemplate` 模板化 prompt

**对应 Demo**：`01-hello-agent.ts`

**官方文档重点**：
- [LangChain.js Overview](https://docs.langchain.com/oss/javascript/langchain/overview)
- [Chat Models 指南](https://docs.langchain.com/oss/javascript/langchain/models)

### 第二阶段：工具与 Agent（2-3 天）

**目标**：理解 Agent 怎么自己做决策、调工具。

- [ ] 用 `tool()` + Zod 定义工具
- [ ] `createReactAgent` 的用法和局限
- [ ] 观察 Agent 的消息流转（看 `result.messages`）
- [ ] 理解 ReAct 循环（Thought → Action → Observation）

**对应 Demo**：`02-agent-with-tools.ts`

**官方文档重点**：
- [Tools 定义指南](https://docs.langchain.com/oss/javascript/langchain/tools)
- [LangGraph Quick Start](https://docs.langchain.com/oss/javascript/langgraph/quickstart)

### 第三阶段：RAG 与检索（2-3 天）

**目标**：理解怎么把私有数据喂给 LLM。

- [ ] 文档加载（PDF、网页、Markdown）
- [ ] 文本切分策略（RecursiveCharacterTextSplitter）
- [ ] Embedding（向量化）概念
- [ ] 向量数据库入门（推荐 LanceDB，零配置）

**对应 Demo**：`03-rag-agent.ts`

**官方文档重点**：
- [RAG Tutorial](https://docs.langchain.com/oss/javascript/langchain/rag)
- [Vector Stores](https://docs.langchain.com/oss/javascript/langchain/vectorstores)

### 第四阶段：LangGraph 工作流（3-5 天）

**目标**：打破线性 Chain 的限制，自定义复杂 Agent 流程。

- [ ] StateGraph 概念（节点、边、条件路由）
- [ ] 手写 Agent 循环（替代 `createReactAgent`）
- [ ] 条件分支（if 工具返回 A 则路由到 B）
- [ ] 并行执行多个工具

**官方文档重点**：
- [LangGraph Overview](https://docs.langchain.com/oss/javascript/langgraph/overview)
- [LangGraph Tutorial](https://docs.langchain.com/oss/javascript/langgraph/tutorial)

### 第五阶段：生产化（持续）

- [ ] LangSmith 调试 & 监控
- [ ] 流式 Agent 输出（聊天 UI 适配）
- [ ] 多 Agent 协作
- [ ] 错误处理 & 重试策略

---

## 5. 与 Demo 代码对照

打开 Demo 仓库边看边对照：

```
src/
├── 01-hello-agent.ts       → ChatModel、Message、invoke/stream
├── 02-agent-with-tools.ts  → Tool 定义、createReactAgent、ReAct 循环
└── 03-rag-agent.ts         → Chunking、Retrieval、Tool + RAG 组合

关键代码位置：
  01-hello-agent.ts:29   ChatModel 实例化
  01-hello-agent.ts:42   invoke() 非流式调用
  01-hello-agent.ts:59   stream() 流式调用
  02-agent-with-tools.ts:34  tool() 工具定义
  02-agent-with-tools.ts:101 createReactAgent() Agent 创建
  02-agent-with-tools.ts:122 agent.invoke() 触发推理循环
  03-rag-agent.ts:48     SimpleKnowledgeBase 简易知识库
  03-rag-agent.ts:72     retrieve() 检索逻辑
  03-rag-agent.ts:109    searchKnowledgeBase 工具（桥接检索和 Agent）
```

---

## 6. 官方资源索引

### 必读

| 资源 | URL | 说明 |
|------|-----|------|
| **LangChain.js 主文档** | [docs.langchain.com/oss/javascript/](https://docs.langchain.com/oss/javascript/) | 概念、指南、集成 |
| **LangGraph.js 文档** | [docs.langchain.com/oss/javascript/langgraph/](https://docs.langchain.com/oss/javascript/langgraph/overview) | Agent 工作流编排 |
| **API 参考** | [reference.langchain.com/javascript/](https://reference.langchain.com/javascript/) | 所有类/方法/类型的 JSDoc |

### 源码 & 社区

| 资源 | URL | 说明 |
|------|-----|------|
| **GitHub 主仓库** | [github.com/langchain-ai/langchainjs](https://github.com/langchain-ai/langchainjs) | 源码、Issues、Examples |
| **LangGraph.js 仓库** | [github.com/langchain-ai/langgraphjs](https://github.com/langchain-ai/langgraphjs) | LangGraph 源码 |
| **DeepWiki 架构分析** | [deepwiki.com/langchain-ai/langchainjs](https://deepwiki.com/langchain-ai/langchainjs) | 社区维护的深度架构文档 |

### 推荐阅读顺序

1. [LangChain.js Overview](https://docs.langchain.com/oss/javascript/langchain/overview) — 了解整体框架
2. [Quick Start](https://docs.langchain.com/oss/javascript/langchain/quickstart) — 动手跑第一个例子
3. [LangGraph Quick Start](https://docs.langchain.com/oss/javascript/langgraph/quickstart) — 理解 Agent 引擎
4. [RAG Tutorial](https://docs.langchain.com/oss/javascript/langchain/rag) — 检索增强生成
5. [API Reference](https://reference.langchain.com/javascript/) — 查具体 API 时用

---

## 7. 常见误区 & 建议

### ❌ 误区 1：把 LangChain 当成银弹

LangChain 是一套抽象，不是魔法。**理解底层原理比记住 API 更重要**。比如你理解了 ReAct 循环的本质是"消息列表的增删改"，那换任何框架都能自己实现。

### ❌ 误区 2：纠结 Python vs JS

两个版本的核心概念 95% 一致。用你熟悉的语言入门，概念迁移到另一门语言只需几天。你现在的 TypeScript 版本学到的 ReAct、RAG、Tool 定义，切到 Python 版本基本是 1:1 映射。

### ❌ 误区 3：一上来就追最新 API

LangChain 的 API 演进很快（旧版 `AgentExecutor` → `createReactAgent` → `createAgent`）。**从 `createReactAgent` 开始**（就是你现在用的），它最稳定、文档最多、社区讨论最丰富。

### ✅ 建议 1：多打印 `result.messages`

 Agent 的推理过程全在 `messages` 数组里。每次 `agent.invoke()` 后把 `result.messages` 打出来看，比看任何文档都直观。

### ✅ 建议 2：先裸写再框架

建议你试一次：不用 `createReactAgent`，手动写一个 `while` 循环来实现 ReAct。写过一次裸的，再看框架源码就通透了。

### ✅ 建议 3：用 LangSmith 调试

Agent 出问题时的地狱体验：不知道模型哪一步决策错了。LangSmith 能可视化整个推理链条，免费额度足够学习用。地址：[smith.langchain.com](https://smith.langchain.com)

---

## 附录：Demo 仓库扩展建议

在 `~/www/langchain-agent-demo/` 中可以继续添加的 Demo：

```
src/
├── 04-memory-agent.ts      # 对话记忆（BufferMemory / SummaryMemory）
├── 05-langgraph-workflow.ts # 手写 StateGraph Agent 循环
├── 06-real-vector-rag.ts    # 接入 LanceDB 做真正的语义检索
├── 07-streaming-agent.ts    # Agent 流式输出（适合前端聊天 UI）
└── 08-multi-agent.ts        # 两个 Agent 分工协作
```

---

> **最后一句**：LangChain 框架会变，但 Agent 的核心思想（工具调用、推理循环、记忆管理、知识检索）不会变。把 Demo 里的代码改着玩，比读十篇文档学得快。
