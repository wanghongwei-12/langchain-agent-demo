# AI Agent 核心概念速查

> 这是 Demo 03 的示例知识库，模拟企业内部的文档系统。

---

## 什么是 AI Agent

AI Agent（智能体）是一个能够**自主感知环境、做出决策、执行行动**的 AI 系统。与传统的"一问一答"式 LLM 不同，Agent 具备以下核心能力：

- **工具调用 (Tool Use)**：Agent 可以调用外部工具（计算器、搜索引擎、API、数据库等）来获取信息或执行操作
- **规划与推理 (Planning)**：能够将一个复杂任务分解为多个步骤，逐步执行
- **记忆 (Memory)**：在交互过程中保持上下文，记住之前的对话和操作结果
- **反思与纠错 (Reflection)**：观察执行结果，判断是否达成目标，必要时调整策略

**典型应用场景**：客服机器人、代码助手、数据分析、自动化工作流等。

---

## ReAct 模式 — Reasoning + Acting

ReAct 是目前最主流的 Agent 推理模式，由 Google 在 2022 年提出。

**工作流程**：

```
用户提问 → Thought(思考) → Action(行动/调用工具) → Observation(观察结果) → Thought → ... → Final Answer
```

**核心思想**：让 LLM 交替进行"思考"和"行动"，而不是一次性生成最终答案。每一步都基于上一步的观察结果来调整下一步的行动。

**示例**（用户问："纽约今天的天气怎么样？"）：
1. Thought: 我需要知道今天的日期和纽约的天气信息
2. Action: 调用 datetime 工具获取今天日期
3. Observation: 今天是 2026 年 6 月 18 日
4. Thought: 现在我有日期了，需要获取纽约的天气
5. Action: 调用 weather_search 工具，参数为 "New York 2026-06-18"
6. Observation: 纽约今天晴朗，18-25°C
7. Final Answer: 纽约今天（6 月 18 日）天气晴朗，气温 18 到 25 摄氏度

LangChain 和 LangGraph 都提供了 ReAct Agent 的内置实现。

---

## RAG — 检索增强生成

RAG (Retrieval-Augmented Generation) 是解决 LLM **知识截断**和**幻觉**问题的核心技术。

**三个步骤**：

1. **Retrieve (检索)**：将用户问题与知识库中的文档做匹配，找到最相关的片段
2. **Augment (增强)**：将检索到的文档片段作为额外上下文，拼接到 prompt 中
3. **Generate (生成)**：LLM 基于增强后的 prompt 生成回答

**为什么需要 RAG**：
- LLM 的知识有截止日期（训练数据的时间限制）
- LLM 不了解企业内部文档和私有数据
- 直接让 LLM 回答可能产生"幻觉"（编造不存在的事实）
- RAG 让回答有据可查，提高可信度

**实际实现的关键环节**：
- **文档加载**：PDF、网页、数据库、API 等
- **文本切分 (Chunking)**：将长文档切分为适合检索的小块（通常 500-2000 字符）
- **向量化 (Embedding)**：将文本转为向量表示
- **向量数据库**：存储和检索向量（Chroma、Pinecone、Weaviate 等）
- **相似度搜索**：找到与查询最相似的文档块

---

## LangChain 核心模块

LangChain 是一个用于构建 LLM 应用的框架，核心模块包括：

| 模块 | 功能 | 典型用法 |
|------|------|----------|
| **Models** | 封装各种 LLM 和 Embedding 模型 | ChatAnthropic, ChatOpenAI |
| **Prompts** | 模板化 prompt 管理 | ChatPromptTemplate |
| **Chains** | 将多个步骤串联成流水线 | LLMChain, SequentialChain |
| **Tools** | 定义模型可调用的外部函数 | calculator, web_search |
| **Agents** | LLM 自主决策调用哪些工具 | createReactAgent |
| **Memory** | 跨轮次对话的记忆管理 | BufferMemory, ConversationSummaryMemory |
| **Retrievers** | 文档检索接口 | VectorStoreRetriever |
| **Callbacks** | 日志、监控、流式输出 | LangSmith 集成 |

---

## 工具定义最佳实践

为 Agent 定义工具时，遵循以下原则：

1. **描述要精确**：工具的 `description` 决定了模型何时调用它，务必写清楚用途和适用场景
2. **Schema 要明确**：用 Zod 定义清晰的输入类型，每个字段加上 `.describe()`
3. **错误处理**：工具内部要做好 try-catch，返回有意义的错误信息而非直接抛异常
4. **单一职责**：一个工具只做一件事，让模型灵活组合
5. **返回自然语言**：工具返回的结果应该是模型可以直接理解和使用的文本

**反面示例**：
```typescript
// ❌ 描述模糊，模型不知道该什么时候用
const myTool = tool(fn, {
  name: "helper",
  description: "helps with stuff",
  schema: z.object({ input: z.string() }),
});
```

**正面示例**：
```typescript
// ✅ 描述清晰，模型能准确判断使用时机
const weatherSearch = tool(fn, {
  name: "weather_search",
  description: "搜索指定城市在指定日期的天气情况。仅在用户询问天气时使用。",
  schema: z.object({
    city: z.string().describe("城市名称，如 '北京' 或 'New York'"),
    date: z.string().describe("日期，ISO 格式如 '2026-06-18'"),
  }),
});
```
