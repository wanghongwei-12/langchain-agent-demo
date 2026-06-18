/**
 * Demo 03 — RAG (检索增强生成)
 *
 * 目标：理解 RAG 的核心模式 —— 先检索相关知识，再让 LLM 基于检索结果回答。
 *
 * RAG 工作流程：
 *   1. 用户提问
 *   2. 从知识库中检索最相关的文档片段
 *   3. 将检索结果作为上下文嵌入 prompt
 *   4. LLM 基于上下文生成回答
 *
 * 核心概念：
 * - Chunking:  将长文档切分成小块，便于精确检索
 * - Retrieval: 根据查询找到最相关的 chunk
 * - Augmented Generation: 用检索结果增强 LLM 回答
 */

import "dotenv/config";
import { ChatOpenAI } from "@langchain/openai";
import { tool } from "@langchain/core/tools";
import { HumanMessage } from "@langchain/core/messages";
import { createReactAgent } from "@langchain/langgraph/prebuilt";
import { z } from "zod";
import * as fs from "fs";
import * as path from "path";

// DeepSeek API 配置
const modelConfig = {
  model: "deepseek-chat",
  temperature: 0.3,
  configuration: {
    baseURL: "https://api.deepseek.com",
  },
};

// ============================================================
// 简易知识库实现
// ============================================================

interface Chunk {
  id: number;
  title: string;
  content: string;
}

class SimpleKnowledgeBase {
  private chunks: Chunk[] = [];

  constructor(filePath: string) {
    this.loadAndChunk(filePath);
  }

  /** 加载文件并按 ## 标题切分成 chunks */
  private loadAndChunk(filePath: string): void {
    const raw = fs.readFileSync(filePath, "utf-8");
    const sections = raw.split(/(?=^## )/gm).filter((s) => s.trim());

    this.chunks = sections.map((section, i) => {
      const lines = section.trim().split("\n");
      const title = lines[0].replace(/^## /, "").trim();
      return { id: i, title, content: section.trim() };
    });

    console.log(`📚 知识库加载完成: ${this.chunks.length} 个片段\n`);
    for (const c of this.chunks) {
      console.log(`   [${c.id}] ${c.title}`);
    }
    console.log();
  }

  /** 简易检索：关键字重叠度评分 */
  retrieve(query: string, topK: number = 3): Chunk[] {
    const queryWords = new Set(
      query.toLowerCase().split(/\s+/).filter((w) => w.length > 1)
    );

    const scored = this.chunks.map((chunk) => {
      const chunkLower = chunk.content.toLowerCase();
      let score = 0;
      for (const word of queryWords) {
        if (chunkLower.includes(word)) {
          score += 1;
          if (chunk.title.toLowerCase().includes(word)) score += 2;
        }
      }
      return { chunk, score };
    });

    return scored
      .filter((s) => s.score > 0)
      .sort((a, b) => b.score - a.score)
      .slice(0, topK)
      .map((s) => s.chunk);
  }
}

// ============================================================
// 初始化知识库
// ============================================================

const kbPath = path.resolve(import.meta.dirname, "..", "data", "knowledge.md");
const kb = new SimpleKnowledgeBase(kbPath);

// ============================================================
// 工具：知识库搜索
// ============================================================

const searchKnowledgeBase = tool(
  async ({ query }: { query: string }) => {
    console.log(`\n   🔍 正在检索: "${query}"`);
    const results = kb.retrieve(query, 3);

    if (results.length === 0) {
      return "未找到相关内容。请尝试换个关键词搜索。";
    }

    const formatted = results
      .map((c, i) => `[资料 ${i + 1}] 主题: ${c.title}\n${c.content}`)
      .join("\n\n---\n\n");

    console.log(`   ✅ 找到 ${results.length} 个相关片段`);
    return formatted;
  },
  {
    name: "search_knowledge_base",
    description:
      "搜索知识库获取 AI Agent 相关的知识和概念解释。当用户询问 AI、Agent、RAG、LLM 等技术概念时使用此工具。",
    schema: z.object({
      query: z.string().describe("搜索关键词，如 '什么是 ReAct' 或 'RAG 的原理'"),
    }),
  }
);

// ============================================================
// 主流程
// ============================================================

async function main() {
  console.log("━━━ RAG 检索增强生成 Demo ━━━\n");

  const model = new ChatOpenAI(modelConfig);
  const agent = createReactAgent({
    llm: model,
    tools: [searchKnowledgeBase],
  });

  const testCases = [
    {
      label: "概念查询",
      question: "什么是 ReAct 模式？它在 Agent 中怎么工作？",
    },
    {
      label: "综合问题",
      question: "RAG 是什么？它解决了什么问题？请基于知识库回答。",
    },
  ];

  for (const { label, question } of testCases) {
    console.log(`\n${"─".repeat(60)}`);
    console.log(`📌 ${label}`);
    console.log(`❓ ${question}`);
    console.log(`${"─".repeat(60)}`);

    const result = await agent.invoke({
      messages: [new HumanMessage(question)],
    });

    const finalMessage = result.messages[result.messages.length - 1];
    console.log(`\n🤖 回答:\n${finalMessage.content}\n`);
  }

  console.log(`${"─".repeat(60)}`);
  console.log("✅ Demo 03 完成！");
  console.log("\n💡 核心要点:");
  console.log("   1. RAG = Retrieve(检索) + Augment(增强) + Generate(生成)");
  console.log("   2. 先用 search_knowledge_base 检索 → 再基于检索结果回答");
  console.log("   3. 这解决了 LLM 的知识截断和幻觉问题");
}

main().catch((err) => {
  console.error("❌ 运行失败:", err.message);
  if (err.message.includes("API key") || err.message.includes("401")) {
    console.error("\n💡 提示: 请先设置 DEEPSEEK_API_KEY 环境变量");
  }
  process.exit(1);
});
