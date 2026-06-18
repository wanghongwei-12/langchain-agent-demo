/**
 * Demo 01 — 最简 LLM 调用
 *
 * 目标：理解 LangChain 最基本的用法 —— 创建一个聊天模型并发消息。
 *
 * 核心概念：
 * - ChatModel:  对 LLM 的抽象封装，统一了不同提供商的调用方式
 * - Message:    结构化的消息类型 (SystemMessage / HumanMessage / AIMessage)
 * - .invoke():  同步调用，等待完整响应
 * - .stream():  流式调用，逐 token 返回（适合聊天 UI）
 */

import "dotenv/config";
import { ChatOpenAI } from "@langchain/openai";
import { HumanMessage, SystemMessage } from "@langchain/core/messages";

// DeepSeek API 配置（兼容 OpenAI 接口）
const modelConfig = {
  model: "deepseek-chat",
  temperature: 0.7,
  configuration: {
    baseURL: "https://api.deepseek.com",
  },
};

// ============================================================
// 1. 非流式调用 — 等完整响应
// ============================================================
async function basicInvoke() {
  console.log("━━━ 01. 非流式调用 ━━━\n");

  const model = new ChatOpenAI(modelConfig);

  const messages = [
    new SystemMessage("你是一个简洁的助手，回答不超过一句话。"),
    new HumanMessage("用一句话解释什么是 AI Agent"),
  ];

  const response = await model.invoke(messages);

  console.log("响应类型:", response.constructor.name);
  console.log("响应内容:", response.content);
  console.log("Token 用量:", JSON.stringify(response.usage_metadata, null, 2));
}

// ============================================================
// 2. 流式调用 — 逐 token 输出
// ============================================================
async function basicStream() {
  console.log("\n━━━ 02. 流式调用 ━━━\n");

  const model = new ChatOpenAI(modelConfig);

  const messages = [
    new SystemMessage("你是一个有帮助的助手。"),
    new HumanMessage("用 markdown 写一段关于 LangChain 的简短介绍，包括它的核心模块。"),
  ];

  const stream = await model.stream(messages);

  process.stdout.write("→ ");
  for await (const chunk of stream) {
    process.stdout.write(chunk.content as string);
  }
  console.log("\n");
}

// ============================================================
// 入口
// ============================================================
async function main() {
  await basicInvoke();
  await basicStream();
  console.log("✅ Demo 01 完成！\n");
}

main().catch((err) => {
  console.error("❌ 运行失败:", err.message);
  if (err.message.includes("API key") || err.message.includes("401")) {
    console.error("\n💡 提示: 请先设置 DEEPSEEK_API_KEY 环境变量");
    console.error("   cp .env.example .env 并填入你的 API Key");
  }
  process.exit(1);
});
