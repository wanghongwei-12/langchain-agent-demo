/**
 * Demo 02 — Agent 与工具调用
 *
 * 目标：理解 Agent 的核心工作机制 —— 模型自主决定何时调用工具、如何组合工具。
 *
 * 核心概念：
 * - Tool:       一个可被模型调用的函数，有明确的输入 schema 和描述
 * - Agent:      将 LLM + Tools + 推理循环打包在一起
 * - ReAct 模式:  Reasoning + Acting，即"思考→行动→观察→再思考"循环
 *
 * 在这个 Demo 中，Agent 会拿到两个工具：
 *   1. calculator — 安全的数学表达式计算器
 *   2. datetime   — 日期时间查询工具
 *
 * 你可以尝试问复合问题，看 Agent 如何自动分解并组合工具调用。
 */

import "dotenv/config";
import { ChatOpenAI } from "@langchain/openai";
import { tool } from "@langchain/core/tools";
import { HumanMessage } from "@langchain/core/messages";
import { createReactAgent } from "@langchain/langgraph/prebuilt";
import { z } from "zod";

// DeepSeek API 配置
const modelConfig = {
  model: "deepseek-chat",
  temperature: 0,
  configuration: {
    baseURL: "https://api.deepseek.com",
  },
};

// ============================================================
// 工具定义
// ============================================================

/**
 * 工具 1: 计算器
 * 使用 Function 构造器做安全表达式求值（仅允许数学运算）
 */
const calculator = tool(
  async ({ expression }: { expression: string }) => {
    const sanitized = expression.replace(/\s/g, "");

    // 安全检查：只允许数字和数学运算符
    if (!/^[\d+\-*/().%\s]+$/.test(sanitized)) {
      return `错误：表达式包含不允许的字符。只允许数字和 + - * / ( ) . %`;
    }

    try {
      const result = Function(`"use strict"; return (${sanitized})`)();
      return `${expression} = ${result}`;
    } catch {
      return `错误：无法计算表达式 "${expression}"，请检查语法`;
    }
  },
  {
    name: "calculator",
    description:
      "计算数学表达式。支持加减乘除、括号、百分比。输入示例：'2 + 3 * 4' 或 '(15 + 8) * 2'",
    schema: z.object({
      expression: z.string().describe("要计算的数学表达式，如 '2 + 3 * 4' 或 '(100 - 25) / 5'"),
    }),
  }
);

/**
 * 工具 2: 日期时间查询
 */
const datetime = tool(
  async ({ query }: { query: string }) => {
    const now = new Date();
    const weekdays = ["日", "一", "二", "三", "四", "五", "六"];

    const info = {
      date: now.toLocaleDateString("zh-CN", {
        year: "numeric",
        month: "long",
        day: "numeric",
      }),
      time: now.toLocaleTimeString("zh-CN", { hour12: false }),
      weekday: `星期${weekdays[now.getDay()]}`,
      iso: now.toISOString(),
    };

    const q = query.toLowerCase();
    if (q.includes("星期") || q.includes("周")) {
      return `今天是 ${info.date}，${info.weekday}`;
    }
    if (q.includes("时间") || q.includes("几点")) {
      return `当前时间是 ${info.time}`;
    }
    if (q.includes("日期") || q.includes("今天")) {
      return `今天是 ${info.date}`;
    }

    return [`当前日期: ${info.date} ${info.weekday}`, `当前时间: ${info.time}`, `ISO: ${info.iso}`].join("\n");
  },
  {
    name: "datetime",
    description: "查询当前日期、时间、星期几等信息",
    schema: z.object({
      query: z.string().describe("查询类型，如 '今天几号'、'现在几点'、'今天星期几'、'完整时间'"),
    }),
  }
);

// ============================================================
// Agent 创建 & 交互
// ============================================================

async function main() {
  console.log("━━━ Agent 工具调用 Demo ━━━\n");

  const model = new ChatOpenAI(modelConfig);
  const agent = createReactAgent({
    llm: model,
    tools: [calculator, datetime],
  });

  const testCases = [
    {
      label: "单步计算",
      question: "计算 (15 * 8 + 42) / 3 的结果",
    },
    {
      label: "查询时间",
      question: "今天是什么日子？星期几？",
    },
    {
      label: "组合工具调用（多步推理）",
      question:
        "我的年龄是 34 岁，今天是 2026 年 6 月 18 日。请告诉我：我出生年份的各位数字之和是多少？另外今天是星期几？",
    },
  ];

  for (const { label, question } of testCases) {
    console.log(`\n${"─".repeat(60)}`);
    console.log(`📌 ${label}`);
    console.log(`❓ ${question}`);
    console.log(`${"─".repeat(60)}\n`);

    const result = await agent.invoke({
      messages: [new HumanMessage(question)],
    });

    const messages = result.messages;
    const finalMessage = messages[messages.length - 1];

    console.log(`🤖 最终回答:\n${finalMessage.content}\n`);

    const toolCalls = messages.filter((m) => m.getType() === "tool");
    if (toolCalls.length > 0) {
      console.log(`🔧 工具调用次数: ${toolCalls.length}`);
      for (const tc of toolCalls) {
        console.log(`   - ${tc.name}: ${tc.content}`);
      }
    }
  }

  console.log(`${"─".repeat(60)}`);
  console.log("✅ Demo 02 完成！");
  console.log("\n💡 试试修改上面的 question，看 Agent 如何处理不同问题！");
}

main().catch((err) => {
  console.error("❌ 运行失败:", err.message);
  if (err.message.includes("API key") || err.message.includes("401")) {
    console.error("\n💡 提示: 请先设置 DEEPSEEK_API_KEY 环境变量");
  }
  process.exit(1);
});
