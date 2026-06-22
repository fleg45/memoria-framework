"""Generate a 200-question Chinese memory evaluation dataset using LLM.

Creates 10 scenarios (each 15-25 turns dialog + 20 Q&A pairs) covering
diverse domains to evaluate Chinese-language memory retrieval quality.

Usage:
    python benchmarks/custom_chinese/generate.py \
        --api-key=sk-xxx --output=dataset.json
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from memoria.llm.openai_compatible import OpenAICompatibleLLMProvider
from memoria.config import LLMConfig

SCENARIOS = [
    {
        "id": "travel_001",
        "name": "旅游规划",
        "theme": "用户和AI助手讨论日本东京旅行计划，涉及预算、景点、签证、住宿等多个细节",
        "topics": ["东京塔", "浅草寺", "秋叶原", "预算3万元", "7天行程", "签证办理", "日币兑换"],
    },
    {
        "id": "tech_002",
        "name": "技术故障排查",
        "theme": "用户报告服务器CPU异常升高，AI逐步引导排查：检查进程→分析日志→定位内存泄漏→修复部署",
        "topics": ["Docker容器", "Nginx 502", "Python asyncio", "内存泄漏", "Prometheus监控", "回滚部署"],
    },
    {
        "id": "preference_003",
        "name": "个人偏好与习惯",
        "theme": "多次对话中用户透露各种偏好：咖啡口味、代码风格、工作时间、不喜欢被打断等",
        "topics": ["冰美式", "VSCode主题Nord", "上午10点后开会", "异步编程", "番茄工作法", "Neovim"],
    },
    {
        "id": "learning_004",
        "name": "学习辅导",
        "theme": "用户在学习机器学习，AI辅导从线性回归→决策树→随机森林→XGBoost的渐进学习过程",
        "topics": ["过拟合", "交叉验证", "特征工程", "Kaggle竞赛", "PyTorch vs TensorFlow", "GPU显存不足"],
    },
    {
        "id": "health_005",
        "name": "健康管理",
        "theme": "用户记录健康数据并获取建议：睡眠质量、运动量、饮食记录、体检指标追踪",
        "topics": ["深度睡眠2.5小时", "每周跑步3次", "血压120/80", "维生素D偏低", "碳水分量控制"],
    },
    {
        "id": "work_006",
        "name": "工作协作",
        "theme": "跨部门项目协作讨论：PR review流程、发布计划、on-call排班、技术债务处理",
        "topics": ["Sprint回顾", "Postmortem文档", "Git Flow vs Trunk Based", "CI/CD流水线", "Code Review标准"],
    },
    {
        "id": "entertainment_007",
        "name": "娱乐推荐",
        "theme": "AI根据用户历史偏好推荐电影/音乐/书籍，用户提供反馈逐步优化推荐",
        "topics": ["科幻电影", "Hans Zimmer配乐", "三体小说", "独立游戏", "Netflix纪录片"],
    },
    {
        "id": "finance_008",
        "name": "理财规划",
        "theme": "用户咨询理财建议：基金定投、保险配置、税收优化、购房首付规划",
        "topics": ["沪深300指数", "年化收益6%目标", "房贷利率LPR", "个税专项扣除", "应急金6个月"],
    },
    {
        "id": "social_009",
        "name": "社交关系",
        "theme": "用户讨论职场人际关系：团队冲突调解、1:1沟通技巧、向上管理策略",
        "topics": ["非暴力沟通", "利益相关者分析", "PIP改进计划", "跨文化团队", "远程办公沟通"],
    },
    {
        "id": "creative_010",
        "name": "创意写作",
        "theme": "用户和AI协作写短篇小说：设定世界观→角色设计→情节大纲→逐章写作→反复修改",
        "topics": ["赛博朋克2077世界观", "女主角黑客ID叫Neon", "反派是AI公司CEO", "反转结局设计", "第一人称视角"],
    },
]

PROMPT_TEMPLATE = """你是一个数据集合成助手。请根据以下场景主题生成模拟对话和问答对。

场景：{name}（{theme}）
关键话题：{topics}

请生成：
1. 一个 15-25 轮的模拟对话（user 和 assistant 交替发言），对话中自然融入关键话题
2. 20 个基于对话内容的事实性问题（每个问题附带答案和答案出现在第几轮对话中）

请严格按照以下 JSON 格式输出（不要包含其他文字）：
{{
  "dialog": [
    {{"turn": 1, "role": "user", "content": "..."}},
    {{"turn": 2, "role": "assistant", "content": "..."}},
    ...
  ],
  "questions": [
    {{"id": "q001", "question": "...", "answer": "...", "relevant_turn": 3, "type": "semantic", "difficulty": "easy"}},
    ...
  ]
}}

注意：
- questions 数组必须恰好包含 20 个问题
- relevant_turn 必须是对话中确实包含答案信息的轮次编号
- type 从以下选择：semantic（事实型）、episodic（事件型）、temporal（时间型）、relational（关系型）
- difficulty 从以下选择：easy（直接提及）、medium（需要关联2-3轮）、hard（需要多轮推理）
- 对话和问题中必须包含关键话题中的信息"""


async def generate_dataset(
    api_key: str,
    api_base_url: str = "https://api.deepseek.com/v1",
    api_model: str = "deepseek-chat",
    output: str = "dataset.json",
):
    config = LLMConfig(api_key=api_key, base_url=api_base_url, model=api_model)
    llm = OpenAICompatibleLLMProvider(config)

    scenarios_out = []

    for i, scenario in enumerate(SCENARIOS):
        print(f"\n[{i + 1}/{len(SCENARIOS)}] Generating: {scenario['name']}...")

        prompt = PROMPT_TEMPLATE.format(
            name=scenario["name"],
            theme=scenario["theme"],
            topics=", ".join(scenario["topics"]),
        )

        try:
            result = await llm.generate_json(prompt, max_tokens=8192)
        except Exception as e:
            print(f"  Error: {e}")
            continue

        if "dialog" not in result or "questions" not in result:
            print(f"  Invalid response, skipping")
            continue

        # Ensure exactly 20 questions
        questions = result["questions"][:20]
        for j, q in enumerate(questions):
            if "id" not in q:
                q["id"] = f"{scenario['id']}_q{j:03d}"
            if "type" not in q:
                q["type"] = "semantic"
            if "difficulty" not in q:
                q["difficulty"] = "medium"

        scenarios_out.append({
            "id": scenario["id"],
            "name": scenario["name"],
            "dialog": result["dialog"],
            "questions": questions,
        })

        print(f"  Got {len(result['dialog'])} dialog turns, {len(questions)} questions")

    dataset = {
        "scenarios": scenarios_out,
        "total_questions": sum(len(s["questions"]) for s in scenarios_out),
    }

    with open(output, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print(f"\nDataset saved to {output}")
    print(f"Total scenarios: {len(scenarios_out)}")
    print(f"Total questions: {dataset['total_questions']}")


def main():
    parser = argparse.ArgumentParser(description="Generate Chinese memory benchmark dataset")
    parser.add_argument("--api-key", required=True, help="LLM API key")
    parser.add_argument("--api-base-url", default="https://api.deepseek.com/v1")
    parser.add_argument("--api-model", default="deepseek-chat")
    parser.add_argument("--output", default="benchmarks/custom_chinese/dataset.json")
    args = parser.parse_args()

    asyncio.run(
        generate_dataset(
            api_key=args.api_key,
            api_base_url=args.api_base_url,
            api_model=args.api_model,
            output=args.output,
        )
    )


if __name__ == "__main__":
    main()
