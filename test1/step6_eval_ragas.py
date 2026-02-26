import os
import re
import pandas as pd
from dotenv import load_dotenv
from datasets import Dataset
from ragas import evaluate
# 修正导入：使用新版初始化方式
from ragas.metrics import context_recall
from langchain_openai import ChatOpenAI
from step5_rerank import run_day5_rerank

# 1. 加载环境
load_dotenv()

# 2. 智谱补丁（保持不变，解决 JSON 格式问题）
class ZhipuJSONFixer(ChatOpenAI):
    def invoke(self, *args, **kwargs):
        response = super().invoke(*args, **kwargs)
        if hasattr(response, 'content') and isinstance(response.content, str):
            clean_content = re.sub(r'^```(?:json)?\s*', '', response.content.strip())
            clean_content = re.sub(r'\s*```$', '', clean_content)
            response.content = clean_content
        return response

zhipu_api_key = os.getenv("ZHIPUAI_API_KEY")
eval_llm = ZhipuJSONFixer(
    model="glm-4-flash", 
    openai_api_key=zhipu_api_key,
    openai_api_base="https://open.bigmodel.cn/api/paas/v4/",
    temperature=0.01,
)

# 3. 构造测试数据集（Q3 已换成 R&D 投入）
eval_questions = [
    "What was NVIDIA's total revenue and growth rate for fiscal 2024?",
    "What is the case number of the securities class action lawsuit mentioned in Note 13?",
    "How much did NVIDIA spend on Research and Development (R&D) in fiscal 2024?", # 换题
    "What was the specific revenue for the Data Center business in fiscal 2024?",
    "What is Proposal 3 in the 2024 Annual Meeting?"
]

ground_truths = [
    "Revenue was a record $60.9 billion, up 126%.",
    "The case number is 4:18-cv-07669-HSG.",
    "$8.68 billion.", # 换答案
    "Data Center revenue was a record $47.5 billion, up 217%.",
    "Ratification of PwC as independent auditor for fiscal 2025."
]

def run_day6_evaluation():
    print("🚀 启动 Day 6 评估任务（指标初始化修正版）...")
    results_data = []

    for i, query in enumerate(eval_questions):
        print(f"\n[Q{i+1}] 正在检索: {query}")
        # 调大 top_k 以获得更好的召回率
        reranked_docs = run_day5_rerank(query, top_k_rerank=30)
        
        if not reranked_docs:
            contexts = ["No context found"]
        else:
            contexts = [doc['content'] for doc in reranked_docs[:3]]
        
        results_data.append({
            "question": query,
            "contexts": contexts,
            "ground_truth": ground_truths[i]
        })

    dataset = Dataset.from_list(results_data)

    # --- 关键修复：实例化指标并注入 LLM ---
    # 这一步解决了 "All metrics must be initialised" 报错
    context_recall_metric = context_recall
    context_recall_metric.llm = eval_llm

    print("\n🤖 正在请求智谱 AI 打分...")
    
    try:
        result = evaluate(
            dataset=dataset,
            metrics=[context_recall_metric] # 使用已配置好的实例
        )
        
        df = result.to_pandas()
        
        print("\n" + "★" * 50)
        print("✅ 评估成功！")
        if df is not None and not df.empty:
            # 兼容不同版本的列名显示
            print(df)
            print(f"\n📊 平均召回率 (Context Recall): {df['context_recall'].mean():.4f}")
        print("★" * 50)

    except Exception as e:
        print(f"\n🚨 运行出错: {e}")

if __name__ == "__main__":
    run_day6_evaluation()