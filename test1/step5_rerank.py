import os
import pickle
import torch
from FlagEmbedding import FlagReranker
from step4_hybrid_search import run_hybrid_search

def run_day5_rerank(query, top_k_rerank=30):
    print(f"🚀 启动 Day 5 任务：重排序 (Reranking)...")
    
    # 1. 获取 Day 4 的混合检索结果
    # 注意：确保你的 step4 里的 run_hybrid_search 会 return 一个列表
    print("正在进行初步检索（向量 + BM25）...")
    initial_results = run_hybrid_search(query, top_k=top_k_rerank)
    
    if not initial_results or len(initial_results) == 0:
        print("❌ 错误：初步检索没有找到任何结果，请检查 Day 4 或 Day 3 的数据！")
        return

    print(f"✅ 找到 {len(initial_results)} 个候选块，准备开始精排...")

    # 2. 准备精排数据
    passages = [res['content'] for res in initial_results]
    query_passage_pairs = [[query, p] for p in passages]

    # 3. 加载 Reranker 模型（锁定本地 3060）
    # 第一次运行会自动下载模型，约 2GB，请耐心等待进度条
    print("🧠 正在加载精排模型 (bge-reranker-v2-m3)...")
    try:
        reranker = FlagReranker('BAAI/bge-reranker-v2-m3', use_fp16=True) 
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    # 4. 计算精排分数
    print(f"⚖️ 正在进行深度语义比对（Cross-Encoder）...")
    scores = reranker.compute_score(query_passage_pairs, normalize=True)

    # 5. 合并并重排
    for i, score in enumerate(scores):
        initial_results[i]['rerank_score'] = score

    final_reranked = sorted(initial_results, key=lambda x: x['rerank_score'], reverse=True)

    # 6. 验收输出
    print("\n" + "★"*30)
    print("✅ 重排序 (Rerank) 完成！")
    top_1 = final_reranked[0]
    print(f"ID: {top_1['id']} | 精排得分: {top_1['rerank_score']:.4f}")
    print("-" * 20)
    print(f"【Top 1 核心内容】：\n{top_1['content'][:500]}") # 打印前500字
    print("★"*30)
    return final_reranked

# --- 关键：必须有这段代码，脚本才会执行 ---
if __name__ == "__main__":
    # 验收提问：问一个关于数据中心具体营收的问题
    test_query = "What was the revenue for NVIDIA Data Center business in fiscal year 2024?"
    run_day5_rerank(test_query)