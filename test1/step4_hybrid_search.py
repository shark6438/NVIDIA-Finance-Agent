import os
import pickle
import numpy as np
import chromadb
from rank_bm25 import BM25Okapi
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

# --- 基础配置 (必须与 Day 3 对齐) ---
DB_PATH = "./chroma_db"
COLLECTION_NAME = "nvidia_2024_report"
CHUNKS_CACHE = "chunks_cache.pkl"

def rrf_fusion(vector_ids, bm25_ids, k=60):
    """
    RRF 融合算法实现：通过排名而非原始分数进行融合
    公式：Score = 1 / (k + rank)
    """
    fused_scores = {}
    
    # 处理向量路排名
    for rank, doc_id in enumerate(vector_ids):
        fused_scores[doc_id] = fused_scores.get(doc_id, 0) + 1 / (k + rank + 1)
        
    # 处理关键词路排名
    for rank, doc_id in enumerate(bm25_ids):
        fused_scores[doc_id] = fused_scores.get(doc_id, 0) + 1 / (k + rank + 1)
        
    # 按融合分从高到低排序
    sorted_results = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_results

def run_hybrid_search(query, top_k=10):
    """
    执行混合检索并返回 Top K 个结果
    """
    # 1. 加载 Day 3 的基础数据
    if not os.path.exists(CHUNKS_CACHE):
        raise FileNotFoundError("找不到 chunks_cache.pkl，请先运行 Day 3 构建索引！")
    
    with open(CHUNKS_CACHE, "rb") as f:
        chunks = pickle.load(f)
    
    # --- 第一路：向量检索 (Vector Search) ---
    # 利用 3060 寻找语义相近的块
    client = chromadb.PersistentClient(path=DB_PATH)
    embedding_fn = SentenceTransformerEmbeddingFunction(model_name="BAAI/bge-m3", device="cuda")
    collection = client.get_collection(name=COLLECTION_NAME, embedding_function=embedding_fn)
    
    # 向量路多拿一点数据，给融合留空间
    vector_res = collection.query(query_texts=[query], n_results=top_k * 2)
    vector_ids = vector_res['ids'][0]

    # --- 第二路：关键词检索 (BM25) ---
    # 针对生僻词、特定编号的精准打击
    # 简单分词处理
    tokenized_corpus = [c.page_content.lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    
    tokenized_query = query.lower().split()
    bm25_scores = bm25.get_scores(tokenized_query)
    
    # 拿到 BM25 排名靠前的 ID
    top_bm25_indices = np.argsort(bm25_scores)[::-1][:top_k * 2]
    bm25_ids = [f"id_{i}" for i in top_bm25_indices]

    # --- 第三路：RRF 融合 (Fusing) ---
    fused_ranking = rrf_fusion(vector_ids, bm25_ids)

    # 封装返回结果，供 Day 5 或 Day 6 使用
    final_results = []
    for doc_id, score in fused_ranking[:top_k]:
        idx = int(doc_id.split('_')[1])
        final_results.append({
            "id": doc_id,
            "content": chunks[idx].page_content,
            "rrf_score": score
        })
        
    return final_results

if __name__ == "__main__":
    # 验收：搜索一个包含特定编号或术语的 Query
    test_query = "Note 14. Subsequent Events"
    results = run_hybrid_search(test_query)

    print(f"\n🔍 混合检索结果 (Query: {test_query})")
    print("-" * 50)
    for i, res in enumerate(results[:3]):
        print(f"Rank {i+1} | Score: {res['rrf_score']:.5f} | ID: {res['id']}")
        # 打印前 100 个字预览
        print(f"预览: {res['content'][:150].replace('\n', ' ')}...")
        print("-" * 50)