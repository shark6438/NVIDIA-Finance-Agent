import os
import pickle
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from step2_chunk import run_day2_chunking

# 基础配置
DB_PATH = "./chroma_db"
COLLECTION_NAME = "nvidia_2024_report"
CHUNKS_CACHE = "chunks_cache.pkl" # 缓存切分结果

def build_vector_db():
    print("🚀 开始 Day 3 任务：向量库构建 (优化版)...")
    
    # 1. 解决重复切分问题：检查是否有缓存
    if os.path.exists(CHUNKS_CACHE):
        print(f"📦 发现本地缓存，正在直接加载 {CHUNKS_CACHE}...")
        with open(CHUNKS_CACHE, "rb") as f:
            chunks = pickle.load(f)
    else:
        print("🔍 未发现缓存，正在执行语义切分 (耗时较长)...")
        chunks = run_day2_chunking("nvidia_2024.md")
        # 保存切分结果，下次不用再等 280 秒
        with open(CHUNKS_CACHE, "wb") as f:
            pickle.dump(chunks, f)
        print(f"✅ 切分结果已保存至 {CHUNKS_CACHE}")

    # 2. 初始化 ChromaDB
    client = chromadb.PersistentClient(path=DB_PATH)
    embedding_fn = SentenceTransformerEmbeddingFunction(
        model_name="BAAI/bge-m3",
        device="cuda" # 锁定 3060 加速
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn
    )

    # 3. 分批入库 (解决 OOM 报错的核心)
    print(f"正在分批为 {len(chunks)} 个块建立索引 (每批 5 个，防止 3060 显存溢出)...")
    
    batch_size = 5 # 如果还报错，可以调小到 2
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        
        batch_docs = [c.page_content for c in batch]
        batch_metadatas = [{"source": "nvidia_2024.md", "id": i+j} for j, _ in enumerate(batch)]
        batch_ids = [f"id_{i+j}" for j, _ in enumerate(batch)]
        
        collection.add(
            documents=batch_docs,
            metadatas=batch_metadatas,
            ids=batch_ids
        )
        print(f"✅ 已完成: {min(i + batch_size, len(chunks))}/{len(chunks)}")

    print(f"🎉 恭喜！全量数据已安全存入向量库。")

    # 4. 验证检索 (雷达扫描)
    query = "What is NVIDIA's revenue growth in Data Center business?"
    results = collection.query(query_texts=[query], n_results=1)
    print(f"\n🔍 检索测试成功，最相关内容预览：\n{results['documents'][0][0][:200]}...")

if __name__ == "__main__":
    build_vector_db()