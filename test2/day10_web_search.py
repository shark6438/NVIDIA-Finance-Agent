import os
from typing import List, TypedDict
from tavily import TavilyClient
from dotenv import load_dotenv

load_dotenv()

# --- 复用 Day 8/9 的状态定义 ---
class AgentState(TypedDict):
    question: str
    documents: List[str]
    web_search_needed: bool
    generation: str

# --- 第一步：初始化 Tavily 客户端 ---
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

# --- 第二步：封装 Web 搜索节点 ---
def web_search_node(state: AgentState):
    """
    联网搜索节点：修复了字典提取逻辑。
    """
    print("--- 正在执行联网搜索 (Tavily) ---")
    question = state["question"]
    
    # 1. 执行搜索
    response = tavily.search(query=question, k=3)
    
    # 2. 安全提取结果列表 (重点！)
    results = response.get("results", [])
    
    # 3. 拼接内容
    if not results:
        print("⚠️ Tavily 未找到相关结果")
        return {"documents": state.get("documents", [])}

    joined_contents = "\n\n".join(
        [res.get("content", "") for res in results]
    )
    
    # 4. 更新状态
    documents = state.get("documents", [])
    documents.append(joined_contents)
    
    print(f"✅ 成功从 Web 获取了 {len(results)} 条新证据")
    return {"documents": documents}

# --- 第三步：验收测试 ---
if __name__ == "__main__":
    # 验证问题：验收标准要求的问题
    test_question = "Elon Musk's latest tweet or post from yesterday"
    
    initial_state = {
        "question": test_question,
        "documents": []
    }
    
    print(f"用户提问: {test_question}")
    final_state = web_search_node(initial_state)
    
    print("\n" + "="*50)
    print("🔍 搜索结果预览 (前 500 字):")
    # 这里的 documents 最后一个元素就是刚搜出来的 web 内容
    print(final_state["documents"][-1][:500]) 
    print("="*50)
    
    if len(final_state["documents"]) > 0:
        print("\n✅ Day 10 验收成功：Agent 已成功连接外网！")