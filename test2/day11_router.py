from langgraph.graph import StateGraph, END
from day9_grader import grade_documents # 复用昨天的审计员
from day10_web_search import web_search_node # 复用昨天的搜索器
from typing import List, TypedDict

# --- 1. 状态定义保持一致 ---
class AgentState(TypedDict):
    question: str
    documents: List[str]
    web_search_needed: bool
    generation: str

# --- 2. 核心路由函数：决定生死 ---
def decide_to_generate(state: AgentState):
    """
    路由逻辑：根据 web_search_needed 标志位决定下一站。
    """
    print("--- 路由决策中... ---")
    if state["web_search_needed"]:
        print("💡 结果：文档不足或有噪音，转向联网搜索。")
        return "transform_query" # 这是一个中间逻辑，通往 web_search
    else:
        print("💡 结果：文档质量良好，直接生成回答。")
        return "generate"

# --- 3. 模拟一个生成节点 (Day 12 会细写) ---
def generate_node(state: AgentState):
    print("--- 正在生成最终回答 ---")
    return {"generation": "这是根据财报和联网信息总结的结果。"}

# --- 4. 组装图 ---
workflow = StateGraph(AgentState)

# 添加节点
workflow.add_node("grade_docs", grade_documents)   # 审计
workflow.add_node("web_search", web_search_node)   # 搜网
workflow.add_node("generate", generate_node)       # 生成

# 设置逻辑流
workflow.set_entry_point("grade_docs")

# 【核心：添加条件边】
workflow.add_conditional_edges(
    "grade_docs",           # 从审计节点开始判断
    decide_to_generate,     # 调用决策函数
    {
        "transform_query": "web_search", # 如果返回这个，去搜网
        "generate": "generate"           # 如果返回这个，去生成
    }
)

# 搜索完后再回过头去生成（或者再审一遍，为了简单直接去生成）
workflow.add_edge("web_search", "generate")
workflow.add_edge("generate", END)

# 编译
app = workflow.compile()

# --- 5. 验收测试 ---
if __name__ == "__main__":
    # 测试 1：高质量文档，应跳过搜索
    state_ok = {"question": "英伟达营收", "documents": ["2024年营收609亿"], "web_search_needed": False}
    print("\n--- 场景 A：数据充足 ---")
    app.invoke(state_ok)

    # 测试 2：文档包含干扰项，应触发搜索
    state_noise = {"question": "马斯克推特", "documents": ["红烧肉的做法"], "web_search_needed": False}
    print("\n--- 场景 B：数据有干扰 ---")
    app.invoke(state_noise)