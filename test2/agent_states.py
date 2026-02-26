from typing import List, TypedDict
from langgraph.graph import StateGraph, END

# --- 核心动作：定义状态结构 ---
class AgentState(TypedDict):
    """
    Agent 的共享状态。
    每个键（Key）都代表了 Agent 在决策过程中需要记录的一种信息。
    """
    question: str            # 用户输入的原始财务问题
    documents: List[str]     # 存储检索到的财报文本块列表 (Context)
    web_search_needed: bool  # 逻辑信号：若检索内容不匹配，则设为 True 触发联网搜索
    generation: str          # 存储 LLM 最终生成的财务分析报告内容

# --- 核心动作：初始化与编译 ---
# 1. 声明一个以 AgentState 为蓝图的工作流
workflow = StateGraph(AgentState)

# 2. 验收标准：即使是一个“空”图，也需要至少一个节点和一条边才能通过编译。
# 我们在这里加一个占位节点 (dummy_node) 来通过验证。

def dummy_node(state: AgentState):
    """一个简单的占位节点，仅打印当前状态并返回"""
    print(f"--- 当前处理的问题是: {state.get('question')} ---")
    return state

# 构建极简逻辑：开始 -> 占位节点 -> 结束
workflow.add_node("start_node", dummy_node)
workflow.set_entry_point("start_node")
workflow.add_edge("start_node", END)

# 编译图：如果代码运行到这里没报错，说明 State 定义和图结构完全合法
try:
    app = workflow.compile()
    print("✅ Day 8 验收成功：AgentState 已定义，StateGraph 编译通过！")
except Exception as e:
    print(f"❌ 编译失败: {e}")