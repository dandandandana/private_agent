# tools/__init__.py
from .search_tool import SearchTool
from .summary_tool import SummaryTool
from .intent_tool import IntentAnalysisTool  # 直接引入，不做装饰注册

# 创建搜索工具实例
search_tool = SearchTool()

# 延迟初始化总结工具（需传入LLM实例，在main中完成）
summary_tool = None
intent_tool = None  # 需在主程序中传入LLM实例后赋值

from .view_web_tool import ViewWebTool

view_web_tool = None  # 需在主程序中传入LLM实例后赋值
from .chat_tool import ChatTool
from .check_tool import CheckTool

# 聊天工具（需传入LLM实例，故延迟初始化）
chat_tool = None

# 检查工具（可直接实例化）
check_tool = CheckTool()
from .rag_tool import RagTool

# RAG工具（可直接实例化，若需传入其他依赖可延迟初始化）
rag_tool = RagTool()
from .work_tool import WorkTool
work_tool = WorkTool()
from .merge_search_tool import MergeSearchTool

# 合并搜索-总结工具实例（可直接用，无需传LLM则用默认）
merge_search_tool = MergeSearchTool()
from .prompt_tool import AgentPromptGenerator

# AgentPromptGenerator 为 prompt 专用生成器，支持多 agent 类型和三段式 prompt 自动拼装
prompt_generator = AgentPromptGenerator()
