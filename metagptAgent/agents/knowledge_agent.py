# agents/knowledge_agent.py
from typing import Optional, List
from .base_agent import BaseAgent
from tools.knowledge_tool import KnowledgeTool

class KnowledgeAgent(BaseAgent):
    def __init__(self):
        super().__init__()
        self.knowledge_tool = KnowledgeTool()
        # 注册工具方法
        self.register_tool("search_knowledge", self.knowledge_tool.search_knowledge)
        self.register_tool("add_document", self.knowledge_tool.add_document)

    def run(
        self,
        query: str,
        action: str = "search"  # "search" 检索 / "add" 添加文档
    ) -> Optional[List[str]]:
        try:
            if action == "search":
                return self.call_tool("search_knowledge", query=query)
            elif action == "add":
                return self.call_tool("add_document", filepath=query)  # query 此处为文件路径
            else:
                self.logger.error(f"未知操作: {action}")
                return None
        except Exception as e:
            self.logger.error(f"KnowledgeAgent 执行失败: {str(e)}")
            return None