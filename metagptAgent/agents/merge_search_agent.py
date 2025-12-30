"""
merge_search_agent.py

本Agent用于聚合在线搜索后的多个网页内容，并统一总结输出，调用新版 tools/merge_search_tool.py 的 MergeSearchTool 实现全部聚合流程（接口与新版merge_search_tool.py逻辑保持一致）。
"""

from typing import Optional
from config import config
from tools.merge_search_tool import MergeSearchTool
from langchain_community.chat_models import ChatTongyi

class MergeSearchAgent:
    """
    基于新版 MergeSearchTool 实现。
    搜索得到前若干网页后，批量抓取页面内容，结构化聚合总结输出结论。
    所有底层步骤（搜索、抓取、聚合）委托给新版 merge_search_tool.py，接口保持对齐。
    """
    def __init__(self, llm: Optional[ChatTongyi] = None):
        """
        可自定义LLM，也可用全局配置，默认懒加载ChatTongyi。
        """
        self.tool = MergeSearchTool(llm)

    def merge_search(
        self,
        query: str,
        length: Optional[str] = None,
        num_results: Optional[int] = None
    ) -> Optional[str]:
        """
        外部主入口：直接委托新版MergeSearchTool的merge_search_and_summary方法，输出整体总结。
        Args:
            query: 搜索问题
            length: 总结长度（"简洁"|"详细"），可选
            num_results: 搜索结果数量，默认取tool配置
        Returns:
            聚合结构化总结，查无有效信息/失败时返回None
        """
        return self.tool.merge_search_and_summary(
            query=query,
            length=length,
            num_results=num_results
        )

    def run(
        self,
        query: str,
        length: Optional[str] = None,
        num_results: Optional[int] = None
    ) -> Optional[str]:
        """
        对齐标准agent接口，实际调用merge_search。
        """
        return self.merge_search(query, length=length, num_results=num_results)

# 快捷单例
merge_search_agent = MergeSearchAgent()
