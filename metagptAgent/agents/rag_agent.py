from typing import Optional, List
from .base_agent import BaseAgent
from tools import rag_tool

class RagAgent(BaseAgent):
    """
    基于嵌入的检索增强生成 (RAG) Agent，用于文档语义检索与自动问答
    """

    def __init__(self):
        super().__init__()
        self.rag_tool = rag_tool   # 全局rag_tool实例
        
        # 注册rag_tool暴露的全部方法
        self.register_tool("similarity_search", self.rag_tool.similarity_search)
        self.register_tool("embed_document", self.rag_tool.embed_document)
        self.register_tool("clear_database", self.rag_tool.clear_database)
        # 查漏补缺：rag_tool中还有add_document，按需补充到agent接口
        self.register_tool("add_document", self.rag_tool.add_document)

    def run(
        self,
        query: str,
        action: str = "search",      # "search" 检索 / "embed" 嵌入 / "clear" 清空DB / "add_doc" 添加文件
        texts: Optional[List[str]] = None,
        metadatas: Optional[List[dict]] = None,
        top_k: Optional[int] = None,
        file_path: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> Optional[List[str]]:
        """
        统一接口:
        - search: 检索相似文档 (query)
        - embed: 文档嵌入
        - clear: 清空向量数据库（慎用）
        - add_doc: 添加单个文档文件到知识库
        """
        try:
            if action == "search":
                return self.call_tool("similarity_search", query=query, top_k=top_k)
            elif action == "embed":
                # texts和metadatas都必须传递
                if texts:
                    self.call_tool("embed_document", texts=texts, metadatas=metadatas)
                    return ["✅ 文档已嵌入知识库"]
                else:
                    self.logger.error("嵌入文档时 texts 参数不能为空")
                    return None
            elif action == "clear":
                self.call_tool("clear_database")
                return ["✅ 向量数据库已清空"]
            elif action == "add_doc":
                # add_document 需要 file_path，metadata 可选
                if file_path:
                    success = self.call_tool("add_document", file_path=file_path, metadata=metadata)
                    return ["✅ 文档已添加知识库"] if success else ["❌ 添加文档失败"]
                else:
                    self.logger.error("添加文档时 file_path 参数不能为空")
                    return None
            else:
                self.logger.error(f"未知操作: {action}")
                return None
        except Exception as e:
            self.logger.error(f"RagAgent 执行失败: {str(e)}")
            return None
