from typing import List, Optional

from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import os
from config import config

# 导入各种文档加载器
from langchain_community.document_loaders import TextLoader, PyPDFLoader, Docx2txtLoader
try:
    from langchain_community.document_loaders.markdown import MarkdownLoader
except ImportError:
    MarkdownLoader = None
try:
    from langchain_community.document_loaders import Docx2txtLoader
except ImportError:
    Docx2txtLoader = None

class RagTool:
    """
    文档嵌入存储与相似性检索工具，支持基于嵌入的检索增强生成（RAG）。
    依赖本地向量数据库（如Chroma）和SentenceTransformer嵌入模型。
    """

    def __init__(self):
        # 嵌入模型名称可由 config 设置
        self.embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
        self.vector_db = self._init_vector_db()
        # 可扩展: 支持多vector_db/多知识源

    def _init_vector_db(self) -> Chroma:
        """初始化Chroma向量数据库"""
        return Chroma(
            persist_directory=config.VECTOR_DB_PATH,
            embedding_function=self.embeddings
        )

    def embed_document(self, texts: List[str], metadatas: Optional[List[dict]] = None) -> None:
        """
        嵌入一组文本并保存到向量数据库。支持可选的元数据关联。
        """
        from langchain_core.documents import Document
        docs = [Document(page_content=t, metadata=metadatas[i] if metadatas else {}) for i, t in enumerate(texts)]
        self.vector_db.add_documents(docs)
        self.vector_db.persist()

    def add_document(self, file_path: str, metadata: Optional[dict] = None) -> bool:
        """
        添加单个文档文件到知识库，读取内容并嵌入。成功返回True，否则False。
        支持pdf, doc, docx, txt, markdown格式（自动按扩展名选择合适loader）
        """
        if not os.path.exists(file_path) or not os.path.isfile(file_path):
            return False

        ext = os.path.splitext(file_path)[-1].lower()
        loader = None

        try:
            if ext == ".txt":
                loader = TextLoader(file_path, encoding="utf-8")
            elif ext == ".pdf":
                loader = PyPDFLoader(file_path)
            elif ext == ".docx":
                if Docx2txtLoader is not None:
                    loader = Docx2txtLoader(file_path)
                else:
                    print("Docx2txtLoader不可用，请安装相关依赖")
                    return False
            elif ext == ".doc":
                # 尝试用docx2txt的方式（注：doc格式需第三方库如mammoth等，简单处理）
                if Docx2txtLoader is not None:
                    loader = Docx2txtLoader(file_path)
                else:
                    print("Docx2txtLoader不可用，请安装相关依赖")
                    return False
            elif ext in [".md", ".markdown"]:
                if MarkdownLoader is not None:
                    loader = MarkdownLoader(file_path)
                else:
                    # 兼容方案，若MarkdownLoader找不到，尝试用TextLoader直接读取
                    loader = TextLoader(file_path, encoding="utf-8")
            else:
                print(f"暂不支持的文件类型: {ext}")
                return False

            docs = loader.load()
            # docs为List[Document]，如需要可meta合入
            # 支持传入metadata，分配到每个分块
            meta = metadata if metadata else {}
            contents = [doc.page_content for doc in docs]
            metadatas = [meta for _ in contents]
            self.embed_document(contents, metadatas)
            return True
        except Exception as e:
            print(f"添加文档失败: {str(e)}")
            return False

    def similarity_search(self, query: str, top_k: Optional[int] = None) -> List[str]:
        """
        对query进行语义相似性检索，返回最相似文档内容列表。
        """
        k = top_k or config.KNOWLEDGE_TOP_K
        docs = self.vector_db.similarity_search(query, k=k)
        return [doc.page_content for doc in docs] if docs else []

    def clear_database(self) -> None:
        """
        清空向量数据库内容（慎用）。
        """
        # Chroma数据库暂不支持原生清空API，可重建数据库目录
        db_path = config.VECTOR_DB_PATH
        if os.path.exists(db_path):
            import shutil
            shutil.rmtree(db_path)
        self.vector_db = self._init_vector_db()

