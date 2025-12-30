# tools/knowledge_tool.py
import os
from typing import List, Optional

from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, PyPDFLoader, Docx2txtLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from config import config
from sentence_transformers import SentenceTransformer

# 需要额外安装的包/库说明:
# - 处理 Markdown 加载：需要 langchain_community.document_loaders.MarkdownLoader（pip install markdown, 或者自定义loader）
# - 处理 Excel 加载：需要 langchain_community.document_loaders.ExcelLoader（pip install openpyxl, pandas）
# - 处理图片 OCR：需要 paddleocr 或 pytesseract（pip install paddleocr 或 pip install pytesseract + tesseract安装）

from langchain_community.document_loaders import (
    TextLoader, PyPDFLoader, Docx2txtLoader,
    # ExcelLoader 不再直接导入；见下
)
# 对于 MarkdownLoader，langchain_community 近期已不再导出了，可用自定义/备用方案
try:
    from langchain_community.document_loaders.markdown import MarkdownLoader  # 适配新版
except ImportError:
    MarkdownLoader = None

# ExcelLoader 兼容性导入（兼容 langchain>=0.1.17 变更）
try:
    # LangChain 0.1.17+ 推荐使用如下路径引入
    from langchain_community.document_loaders.excel import ExcelLoader
except ImportError:
    try:
        # 旧版路径（少见于近期版本）
        from langchain_community.document_loaders import ExcelLoader
    except ImportError:
        ExcelLoader = None

# 假设图片OCR用pytesseract
try:
    import pytesseract
    from PIL import Image
except ImportError:
    pytesseract = None

import hashlib
import json

class KnowledgePlan:
    """
    知识库文档管理与操作计划，支持对文档列表的获取、删除、分类、任务规划等功能。
    """

    def __init__(self, knowledge_path: str):
        self.knowledge_path = knowledge_path

    def list_documents(self, tag: Optional[str] = None) -> List[str]:
        """
        列出当前知识库目录下所有支持的文档（txt、pdf、docx、md、xlsx、图片），按标签过滤可选。
        标签通过文件名或元数据中的tag字段实现。
        """
        if not os.path.exists(self.knowledge_path):
            return []
        supported_suffix = (".txt", ".pdf", ".docx", ".md", ".xlsx", ".xls", ".png", ".jpg", ".jpeg")
        files = [
            fname for fname in os.listdir(self.knowledge_path)
            if fname.endswith(supported_suffix) and os.path.isfile(os.path.join(self.knowledge_path, fname))
        ]
        if tag:
            # 假设有一个元数据文件 *.meta.json 存储标签
            files = [f for f in files if self._file_has_tag(f, tag)]
        return files

    def _get_meta_filepath(self, filename: str) -> str:
        return os.path.join(self.knowledge_path, filename + ".meta.json")

    def set_tags(self, filename: str, tags: List[str]) -> bool:
        """
        给文件添加/更新标签（写入到meta json）
        """
        meta_file = self._get_meta_filepath(filename)
        meta = self.get_document_meta(filename)
        meta["tags"] = tags
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False)
        return True

    def get_document_meta(self, filename: str) -> dict:
        """
        获取指定文档的元信息 meta（包含标签等，若无meta json则只给基本信息）
        """
        filepath = os.path.join(self.knowledge_path, filename)
        meta_file = self._get_meta_filepath(filename)
        base_info = {
            "name": filename,
            "path": filepath,
            "size": os.path.getsize(filepath) if os.path.exists(filepath) else 0,
            "suffix": os.path.splitext(filename)[-1],
        }
        if os.path.exists(meta_file):
            try:
                with open(meta_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                base_info.update(data)
            except Exception:
                pass
        return base_info

    def _file_has_tag(self, filename: str, tag: str) -> bool:
        meta = self.get_document_meta(filename)
        tags = meta.get("tags", [])
        return tag in tags if tags else False

    def get_document_info(self, filename: str) -> Optional[dict]:
        """
        获取指定文档基础信息，含tag信息。
        """
        return self.get_document_meta(filename)

    def remove_document(self, filename: str) -> bool:
        """
        从知识库中移除指定文件（包含其标签meta文件）。
        """
        filepath = os.path.join(self.knowledge_path, filename)
        meta_file = self._get_meta_filepath(filename)
        success = True
        for f in [filepath, meta_file]:
            if os.path.exists(f):
                try:
                    os.remove(f)
                except Exception:
                    success = False
        return success

    def plan_update(self) -> dict:
        """
        规划增量更新（简单返回当前文档列表及标签统计等摘要）
        """
        docs = self.list_documents()
        tag_count = {}
        for f in docs:
            for t in self.get_document_meta(f).get("tags", []):
                tag_count[t] = tag_count.get(t, 0) + 1
        return {
            "doc_count": len(docs),
            "documents": docs,
            "tags_stat": tag_count
        }

    def update_document(self, filename: str, src_filepath: str) -> bool:
        """
        用新内容更新替换知识库中的本地文档（同名覆盖）
        """
        dst = os.path.join(self.knowledge_path, filename)
        try:
            os.replace(src_filepath, dst)
            return True
        except Exception:
            return False


class KnowledgeTool:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.document_hash_set = set()
        self.vector_db = self._init_vector_db()
        self._load_local_docs()  # 启动时加载预设目录文档
        try:
            self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            test_embedding = self.embeddings.embed_query("测试文本")
            print(f"模型加载成功，嵌入维度：{len(test_embedding)}")
        except Exception as e:
            print(f"模型加载失败：{str(e)}")

    def _calc_document_hash(self, filepath: str) -> str:
        """计算文档的唯一哈希值，用于去重"""
        hasher = hashlib.md5()
        try:
            with open(filepath, "rb") as f:
                while True:
                    chunk = f.read(65536)
                    if not chunk:
                        break
                    hasher.update(chunk)
            return hasher.hexdigest()
        except Exception:
            return ""

    def _init_vector_db(self) -> Chroma:
        """初始化向量数据库"""
        return Chroma(
            persist_directory=config.VECTOR_DB_PATH,
            embedding_function=self.embeddings
        )

    def _get_loader_and_splitter(self, filepath: str):
        """
        根据文件类型自动选择合适的加载器和分割器
        """
        ext = os.path.splitext(filepath)[-1].lower()
        if ext == ".txt":
            loader = TextLoader(filepath, encoding="utf-8")
            # 代码文件特殊处理，用函数分割（如".py", ".js", ".cpp"等）
            code_exts = (".py", ".js", ".java", ".cpp", ".c", ".go", ".ts", ".rs")
            if filepath.endswith(code_exts):
                # 假设使用 langchain.text_splitter.LanguageSeparator（若无需自定义可替换，用正则分割function/class/def等）
                # 此处应自定义 CodeFunctionSplitter（需实现识别函数/类块，或用开源langchain-community之CodeTextSplitter）
                from langchain.text_splitter import (
                    PythonCodeTextSplitter,
                )
                splitter = PythonCodeTextSplitter(chunk_size=1000)
            else:
                splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
            return loader, splitter

        elif ext == ".pdf":
            loader = PyPDFLoader(filepath)
            splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
            return loader, splitter

        elif ext == ".docx":
            loader = Docx2txtLoader(filepath)
            splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
            return loader, splitter

        elif ext == ".md":
            # 需 pip install markdown
            if MarkdownLoader is not None:
                try:
                    loader = MarkdownLoader(filepath)
                except Exception:
                    loader = TextLoader(filepath, encoding="utf-8")
            else:
                # 回退
                loader = TextLoader(filepath, encoding="utf-8")
            splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=40)
            return loader, splitter

        elif ext in (".xlsx", ".xls"):
            # 需 pip install pandas openpyxl
            if ExcelLoader is None:
                raise ImportError("未找到 ExcelLoader，请确认 langchain_community >=0.0.27 且已安装 openpyxl pandas")
            loader = ExcelLoader(filepath)
            # Excel每行做一个chunk
            splitter = RecursiveCharacterTextSplitter(chunk_size=1, chunk_overlap=0)
            return loader, splitter

        elif ext in (".png", ".jpg", ".jpeg", ".bmp"):
            # OCR图片提取文本（需安装pytesseract + pillow或用paddleocr）
            def ocr_loader(path):
                if pytesseract is None:
                    raise ImportError("pytesseract 未安装，不能OCR图片")
                text = pytesseract.image_to_string(Image.open(path), lang="chi_sim+eng")
                # 伪装成 Document 对象
                from langchain_core.documents import Document
                return [Document(page_content=text, metadata={"source": path})]
            loader = type("OCRLoader", (), {"load": lambda self=filepath: ocr_loader(filepath)})
            splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=40)
            return loader, splitter

        else:
            raise ValueError(f"不支持的文件类型: {ext}")

    def _load_local_docs(self) -> None:
        """加载 KNOWLEDGE_PATH 目录下所有文档，避免重复加载"""
        if not os.path.exists(config.KNOWLEDGE_PATH):
            os.makedirs(config.KNOWLEDGE_PATH)
            return

        # 支持的格式
        supported_suffix = (".txt", ".pdf", ".docx", ".md", ".xlsx", ".xls", ".png", ".jpg", ".jpeg")
        for filename in os.listdir(config.KNOWLEDGE_PATH):
            if not filename.endswith(supported_suffix):
                continue
            filepath = os.path.join(config.KNOWLEDGE_PATH, filename)
            doc_hash = self._calc_document_hash(filepath)
            if not doc_hash or doc_hash in self.document_hash_set:
                continue
            try:
                loader, splitter = self._get_loader_and_splitter(filepath)
                documents = loader.load()
                split_docs = splitter.split_documents(documents)
                if split_docs:
                    self.vector_db.add_documents(split_docs)
                    self.vector_db.persist()
                    self.document_hash_set.add(doc_hash)
            except Exception as e:
                print(f"文档{filename}加载失败: {str(e)}")

    def search_knowledge(self, query: str) -> Optional[List[str]]:
        """检索与查询相关内容"""
        if not config.KNOWLEDGE_ENABLE:
            return None
        results = self.vector_db.similarity_search(
            query, k=config.KNOWLEDGE_TOP_K
        )
        return [doc.page_content for doc in results] if results else None

    def add_document(self, filepath: str, tags: Optional[List[str]] = None) -> bool:
        """
        手动添加单篇文档到知识库，支持动态添加和标注标签
        """
        try:
            ext = os.path.splitext(filepath)[-1].lower()
            filename = os.path.basename(filepath)
            doc_hash = self._calc_document_hash(filepath)
            # 判断是否重复（哈希去重）
            if doc_hash and doc_hash in self.document_hash_set:
                print(f"文档 {filename} 已加载过，重复跳过")
                return False
            loader, splitter = self._get_loader_and_splitter(filepath)
            documents = loader.load()
            split_docs = splitter.split_documents(documents)
            if split_docs:
                self.vector_db.add_documents(split_docs)
                self.vector_db.persist()
                self.document_hash_set.add(doc_hash)

            # 拷贝文件到知识库目录
            dst = os.path.join(config.KNOWLEDGE_PATH, filename)
            if os.path.abspath(filepath) != os.path.abspath(dst):
                import shutil
                shutil.copy(filepath, dst)
            # 保存元数据
            if tags:
                meta_file = os.path.join(config.KNOWLEDGE_PATH, filename + ".meta.json")
                with open(meta_file, "w", encoding="utf-8") as f:
                    json.dump({"tags": tags}, f, ensure_ascii=False)
            return True
        except Exception as e:
            print(f"添加文档失败: {str(e)}")
            return False