from typing import List, Optional, Union
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_community.chat_models import ChatTongyi
import os

# 通用SummaryTool，@knowledge/docs/summary.txt 根据这个知识库进行总结，必须调用其内容

class SummaryTool:
    def __init__(self, llm: ChatTongyi):
        self.llm = llm
        self.default_summary_length = "简洁"
        self.summary_knowledge_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "knowledge", "docs", "summary.txt"
        )
        self.knowledge_summary_template = self._load_knowledge_summary_template()

    def _load_knowledge_summary_template(self) -> str:
        """
        加载知识库里的总结模板
        """
        if not os.path.exists(self.summary_knowledge_path):
            raise FileNotFoundError(f"总结知识库文件未找到: {self.summary_knowledge_path}")
        with open(self.summary_knowledge_path, "r", encoding="utf-8") as f:
            content = f.read()
        # 只取大块注释内的内容以供拼接提示词
        if "总结知识库" in content:
            return content
        else:
            # fallback: 全部内容
            return content

    def make_summary_prompt(
        self,
        content: str,
        user_query: Optional[str] = None,
        length: str = "简洁",
        custom_prompt: Optional[str] = None
    ) -> str:
        """
        生成与@knowledge/docs/summary.txt规范一致的总结提示词
        """
        user_query = user_query or "用户核心需求"
        # 知识库已隐含输出风格与规则，此处补充长度需求
        if length == "简洁":
            length_tip = "请用3-6句话高密度浓缩。"
        elif length == "详细":
            length_tip = "请尽可能补全权威信息与支撑细节，分条/分段。"
        else:
            length_tip = ""
        full_prompt = (
            f"请严格按照如下知识库规范进行总结：\n"
            f"{self.knowledge_summary_template}\n"
            f"\n你的任务：请仅围绕用户的核心需求“{user_query}”对以下内容进行总结。\n"
            f"{length_tip}\n\n"
            f"内容如下：\n{content}\n\n总结："
        )
        if custom_prompt:
            # 若外部传入自定义提示词，优先串接知识库内容+自定prompt
            full_prompt = (
                f"请严格参考知识库规范（如下）进行总结：\n"
                f"{self.knowledge_summary_template}\n\n"
                f"{custom_prompt}\n"
                f"内容如下：\n{content}\n\n总结："
            )
        return full_prompt

    def summarize_texts(
        self,
        texts: List[str],
        length: str = "简洁",
        user_query: Optional[str] = None,
        custom_prompt: Optional[str] = None,
    ) -> Optional[str]:
        """
        多片段文本总结，严格调用@knowledge/docs/summary.txt作为约束
        """
        if not texts:
            print("⚠️ 无文本可总结（输入为空）")
            return None
        prepped_text = "\n".join([
            f"【片段{i+1}】\n{text.strip()}" if isinstance(text, str) else f"【片段{i+1}】\n{text}"
            for i, text in enumerate(texts) if text and str(text).strip()
        ])
        if not prepped_text.strip():
            print("⚠️ 有效文本片段全部为空")
            return None
        try:
            prompt = self.make_summary_prompt(
                prepped_text, user_query, length, custom_prompt
            )
            response = self.llm.invoke(prompt)
            if hasattr(response, "content"):
                return response.content.strip()
            return str(response).strip()
        except Exception as e:
            print(f"❌ 总结失败: {str(e)}")
            return None

    def summarize_conversation(
        self,
        messages: List[BaseMessage],
        length: str = "简洁",
        user_query: Optional[str] = None,
        custom_prompt: Optional[str] = None,
    ) -> Optional[str]:
        """
        对多轮对话做知识库驱动聚焦总结
        """
        if not messages:
            print("⚠️ 无对话可总结（对话为空）")
            return None
        formatted = []
        for msg in messages:
            role = "用户" if isinstance(msg, HumanMessage) else "AI"
            formatted.append(f"{role}：{getattr(msg, 'content', str(msg))}")
        convo_text = "\n".join(formatted)
        try:
            prompt = self.make_summary_prompt(
                convo_text, user_query, length, custom_prompt
            )
            response = self.llm.invoke(prompt)
            if hasattr(response, "content"):
                return response.content.strip()
            return str(response).strip()
        except Exception as e:
            print(f"❌ 对话总结失败: {str(e)}")
            return None

    def summarize_document(
        self,
        content: Union[str, List[str]],
        user_query: Optional[str] = None,
        length: str = "简洁",
        custom_prompt: Optional[str] = None,
    ) -> Optional[str]:
        """
        支持单长文档或文档片段list的聚焦式总结，调用知识库规则
        """
        if isinstance(content, list):
            doc_text = "\n".join(str(x).strip() for x in content if x and str(x).strip())
        else:
            doc_text = str(content).strip()
        if not doc_text:
            print("⚠️ 文档为空")
            return None
        try:
            prompt = self.make_summary_prompt(
                doc_text, user_query, length, custom_prompt
            )
            response = self.llm.invoke(prompt)
            if hasattr(response, "content"):
                return response.content.strip()
            return str(response).strip()
        except Exception as e:
            print(f"❌ 文档总结失败: {str(e)}")
            return None