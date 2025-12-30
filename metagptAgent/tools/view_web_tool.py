from typing import Optional, List
import requests
from langchain_community.chat_models import ChatTongyi
from config import config
from tools.summary_tool import SummaryTool

class ViewWebTool:
    """
    用于获取网页内容并调用LLM进行内容总结或提取特定信息的工具/Agent。
    增强：支持指定'extract'模式，调用LLM提取给定字段或问题答案。
    """

    def __init__(self, llm: Optional[ChatTongyi] = None):
        # 若外部未传llm，则根据项目配置自行创建
        self.llm = llm or ChatTongyi(api_key=config.LLM_API_KEY)
        self.summary_tool = SummaryTool(self.llm)
        self.max_html_length = 4000  # 对网页内容截断的最大长度（可根据模型限制调整）

    def _fetch_web_content(self, url: str) -> Optional[str]:
        """
        获取指定网页的主要文本内容（简单使用requests和粗略正则/分割去除标签）。
        """
        try:
            headers = {
                "User-Agent": "Mozilla/5.0 (compatible; WebSummaryAgent/1.0)"
            }
            resp = requests.get(url, headers=headers, timeout=10)
            resp.raise_for_status()
            html = resp.text
            # 粗略去除HTML标签，仅简单截断（不依赖外部包如bs4）
            text = html.replace('</p>', '\n').replace('<br>', '\n')
            while '<' in text and '>' in text:
                l, r = text.find('<'), text.find('>')
                if l == -1 or r == -1 or r < l:
                    break
                text = text[:l] + text[r+1:]
            # 截断防止LLM输入超长
            text = text.strip()[:self.max_html_length]
            return text if text else None
        except Exception as e:
            print(f"❌ 获取网页内容失败: {str(e)}")
            return None

    def summarize_web(self, url: str, length: str = None, mode: str = "summary", extract_field: str = None) -> Optional[str]:
        """
        获取网页内容并进行总结或提取特定信息。
        Args:
            url: 网页URL
            length: 总结长度("简洁"|"详细")，默认为配置SUMMARY_DEFAULT_LENGTH
            mode: "summary"（摘要）| "extract"（提取信息）
            extract_field: 指定需要提取的信息描述，例如"发布时间"、"作者"或问题
        Returns:
            总结字符串 或 提取到的信息 或 None
        """
        content = self._fetch_web_content(url)
        if not content:
            print("⚠️ 网页内容获取失败或为空")
            return None
        if mode == "extract" and extract_field:
            # 使用LLM提取特定字段
            prompt = f"从以下网页内容中提取'{extract_field}'对应的信息，只返回内容本身：\n\n{content}\n\n答案："
            try:
                # 按SummaryTool能力假定它支持自定义prompt
                # 若没有，可考虑直接调用llm
                if hasattr(self.summary_tool, "llm"):
                    response = self.summary_tool.llm.invoke(prompt)
                    # ChatTongyi/Chat类通常返回dict或str，处理一下
                    result = response["text"] if isinstance(response, dict) and "text" in response else str(response)
                else:
                    result = None
                return result
            except Exception as e:
                print(f"❌ 网页信息提取失败: {str(e)}")
                return None
        else:
            summary_length = length or config.SUMMARY_DEFAULT_LENGTH
            try:
                result = self.summary_tool.summarize_texts([content], length=summary_length)
                return result
            except Exception as e:
                print(f"❌ 网页总结失败: {str(e)}")
                return None


