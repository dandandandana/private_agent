from typing import Optional, List
from config import config
from langchain_community.chat_models import ChatTongyi
from tools.summary_tool import SummaryTool
from tools import search_tool
import requests

class MergeSearchTool:
    """
    用于支持MergeSearchAgent的专属工具：执行多网页搜索+批量抓取+整体总结的聚合流程。
    总结逻辑直接适配新版SummaryTool的入口和定制prompt。
    """

    def __init__(self, llm: Optional[ChatTongyi] = None):
        self.llm = llm or ChatTongyi(api_key=getattr(config, "LLM_API_KEY", None))
        self.summary_tool = SummaryTool(self.llm)
        self.num_results = getattr(config, "SEARCH_DEFAULT_NUM_RESULTS", 3)
        self.default_summary_length = getattr(config, "SUMMARY_DEFAULT_LENGTH", "简洁")
        self.scrapingbee_api_key = getattr(config, "SCRAPINGBEE_API_KEY", "")
        self.scrapingbee_api_url = getattr(config, "SCRAPINGBEE_API_URL", "https://app.scrapingbee.com/api/v1/")
        self.scrapingbee_default_params = getattr(config, "SCRAPINGBEE_DEFAULT_PARAMS", {"render_js": "false", "country_code": "cn"})
        # 可以根据需求调整聚合摘要用Prompt（会和summary_tool知识库拼接）
        self.main_aggregate_prompt = (
            "请你根据以下多来源网页内容，仅围绕用户核心需求“{user_query}”执行高质量结构化总结：\n"
            "1. 优先提出权威、权威时间点、权威数据，必要时注明来源。\n"
            "2. 避免罗列无关和模糊来源，仅保留关键信息。\n"
            "3. 如无充分答案，请简明说明缺失和推荐正规渠道。\n"
            "4. 输出应去冗余、条理清晰。"
        )
        # 单网页内容快速摘要prompt，可按需添加
        self.single_page_prompt = (
            "你是信息去重、要点提炼专家。请仅提炼内容中与“{user_query}”强相关、具权威性的信息，可忽略无关细节。"
        )

    def fetch_with_scrapingbee(self, url: str) -> Optional[str]:
        """
        使用ScrapingBee API拉取网页内容，返回正文文本（失败返回None）
        """
        params = {
            "api_key": self.scrapingbee_api_key,
            "url": url,
            "render_js": self.scrapingbee_default_params.get("render_js", "false"),
            "country_code": self.scrapingbee_default_params.get("country_code", "cn"),
            "extract_rules": '{"body": "body"}'
        }
        try:
            resp = requests.get(self.scrapingbee_api_url, params=params, timeout=18)
            if resp.status_code == 200:
                if resp.headers.get("Content-Type", "").startswith("application/json"):
                    result = resp.json()
                    body = result.get("body", "")
                else:
                    body = resp.text
                text = body.strip()
                if not text or len(text) < 60:
                    return None
                return text
            return None
        except Exception:
            return None

    def _extract_unique_urls(self, snippets, n: int) -> List[str]:
        """
        从搜索结果抽取前n个独立有效链接
        """
        urls = []
        for s in snippets:
            if isinstance(s, dict) and "link" in s:
                linkval = str(s["link"]).strip()
                if linkval.startswith("http://") or linkval.startswith("https://") or linkval.startswith("www."):
                    urls.append(linkval)
            elif isinstance(s, str):
                for line in s.split('\n'):
                    line = line.strip()
                    if line.startswith('链接：') or line.startswith('Link:'):
                        url = line.split("：", 1)[-1].replace('Link:', '').strip()
                        if url and ('http://' in url or 'https://' in url or url.startswith('www.')):
                            urls.append(url)
                        break
        # 去重并按次序只取前n个
        seen = set()
        unique_urls = []
        for u in urls:
            if u not in seen:
                unique_urls.append(u)
                seen.add(u)
            if len(unique_urls) >= n:
                break
        return unique_urls

    def merge_search_and_summary(
        self,
        query: str,
        length: Optional[str] = None,
        num_results: Optional[int] = None
    ) -> Optional[str]:
        """
        搜索-抓取-聚合总结，适配新版summary_tool的逻辑与知识库触发点，结构化输出。
        Args:
            query: 搜索问题
            length: 总结长度（"简洁"|"详细"）
            num_results: 搜索结果数
        Returns:
            结构化总结字符串或None
        """
        if not getattr(config, "LLM_ENABLE_SEARCH", False):
            print("❌ 未启用搜索功能")
            return None

        n = num_results or self.num_results

        # 1. 搜索
        snippets = search_tool.search(query, num_results=n)
        if not snippets:
            print("⚠️ 搜索无结果")
            return None

        # 2. 提取前n个有效URL
        urls = self._extract_unique_urls(snippets, n)
        if not urls:
            print("⚠️ 搜索结果中未检测到可用链接。")
            return None

        # 3. 批量抓取网页内容，构成原始数据
        sources = []
        for i, url in enumerate(urls):
            content = self.fetch_with_scrapingbee(url)
            if content and content.strip():
                sources.append({
                    "index": i+1,
                    "url": url,
                    "content": content.strip()
                })
        if not sources:
            print("⚠️ 所有网页内容抓取失败或为空")
            return None

        # 4. 单页内容去重聚焦摘要（调用新版 summary_tool）
        single_source_summaries = []
        for src in sources:
            content_to_summarize = src.get("content", "").strip()
            if not content_to_summarize or len(content_to_summarize) < 30:
                continue
            # 采用新版 summary_tool，总结每个网页，通过 custom_prompt 聚焦本页面去重提炼
            try:
                single_summary = self.summary_tool.summarize_document(
                    content_to_summarize,
                    user_query=query,
                    length="简洁",
                    custom_prompt=self.single_page_prompt.format(user_query=query)
                )
                if single_summary and isinstance(single_summary, str) and len(single_summary.strip()) > 5:
                    tag = f"【来源{src['index']} - {src['url']}】\n"
                    single_source_summaries.append(tag + single_summary.strip())
                else:
                    # 兜底取网页正文片段
                    fallback_excerpt = content_to_summarize[:200].replace('\n', ' ')
                    tag = f"【来源{src['index']} - {src['url']}】\n"
                    single_source_summaries.append(
                        tag + f"【网页内容片段】{fallback_excerpt}"
                    )
            except Exception:
                # 异常直接做兜底
                tag = f"【来源{src['index']} - {src['url']}】\n"
                fallback_excerpt = content_to_summarize[:200].replace('\n', ' ')
                single_source_summaries.append(
                    tag + f"【网页内容片段】{fallback_excerpt}"
                )

        # 修复：若全部single_source_summaries失败，强行用正文拼接
        if not single_source_summaries and sources:
            for src in sources:
                content_to_summarize = src.get("content", "").strip()
                fallback_excerpt = content_to_summarize[:200].replace('\n', ' ')
                tag = f"【来源{src['index']} - {src['url']}】\n"
                single_source_summaries.append(
                    tag + f"【网页内容片段】{fallback_excerpt}"
                )
        if not single_source_summaries:
            print("⚠️ 单网页内容初筛全部失败")
            return None

        # 5. 总结所有来源摘要为最终结构化答案（新版summary_tool聚合，带聚合专用prompt）
        summary_length = length or self.default_summary_length
        try:
            final_summary = self.summary_tool.summarize_texts(
                single_source_summaries,
                length=summary_length,
                user_query=query,
                custom_prompt=self.main_aggregate_prompt.format(user_query=query)
            )
            return final_summary
        except Exception as e:
            print(f"❌ 汇总总结失败: {str(e)}")
            if single_source_summaries:
                return "\n\n".join(single_source_summaries)
            return None

# 快捷单例
merge_search_tool = MergeSearchTool()
