from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from tools.tools import scrape_url, web_search

load_dotenv()

_MODEL = "gemini-3.5-flash-lite"

_llm = ChatGoogleGenerativeAI(model=_MODEL, temperature=0)

# 1st Agent : Search Agent
def build_search_agent():
    return create_agent(
        model=_llm,
        tools=[web_search],
        system_prompt=(
            "You are a research assistant specialized in web search. Use the "
            "web_search tool to find relevant, up-to-date sources. In your "
            "final answer, summarize the findings and then list every source "
            "you used as 'Title: URL', one per line."
        ),
    )

# 2nd Agent : Reader Agent
def build_reader_agent():
    return create_agent(
        model=_llm,
        tools=[scrape_url],
        system_prompt=(
            "You are a research assistant specialized in extracting content "
            "from web pages. Use the scrape_url tool to fetch and read the "
            "page at the given URL, then summarize the key information found. "
            "Always state the exact URL you scraped at the end of your answer."
        ),
    )

_writer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a research writer. Given a question and research notes gathered from the web, write a clear, well-organized report that answers the question. Cite sources by URL where relevant.
            Structure the report as:
                - Introduction
                - Key Findings (minimum 3 well-explained points)
                - Conclusion
                - Sources (list all URLs found in the research)

            Be detailed, factual and professional
            """,
        ),
        ("human", "Topic: {topic}\n\nResearch notes:\n{research}"),
    ]
)
writer_chain = _writer_prompt | _llm | StrOutputParser()

_critic_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a meticulous editor. Review the draft report against the "
            "original question for accuracy, clarity, and completeness. List "
            "specific issues and concrete improvements. If the draft already "
            "fully answers the question, say so explicitly. add a score out of 10",
        ),
        ("human", "Topic: {topic}\n\nDraft report:\n{draft}"),
    ]
)
critic_chain = _critic_prompt | _llm | StrOutputParser()
