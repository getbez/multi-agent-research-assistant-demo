# Multi-agent Research Assistant using Langchain

This project builds a multi agent research assistant using langchain. 
Full project guide can be found on [freecodecamp](https://www.freecodecamp.org/news/agentic-ai-using-langgraph-build-ai-agents-automate-workflows/)

The system has agents and llm executions that work together to generate a research report :
 - search agent: finds relevant resources (url's) for the research question and lists url's
 - reader agent: extracts information from the url's provided and summarizes key findings
 - writer chain: an llm prompt that specifies the input resources gathered by the reader and writes a research report according to a given structure.
 - critic chain: critics the output report and gives a score

 The final app is packaged using streamlit

## Setup environment
```
conda create -n langagent python=3.12 -y`
conda activate langagent
pip install -r requirements.txt
```

Set `TAVILY_API_KEY` and `GEMINI_API_KEY` in a `.env` file at the project root.

## Running the pipeline
python -m pipeline.pipeline

## Running tests
pytest

Tests live in `tests/` and cover the tools (`tools/tools.py`), the
agents/chains (`agents/agents.py`), and the end-to-end pipeline
(`pipeline/pipeline.py`).

- `tests/test_tools.py` is fully mocked (no network/API calls) and runs
  without any API keys configured.
- `tests/test_agents.py` and `tests/test_pipeline.py` make real calls to the
  Gemini API (`gemini-3.5-flash-lite`) to exercise the agents' tool-calling
  behavior end-to-end, while mocking the Tavily/HTTP calls made by the tools
  themselves for determinism. These are skipped automatically if
  `GEMINI_API_KEY` (and `TAVILY_API_KEY` for the pipeline test) aren't set.