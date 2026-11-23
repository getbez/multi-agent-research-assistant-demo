# multi-agent-research-assistant-demo

## Setup environment
conda create -n langagent python=3.12 -y
conda activate langagent
pip install -r requirements.txt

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