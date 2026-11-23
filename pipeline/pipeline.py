from agents.agents import critic_chain, build_reader_agent, build_search_agent, writer_chain


def _last_message_text(agent_result: dict) -> str:
    return agent_result["messages"][-1].text


def run_research_pipeline(topic: str) -> dict:
    """Run the full multi-agent research assistant pipeline for a question.

    Steps:
        1. search_agent finds relevant sources for the question.
        2. scrap_agent reads the most relevant source in full.
        3. writer_chain drafts a report from the combined research notes.
        4. critic_chain reviews the draft and returns feedback.

    Returns a dict with every intermediate output plus the final critique,
    so callers can inspect or log each stage of the pipeline.
    """
    state = {}

    #search agent working 
    print("\n"+" ="*50)
    print("step 1 - search agent is working ...")
    print("="*50)

    search_agent = build_search_agent()
    search_result = search_agent.invoke({
        "messages" : [("user", f"Find recent, reliable and detailed information about: {topic}")]
    })
    state["search_results"] = search_result['messages'][-1].text

    print("\n search result ",state['search_results'])


    #step 2 - reader agent 
    print("\n"+" ="*50)
    print("step 2 - Reader agent is scraping top resources ...")
    print("="*50)

    reader_agent = build_reader_agent()
    reader_result = reader_agent.invoke({
        "messages": [("user",
            f"Based on the following search results about '{topic}', "
            f"pick the most relevant URL and scrape it for deeper content.\n\n"
            f"Search Results:\n{state['search_results'][:800]}"
        )]
    })

    state['scraped_content'] = reader_result['messages'][-1].text

    print("\nscraped content: \n", state['scraped_content'])


    #step 3 - writer chain 

    print("\n"+" ="*50)
    print("step 3 - Writer is drafting the report ...")
    print("="*50)

    research_combined = (
        f"SEARCH RESULTS : \n {state['search_results']} \n\n"
        f"DETAILED SCRAPED CONTENT : \n {state['scraped_content']}"
    )

    state["report"] = writer_chain.invoke({
        "topic" : topic,
        "research" : research_combined
    })

    print("\n Final Report\n",state['report'])


    #critic report 

    print("\n"+" ="*50)
    print("step 4 - critic is reviewing the report ")
    print("="*50)

    state["feedback"] = critic_chain.invoke({
        "topic": topic,
        "draft": state['report']
    })

    print("\n critic report \n", state['feedback'])

    return state
    