from agent import agent_scraping , agent_search , writer_chain ,critic_chain


def run_research_pipeline(topic : str)->dict:
    
    state = {}

    # search agent working
    
    search_agent = agent_search()
    search_result = search_agent.invoke({
        "messages":[("user" , f"find recent, reliable and detailed information about : topic {topic}")]

    })
    
    state['search_result'] = search_result['messages'][-1].content
    
    # scraper agaent 
    scraper_agent = agent_scraping()
    scraper_result = scraper_agent.invoke({
    "messages": [
        ("user", f"""
        Based on the following research topic: {topic}

        Pick the most relevant URL and scrape it for deeper content.

        Search result:
        {state['search_result'][:800]}
        """)
    ]
        })
    
    state['scraper_result'] = scraper_result['messages'][-1].content
    
    
    # writer chain
    
    research_combined = (
    f"Search result: {state['search_result']}\n\n"
    f"Detailed result: {state['scraper_result']}\n\n"
)
     
    state['report'] = writer_chain.invoke({
         "topic" : topic,
         "research" : research_combined[:12000]
     })
    
    state['feedback'] = critic_chain.invoke({
        "research":state['report']
    })
    
    return state

if __name__ == "__main__":
    topic = input("What is your topic of research? ")

    result = run_research_pipeline(topic=topic)

    print("\n========== RESEARCH REPORT ==========\n")
    print(result['report'])

    print("\n========== CRITIC FEEDBACK ==========\n")
    print(result['feedback'])