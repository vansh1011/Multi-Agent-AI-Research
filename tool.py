from langchain.tools import tool
from dotenv import load_dotenv
from rich import print
from bs4 import BeautifulSoup
from tavily import TavilyClient
import os
import requests
load_dotenv()

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def web_search(query : str)-> str:
    """ Search web for the latest news , and return the title , urls and summary"""
    result = tavily.search(query=query , max_results=5)
    
    return result;

# result =  web_search.invoke("what is the job market condition ? ")
# print(result['results'][0]['content'])


@tool 
def web_scraping(url : str)->str:
    """ it scrape the full detail about a article from the url """

    try:
        resp = requests.get(url, timeout=8,headers={"User-Agent" : "Mozilla/5.0"})
        soup = BeautifulSoup(resp.text , "html.parser")
        for tag in soup(["script" , "style" , "nav" , "footer"]):
            tag.decompose()
        return soup.get_text(separator="" , strip=True)[:3000]
    except Exception as e:
        return f"Couldn't reach to url : {str(e)}"
    
# print(web_scraping.invoke("https://www.aljazeera.com/news/2026/12/11/world-reacts-as-gadi-eisenkot-prepares-to-lead-israel"))
    

