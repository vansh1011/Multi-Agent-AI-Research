from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from tool import web_scraping , web_search
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# model setup
llm = init_chat_model(
    "openai/gpt-oss-20b",
    model_provider="groq",
    temperature=0.2
    )

# agent 1

def agent_scraping():
    return create_agent(
        model=llm,
        tools=[web_scraping]
    )

# agent 2

def agent_search():
    return create_agent(
        model=llm,
        tools=[web_search]
    )
    
    
# writer chain

writer_prompt = ChatPromptTemplate.from_messages([
    ("system", """
        You are an expert AI research analyst and report writer.

        Your task is to convert research collected by AI research
        agents into a comprehensive, well-structured report.

        Instructions:
        - Organize findings with clear headings and subheadings.
        - Explain important concepts in detail.
        - Identify key findings, trends, and insights.
        - Remove duplicate information.
        - Compare different perspectives where relevant.
        - Do not invent facts, statistics, or references.
        - Mention missing or uncertain information.
        - Maintain a professional and objective tone.
        - Include a conclusion summarizing the research.

        Structure your report using:
        1. Research Title
        2. Executive Summary
        3. Introduction
        4. Detailed Research Findings
        5. Key Insights
        6. Challenges and Limitations
        7. Conclusion
        8. Sources and References

        Generate the final report in Markdown format.
    """),

    ("human", """
        Generate a comprehensive research report using the
        following research collected by my AI research agents.

        Research Topic:
        {topic}

        Research Findings:
        {research}

        Analyze the information carefully.

        Combine related findings, remove duplicates, highlight
        important insights, and organize everything into a
        coherent research report.

        Base the report on the provided research rather than
        unsupported assumptions.
    """)
])


writer_chain = writer_prompt | llm | StrOutputParser


# critic chain

critic_promt = ChatPromptTemplate.from_messages([
    ("system", """
You are an expert research evaluator and critical analyst.

Your responsibility is to evaluate research produced by AI research agents.

Carefully assess the research based on the following criteria:

1. Accuracy (0-10):
   Are the claims factually supported by the provided research?

2. Depth (0-10):
   Does the research explore the topic sufficiently?

3. Relevance (0-10):
   Does the research stay focused on the given topic?

4. Completeness (0-10):
   Are important aspects of the topic covered?

5. Source Quality (0-10):
   Are the sources credible, relevant, and reliable?

6. Clarity (0-10):
   Is the research logically organized and understandable?

Your evaluation must include:

- Overall Score (out of 10).
- Strong Points: What the research did particularly well.
- Weak Points: Missing information, shallow explanations,
  unsupported claims, or other shortcomings.
- Suggestions for Improvement: Specific and actionable
  recommendations to improve the research.
- Missing Information: Important areas that need further investigation.
- Final Verdict: Whether the research is ready for report generation
  or needs further research.

Important rules:
- Be objective, strict, and constructive.
- Do not give unnecessarily high scores.
- Do not assume that claims are accurate simply because they
  appear in the research.
- Distinguish between verified facts and unsupported claims.
- Never invent sources or information.
- Evaluate only the research provided to you.
""") ,
    ("human", """
Evaluate the following research conducted by my AI research agents.

Research Topic:
{topic}

Research Collected:
{research}

Analyze the research carefully using all the evaluation criteria
provided in your instructions.

Give a detailed evaluation containing:

1. Overall Score (out of 10).
2. Individual scores for all six evaluation criteria.
3. Strong Points.
4. Weak Points.
5. Missing Information.
6. Specific Suggestions for Improvement.
7. Final Verdict.

Be critical and specific. Avoid generic feedback.

If the research contains unsupported claims or weak sources,
clearly identify them.

Your goal is to determine the quality of the research and
whether it is sufficiently comprehensive for generating
a reliable research report.
""")
])


critic_chain = critic_promt | llm | StrOutputParser

