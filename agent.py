import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from langchain import hub
from langchain.agents import create_react_agent, AgentExecutor

# --- Set API Keys ---
# Best practice is to set these as environment variables
os.environ["GOOGLE_API_KEY"] = ""
os.environ["TAVILY_API_KEY"] = ""

# 1. The Brain (LLM)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# 2. The Hands (Tools) - a list of tools the agent can use.
# We will give it one tool: a search engine.
tools = [TavilySearch(max_results=1)]

# 3. The Prompt - This tells the LLM how to reason and format its thoughts.
# We will pull a standard ReAct prompt template from LangChain Hub.
prompt = hub.pull("hwchase17/react")

# 4. Create the Agent by combining the LLM, tools, and prompt.
agent = create_react_agent(llm, tools, prompt)

# 5. Create the Agent Executor - This runs the agent's ReAct loop.
# verbose=True is critical - it prints the agent's thought process.
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# 6. Run the agent and get the response
question = "Who won the last FIFA World Cup and what was the score?"
response = agent_executor.invoke({"input": question})

print("\n--- FINAL ANSWER ---")
print(response["output"])