from app.config import get_llm
from app.tools.adzuna_tool import search_adzuna_jobs


def test_stage_1():
    llm = get_llm()

    # 1. Bind the tool to the LLM so the model knows it exists
    llm_with_tools = llm.bind_tools([search_adzuna_jobs])

    prompt = (
        "You are a talent market scout. Find live job postings for a "
        "Mid-level Data Analyst in Bangalore, India using your search tool."
    )

    # 2. Ask the LLM — it will NOT return text; it will return a tool_call request
    ai_response = llm_with_tools.invoke(prompt)
    print("LLM Tool Calls Requested:", ai_response.tool_calls)

    # 3. Execute the requested tool call
    if ai_response.tool_calls:
        first_call = ai_response.tool_calls[0]
        tool_result = search_adzuna_jobs.invoke(first_call["args"])
        print(f"\nTotal matching jobs on Adzuna: {tool_result.get('total_available')}")
        print(f"Fetched in this batch: {tool_result.get('fetched_count')}")
        if tool_result.get("postings"):
            sample = tool_result["postings"][0]
            print("Sample Job:", sample["title"], "| Company:", sample["company"], "| Salary Min:", sample["salary_min"])


if __name__ == "__main__":
    test_stage_1()