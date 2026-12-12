import os
from dotenv import load_dotenv

load_dotenv()


def get_llm(temperature: float = 0.0):
    """Returns a configured LangChain chat model."""
    if os.getenv("GOOGLE_API_KEY"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-4-hydrogen"),
        )

    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=temperature,
        )

    raise ValueError(
        "Missing LLM API key. Set GOOGLE_API_KEY or OPENAI_API_KEY in your .env file."
    )