from functools import lru_cache
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from app.config import settings

@lru_cache(maxsize=1)
def chat_model():
    return ChatGroq(model=settings.groq_chat_model, api_key=settings.groq_api_key, temperature=0)

def respond(system, question):
    output = chat_model().invoke([SystemMessage(content=system), HumanMessage(content=question)]).content
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        return ' '.join(x.get('text', '') for x in output if isinstance(x, dict)).strip()
    return str(output)
