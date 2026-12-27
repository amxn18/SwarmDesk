from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    groq_api_key: str = ''
    groq_chat_model: str = 'llama-3.3-70b-versatile'
    huggingface_embedding_model: str = 'sentence-transformers/all-MiniLM-L6-v2'
    pinecone_api_key: str = ''
    pinecone_index: str = 'enterprise-multi-agent'
    pinecone_cloud: str = 'aws'
    pinecone_region: str = 'us-east-1'
    database_url: str = ''
    langsmith_tracing: bool = False
    langsmith_api_key: str = ''
    langsmith_project: str = 'SwarmDesk'
    langsmith_endpoint: str = 'https://api.smith.langchain.com'
    redis_url: str = ''
    policy_cache_ttl_seconds: int = 3600
    policy_cache_version: str = 'v1'
    enable_nemo: bool = True
    model_config = SettingsConfigDict(env_file='.env', extra='ignore')

    
settings=Settings()
