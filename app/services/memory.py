"""Pinecone policy retrieval and thread-isolated semantic memory. No offline fallback."""
import hashlib, time
from functools import lru_cache
from app.config import settings
DIM = 384

@lru_cache(maxsize=1)
def client():
    from pinecone import Pinecone
    if not settings.pinecone_api_key:
        raise RuntimeError('PINECONE_API_KEY is required')
    return Pinecone(api_key=settings.pinecone_api_key)

def ensure_index():
    from pinecone import SchemaBuilder
    pc = client()
    if settings.pinecone_index not in pc.list_indexes().names():
        schema = (SchemaBuilder()
                  .add_dense_vector_field('embedding', dimension=DIM, metric='cosine')
                  .add_string_field('title', full_text_search=True)
                  .build())
        pc.indexes.create(
            name=settings.pinecone_index,
            schema=schema,
            deployment={'deployment_type': 'managed', 'cloud': settings.pinecone_cloud,
                        'region': settings.pinecone_region},
        )
    for _ in range(60):
        info = pc.describe_index(settings.pinecone_index)
        if info.dimension != DIM:
            raise RuntimeError(f'Pinecone index has dimension {info.dimension}; expected {DIM}')
        if info.status.get('ready'):
            return pc.index(settings.pinecone_index)
        time.sleep(2)
    raise RuntimeError('Pinecone index not ready within 120 seconds')

@lru_cache(maxsize=1)
def index():
    return ensure_index()

def embedding(text):
    vector = embeddings_model().encode(text, normalize_embeddings=True).tolist()
    if len(vector) != DIM:
        raise RuntimeError('Embedding dimension mismatch')
    return vector

@lru_cache(maxsize=1)
def embeddings_model():
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(settings.huggingface_embedding_model)
    dimension = model.get_sentence_embedding_dimension()
    if dimension != DIM:
        raise RuntimeError(f'Embedding model dimension is {dimension}; expected {DIM}')
    return model

def seed_policies(docs):
    idx = index()
    for doc in docs:
        content = f"{doc['title']}\n{doc['body']}"
        idx.documents.upsert(
            namespace='company-policy',
            documents=[{'_id': str(doc['id']), 'embedding': embedding(content),
                        'title': doc['title'], 'text': content}],
        )
    return {'indexed': len(docs), 'namespace': 'company-policy'}

def search_policies(question, top_k=4):
    from pinecone import DenseVectorQuery
    result = index().documents.search(
        namespace='company-policy', top_k=top_k,
        score_by=[DenseVectorQuery(field='embedding', values=embedding(question))],
        include_fields=['text'],
    )
    return [m.text for m in result.matches if getattr(m, 'text', None)]

def upsert_fact(thread_id, key, value):
    """Stable vector ID overwrites old preference when updated; scoped by thread."""
    text = f'{key}: {value}'
    vector_id = hashlib.sha256(f'{thread_id}:{key}'.encode()).hexdigest()
    index().documents.upsert(
        namespace='customer-memory',
        documents=[{'_id': vector_id, 'embedding': embedding(text), 'text': text,
                    'thread_id': thread_id, 'key': key}],
    )

def search_memories(thread_id, question, top_k=5):
    from pinecone import DenseVectorQuery
    result = index().documents.search(
        namespace='customer-memory', top_k=top_k,
        score_by=[DenseVectorQuery(field='embedding', values=embedding(question))],
        include_fields=['text'], filter={'thread_id': {'$eq': thread_id}},
    )
    return [m.text for m in result.matches if getattr(m, 'text', None)]
