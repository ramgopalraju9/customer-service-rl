from typing import List
from pydantic import BaseModel


class KBSearchRequest(BaseModel):
    query: str
    top_k: int = 3


class KBArticle(BaseModel):
    article_id:      str
    title:           str
    content:         str
    category:        str    # shipping | refunds | account | billing | products | general
    relevance_score: float


class KBSearchResponse(BaseModel):
    query:    str
    articles: List[KBArticle]
    success:  bool = True
