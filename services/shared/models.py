from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional, Dict, Any, List
from enum import Enum


class ServiceStatus(str, Enum):
    HEALTHY = "healthy"
    UNHEALTHY = "unhealthy"
    STARTING = "starting"


@dataclass
class TelegramMessage:
    message_id: int
    channel_username: str
    channel_id: int
    text: str
    date: datetime
    url: str
    has_media: bool = False
    media_type: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data['date'] = self.date.isoformat()
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TelegramMessage':
        if isinstance(data['date'], str):
            data['date'] = datetime.fromisoformat(data['date'])
        return cls(**data)


@dataclass
class EmbeddingRequest:
    texts: List[str]
    model: str = "text-embedding-3-small"
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EmbeddingResponse:
    embeddings: List[List[float]]
    model: str
    total_tokens: int
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SearchQuery:
    query: str
    k: int = 10
    filter_channel: Optional[str] = None
    filter_date_from: Optional[datetime] = None
    filter_date_to: Optional[datetime] = None
    use_bm25_only: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        if self.filter_date_from:
            data['filter_date_from'] = self.filter_date_from.isoformat()
        if self.filter_date_to:
            data['filter_date_to'] = self.filter_date_to.isoformat()
        return data


@dataclass
class SearchResult:
    message: TelegramMessage
    score: float
    bm25_score: float = 0.0
    vector_score: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'message': self.message.to_dict(),
            'score': self.score,
            'bm25_score': self.bm25_score,
            'vector_score': self.vector_score
        }


@dataclass
class HealthCheck:
    service: str
    status: ServiceStatus
    version: str
    uptime_seconds: float
    details: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data['status'] = self.status.value
        return data

