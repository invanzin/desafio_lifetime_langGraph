"""
Main FastAPI Application - LangGraph Meeting Processor v2

Este módulo implementa a aplicação FastAPI principal que expõe o endpoint
para processamento de reuniões usando o LangGraph. Integra todos os componentes:
grafo LangGraph, cache Redis, normalização de dados, e observabilidade.

ARQUITETURA DA API:

1. ENTRADA: POST /process com MeetingRequest
2. VALIDAÇÃO: Pydantic valida entrada
3. NORMALIZAÇÃO: MeetingRequest → NormalizedInput
4. CACHE: Verifica Redis para idempotência
5. GRAFO: Executa LangGraph com estado inicial
6. RESPOSTA: Formata resultado final

ENDPOINTS:

- POST /process: Processamento principal de reuniões
- GET /health: Health check da aplicação
- GET /docs: Documentação Swagger automática
- GET /metrics: Métricas Prometheus (se configurado)

MIDDLEWARE:

- Request ID: Correlação de logs
- CORS: Cross-origin resource sharing
- Logging: Logs estruturados
- Rate Limiting: Controle de taxa (opcional)

EXEMPLO DE USO:

```bash
curl -X POST "http://localhost:8000/process" \
  -H "Content-Type: application/json" \
  -d '{
    "transcript": "Cliente: Bom dia...",
    "intent": "both",
    "metadata": {
      "meeting_id": "MTG123",
      "customer_id": "CUST456"
    }
  }'
```

RESPOSTA:

```json
{
  "success": true,
  "data": {
    "extracted": { ... },
    "analyzed": { ... }
  },
  "metadata": {
    "request_id": "req-123",
    "processing_steps": ["supervisor_routing", "extracted", "analyzed"],
    "cache_hit": false,
    "processing_time_ms": 2500
  }
}
```

PRINCÍPIOS DE DESIGN:

- **Simplicidade**: API REST clara e intuitiva
- **Robustez**: Tratamento de erros em todas as camadas
- **Observabilidade**: Logs estruturados e métricas
- **Performance**: Cache Redis e processamento assíncrono
- **Flexibilidade**: Suporta todos os tipos de intent
"""

import os
import time
import uuid
import logging
from typing import Dict, Any, Optional
from datetime import datetime

# FastAPI
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

# Pydantic
from pydantic import ValidationError

# Schemas
from app.models.schemas_common import MeetingRequest, NormalizedInput
from app.models.schemas_extract import ExtractedMeeting
from app.models.schemas_analyze import AnalyzedMeeting

# LangGraph
from app.graph.meeting_processor import create_meeting_processor_graph
from app.graph.state import MeetingProcessorState

# Utils (versões simplificadas)
from app.utils import get_model_from_env

# Configuração de logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURAÇÃO DA APLICAÇÃO
# ============================================================================

# Criar aplicação FastAPI
app = FastAPI(
    title="Meeting Processor V2",
    description="API para processamento inteligente de reuniões usando LangGraph",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Configurações
CACHE_TTL_HOURS = int(os.getenv("CACHE_TTL_HOURS", "24"))
ENABLE_CACHE = os.getenv("ENABLE_CACHE", "true").lower() == "true"
ENABLE_METRICS = os.getenv("ENABLE_METRICS", "true").lower() == "true"

# ============================================================================
# SCHEMAS DE RESPOSTA
# ============================================================================

class ProcessResponse:
    """Schema de resposta para processamento bem-sucedido."""
    
    def __init__(
        self,
        extracted_data: Optional[ExtractedMeeting] = None,
        analyzed_data: Optional[AnalyzedMeeting] = None,
        request_id: str = "",
        processing_steps: list = None,
        cache_hit: bool = False,
        processing_time_ms: int = 0
    ):
        self.success = True
        self.data = {}
        
        if extracted_data:
            self.data["extracted"] = extracted_data.model_dump()
        
        if analyzed_data:
            self.data["analyzed"] = analyzed_data.model_dump()
        
        self.metadata = {
            "request_id": request_id,
            "processing_steps": processing_steps or [],
            "cache_hit": cache_hit,
            "processing_time_ms": processing_time_ms,
            "timestamp": datetime.utcnow().isoformat()
        }
    
    def model_dump(self) -> Dict[str, Any]:
        """Converte para dicionário para serialização JSON."""
        return {
            "success": self.success,
            "data": self.data,
            "metadata": self.metadata
        }


class ErrorResponse:
    """Schema de resposta para erros."""
    
    def __init__(
        self,
        error_type: str,
        message: str,
        request_id: str = "",
        details: Optional[Dict[str, Any]] = None
    ):
        self.success = False
        self.error = {
            "type": error_type,
            "message": message,
            "details": details or {}
        }
        self.metadata = {
            "request_id": request_id,
            "timestamp": datetime.utcnow().isoformat()
        }
    
    def model_dump(self) -> Dict[str, Any]:
        """Converte para dicionário para serialização JSON."""
        return {
            "success": self.success,
            "error": self.error,
            "metadata": self.metadata
        }

# ============================================================================
# FUNÇÕES AUXILIARES
# ============================================================================

def generate_request_id() -> str:
    """Gera um ID único para a requisição."""
    return f"req-{uuid.uuid4().hex[:8]}"


# Cache simplificado em memória
_cache: Dict[str, Dict[str, Any]] = {}

async def get_from_cache(cache_key: str) -> Optional[Dict[str, Any]]:
    """Busca no cache em memória (versão simplificada)."""
    return _cache.get(cache_key)


async def save_to_cache(cache_key: str, data: Dict[str, Any], ttl_hours: int = 24) -> None:
    """Salva no cache em memória (versão simplificada)."""
    _cache[cache_key] = data


# Funções de métricas simplificadas
def record_api_request(method: str, endpoint: str, status: str) -> None:
    """Registra requisição da API (versão simplificada)."""
    logger.debug(f"API request - {method} {endpoint} - {status}")


def record_api_error(method: str, endpoint: str, status_code: int, error: str) -> None:
    """Registra erro da API (versão simplificada)."""
    logger.error(f"API error - {method} {endpoint} - {status_code} - {error}")


def create_initial_state(
    normalized_input: NormalizedInput,
    request_id: str,
    cache_hit: bool = False
) -> MeetingProcessorState:
    """
    Cria o estado inicial para o LangGraph.
    
    Args:
        normalized_input: Dados normalizados da requisição
        request_id: ID único da requisição
        cache_hit: Se o resultado veio do cache
        
    Returns:
        MeetingProcessorState: Estado inicial para o grafo
    """
    return {
        "normalized_input": normalized_input,
        "chunks": None,
        "chunk_results": None,
        "extracted_data": None,
        "analyzed_data": None,
        "current_step": "routing",
        "processing_steps": [],
        "errors": [],
        "request_id": request_id,
        "cache_hit": cache_hit,
        "retry_count": 0
    }


async def process_meeting_request(
    request: MeetingRequest,
    request_id: str
) -> ProcessResponse:
    """
    Processa uma requisição de reunião usando o LangGraph.
    
    Args:
        request: Requisição validada pelo Pydantic
        request_id: ID único da requisição
        
    Returns:
        ProcessResponse: Resposta formatada com dados processados
        
    Raises:
        HTTPException: Em caso de erro no processamento
    """
    start_time = time.time()
    
    try:
        # 1. Normalizar dados de entrada
        logger.info(f"[{request_id}] [API] Normalizing request data")
        normalized_input = request.to_normalized()
        
        # 2. Verificar cache (se habilitado)
        cache_hit = False
        if ENABLE_CACHE:
            cache_key = normalized_input.compute_idempotency_key()
            if cache_key:
                cached_result = await get_from_cache(cache_key)
                if cached_result:
                    logger.info(f"[{request_id}] [API] Cache hit for key: {cache_key[:16]}...")
                    cache_hit = True
                    processing_time_ms = int((time.time() - start_time) * 1000)
                    
                    return ProcessResponse(
                        extracted_data=cached_result.get("extracted_data"),
                        analyzed_data=cached_result.get("analyzed_data"),
                        request_id=request_id,
                        processing_steps=cached_result.get("processing_steps", []),
                        cache_hit=True,
                        processing_time_ms=processing_time_ms
                    )
        
        # 3. Criar estado inicial para o grafo
        logger.info(f"[{request_id}] [API] Creating initial state for LangGraph")
        initial_state = create_initial_state(normalized_input, request_id, cache_hit)
        
        # 4. Executar grafo LangGraph
        logger.info(f"[{request_id}] [API] Executing LangGraph workflow")
        graph = create_meeting_processor_graph()
        final_state = await graph.ainvoke(initial_state)
        
        # 5. Verificar se houve erros
        errors = final_state.get("errors", [])
        if errors:
            error_msg = f"Processing errors: {'; '.join(errors)}"
            logger.error(f"[{request_id}] [API] {error_msg}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=error_msg
            )
        
        # 6. Salvar no cache (se habilitado e não foi cache hit)
        if ENABLE_CACHE and not cache_hit:
            cache_key = normalized_input.compute_idempotency_key()
            if cache_key:
                cache_data = {
                    "extracted_data": final_state.get("extracted_data"),
                    "analyzed_data": final_state.get("analyzed_data"),
                    "processing_steps": final_state.get("processing_steps", [])
                }
                await save_to_cache(cache_key, cache_data, ttl_hours=CACHE_TTL_HOURS)
                logger.info(f"[{request_id}] [API] Saved to cache: {cache_key[:16]}...")
        
        # 7. Formatar resposta
        processing_time_ms = int((time.time() - start_time) * 1000)
        logger.info(f"[{request_id}] [API] Processing completed in {processing_time_ms}ms")
        
        return ProcessResponse(
            extracted_data=final_state.get("extracted_data"),
            analyzed_data=final_state.get("analyzed_data"),
            request_id=request_id,
            processing_steps=final_state.get("processing_steps", []),
            cache_hit=cache_hit,
            processing_time_ms=processing_time_ms
        )
        
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        error_msg = f"Unexpected error during processing: {str(e)}"
        logger.error(f"[{request_id}] [API] {error_msg}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=error_msg
        )

# ============================================================================
# MIDDLEWARE
# ============================================================================

@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    """Middleware para adicionar Request ID a todas as requisições."""
    request_id = generate_request_id()
    request.state.request_id = request_id
    
    # Adicionar request_id aos logs
    logger.info(f"[{request_id}] [API] {request.method} {request.url.path}")
    
    response = await call_next(request)
    
    # Adicionar request_id ao header da resposta
    response.headers["X-Request-ID"] = request_id
    
    return response

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Em produção, especificar domínios específicos
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# ENDPOINTS
# ============================================================================

@app.post("/process")
async def process_meeting(request: MeetingRequest):
    """
    Processa uma reunião usando LangGraph.
    
    Este endpoint aceita uma transcrição de reunião e retorna dados estruturados
    e análise de sentimento baseado no intent especificado.
    
    Args:
        request: MeetingRequest com transcrição e metadados
        
    Returns:
        ProcessResponse: Dados processados e metadados
        
    Raises:
        HTTPException: Em caso de erro na validação ou processamento
    """
    request_id = getattr(request, 'request_id', generate_request_id())
    
    try:
        # Registrar métrica de requisição
        if ENABLE_METRICS:
            record_api_request("POST", "/process", "started")
        
        # Processar requisição
        result = await process_meeting_request(request, request_id)
        
        # Registrar métrica de sucesso
        if ENABLE_METRICS:
            record_api_request("POST", "/process", "success")
        
        return result.model_dump()
        
    except HTTPException as e:
        # Registrar métrica de erro HTTP
        if ENABLE_METRICS:
            record_api_error("POST", "/process", e.status_code, str(e.detail))
        raise
    except Exception as e:
        # Registrar métrica de erro interno
        if ENABLE_METRICS:
            record_api_error("POST", "/process", 500, str(e))
        
        logger.error(f"[{request_id}] [API] Unexpected error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error"
        )


@app.get("/health")
async def health_check():
    """
    Health check endpoint.
    
    Returns:
        dict: Status da aplicação
    """
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "version": "2.0.0",
        "components": {
            "langgraph": "ready",
            "cache": "enabled" if ENABLE_CACHE else "disabled",
            "metrics": "enabled" if ENABLE_METRICS else "disabled"
        }
    }


@app.get("/")
async def root():
    """
    Endpoint raiz com informações da API.
    
    Returns:
        dict: Informações básicas da API
    """
    return {
        "name": "Meeting Processor V2",
        "description": "API para processamento inteligente de reuniões usando LangGraph",
        "version": "2.0.0",
        "docs": "/docs",
        "health": "/health"
    }

# ============================================================================
# EXCEPTION HANDLERS
# ============================================================================

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handler para erros de validação do Pydantic."""
    request_id = getattr(request.state, 'request_id', 'unknown')
    
    logger.warning(f"[{request_id}] [API] Validation error: {exc.errors()}")
    
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=ErrorResponse(
            error_type="validation_error",
            message="Invalid request data",
            request_id=request_id,
            details={"validation_errors": exc.errors()}
        ).model_dump()
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handler para exceções HTTP."""
    request_id = getattr(request.state, 'request_id', 'unknown')
    
    logger.error(f"[{request_id}] [API] HTTP error {exc.status_code}: {exc.detail}")
    
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error_type="http_error",
            message=exc.detail,
            request_id=request_id
        ).model_dump()
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handler para exceções gerais."""
    request_id = getattr(request.state, 'request_id', 'unknown')
    
    logger.error(f"[{request_id}] [API] Unexpected error: {str(exc)}")
    
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            error_type="internal_error",
            message="Internal server error",
            request_id=request_id
        ).model_dump()
    )

# ============================================================================
# STARTUP E SHUTDOWN
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Evento de inicialização da aplicação."""
    logger.info("Starting Meeting Processor V2 API...")
    logger.info(f"Cache enabled: {ENABLE_CACHE}")
    logger.info(f"Metrics enabled: {ENABLE_METRICS}")
    logger.info(f"Cache TTL: {CACHE_TTL_HOURS} hours")


@app.on_event("shutdown")
async def shutdown_event():
    """Evento de encerramento da aplicação."""
    logger.info("Shutting down Meeting Processor V2 API...")


# ============================================================================
# EXECUÇÃO
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    
    # Configurações para desenvolvimento
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
