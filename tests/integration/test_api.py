"""
Testes de integração para a API FastAPI.

Este módulo testa a integração completa da API:
- Endpoint /process com diferentes cenários
- Validação de entrada e saída
- Integração com LangGraph
- Cache Redis
- Tratamento de erros
- Middleware (Request ID, CORS)
"""

import pytest
import asyncio
from datetime import datetime
from fastapi.testclient import TestClient
from unittest.mock import patch, AsyncMock

from app.main import app
from app.models.schemas_common import MeetingRequest, NormalizedInput
from app.models.schemas_extract import ExtractedMeeting
from app.models.schemas_analyze import AnalyzedMeeting


@pytest.fixture
def client():
    """Fixture com cliente de teste FastAPI."""
    return TestClient(app)


@pytest.fixture
def sample_transcript():
    """Fixture com transcrição de exemplo."""
    return """
    Cliente: Bom dia, gostaria de abrir uma conta corrente.
    Banker: Olá! Claro, vou te ajudar com isso. Qual é o seu nome completo?
    Cliente: João Silva, sou empresário.
    Banker: Perfeito, João. Você tem algum documento com foto?
    Cliente: Sim, tenho RG e CNH.
    Banker: Ótimo! Vamos precisar também de comprovante de renda.
    Cliente: Posso trazer na próxima semana.
    Banker: Perfeito. Vou preparar a documentação para você.
    """


@pytest.fixture
def sample_metadata():
    """Fixture com metadados de exemplo."""
    return {
        "meeting_id": "MTG123",
        "customer_id": "CUST456",
        "customer_name": "João Silva",
        "banker_id": "BKR789",
        "banker_name": "Maria Santos",
        "meet_type": "Primeira Reunião",
        "meet_date": "2025-01-15T14:30:00Z"
    }


@pytest.fixture
def sample_raw_meeting():
    """Fixture com raw_meeting de exemplo."""
    return {
        "meet_id": "MTG123",
        "customer_id": "CUST456",
        "customer_name": "João Silva",
        "customer_email": "joao@email.com",
        "banker_id": "BKR789",
        "banker_name": "Maria Santos",
        "meet_date": "2025-01-15T14:30:00Z",
        "meet_type": "Primeira Reunião",
        "meet_transcription": "Cliente: Bom dia, gostaria de abrir uma conta corrente."
    }


class TestProcessEndpoint:
    """Testes para o endpoint POST /process."""
    
    def test_process_endpoint_transcript_metadata(self, client, sample_transcript, sample_metadata):
        """Testa endpoint com transcript + metadata."""
        payload = {
            "transcript": sample_transcript,
            "metadata": sample_metadata,
            "intent": "both"
        }
        
        # Mock do grafo LangGraph
        with patch('app.main.create_meeting_processor_graph') as mock_graph:
            # Mock do estado final
            mock_final_state = {
                "normalized_input": NormalizedInput(transcript=sample_transcript),
                "extracted_data": ExtractedMeeting(
                    title="Reunião de Abertura de Conta",
                    participants=["João Silva", "Maria Santos"],
                    meet_date=datetime(2025, 1, 15, 14, 30),
                    meet_type="Primeira Reunião",
                    summary="Cliente interessado em abrir conta corrente e cartão de crédito para uso pessoal e profissional"
                ),
                "analyzed_data": AnalyzedMeeting(
                    sentiment_label="positive",
                    sentiment_score=0.85,
                    summary="Reunião positiva com cliente engajado e interessado nos produtos oferecidos pelo banco"
                ),
                "processing_steps": ["supervisor_routing", "extracted", "analyzed"],
                "errors": [],
                "request_id": "req-123",
                "cache_hit": False,
                "retry_count": 0
            }
            
            # Mock do grafo
            mock_graph_instance = AsyncMock()
            mock_graph_instance.ainvoke.return_value = mock_final_state
            mock_graph.return_value = mock_graph_instance
            
            # Mock do cache
            with patch('app.main.get_from_cache', return_value=None):
                with patch('app.main.save_to_cache'):
                    response = client.post("/process", json=payload)
            
            # Verificar resposta
            assert response.status_code == 200
            data = response.json()
            
            # Verificar estrutura da resposta
            assert data["success"] is True
            assert "data" in data
            assert "metadata" in data
            
            # Verificar dados extraídos
            assert "extracted" in data["data"]
            assert data["data"]["extracted"]["title"] == "Reunião de Abertura de Conta"
            
            # Verificar dados analisados
            assert "analyzed" in data["data"]
            assert data["data"]["analyzed"]["sentiment_label"] == "positive"
            
            # Verificar metadados
            assert data["metadata"]["request_id"] == "req-123"
            assert data["metadata"]["cache_hit"] is False
            assert "processing_time_ms" in data["metadata"]
    
    def test_process_endpoint_raw_meeting(self, client, sample_raw_meeting):
        """Testa endpoint com raw_meeting."""
        payload = {
            "raw_meeting": sample_raw_meeting,
            "intent": "extract"
        }
        
        # Mock do grafo LangGraph
        with patch('app.main.create_meeting_processor_graph') as mock_graph:
            # Mock do estado final
            mock_final_state = {
                "normalized_input": NormalizedInput(transcript=sample_raw_meeting["meet_transcription"]),
                "extracted_data": ExtractedMeeting(
                    title="Reunião de Abertura de Conta",
                    participants=["João Silva", "Maria Santos"],
                    meet_date=datetime(2025, 1, 15, 14, 30),
                    meet_type="Primeira Reunião",
                    summary="Cliente interessado em abrir conta corrente e cartão de crédito para uso pessoal e profissional"
                ),
                "analyzed_data": None,
                "processing_steps": ["supervisor_routing", "extracted"],
                "errors": [],
                "request_id": "req-123",
                "cache_hit": False,
                "retry_count": 0
            }
            
            # Mock do grafo
            mock_graph_instance = AsyncMock()
            mock_graph_instance.ainvoke.return_value = mock_final_state
            mock_graph.return_value = mock_graph_instance
            
            # Mock do cache
            with patch('app.main.get_from_cache', return_value=None):
                with patch('app.main.save_to_cache'):
                    response = client.post("/process", json=payload)
            
            # Verificar resposta
            assert response.status_code == 200
            data = response.json()
            
            # Verificar estrutura da resposta
            assert data["success"] is True
            assert "extracted" in data["data"]
            assert "analyzed" not in data["data"]  # Intent="extract" só extrai
    
    def test_process_endpoint_analyze_only(self, client, sample_transcript):
        """Testa endpoint com intent='analyze' apenas."""
        payload = {
            "transcript": sample_transcript,
            "intent": "analyze"
        }
        
        # Mock do grafo LangGraph
        with patch('app.main.create_meeting_processor_graph') as mock_graph:
            # Mock do estado final
            mock_final_state = {
                "normalized_input": NormalizedInput(transcript=sample_transcript),
                "extracted_data": None,
                "analyzed_data": AnalyzedMeeting(
                    sentiment_label="positive",
                    sentiment_score=0.85,
                    summary="Reunião positiva com cliente engajado e interessado nos produtos oferecidos pelo banco"
                ),
                "processing_steps": ["supervisor_routing", "analyzed"],
                "errors": [],
                "request_id": "req-123",
                "cache_hit": False,
                "retry_count": 0
            }
            
            # Mock do grafo
            mock_graph_instance = AsyncMock()
            mock_graph_instance.ainvoke.return_value = mock_final_state
            mock_graph.return_value = mock_graph_instance
            
            # Mock do cache
            with patch('app.main.get_from_cache', return_value=None):
                with patch('app.main.save_to_cache'):
                    response = client.post("/process", json=payload)
            
            # Verificar resposta
            assert response.status_code == 200
            data = response.json()
            
            # Verificar estrutura da resposta
            assert data["success"] is True
            assert "extracted" not in data["data"]  # Intent="analyze" só analisa
            assert "analyzed" in data["data"]
    
    def test_process_endpoint_auto_detect(self, client, sample_transcript):
        """Testa endpoint com intent=None (auto-detecção)."""
        payload = {
            "transcript": sample_transcript
            # Sem intent = auto-detecção
        }
        
        # Mock do grafo LangGraph
        with patch('app.main.create_meeting_processor_graph') as mock_graph:
            # Mock do estado final
            mock_final_state = {
                "normalized_input": NormalizedInput(transcript=sample_transcript),
                "extracted_data": ExtractedMeeting(
                    title="Reunião de Abertura de Conta",
                    participants=["João Silva", "Maria Santos"],
                    meet_date=datetime(2025, 1, 15, 14, 30),
                    meet_type="Primeira Reunião",
                    summary="Cliente interessado em abrir conta corrente e cartão de crédito para uso pessoal e profissional"
                ),
                "analyzed_data": AnalyzedMeeting(
                    sentiment_label="positive",
                    sentiment_score=0.85,
                    summary="Reunião positiva com cliente engajado e interessado nos produtos oferecidos pelo banco"
                ),
                "processing_steps": ["supervisor_routing", "extracted", "analyzed"],
                "errors": [],
                "request_id": "req-123",
                "cache_hit": False,
                "retry_count": 0
            }
            
            # Mock do grafo
            mock_graph_instance = AsyncMock()
            mock_graph_instance.ainvoke.return_value = mock_final_state
            mock_graph.return_value = mock_graph_instance
            
            # Mock do cache
            with patch('app.main.get_from_cache', return_value=None):
                with patch('app.main.save_to_cache'):
                    response = client.post("/process", json=payload)
            
            # Verificar resposta
            assert response.status_code == 200
            data = response.json()
            
            # Verificar estrutura da resposta
            assert data["success"] is True
            assert "extracted" in data["data"]  # Auto-detecção faz ambos
            assert "analyzed" in data["data"]
    
    def test_process_endpoint_cache_hit(self, client, sample_transcript, sample_metadata):
        """Testa endpoint com cache hit."""
        payload = {
            "transcript": sample_transcript,
            "metadata": sample_metadata,
            "intent": "both"
        }
        
        # Mock do cache com dados em cache
        cached_data = {
            "extracted_data": ExtractedMeeting(
                title="Reunião de Abertura de Conta",
                participants=["João Silva", "Maria Santos"],
                meet_date=datetime(2025, 1, 15, 14, 30),
                meet_type="Primeira Reunião",
                summary="Cliente interessado em abrir conta corrente e cartão de crédito para uso pessoal e profissional"
            ),
            "analyzed_data": AnalyzedMeeting(
                sentiment_label="positive",
                sentiment_score=0.85,
                summary="Reunião positiva com cliente engajado e interessado nos produtos oferecidos pelo banco"
            ),
            "processing_steps": ["supervisor_routing", "extracted", "analyzed"]
        }
        
        with patch('app.main.get_from_cache', return_value=cached_data):
            response = client.post("/process", json=payload)
        
        # Verificar resposta
        assert response.status_code == 200
        data = response.json()
        
        # Verificar que veio do cache
        assert data["metadata"]["cache_hit"] is True
        assert data["metadata"]["processing_time_ms"] < 100  # Deve ser rápido
    
    def test_process_endpoint_validation_error(self, client):
        """Testa endpoint com erro de validação."""
        # Payload inválido (sem transcript nem raw_meeting)
        payload = {
            "intent": "extract"
        }
        
        response = client.post("/process", json=payload)
        
        # Verificar resposta de erro
        assert response.status_code == 422
        data = response.json()
        
        # Verificar estrutura do erro
        assert data["success"] is False
        assert "error" in data
        assert data["error"]["type"] == "validation_error"
    
    def test_process_endpoint_both_formats_error(self, client, sample_transcript, sample_raw_meeting):
        """Testa endpoint com ambos os formatos (erro de validação)."""
        payload = {
            "transcript": sample_transcript,
            "raw_meeting": sample_raw_meeting,
            "intent": "both"
        }
        
        response = client.post("/process", json=payload)
        
        # Verificar resposta de erro
        assert response.status_code == 422
        data = response.json()
        
        # Verificar estrutura do erro
        assert data["success"] is False
        assert "error" in data
        assert data["error"]["type"] == "validation_error"
    
    def test_process_endpoint_processing_error(self, client, sample_transcript):
        """Testa endpoint com erro de processamento."""
        payload = {
            "transcript": sample_transcript,
            "intent": "both"
        }
        
        # Mock do grafo LangGraph com erro
        with patch('app.main.create_meeting_processor_graph') as mock_graph:
            # Mock do estado final com erro
            mock_final_state = {
                "normalized_input": NormalizedInput(transcript=sample_transcript),
                "extracted_data": None,
                "analyzed_data": None,
                "processing_steps": ["supervisor_routing"],
                "errors": ["OpenAI API error"],
                "request_id": "req-123",
                "cache_hit": False,
                "retry_count": 0
            }
            
            # Mock do grafo
            mock_graph_instance = AsyncMock()
            mock_graph_instance.ainvoke.return_value = mock_final_state
            mock_graph.return_value = mock_graph_instance
            
            # Mock do cache
            with patch('app.main.get_from_cache', return_value=None):
                response = client.post("/process", json=payload)
            
            # Verificar resposta de erro
            assert response.status_code == 500
            data = response.json()
            
            # Verificar estrutura do erro
            assert data["success"] is False
            assert "error" in data
            assert data["error"]["type"] == "http_error"


class TestHealthEndpoint:
    """Testes para o endpoint GET /health."""
    
    def test_health_endpoint(self, client):
        """Testa endpoint de health check."""
        response = client.get("/health")
        
        # Verificar resposta
        assert response.status_code == 200
        data = response.json()
        
        # Verificar estrutura da resposta
        assert data["status"] == "healthy"
        assert "timestamp" in data
        assert data["version"] == "2.0.0"
        assert "components" in data
        
        # Verificar componentes
        components = data["components"]
        assert "langgraph" in components
        assert "cache" in components
        assert "metrics" in components


class TestRootEndpoint:
    """Testes para o endpoint raiz GET /."""
    
    def test_root_endpoint(self, client):
        """Testa endpoint raiz."""
        response = client.get("/")
        
        # Verificar resposta
        assert response.status_code == 200
        data = response.json()
        
        # Verificar estrutura da resposta
        assert data["name"] == "Meeting Processor V2"
        assert data["description"] == "API para processamento inteligente de reuniões usando LangGraph"
        assert data["version"] == "2.0.0"
        assert data["docs"] == "/docs"
        assert data["health"] == "/health"


class TestMiddleware:
    """Testes para middleware da API."""
    
    def test_request_id_middleware(self, client, sample_transcript):
        """Testa middleware de Request ID."""
        payload = {
            "transcript": sample_transcript,
            "intent": "extract"
        }
        
        # Mock do grafo
        with patch('app.main.create_meeting_processor_graph') as mock_graph:
            mock_final_state = {
                "normalized_input": NormalizedInput(transcript=sample_transcript),
                "extracted_data": ExtractedMeeting(
                    title="Teste",
                    participants=["João"],
                    meet_date=datetime(2025, 1, 15, 14, 30),
                    meet_type="Teste",
                    summary="Resumo de teste para validação do sistema de processamento de reuniões"
                ),
                "analyzed_data": None,
                "processing_steps": ["supervisor_routing", "extracted"],
                "errors": [],
                "request_id": "req-123",
                "cache_hit": False,
                "retry_count": 0
            }
            
            mock_graph_instance = AsyncMock()
            mock_graph_instance.ainvoke.return_value = mock_final_state
            mock_graph.return_value = mock_graph_instance
            
            with patch('app.main.get_from_cache', return_value=None):
                with patch('app.main.save_to_cache'):
                    response = client.post("/process", json=payload)
        
        # Verificar Request ID no header
        assert response.status_code == 200
        assert "X-Request-ID" in response.headers
        assert response.headers["X-Request-ID"].startswith("req-")
    
    def test_cors_middleware(self, client):
        """Testa middleware CORS."""
        response = client.options("/process")
        
        # Verificar headers CORS
        assert "access-control-allow-origin" in response.headers
        assert "access-control-allow-methods" in response.headers
        assert "access-control-allow-headers" in response.headers


class TestErrorHandling:
    """Testes para tratamento de erros da API."""
    
    def test_validation_error_handler(self, client):
        """Testa handler de erro de validação."""
        # Payload inválido
        payload = {
            "intent": "invalid_intent"  # Intent inválido
        }
        
        response = client.post("/process", json=payload)
        
        # Verificar resposta de erro
        assert response.status_code == 422
        data = response.json()
        
        # Verificar estrutura do erro
        assert data["success"] is False
        assert data["error"]["type"] == "validation_error"
        assert "metadata" in data
        assert "request_id" in data["metadata"]
    
    def test_http_error_handler(self, client, sample_transcript):
        """Testa handler de erro HTTP."""
        payload = {
            "transcript": sample_transcript,
            "intent": "both"
        }
        
        # Mock do grafo com erro
        with patch('app.main.create_meeting_processor_graph') as mock_graph:
            mock_graph_instance = AsyncMock()
            mock_graph_instance.ainvoke.side_effect = Exception("Processing error")
            mock_graph.return_value = mock_graph_instance
            
            with patch('app.main.get_from_cache', return_value=None):
                response = client.post("/process", json=payload)
        
        # Verificar resposta de erro
        assert response.status_code == 500
        data = response.json()
        
        # Verificar estrutura do erro
        assert data["success"] is False
        assert data["error"]["type"] == "internal_error"
        assert "metadata" in data
        assert "request_id" in data["metadata"]
    
    def test_general_error_handler(self, client):
        """Testa handler de erro geral."""
        # Simular erro interno
        with patch('app.main.process_meeting_request') as mock_process:
            mock_process.side_effect = Exception("Unexpected error")
            
            response = client.post("/process", json={"transcript": "test"})
        
        # Verificar resposta de erro
        assert response.status_code == 500
        data = response.json()
        
        # Verificar estrutura do erro
        assert data["success"] is False
        assert data["error"]["type"] == "internal_error"
        assert "metadata" in data
        assert "request_id" in data["metadata"]

