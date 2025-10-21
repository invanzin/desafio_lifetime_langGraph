"""
Testes unitários para o supervisor/router do LangGraph.

Este módulo testa a lógica de roteamento inteligente do supervisor:
- Decisões baseadas em intent explícito
- Detecção automática de próximos passos
- Roteamento condicional entre agentes
- Tratamento de erros e casos extremos
"""

import pytest
from datetime import datetime

from app.graph.supervisor import (
    supervisor_node,
    should_extract,
    should_analyze,
    should_complete,
    should_error,
    _make_routing_decision,
    _estimate_token_count,
    _estimate_chunk_count
)
from app.models.schemas_common import NormalizedInput
from app.graph.state import MeetingProcessorState


class TestSupervisorNode:
    """Testes para a função principal supervisor_node."""
    
    def test_supervisor_node_extract_intent(self):
        """Testa roteamento com intent='extract'."""
        # Estado inicial
        normalized_input = NormalizedInput(
            transcript="Cliente: Bom dia...",
            intent="extract"
        )
        state = {
            "normalized_input": normalized_input,
            "extracted_data": None,
            "analyzed_data": None,
            "current_step": "routing",
            "processing_steps": [],
            "errors": [],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_count": 0
        }
        
        # Executar supervisor
        result = supervisor_node(state)
        
        # Verificar decisão
        assert result["current_step"] == "extracting"
        assert "supervisor_routing" in result["processing_steps"]
        assert len(result["errors"]) == 0
    
    def test_supervisor_node_analyze_intent(self):
        """Testa roteamento com intent='analyze'."""
        # Estado inicial
        normalized_input = NormalizedInput(
            transcript="Cliente: Bom dia...",
            intent="analyze"
        )
        state = {
            "normalized_input": normalized_input,
            "extracted_data": None,
            "analyzed_data": None,
            "current_step": "routing",
            "processing_steps": [],
            "errors": [],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_count": 0
        }
        
        # Executar supervisor
        result = supervisor_node(state)
        
        # Verificar decisão
        assert result["current_step"] == "analyzing"
        assert "supervisor_routing" in result["processing_steps"]
        assert len(result["errors"]) == 0
    
    def test_supervisor_node_both_intent(self):
        """Testa roteamento com intent='both'."""
        # Estado inicial
        normalized_input = NormalizedInput(
            transcript="Cliente: Bom dia...",
            intent="both"
        )
        state = {
            "normalized_input": normalized_input,
            "extracted_data": None,
            "analyzed_data": None,
            "current_step": "routing",
            "processing_steps": [],
            "errors": [],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_count": 0
        }
        
        # Executar supervisor
        result = supervisor_node(state)
        
        # Verificar decisão
        assert result["current_step"] == "extracting"
        assert "supervisor_routing" in result["processing_steps"]
        assert len(result["errors"]) == 0
    
    def test_supervisor_node_auto_detect(self):
        """Testa roteamento automático (intent=None)."""
        # Estado inicial
        normalized_input = NormalizedInput(
            transcript="Cliente: Bom dia...",
            intent=None
        )
        state = {
            "normalized_input": normalized_input,
            "extracted_data": None,
            "analyzed_data": None,
            "current_step": "routing",
            "processing_steps": [],
            "errors": [],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_count": 0
        }
        
        # Executar supervisor
        result = supervisor_node(state)
        
        # Verificar decisão
        assert result["current_step"] == "extracting"
        assert "supervisor_routing" in result["processing_steps"]
        assert len(result["errors"]) == 0
    
    def test_supervisor_node_extract_already_done(self):
        """Testa supervisor quando extração já foi feita."""
        # Estado com dados já extraídos
        normalized_input = NormalizedInput(
            transcript="Cliente: Bom dia...",
            intent="extract"
        )
        state = {
            "normalized_input": normalized_input,
            "extracted_data": {"title": "Reunião Teste"},  # Mock de dados extraídos
            "analyzed_data": None,
            "current_step": "routing",
            "processing_steps": [],
            "errors": [],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_count": 0
        }
        
        # Executar supervisor
        result = supervisor_node(state)
        
        # Verificar decisão
        assert result["current_step"] == "completed"
        assert "supervisor_routing" in result["processing_steps"]
        assert len(result["errors"]) == 0
    
    def test_supervisor_node_analyze_with_extracted_data(self):
        """Testa supervisor quando tem dados extraídos e intent='analyze'."""
        # Estado com dados extraídos
        normalized_input = NormalizedInput(
            transcript="Cliente: Bom dia...",
            intent="analyze"
        )
        state = {
            "normalized_input": normalized_input,
            "extracted_data": {"title": "Reunião Teste"},  # Mock de dados extraídos
            "analyzed_data": None,
            "current_step": "routing",
            "processing_steps": [],
            "errors": [],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_count": 0
        }
        
        # Executar supervisor
        result = supervisor_node(state)
        
        # Verificar decisão
        assert result["current_step"] == "analyzing"
        assert "supervisor_routing" in result["processing_steps"]
        assert len(result["errors"]) == 0
    
    def test_supervisor_node_both_completed(self):
        """Testa supervisor quando ambos (extract + analyze) já foram feitos."""
        # Estado com ambos os dados
        normalized_input = NormalizedInput(
            transcript="Cliente: Bom dia...",
            intent="both"
        )
        state = {
            "normalized_input": normalized_input,
            "extracted_data": {"title": "Reunião Teste"},  # Mock
            "analyzed_data": {"sentiment_label": "positive"},  # Mock
            "current_step": "routing",
            "processing_steps": [],
            "errors": [],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_count": 0
        }
        
        # Executar supervisor
        result = supervisor_node(state)
        
        # Verificar decisão
        assert result["current_step"] == "completed"
        assert "supervisor_routing" in result["processing_steps"]
        assert len(result["errors"]) == 0
    
    def test_supervisor_node_with_errors(self):
        """Testa supervisor quando há erros no estado."""
        # Estado com erros
        normalized_input = NormalizedInput(
            transcript="Cliente: Bom dia...",
            intent="extract"
        )
        state = {
            "normalized_input": normalized_input,
            "extracted_data": None,
            "analyzed_data": None,
            "current_step": "routing",
            "processing_steps": [],
            "errors": ["Erro de processamento"],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_count": 0
        }
        
        # Executar supervisor
        result = supervisor_node(state)
        
        # Verificar decisão
        assert result["current_step"] == "error"
        assert "supervisor_error" in result["processing_steps"]
    
    def test_supervisor_node_missing_normalized_input(self):
        """Testa supervisor quando normalized_input está ausente."""
        # Estado sem normalized_input
        state = {
            "normalized_input": None,
            "extracted_data": None,
            "analyzed_data": None,
            "current_step": "routing",
            "processing_steps": [],
            "errors": [],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_count": 0
        }
        
        # Executar supervisor
        result = supervisor_node(state)
        
        # Verificar decisão
        assert result["current_step"] == "error"
        assert len(result["errors"]) == 1
        assert "normalized_input is required" in result["errors"][0]


class TestRoutingDecision:
    """Testes para a função _make_routing_decision."""
    
    def test_routing_decision_extract_intent(self):
        """Testa decisão de roteamento com intent='extract'."""
        decision = _make_routing_decision(
            intent="extract",
            transcript="Cliente: Bom dia...",
            extracted_data=None,
            analyzed_data=None,
            request_id="req-123"
        )
        
        assert decision["next_step"] == "extracting"
        assert decision["decision"] == "route_to_extractor"
        assert "Intent=extract" in decision["reason"]
    
    def test_routing_decision_analyze_intent(self):
        """Testa decisão de roteamento com intent='analyze'."""
        decision = _make_routing_decision(
            intent="analyze",
            transcript="Cliente: Bom dia...",
            extracted_data=None,
            analyzed_data=None,
            request_id="req-123"
        )
        
        assert decision["next_step"] == "analyzing"
        assert decision["decision"] == "route_to_analyzer_direct"
        assert "Intent=analyze" in decision["reason"]
    
    def test_routing_decision_both_intent(self):
        """Testa decisão de roteamento com intent='both'."""
        decision = _make_routing_decision(
            intent="both",
            transcript="Cliente: Bom dia...",
            extracted_data=None,
            analyzed_data=None,
            request_id="req-123"
        )
        
        assert decision["next_step"] == "extracting"
        assert decision["decision"] == "route_to_extractor_for_both"
        assert "Intent=both" in decision["reason"]
    
    def test_routing_decision_auto_detect(self):
        """Testa decisão de roteamento automático (intent=None)."""
        decision = _make_routing_decision(
            intent=None,
            transcript="Cliente: Bom dia...",
            extracted_data=None,
            analyzed_data=None,
            request_id="req-123"
        )
        
        assert decision["next_step"] == "extracting"
        assert decision["decision"] == "auto_extract_first"
        assert "No intent specified" in decision["reason"]
    
    def test_routing_decision_extract_already_done(self):
        """Testa decisão quando extração já foi feita."""
        decision = _make_routing_decision(
            intent="extract",
            transcript="Cliente: Bom dia...",
            extracted_data={"title": "Teste"},  # Mock
            analyzed_data=None,
            request_id="req-123"
        )
        
        assert decision["next_step"] == "completed"
        assert decision["decision"] == "complete_extract_only"
    
    def test_routing_decision_analyze_already_done(self):
        """Testa decisão quando análise já foi feita."""
        decision = _make_routing_decision(
            intent="analyze",
            transcript="Cliente: Bom dia...",
            extracted_data=None,
            analyzed_data={"sentiment_label": "positive"},  # Mock
            request_id="req-123"
        )
        
        assert decision["next_step"] == "completed"
        assert decision["decision"] == "complete_analyze_only"
    
    def test_routing_decision_both_with_extracted(self):
        """Testa decisão quando intent='both' e tem dados extraídos."""
        decision = _make_routing_decision(
            intent="both",
            transcript="Cliente: Bom dia...",
            extracted_data={"title": "Teste"},  # Mock
            analyzed_data=None,
            request_id="req-123"
        )
        
        assert decision["next_step"] == "analyzing"
        assert decision["decision"] == "route_to_analyzer_after_extract"
    
    def test_routing_decision_inconsistent_state(self):
        """Testa decisão com estado inconsistente (analyzed sem extracted)."""
        decision = _make_routing_decision(
            intent=None,
            transcript="Cliente: Bom dia...",
            extracted_data=None,
            analyzed_data={"sentiment_label": "positive"},  # Mock
            request_id="req-123"
        )
        
        assert decision["next_step"] == "extracting"
        assert decision["decision"] == "fix_inconsistent_state"
        assert "Inconsistent state" in decision["reason"]


class TestConditionalFunctions:
    """Testes para as funções condicionais de roteamento."""
    
    def test_should_extract(self):
        """Testa função should_extract."""
        # Deve executar extractor
        state = {"current_step": "extracting"}
        assert should_extract(state) is True
        
        # Não deve executar extractor
        state = {"current_step": "analyzing"}
        assert should_extract(state) is False
        
        state = {"current_step": "completed"}
        assert should_extract(state) is False
    
    def test_should_analyze(self):
        """Testa função should_analyze."""
        # Deve executar analyzer
        state = {"current_step": "analyzing"}
        assert should_analyze(state) is True
        
        # Não deve executar analyzer
        state = {"current_step": "extracting"}
        assert should_analyze(state) is False
        
        state = {"current_step": "completed"}
        assert should_analyze(state) is False
    
    def test_should_complete(self):
        """Testa função should_complete."""
        # Deve completar
        state = {"current_step": "completed"}
        assert should_complete(state) is True
        
        # Não deve completar
        state = {"current_step": "extracting"}
        assert should_complete(state) is False
        
        state = {"current_step": "analyzing"}
        assert should_complete(state) is False
    
    def test_should_error(self):
        """Testa função should_error."""
        # Deve tratar erro
        state = {"current_step": "error"}
        assert should_error(state) is True
        
        # Não deve tratar erro
        state = {"current_step": "extracting"}
        assert should_error(state) is False
        
        state = {"current_step": "completed"}
        assert should_error(state) is False


class TestUtilityFunctions:
    """Testes para funções utilitárias do supervisor."""
    
    def test_estimate_token_count(self):
        """Testa estimativa de tokens."""
        # Texto curto
        short_text = "Cliente: Bom dia"
        tokens = _estimate_token_count(short_text)
        assert tokens > 0
        assert tokens < 100
        
        # Texto longo
        long_text = "Cliente: Bom dia, gostaria de abrir uma conta corrente. " * 100
        tokens = _estimate_token_count(long_text)
        assert tokens > 1000
        
        # Texto vazio
        empty_text = ""
        tokens = _estimate_token_count(empty_text)
        assert tokens == 0
    
    def test_estimate_chunk_count(self):
        """Testa estimativa de chunks."""
        # Poucos tokens
        tokens = 1000
        chunks = _estimate_chunk_count(tokens)
        assert chunks == 1
        
        # Muitos tokens
        tokens = 10000
        chunks = _estimate_chunk_count(tokens)
        assert chunks > 1
        assert chunks >= 2
        
        # Tokens exatos no limite
        tokens = 4000
        chunks = _estimate_chunk_count(tokens)
        assert chunks == 1


class TestSupervisorEdgeCases:
    """Testes para casos extremos do supervisor."""
    
    def test_supervisor_node_exception_handling(self):
        """Testa tratamento de exceções no supervisor."""
        # Estado malformado que pode causar exceção
        state = {
            "normalized_input": "invalid",  # Deveria ser NormalizedInput
            "current_step": "routing",
            "processing_steps": [],
            "errors": [],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_count": 0
        }
        
        # Executar supervisor
        result = supervisor_node(state)
        
        # Verificar que erro foi tratado
        assert result["current_step"] == "error"
        assert len(result["errors"]) > 0
        assert "supervisor_exception" in result["processing_steps"]
    
    def test_routing_decision_fallback(self):
        """Testa fallback da decisão de roteamento."""
        # Caso extremo que não deveria acontecer
        decision = _make_routing_decision(
            intent="unknown",  # Intent inválido
            transcript="Cliente: Bom dia...",
            extracted_data={"title": "Teste"},  # Mock
            analyzed_data={"sentiment_label": "positive"},  # Mock
            request_id="req-123"
        )
        
        # Deve retornar uma decisão válida
        assert decision["next_step"] in ["extracting", "analyzing", "completed", "error"]
        assert "decision" in decision
        assert "reason" in decision
    
    def test_large_transcript_handling(self):
        """Testa tratamento de transcrições muito grandes."""
        # Transcrição muito grande
        large_transcript = "Cliente: Bom dia. " * 10000  # ~50k caracteres
        
        normalized_input = NormalizedInput(
            transcript=large_transcript,
            intent="extract"
        )
        state = {
            "normalized_input": normalized_input,
            "extracted_data": None,
            "analyzed_data": None,
            "current_step": "routing",
            "processing_steps": [],
            "errors": [],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_count": 0
        }
        
        # Executar supervisor
        result = supervisor_node(state)
        
        # Deve processar normalmente (chunking será implementado depois)
        assert result["current_step"] == "extracting"
        assert len(result["errors"]) == 0

