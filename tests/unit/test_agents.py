"""
Testes unitários para os agentes LangGraph.

Este módulo testa os agentes extractor e analyzer:
- Validação de entrada e saída
- Tratamento de erros
- Integração com OpenAI
- Validação Pydantic
- Logs estruturados
"""

import pytest
from unittest.mock import Mock, patch, AsyncMock
from datetime import datetime

from app.graph.state import MeetingProcessorState
from app.models.schemas_common import NormalizedInput
from app.models.schemas_extract import ExtractedMeeting
from app.models.schemas_analyze import AnalyzedMeeting


class TestExtractorAgent:
    """Testes para o agente extractor."""
    
    @pytest.fixture
    def mock_normalized_input(self):
        """Fixture com NormalizedInput de teste."""
        return NormalizedInput(
            transcript="Cliente: Bom dia, gostaria de abrir uma conta corrente. Banker: Olá, claro! Vou te ajudar com isso.",
            intent="extract",
            meeting_id="MTG123",
            customer_id="CUST456",
            customer_name="João Silva",
            banker_id="BKR789",
            banker_name="Maria Santos",
            meet_type="Primeira Reunião",
            meet_date=datetime(2025, 1, 15, 14, 30)
        )
    
    @pytest.fixture
    def mock_state(self, mock_normalized_input):
        """Fixture com estado de teste."""
        return {
            "normalized_input": mock_normalized_input,
            "extracted_data": None,
            "analyzed_data": None,
            "current_step": "extracting",
            "processing_steps": [],
            "errors": [],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_count": 0
        }
    
    @patch('app.graph.extractor_agent.extract_meeting_chain')
    def test_extractor_agent_success(self, mock_extract, mock_state):
        """Testa execução bem-sucedida do extractor."""
        # Mock da resposta do extractor
        mock_extracted = ExtractedMeeting(
            title="Reunião de Abertura de Conta",
            participants=["João Silva", "Maria Santos"],
            meet_date=datetime(2025, 1, 15, 14, 30),
            meet_type="Primeira Reunião",
            summary="Cliente interessado em abrir conta corrente e cartão de crédito para uso pessoal e profissional"
        )
        mock_extract.return_value = mock_extracted
        
        # Importar e executar o agente
        from app.graph.extractor_agent import extractor_node
        
        result = extractor_node(mock_state)
        
        # Verificar resultado
        assert result["extracted_data"] == mock_extracted
        assert "extracted" in result["processing_steps"]
        assert len(result["errors"]) == 0
        assert result["current_step"] == "extracting"
    
    @patch('app.graph.extractor_agent.extract_meeting_chain')
    def test_extractor_agent_error(self, mock_extract, mock_state):
        """Testa tratamento de erro no extractor."""
        # Mock de erro
        mock_extract.side_effect = Exception("OpenAI API error")
        
        # Importar e executar o agente
        from app.graph.extractor_agent import extractor_node
        
        result = extractor_node(mock_state)
        
        # Verificar tratamento de erro
        assert result["extracted_data"] is None
        assert len(result["errors"]) > 0
        assert "OpenAI API error" in result["errors"][0]
        assert "extracted" in result["processing_steps"]
    
    def test_extractor_agent_missing_normalized_input(self):
        """Testa extractor com normalized_input ausente."""
        # Estado sem normalized_input
        state = {
            "normalized_input": None,
            "extracted_data": None,
            "analyzed_data": None,
            "current_step": "extracting",
            "processing_steps": [],
            "errors": [],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_count": 0
        }
        
        # Importar e executar o agente
        from app.graph.extractor_agent import extractor_node
        
        result = extractor_node(state)
        
        # Verificar tratamento de erro
        assert result["extracted_data"] is None
        assert len(result["errors"]) > 0
        assert "normalized_input is required" in result["errors"][0]
    
    @patch('app.graph.extractor_agent.extract_meeting_chain')
    def test_extractor_agent_validation_error(self, mock_extract, mock_state):
        """Testa tratamento de erro de validação Pydantic."""
        # Mock de erro de validação
        from pydantic import ValidationError
        mock_extract.side_effect = ValidationError.from_exception_data(
            "ExtractedMeeting", 
            [{"type": "value_error", "loc": ("title",), "msg": "Title is required"}]
        )
        
        # Importar e executar o agente
        from app.graph.extractor_agent import extractor_node
        
        result = extractor_node(mock_state)
        
        # Verificar tratamento de erro
        assert result["extracted_data"] is None
        assert len(result["errors"]) > 0
        assert "validation" in result["errors"][0].lower()


class TestAnalyzerAgent:
    """Testes para o agente analyzer."""
    
    @pytest.fixture
    def mock_extracted_data(self):
        """Fixture com dados extraídos de teste."""
        return ExtractedMeeting(
            title="Reunião de Abertura de Conta",
            participants=["João Silva", "Maria Santos"],
            meet_date=datetime(2025, 1, 15, 14, 30),
            meet_type="Primeira Reunião",
            summary="Cliente interessado em abrir conta corrente e cartão de crédito para uso pessoal e profissional"
        )
    
    @pytest.fixture
    def mock_normalized_input(self):
        """Fixture com NormalizedInput de teste."""
        return NormalizedInput(
            transcript="Cliente: Bom dia, gostaria de abrir uma conta corrente. Banker: Olá, claro! Vou te ajudar com isso.",
            intent="analyze",
            meeting_id="MTG123",
            customer_id="CUST456",
            customer_name="João Silva"
        )
    
    @pytest.fixture
    def mock_state_with_extracted(self, mock_normalized_input, mock_extracted_data):
        """Fixture com estado que já tem dados extraídos."""
        return {
            "normalized_input": mock_normalized_input,
            "extracted_data": mock_extracted_data,
            "analyzed_data": None,
            "current_step": "analyzing",
            "processing_steps": ["extracted"],
            "errors": [],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_count": 0
        }
    
    @pytest.fixture
    def mock_state_without_extracted(self, mock_normalized_input):
        """Fixture com estado sem dados extraídos (intent='analyze')."""
        return {
            "normalized_input": mock_normalized_input,
            "extracted_data": None,
            "analyzed_data": None,
            "current_step": "analyzing",
            "processing_steps": [],
            "errors": [],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_countyd": 0
        }
    
    @patch('app.graph.analyzer_agent.analyze_sentiment_chain')
    def test_analyzer_agent_success_with_extracted(self, mock_analyze, mock_state_with_extracted):
        """Testa execução bem-sucedida do analyzer com dados extraídos."""
        # Mock da resposta do analyzer
        mock_analyzed = AnalyzedMeeting(
            sentiment_label="positive",
            sentiment_score=0.85,
            summary="Reunião positiva com cliente engajado e interessado nos produtos oferecidos pelo banco"
        )
        mock_analyze.return_value = mock_analyzed
        
        # Importar e executar o agente
        from app.graph.analyzer_agent import analyzer_node
        
        result = analyzer_node(mock_state_with_extracted)
        
        # Verificar resultado
        assert result["analyzed_data"] == mock_analyzed
        assert "analyzed" in result["processing_steps"]
        assert len(result["errors"]) == 0
        assert result["current_step"] == "analyzing"
    
    @patch('app.graph.analyzer_agent.analyze_sentiment_chain')
    def test_analyzer_agent_success_without_extracted(self, mock_analyze, mock_state_without_extracted):
        """Testa execução bem-sucedida do analyzer sem dados extraídos."""
        # Mock da resposta do analyzer
        mock_analyzed = AnalyzedMeeting(
            sentiment_label="positive",
            sentiment_score=0.85,
            summary="Reunião positiva com cliente engajado e interessado nos produtos oferecidos pelo banco"
        )
        mock_analyze.return_value = mock_analyzed
        
        # Importar e executar o agente
        from app.graph.analyzer_agent import analyzer_node
        
        result = analyzer_node(mock_state_without_extracted)
        
        # Verificar resultado
        assert result["analyzed_data"] == mock_analyzed
        assert "analyzed" in result["processing_steps"]
        assert len(result["errors"]) == 0
        assert result["current_step"] == "analyzing"
    
    @patch('app.graph.analyzer_agent.analyze_sentiment_chain')
    def test_analyzer_agent_error(self, mock_analyze, mock_state_with_extracted):
        """Testa tratamento de erro no analyzer."""
        # Mock de erro
        mock_analyze.side_effect = Exception("OpenAI API error")
        
        # Importar e executar o agente
        from app.graph.analyzer_agent import analyzer_node
        
        result = analyzer_node(mock_state_with_extracted)
        
        # Verificar tratamento de erro
        assert result["analyzed_data"] is None
        assert len(result["errors"]) > 0
        assert "OpenAI API error" in result["errors"][0]
        assert "analyzed" in result["processing_steps"]
    
    def test_analyzer_agent_missing_normalized_input(self):
        """Testa analyzer com normalized_input ausente."""
        # Estado sem normalized_input
        state = {
            "normalized_input": None,
            "extracted_data": None,
            "analyzed_data": None,
            "current_step": "analyzing",
            "processing_steps": [],
            "errors": [],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_count": 0
        }
        
        # Importar e executar o agente
        from app.graph.analyzer_agent import analyzer_node
        
        result = analyzer_node(state)
        
        # Verificar tratamento de erro
        assert result["analyzed_data"] is None
        assert len(result["errors"]) > 0
        assert "normalized_input is required" in result["errors"][0]
    
    @patch('app.graph.analyzer_agent.analyze_sentiment_chain')
    def test_analyzer_agent_validation_error(self, mock_analyze, mock_state_with_extracted):
        """Testa tratamento de erro de validação Pydantic."""
        # Mock de erro de validação
        from pydantic import ValidationError
        mock_analyze.side_effect = ValidationError.from_exception_data(
            "AnalyzedMeeting", 
            [{"type": "value_error", "loc": ("sentiment_label",), "msg": "Invalid sentiment label"}]
        )
        
        # Importar e executar o agente
        from app.graph.analyzer_agent import analyzer_node
        
        result = analyzer_node(mock_state_with_extracted)
        
        # Verificar tratamento de erro
        assert result["analyzed_data"] is None
        assert len(result["errors"]) > 0
        assert "validation" in result["errors"][0].lower()


class TestAgentIntegration:
    """Testes de integração entre agentes."""
    
    @pytest.fixture
    def mock_normalized_input(self):
        """Fixture com NormalizedInput de teste."""
        return NormalizedInput(
            transcript="Cliente: Bom dia, gostaria de abrir uma conta corrente. Banker: Olá, claro! Vou te ajudar com isso.",
            intent="both",
            meeting_id="MTG123",
            customer_id="CUST456",
            customer_name="João Silva"
        )
    
    @patch('app.graph.extractor_agent.extract_meeting_chain')
    @patch('app.graph.analyzer_agent.analyze_sentiment_chain')
    def test_extract_then_analyze_flow(
        self, 
        mock_analyze, 
        mock_extract, 
        mock_normalized_input
    ):
        """Testa fluxo completo: extractor → analyzer."""
        # Mock do extractor
        mock_extracted = ExtractedMeeting(
            title="Reunião de Abertura de Conta",
            participants=["João Silva", "Maria Santos"],
            meet_date=datetime(2025, 1, 15, 14, 30),
            meet_type="Primeira Reunião",
            summary="Cliente interessado em abrir conta corrente e cartão de crédito para uso pessoal e profissional"
        )
        mock_extract.return_value = mock_extracted
        
        # Mock do analyzer
        mock_analyzed = AnalyzedMeeting(
            sentiment_label="positive",
            sentiment_score=0.85,
            summary="Reunião positiva com cliente engajado e interessado nos produtos oferecidos pelo banco"
        )
        mock_analyze.return_value = mock_analyzed
        
        # Estado inicial
        state = {
            "normalized_input": mock_normalized_input,
            "extracted_data": None,
            "analyzed_data": None,
            "current_step": "extracting",
            "processing_steps": [],
            "errors": [],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_count": 0
        }
        
        # Executar extractor
        from app.graph.extractor_agent import extractor_node
        extractor_result = extractor_node(state)
        
        # Verificar resultado do extractor
        assert extractor_result["extracted_data"] == mock_extracted
        assert "extracted" in extractor_result["processing_steps"]
        
        # Executar analyzer com resultado do extractor
        from app.graph.analyzer_agent import analyzer_node
        analyzer_result = analyzer_node(extractor_result)
        
        # Verificar resultado do analyzer
        assert analyzer_result["analyzed_data"] == mock_analyzed
        assert "analyzed" in analyzer_result["processing_steps"]
        assert analyzer_result["extracted_data"] == mock_extracted  # Deve manter dados do extractor
    
    @patch('app.graph.analyzer_agent.analyze_sentiment_chain')
    def test_analyze_only_flow(self, mock_analyze, mock_normalized_input):
        """Testa fluxo apenas com analyzer (intent='analyze')."""
        # Mock do analyzer
        mock_analyzed = AnalyzedMeeting(
            sentiment_label="positive",
            sentiment_score=0.85,
            summary="Reunião positiva com cliente engajado e interessado nos produtos oferecidos pelo banco"
        )
        mock_analyze.return_value = mock_analyzed
        
        # Estado inicial (sem dados extraídos)
        state = {
            "normalized_input": mock_normalized_input,
            "extracted_data": None,
            "analyzed_data": None,
            "current_step": "analyzing",
            "processing_steps": [],
            "errors": [],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_count": 0
        }
        
        # Executar analyzer diretamente
        from app.graph.analyzer_agent import analyzer_node
        result = analyzer_node(state)
        
        # Verificar resultado
        assert result["analyzed_data"] == mock_analyzed
        assert "analyzed" in result["processing_steps"]
        assert result["extracted_data"] is None  # Não deve ter dados extraídos


class TestAgentErrorHandling:
    """Testes para tratamento de erros nos agentes."""
    
    @pytest.fixture
    def mock_normalized_input(self):
        """Fixture com NormalizedInput de teste."""
        return NormalizedInput(
            transcript="Cliente: Bom dia...",
            intent="extract"
        )
    
    def test_extractor_agent_retry_mechanism(self, mock_normalized_input):
        """Testa mecanismo de retry no extractor."""
        # Estado com retry_count > 0
        state = {
            "normalized_input": mock_normalized_input,
            "extracted_data": None,
            "analyzed_data": None,
            "current_step": "extracting",
            "processing_steps": [],
            "errors": [],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_count": 2
        }
        
        # Mock de erro que deve ser tratado
        with patch('app.graph.extractor_agent.extract_meeting_chain') as mock_extract:
            mock_extract.side_effect = Exception("Temporary error")
            
            from app.graph.extractor_agent import extractor_node
            result = extractor_node(state)
            
            # Verificar que erro foi tratado
            assert result["extracted_data"] is None
            assert len(result["errors"]) > 0
            assert result["retry_count"] >= 2  # Deve incrementar retry_count
    
    def test_analyzer_agent_retry_mechanism(self, mock_normalized_input):
        """Testa mecanismo de retry no analyzer."""
        # Estado com retry_count > 0
        state = {
            "normalized_input": mock_normalized_input,
            "extracted_data": None,
            "analyzed_data": None,
            "current_step": "analyzing",
            "processing_steps": [],
            "errors": [],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_count": 2
        }
        
        # Mock de erro que deve ser tratado
        with patch('app.graph.analyzer_agent.analyze_sentiment_chain') as mock_analyze:
            mock_analyze.side_effect = Exception("Temporary error")
            
            from app.graph.analyzer_agent import analyzer_node
            result = analyzer_node(state)
            
            # Verificar que erro foi tratado
            assert result["analyzed_data"] is None
            assert len(result["errors"]) > 0
            assert result["retry_count"] >= 2  # Deve incrementar retry_count
    
    def test_agent_preserves_state_on_error(self, mock_normalized_input):
        """Testa que agentes preservam estado quando há erro."""
        # Estado com dados já processados
        state = {
            "normalized_input": mock_normalized_input,
            "extracted_data": {"title": "Teste"},  # Mock
            "analyzed_data": None,
            "current_step": "analyzing",
            "processing_steps": ["extracted"],
            "errors": [],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_count": 0
        }
        
        # Mock de erro
        with patch('app.graph.analyzer_agent.analyze_sentiment_chain') as mock_analyze:
            mock_analyze.side_effect = Exception("Analyzer error")
            
            from app.graph.analyzer_agent import analyzer_node
            result = analyzer_node(state)
            
            # Verificar que estado foi preservado
            assert result["extracted_data"] == {"title": "Teste"}  # Deve manter
            assert "extracted" in result["processing_steps"]  # Deve manter
            assert result["analyzed_data"] is None  # Não deve ter sido processado
            assert len(result["errors"]) > 0  # Deve ter erro

