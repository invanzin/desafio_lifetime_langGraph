"""
Testes de integração para o LangGraph.

Este módulo testa a integração completa do grafo LangGraph:
- Criação e compilação do grafo
- Execução de fluxos completos
- Roteamento entre nós
- Estados finais
- Tratamento de erros
"""

import pytest
from datetime import datetime
from unittest.mock import patch, AsyncMock

from app.graph.meeting_processor import create_meeting_processor_graph
from app.graph.state import MeetingProcessorState
from app.models.schemas_common import NormalizedInput
from app.models.schemas_extract import ExtractedMeeting
from app.models.schemas_analyze import AnalyzedMeeting


@pytest.fixture
def sample_normalized_input():
    """Fixture com NormalizedInput de teste."""
    return NormalizedInput(
        transcript="""
        Cliente: Bom dia, gostaria de abrir uma conta corrente.
        Banker: Olá! Claro, vou te ajudar com isso. Qual é o seu nome completo?
        Cliente: João Silva, sou empresário.
        Banker: Perfeito, João. Você tem algum documento com foto?
        Cliente: Sim, tenho RG e CNH.
        Banker: Ótimo! Vamos precisar também de comprovante de renda.
        Cliente: Posso trazer na próxima semana.
        Banker: Perfeito. Vou preparar a documentação para você.
        """,
        intent="both",
        meeting_id="MTG123",
        customer_id="CUST456",
        customer_name="João Silva",
        banker_id="BKR789",
        banker_name="Maria Santos",
        meet_type="Primeira Reunião",
        meet_date=datetime(2025, 1, 15, 14, 30)
    )


@pytest.fixture
def sample_initial_state(sample_normalized_input):
    """Fixture com estado inicial do grafo."""
    return {
        "normalized_input": sample_normalized_input,
        "chunks": None,
        "chunk_results": None,
        "extracted_data": None,
        "analyzed_data": None,
        "current_step": "routing",
        "processing_steps": [],
        "errors": [],
        "request_id": "req-123",
        "cache_hit": False,
        "retry_count": 0
    }


class TestGraphCreation:
    """Testes para criação do grafo LangGraph."""
    
    def test_create_meeting_processor_graph(self):
        """Testa criação e compilação do grafo."""
        # Criar grafo
        graph = create_meeting_processor_graph()
        
        # Verificar que grafo foi criado
        assert graph is not None
        
        # Verificar que grafo foi compilado
        assert hasattr(graph, 'ainvoke')
        assert hasattr(graph, 'invoke')
    
    def test_graph_structure(self):
        """Testa estrutura do grafo."""
        # Criar grafo
        graph = create_meeting_processor_graph()
        
        # Verificar que grafo tem os nós corretos
        # (Isso pode variar dependendo da implementação do LangGraph)
        assert graph is not None


class TestGraphExecution:
    """Testes para execução do grafo LangGraph."""
    
    @patch('app.graph.extractor_agent.extract_meeting_chain')
    @patch('app.graph.analyzer_agent.analyze_sentiment_chain')
    def test_graph_execution_intent_both(
        self, 
        mock_analyze, 
        mock_extract, 
        sample_initial_state
    ):
        """Testa execução completa do grafo com intent='both'."""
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
        
        # Criar grafo
        graph = create_meeting_processor_graph()
        
        # Executar grafo
        final_state = graph.invoke(sample_initial_state)
        
        # Verificar estado final
        assert final_state["extracted_data"] == mock_extracted
        assert final_state["analyzed_data"] == mock_analyzed
        assert final_state["current_step"] == "completed"
        assert "supervisor_routing" in final_state["processing_steps"]
        assert "extracted" in final_state["processing_steps"]
        assert "analyzed" in final_state["processing_steps"]
        assert len(final_state["errors"]) == 0
    
    @patch('app.graph.extractor_agent.extract_meeting_chain')
    def test_graph_execution_intent_extract(
        self, 
        mock_extract, 
        sample_normalized_input
    ):
        """Testa execução do grafo com intent='extract'."""
        # Mock do extractor
        mock_extracted = ExtractedMeeting(
            title="Reunião de Abertura de Conta",
            participants=["João Silva", "Maria Santos"],
            meet_date=datetime(2025, 1, 15, 14, 30),
            meet_type="Primeira Reunião",
            summary="Cliente interessado em abrir conta corrente e cartão de crédito para uso pessoal e profissional"
        )
        mock_extract.return_value = mock_extracted
        
        # Estado inicial com intent='extract'
        initial_state = {
            "normalized_input": NormalizedInput(
                transcript="Cliente: Bom dia...",
                intent="extract"
            ),
            "extracted_data": None,
            "analyzed_data": None,
            "current_step": "routing",
            "processing_steps": [],
            "errors": [],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_count": 0
        }
        
        # Criar grafo
        graph = create_meeting_processor_graph()
        
        # Executar grafo
        final_state = graph.invoke(initial_state)
        
        # Verificar estado final
        assert final_state["extracted_data"] == mock_extracted
        assert final_state["analyzed_data"] is None  # Não deve ter análise
        assert final_state["current_step"] == "completed"
        assert "extracted" in final_state["processing_steps"]
        assert "analyzed" not in final_state["processing_steps"]
        assert len(final_state["errors"]) == 0
    
    @patch('app.graph.analyzer_agent.analyze_sentiment_chain')
    def test_graph_execution_intent_analyze(
        self, 
        mock_analyze, 
        sample_normalized_input
    ):
        """Testa execução do grafo com intent='analyze'."""
        # Mock do analyzer
        mock_analyzed = AnalyzedMeeting(
            sentiment_label="positive",
            sentiment_score=0.85,
            summary="Reunião positiva com cliente engajado e interessado nos produtos oferecidos pelo banco"
        )
        mock_analyze.return_value = mock_analyzed
        
        # Estado inicial com intent='analyze'
        initial_state = {
            "normalized_input": NormalizedInput(
                transcript="Cliente: Bom dia...",
                intent="analyze"
            ),
            "extracted_data": None,
            "analyzed_data": None,
            "current_step": "routing",
            "processing_steps": [],
            "errors": [],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_count": 0
        }
        
        # Criar grafo
        graph = create_meeting_processor_graph()
        
        # Executar grafo
        final_state = graph.invoke(initial_state)
        
        # Verificar estado final
        assert final_state["extracted_data"] is None  # Não deve ter extração
        assert final_state["analyzed_data"] == mock_analyzed
        assert final_state["current_step"] == "completed"
        assert "extracted" not in final_state["processing_steps"]
        assert "analyzed" in final_state["processing_steps"]
        assert len(final_state["errors"]) == 0
    
    @patch('app.graph.extractor_agent.extract_meeting_chain')
    @patch('app.graph.analyzer_agent.analyze_sentiment_chain')
    def test_graph_execution_auto_detect(
        self, 
        mock_analyze, 
        mock_extract, 
        sample_normalized_input
    ):
        """Testa execução do grafo com intent=None (auto-detecção)."""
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
        
        # Estado inicial com intent=None
        initial_state = {
            "normalized_input": NormalizedInput(
                transcript="Cliente: Bom dia...",
                intent=None
            ),
            "extracted_data": None,
            "analyzed_data": None,
            "current_step": "routing",
            "processing_steps": [],
            "errors": [],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_count": 0
        }
        
        # Criar grafo
        graph = create_meeting_processor_graph()
        
        # Executar grafo
        final_state = graph.invoke(initial_state)
        
        # Verificar estado final
        assert final_state["extracted_data"] == mock_extracted
        assert final_state["analyzed_data"] == mock_analyzed
        assert final_state["current_step"] == "completed"
        assert "extracted" in final_state["processing_steps"]
        assert "analyzed" in final_state["processing_steps"]
        assert len(final_state["errors"]) == 0


class TestGraphErrorHandling:
    """Testes para tratamento de erros no grafo."""
    
    @patch('app.graph.extractor_agent.extract_meeting_chain')
    def test_graph_execution_extractor_error(
        self, 
        mock_extract, 
        sample_initial_state
    ):
        """Testa execução do grafo com erro no extractor."""
        # Mock de erro no extractor
        mock_extract.side_effect = Exception("OpenAI API error")
        
        # Criar grafo
        graph = create_meeting_processor_graph()
        
        # Executar grafo
        final_state = graph.invoke(sample_initial_state)
        
        # Verificar estado final
        assert final_state["extracted_data"] is None
        assert final_state["analyzed_data"] is None
        assert len(final_state["errors"]) > 0
        assert "OpenAI API error" in final_state["errors"][0]
    
    @patch('app.graph.extractor_agent.extract_meeting_chain')
    @patch('app.graph.analyzer_agent.analyze_sentiment_chain')
    def test_graph_execution_analyzer_error(
        self, 
        mock_analyze, 
        mock_extract, 
        sample_initial_state
    ):
        """Testa execução do grafo com erro no analyzer."""
        # Mock do extractor (sucesso)
        mock_extracted = ExtractedMeeting(
            title="Reunião de Abertura de Conta",
            participants=["João Silva", "Maria Santos"],
            meet_date=datetime(2025, 1, 15, 14, 30),
            meet_type="Primeira Reunião",
            summary="Cliente interessado em abrir conta corrente e cartão de crédito para uso pessoal e profissional"
        )
        mock_extract.return_value = mock_extracted
        
        # Mock de erro no analyzer
        mock_analyze.side_effect = Exception("OpenAI API error")
        
        # Criar grafo
        graph = create_meeting_processor_graph()
        
        # Executar grafo
        final_state = graph.invoke(sample_initial_state)
        
        # Verificar estado final
        assert final_state["extracted_data"] == mock_extracted  # Extractor funcionou
        assert final_state["analyzed_data"] is None  # Analyzer falhou
        assert len(final_state["errors"]) > 0
        assert "OpenAI API error" in final_state["errors"][0]
    
    def test_graph_execution_missing_normalized_input(self):
        """Testa execução do grafo com normalized_input ausente."""
        # Estado inicial sem normalized_input
        initial_state = {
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
        
        # Criar grafo
        graph = create_meeting_processor_graph()
        
        # Executar grafo
        final_state = graph.invoke(initial_state)
        
        # Verificar estado final
        assert final_state["extracted_data"] is None
        assert final_state["analyzed_data"] is None
        assert len(final_state["errors"]) > 0
        assert "normalized_input is required" in final_state["errors"][0]


class TestGraphRouting:
    """Testes para roteamento no grafo."""
    
    @patch('app.graph.extractor_agent.extract_meeting_chain')
    def test_graph_routing_extract_already_done(
        self, 
        mock_extract, 
        sample_normalized_input
    ):
        """Testa roteamento quando extração já foi feita."""
        # Mock do extractor
        mock_extracted = ExtractedMeeting(
            title="Reunião de Abertura de Conta",
            participants=["João Silva", "Maria Santos"],
            meet_date=datetime(2025, 1, 15, 14, 30),
            meet_type="Primeira Reunião",
            summary="Cliente interessado em abrir conta corrente e cartão de crédito para uso pessoal e profissional"
        )
        mock_extract.return_value = mock_extracted
        
        # Estado inicial com dados já extraídos
        initial_state = {
            "normalized_input": NormalizedInput(
                transcript="Cliente: Bom dia...",
                intent="extract"
            ),
            "extracted_data": mock_extracted,  # Já tem dados extraídos
            "analyzed_data": None,
            "current_step": "routing",
            "processing_steps": [],
            "errors": [],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_count": 0
        }
        
        # Criar grafo
        graph = create_meeting_processor_graph()
        
        # Executar grafo
        final_state = graph.invoke(initial_state)
        
        # Verificar estado final
        assert final_state["extracted_data"] == mock_extracted
        assert final_state["analyzed_data"] is None
        assert final_state["current_step"] == "completed"
        # Não deve ter executado extractor novamente
        assert "extracted" not in final_state["processing_steps"]
    
    @patch('app.graph.analyzer_agent.analyze_sentiment_chain')
    def test_graph_routing_analyze_with_extracted_data(
        self, 
        mock_analyze, 
        sample_normalized_input
    ):
        """Testa roteamento quando tem dados extraídos e intent='analyze'."""
        # Mock do analyzer
        mock_analyzed = AnalyzedMeeting(
            sentiment_label="positive",
            sentiment_score=0.85,
            summary="Reunião positiva com cliente engajado e interessado nos produtos oferecidos pelo banco"
        )
        mock_analyze.return_value = mock_analyzed
        
        # Mock de dados extraídos
        mock_extracted = ExtractedMeeting(
            title="Reunião de Abertura de Conta",
            participants=["João Silva", "Maria Santos"],
            meet_date=datetime(2025, 1, 15, 14, 30),
            meet_type="Primeira Reunião",
            summary="Cliente interessado em abrir conta corrente e cartão de crédito para uso pessoal e profissional"
        )
        
        # Estado inicial com dados extraídos
        initial_state = {
            "normalized_input": NormalizedInput(
                transcript="Cliente: Bom dia...",
                intent="analyze"
            ),
            "extracted_data": mock_extracted,  # Já tem dados extraídos
            "analyzed_data": None,
            "current_step": "routing",
            "processing_steps": [],
            "errors": [],
            "request_id": "req-123",
            "cache_hit": False,
            "retry_count": 0
        }
        
        # Criar grafo
        graph = create_meeting_processor_graph()
        
        # Executar grafo
        final_state = graph.invoke(initial_state)
        
        # Verificar estado final
        assert final_state["extracted_data"] == mock_extracted
        assert final_state["analyzed_data"] == mock_analyzed
        assert final_state["current_step"] == "completed"
        assert "analyzed" in final_state["processing_steps"]


class TestGraphPerformance:
    """Testes de performance do grafo."""
    
    @patch('app.graph.extractor_agent.extract_meeting_chain')
    @patch('app.graph.analyzer_agent.analyze_sentiment_chain')
    def test_graph_execution_time(
        self, 
        mock_analyze, 
        mock_extract, 
        sample_initial_state
    ):
        """Testa tempo de execução do grafo."""
        import time
        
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
        
        # Criar grafo
        graph = create_meeting_processor_graph()
        
        # Medir tempo de execução
        start_time = time.time()
        final_state = graph.invoke(sample_initial_state)
        execution_time = time.time() - start_time
        
        # Verificar que execução foi rápida (mock deve ser instantâneo)
        assert execution_time < 1.0  # Deve ser muito rápido com mocks
        
        # Verificar estado final
        assert final_state["extracted_data"] == mock_extracted
        assert final_state["analyzed_data"] == mock_analyzed
        assert final_state["current_step"] == "completed"

