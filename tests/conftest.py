"""
Fixtures compartilhadas para todos os testes.

Este módulo contém fixtures reutilizáveis para testes:
- Dados de exemplo (transcrições, metadados, etc.)
- Mocks comuns
- Configurações de teste
- Utilitários de teste
"""

import pytest
from datetime import datetime
from unittest.mock import Mock, AsyncMock

from app.models.schemas_common import NormalizedInput, Metadata, RawMeeting
from app.models.schemas_extract import ExtractedMeeting
from app.models.schemas_analyze import AnalyzedMeeting


# ============================================================================
# FIXTURES DE DADOS
# ============================================================================

@pytest.fixture
def sample_transcript():
    """Transcrição de exemplo para testes."""
    return """
    Cliente: Bom dia, gostaria de abrir uma conta corrente.
    Banker: Olá! Claro, vou te ajudar com isso. Qual é o seu nome completo?
    Cliente: João Silva, sou empresário.
    Banker: Perfeito, João. Você tem algum documento com foto?
    Cliente: Sim, tenho RG e CNH.
    Banker: Ótimo! Vamos precisar também de comprovante de renda.
    Cliente: Posso trazer na próxima semana.
    Banker: Perfeito. Vou preparar a documentação para você.
    Cliente: E sobre o cartão de crédito?
    Banker: Sim, podemos incluir um cartão básico. Qual o seu faturamento mensal?
    Cliente: Em torno de R$ 50.000,00.
    Banker: Excelente! Com esse faturamento, podemos oferecer um cartão com limite de R$ 15.000,00.
    Cliente: Perfeito! Quando posso começar a usar?
    Banker: Assim que aprovarmos a documentação, em cerca de 5 dias úteis.
    Cliente: Ótimo, muito obrigado!
    Banker: De nada! Qualquer dúvida, é só entrar em contato.
    """


@pytest.fixture
def sample_metadata():
    """Metadados de exemplo para testes."""
    return Metadata(
        meeting_id="MTG123",
        customer_id="CUST456",
        customer_name="João Silva",
        banker_id="BKR789",
        banker_name="Maria Santos",
        meet_type="Primeira Reunião",
        meet_date=datetime(2025, 1, 15, 14, 30)
    )


@pytest.fixture
def sample_raw_meeting():
    """RawMeeting de exemplo para testes."""
    return RawMeeting(
        meet_id="MTG123",
        customer_id="CUST456",
        customer_name="João Silva",
        customer_email="joao@email.com",
        banker_id="BKR789",
        banker_name="Maria Santos",
        meet_date=datetime(2025, 1, 15, 14, 30),
        meet_type="Primeira Reunião",
        meet_transcription="Cliente: Bom dia, gostaria de abrir uma conta corrente."
    )


@pytest.fixture
def sample_normalized_input(sample_transcript):
    """NormalizedInput de exemplo para testes."""
    return NormalizedInput(
        transcript=sample_transcript,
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
def sample_extracted_meeting():
    """ExtractedMeeting de exemplo para testes."""
    return ExtractedMeeting(
        title="Reunião de Abertura de Conta",
        participants=["João Silva", "Maria Santos"],
        customer_id="CUST456",
        customer_name="João Silva",
        banker_id="BKR789",
        banker_name="Maria Santos",
        meet_date=datetime(2025, 1, 15, 14, 30),
        duration_minutes=45,
        meet_type="Primeira Reunião",
        summary="Cliente interessado em abrir conta corrente e cartão de crédito para uso pessoal e profissional. Reunião produtiva com discussão sobre produtos bancários adequados ao perfil do cliente.",
        key_points=[
            "Abertura de conta corrente",
            "Cartão de crédito com limite de R$ 15.000,00",
            "Documentação necessária: RG, CNH e comprovante de renda",
            "Faturamento mensal de R$ 50.000,00"
        ],
        action_items=[
            "Cliente deve trazer comprovante de renda na próxima semana",
            "Preparar documentação para abertura de conta",
            "Processar solicitação de cartão de crédito",
            "Agendar retorno para entrega dos documentos"
        ]
    )


@pytest.fixture
def sample_analyzed_meeting():
    """AnalyzedMeeting de exemplo para testes."""
    return AnalyzedMeeting(
        sentiment_label="positive",
        sentiment_score=0.85,
        summary="Reunião muito positiva com cliente engajado e interessado nos produtos oferecidos. Cliente demonstrou satisfação com as opções apresentadas e está disposto a fornecer toda a documentação necessária.",
        key_points=[
            "Cliente satisfeito com os produtos oferecidos",
            "Demonstrou interesse genuíno em abrir conta",
            "Perfil adequado para produtos bancários premium",
            "Comunicação clara e objetiva"
        ],
        action_items=[
            "Fazer follow-up para entrega da documentação",
            "Preparar proposta formal de produtos",
            "Agendar próxima reunião para assinatura",
            "Enviar informações sobre benefícios do cartão"
        ],
        risks=[
            "Cliente ainda não possui comprovante de renda",
            "Possível demora na entrega da documentação"
        ]
    )


# ============================================================================
# FIXTURES DE ESTADO
# ============================================================================

@pytest.fixture
def sample_initial_state(sample_normalized_input):
    """Estado inicial do LangGraph para testes."""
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


@pytest.fixture
def sample_state_with_extracted(sample_normalized_input, sample_extracted_meeting):
    """Estado com dados extraídos para testes."""
    return {
        "normalized_input": sample_normalized_input,
        "chunks": None,
        "chunk_results": None,
        "extracted_data": sample_extracted_meeting,
        "analyzed_data": None,
        "current_step": "analyzing",
        "processing_steps": ["supervisor_routing", "extracted"],
        "errors": [],
        "request_id": "req-123",
        "cache_hit": False,
        "retry_count": 0
    }


@pytest.fixture
def sample_state_with_analyzed(sample_normalized_input, sample_analyzed_meeting):
    """Estado com dados analisados para testes."""
    return {
        "normalized_input": sample_normalized_input,
        "chunks": None,
        "chunk_results": None,
        "extracted_data": None,
        "analyzed_data": sample_analyzed_meeting,
        "current_step": "completed",
        "processing_steps": ["supervisor_routing", "analyzed"],
        "errors": [],
        "request_id": "req-123",
        "cache_hit": False,
        "retry_count": 0
    }


@pytest.fixture
def sample_state_complete(sample_normalized_input, sample_extracted_meeting, sample_analyzed_meeting):
    """Estado completo (extract + analyze) para testes."""
    return {
        "normalized_input": sample_normalized_input,
        "chunks": None,
        "chunk_results": None,
        "extracted_data": sample_extracted_meeting,
        "analyzed_data": sample_analyzed_meeting,
        "current_step": "completed",
        "processing_steps": ["supervisor_routing", "extracted", "analyzed"],
        "errors": [],
        "request_id": "req-123",
        "cache_hit": False,
        "retry_count": 0
    }


@pytest.fixture
def sample_state_with_errors(sample_normalized_input):
    """Estado com erros para testes."""
    return {
        "normalized_input": sample_normalized_input,
        "chunks": None,
        "chunk_results": None,
        "extracted_data": None,
        "analyzed_data": None,
        "current_step": "error",
        "processing_steps": ["supervisor_routing"],
        "errors": ["OpenAI API error", "Processing failed"],
        "request_id": "req-123",
        "cache_hit": False,
        "retry_count": 2
    }


# ============================================================================
# FIXTURES DE MOCKS
# ============================================================================

@pytest.fixture
def mock_openai_client():
    """Mock do cliente OpenAI."""
    mock_client = Mock()
    mock_client.chat.completions.create = AsyncMock()
    return mock_client


@pytest.fixture
def mock_extractor_chain():
    """Mock da chain do extractor."""
    mock_chain = Mock()
    mock_chain.ainvoke = AsyncMock()
    return mock_chain


@pytest.fixture
def mock_analyzer_chain():
    """Mock da chain do analyzer."""
    mock_chain = Mock()
    mock_chain.ainvoke = AsyncMock()
    return mock_chain


@pytest.fixture
def mock_cache_manager():
    """Mock do gerenciador de cache."""
    mock_cache = Mock()
    mock_cache.get_from_cache = AsyncMock()
    mock_cache.save_to_cache = AsyncMock()
    mock_cache.clear_cache = AsyncMock()
    return mock_cache


# ============================================================================
# FIXTURES DE CONFIGURAÇÃO
# ============================================================================

@pytest.fixture
def test_config():
    """Configurações para testes."""
    return {
        "OPENAI_API_KEY": "test-key",
        "OPENAI_MODEL": "gpt-4o",
        "CACHE_TTL_HOURS": "24",
        "ENABLE_CACHE": "true",
        "ENABLE_METRICS": "true",
        "LOG_LEVEL": "INFO"
    }


@pytest.fixture(autouse=True)
def setup_test_env(test_config):
    """Configura ambiente de teste."""
    import os
    
    # Salvar configurações originais
    original_env = {}
    for key, value in test_config.items():
        original_env[key] = os.environ.get(key)
        os.environ[key] = value
    
    yield
    
    # Restaurar configurações originais
    for key, original_value in original_env.items():
        if original_value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = original_value


# ============================================================================
# UTILITÁRIOS DE TESTE
# ============================================================================

@pytest.fixture
def assert_valid_response():
    """Utilitário para validar respostas da API."""
    def _assert_valid_response(response_data):
        # Verificar estrutura básica
        assert "success" in response_data
        assert "metadata" in response_data
        
        # Verificar metadados
        metadata = response_data["metadata"]
        assert "request_id" in metadata
        assert "timestamp" in metadata
        
        # Se sucesso, verificar dados
        if response_data["success"]:
            assert "data" in response_data
        else:
            assert "error" in response_data
    
    return _assert_valid_response


@pytest.fixture
def assert_valid_state():
    """Utilitário para validar estados do LangGraph."""
    def _assert_valid_state(state):
        # Verificar campos obrigatórios
        assert "normalized_input" in state
        assert "current_step" in state
        assert "processing_steps" in state
        assert "errors" in state
        assert "request_id" in state
        assert "cache_hit" in state
        assert "retry_count" in state
        
        # Verificar tipos
        assert isinstance(state["processing_steps"], list)
        assert isinstance(state["errors"], list)
        assert isinstance(state["cache_hit"], bool)
        assert isinstance(state["retry_count"], int)
        
        # Verificar current_step válido
        valid_steps = ["routing", "extracting", "analyzing", "completed", "error"]
        assert state["current_step"] in valid_steps
    
    return _assert_valid_state


# ============================================================================
# FIXTURES DE DADOS ESPECÍFICOS
# ============================================================================

@pytest.fixture
def short_transcript():
    """Transcrição curta para testes."""
    return "Cliente: Bom dia, gostaria de abrir uma conta. Banker: Claro, vou te ajudar."


@pytest.fixture
def long_transcript():
    """Transcrição longa para testes de chunking."""
    return "Cliente: Bom dia. " * 10000  # ~50k caracteres


@pytest.fixture
def negative_transcript():
    """Transcrição com sentimento negativo para testes."""
    return """
    Cliente: Estou muito insatisfeito com o atendimento.
    Banker: Entendo sua frustração.
    Cliente: O processo está muito demorado e confuso.
    Banker: Vou verificar o que está acontecendo.
    Cliente: Já faz uma semana que estou tentando resolver isso.
    Banker: Peço desculpas pela demora.
    Cliente: Isso é inaceitável!
    Banker: Vou escalar para o gerente.
    """


@pytest.fixture
def neutral_transcript():
    """Transcrição com sentimento neutro para testes."""
    return """
    Cliente: Preciso de informações sobre a conta.
    Banker: Claro, posso te ajudar com isso.
    Cliente: Qual é o saldo atual?
    Banker: O saldo é de R$ 1.500,00.
    Cliente: E os extratos dos últimos meses?
    Banker: Posso imprimir para você.
    Cliente: Obrigado.
    Banker: De nada, mais alguma coisa?
    Cliente: Não, é só isso mesmo.
    """

