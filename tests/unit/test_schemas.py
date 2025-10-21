"""
Testes unitários para schemas Pydantic.

Este módulo testa todas as classes de schema do sistema:
- MeetingRequest (validação de entrada)
- NormalizedInput (normalização)
- ExtractedMeeting (dados extraídos)
- AnalyzedMeeting (análise de sentimento)
- Metadata, RawMeeting (schemas auxiliares)
"""

import pytest
from datetime import datetime
from pydantic import ValidationError

from app.models.schemas_common import (
    MeetingRequest, 
    NormalizedInput, 
    Metadata, 
    RawMeeting
)
from app.models.schemas_extract import ExtractedMeeting
from app.models.schemas_analyze import AnalyzedMeeting


class TestMetadata:
    """Testes para o schema Metadata."""
    
    def test_metadata_empty(self):
        """Testa criação de Metadata vazio."""
        metadata = Metadata()
        assert metadata.meeting_id is None
        assert metadata.customer_id is None
        assert metadata.customer_name is None
        assert metadata.banker_id is None
        assert metadata.banker_name is None
        assert metadata.meet_type is None
        assert metadata.meet_date is None
    
    def test_metadata_partial(self):
        """Testa criação de Metadata com campos parciais."""
        metadata = Metadata(
            meeting_id="MTG123",
            customer_id="CUST456",
            customer_name="João Silva"
        )
        assert metadata.meeting_id == "MTG123"
        assert metadata.customer_id == "CUST456"
        assert metadata.customer_name == "João Silva"
        assert metadata.banker_id is None
    
    def test_metadata_full(self):
        """Testa criação de Metadata com todos os campos."""
        meet_date = datetime(2025, 1, 15, 14, 30)
        metadata = Metadata(
            meeting_id="MTG123",
            customer_id="CUST456",
            customer_name="João Silva",
            banker_id="BKR789",
            banker_name="Maria Santos",
            meet_type="Primeira Reunião",
            meet_date=meet_date
        )
        assert metadata.meet_date == meet_date
        assert metadata.meet_type == "Primeira Reunião"


class TestRawMeeting:
    """Testes para o schema RawMeeting."""
    
    def test_raw_meeting_valid(self):
        """Testa criação de RawMeeting válido."""
        meet_date = datetime(2025, 1, 15, 14, 30)
        raw_meeting = RawMeeting(
            meet_id="MTG123",
            customer_id="CUST456",
            customer_name="João Silva",
            banker_id="BKR789",
            banker_name="Maria Santos",
            meet_date=meet_date,
            meet_type="Primeira Reunião",
            meet_transcription="Cliente: Bom dia..."
        )
        assert raw_meeting.meet_id == "MTG123"
        assert raw_meeting.meet_transcription == "Cliente: Bom dia..."
    
    def test_raw_meeting_with_email(self):
        """Testa RawMeeting com email opcional."""
        meet_date = datetime(2025, 1, 15, 14, 30)
        raw_meeting = RawMeeting(
            meet_id="MTG123",
            customer_id="CUST456",
            customer_name="João Silva",
            customer_email="joao@email.com",
            banker_id="BKR789",
            banker_name="Maria Santos",
            meet_date=meet_date,
            meet_type="Primeira Reunião",
            meet_transcription="Cliente: Bom dia..."
        )
        assert raw_meeting.customer_email == "joao@email.com"


class TestMeetingRequest:
    """Testes para o schema MeetingRequest."""
    
    def test_meeting_request_transcript_only(self):
        """Testa MeetingRequest com apenas transcript."""
        request = MeetingRequest(transcript="Cliente: Bom dia...")
        assert request.transcript == "Cliente: Bom dia..."
        assert request.metadata is None
        assert request.raw_meeting is None
    
    def test_meeting_request_with_metadata(self):
        """Testa MeetingRequest com transcript + metadata."""
        metadata = Metadata(meeting_id="MTG123")
        request = MeetingRequest(
            transcript="Cliente: Bom dia...",
            metadata=metadata
        )
        assert request.transcript == "Cliente: Bom dia..."
        assert request.metadata.meeting_id == "MTG123"
        assert request.raw_meeting is None
    
    def test_meeting_request_raw_meeting(self):
        """Testa MeetingRequest com raw_meeting."""
        meet_date = datetime(2025, 1, 15, 14, 30)
        raw_meeting = RawMeeting(
            meet_id="MTG123",
            customer_id="CUST456",
            customer_name="João Silva",
            banker_id="BKR789",
            banker_name="Maria Santos",
            meet_date=meet_date,
            meet_type="Primeira Reunião",
            meet_transcription="Cliente: Bom dia..."
        )
        request = MeetingRequest(raw_meeting=raw_meeting)
        assert request.transcript is None
        assert request.metadata is None
        assert request.raw_meeting.meet_id == "MTG123"
    
    def test_meeting_request_both_formats_error(self):
        """Testa erro ao fornecer ambos os formatos."""
        metadata = Metadata(meeting_id="MTG123")
        meet_date = datetime(2025, 1, 15, 14, 30)
        raw_meeting = RawMeeting(
            meet_id="MTG123",
            customer_id="CUST456",
            customer_name="João Silva",
            banker_id="BKR789",
            banker_name="Maria Santos",
            meet_date=meet_date,
            meet_type="Primeira Reunião",
            meet_transcription="Cliente: Bom dia..."
        )
        
        with pytest.raises(ValidationError) as exc_info:
            MeetingRequest(
                transcript="Cliente: Bom dia...",
                metadata=metadata,
                raw_meeting=raw_meeting
            )
        
        assert "Forneça 'transcript' OU 'raw_meeting'" in str(exc_info.value)
    
    def test_meeting_request_no_format_error(self):
        """Testa erro ao não fornecer nenhum formato."""
        with pytest.raises(ValidationError) as exc_info:
            MeetingRequest()
        
        assert "Forneça 'transcript' OU 'raw_meeting'" in str(exc_info.value)
    
    def test_meeting_request_to_normalized_transcript(self):
        """Testa conversão transcript + metadata para NormalizedInput."""
        metadata = Metadata(
            meeting_id="MTG123",
            customer_id="CUST456",
            customer_name="João Silva"
        )
        request = MeetingRequest(
            transcript="Cliente: Bom dia...",
            metadata=metadata
        )
        
        normalized = request.to_normalized()
        assert isinstance(normalized, NormalizedInput)
        assert normalized.transcript == "Cliente: Bom dia..."
        assert normalized.meeting_id == "MTG123"
        assert normalized.customer_id == "CUST456"
    
    def test_meeting_request_to_normalized_raw_meeting(self):
        """Testa conversão raw_meeting para NormalizedInput."""
        meet_date = datetime(2025, 1, 15, 14, 30)
        raw_meeting = RawMeeting(
            meet_id="MTG123",
            customer_id="CUST456",
            customer_name="João Silva",
            banker_id="BKR789",
            banker_name="Maria Santos",
            meet_date=meet_date,
            meet_type="Primeira Reunião",
            meet_transcription="Cliente: Bom dia..."
        )
        request = MeetingRequest(raw_meeting=raw_meeting)
        
        normalized = request.to_normalized()
        assert isinstance(normalized, NormalizedInput)
        assert normalized.transcript == "Cliente: Bom dia..."
        assert normalized.meeting_id == "MTG123"
        assert normalized.customer_id == "CUST456"
        assert normalized.meet_date == meet_date


class TestNormalizedInput:
    """Testes para o schema NormalizedInput."""
    
    def test_normalized_input_minimal(self):
        """Testa NormalizedInput com apenas transcript."""
        normalized = NormalizedInput(transcript="Cliente: Bom dia...")
        assert normalized.transcript == "Cliente: Bom dia..."
        assert normalized.intent is None
        assert normalized.meeting_id is None
    
    def test_normalized_input_with_intent(self):
        """Testa NormalizedInput com intent."""
        normalized = NormalizedInput(
            transcript="Cliente: Bom dia...",
            intent="extract"
        )
        assert normalized.intent == "extract"
        
        normalized = NormalizedInput(
            transcript="Cliente: Bom dia...",
            intent="analyze"
        )
        assert normalized.intent == "analyze"
        
        normalized = NormalizedInput(
            transcript="Cliente: Bom dia...",
            intent="both"
        )
        assert normalized.intent == "both"
    
    def test_normalized_input_invalid_intent(self):
        """Testa NormalizedInput com intent inválido."""
        with pytest.raises(ValidationError) as exc_info:
            NormalizedInput(
                transcript="Cliente: Bom dia...",
                intent="invalid"
            )
        
        assert "Input should be" in str(exc_info.value)
    
    def test_normalized_input_idempotency_key(self):
        """Testa geração de idempotency_key."""
        meet_date = datetime(2025, 1, 15, 14, 30)
        normalized = NormalizedInput(
            transcript="Cliente: Bom dia...",
            meeting_id="MTG123",
            customer_id="CUST456",
            meet_date=meet_date
        )
        
        key = normalized.compute_idempotency_key()
        assert key is not None
        assert len(key) == 64  # SHA-256 hex string
        assert isinstance(key, str)
    
    def test_normalized_input_idempotency_key_incomplete(self):
        """Testa idempotency_key com dados incompletos."""
        normalized = NormalizedInput(
            transcript="Cliente: Bom dia...",
            meeting_id="MTG123"
            # Faltando customer_id e meet_date
        )
        
        key = normalized.compute_idempotency_key()
        assert key is None


class TestExtractedMeeting:
    """Testes para o schema ExtractedMeeting."""
    
    def test_extracted_meeting_minimal(self):
        """Testa ExtractedMeeting com campos mínimos."""
        long_summary = "Este é um resumo de teste suficientemente longo para passar na validação de comprimento mínimo de 100 palavras. Ele descreve uma reunião de teste onde vários tópicos foram discutidos, incluindo a abertura de uma nova conta, a solicitação de um cartão de crédito e a discussão sobre possíveis investimentos futuros. A reunião foi produtiva e resultou em vários itens de ação para ambas as partes. O cliente, João Silva, parecia satisfeito com as propostas apresentadas pelo banqueiro. O objetivo deste texto é apenas satisfazer o validador de comprimento do Pydantic para que o teste unitário possa ser executado com sucesso sem falhar nesta etapa crucial."
        extracted = ExtractedMeeting(
            meeting_id="MTG-001",
            customer_id="CUST-001",
            customer_name="João Silva",
            banker_id="BANK-001",
            banker_name="Maria Santos",
            title="Reunião de Teste",
            participants=["João Silva"],
            meet_date=datetime(2025, 1, 15, 14, 30),
            meet_type="Primeira Reunião",
            summary="Resumo da reunião de teste"
            summary=long_summary,
            key_points=["Ponto chave 1", "Ponto chave 2"],
            action_items=["Ação 1", "Ação 2"],
            topics=["Abertura de Conta", "Investimentos"]
        )
        assert extracted.title == "Reunião de Teste"
        assert extracted.participants == ["João Silva"]
        assert extracted.meet_type == "Primeira Reunião"
    
    def test_extracted_meeting_full(self):
        """Testa ExtractedMeeting com todos os campos."""
        meet_date = datetime(2025, 1, 15, 14, 30)
        long_summary = "Este é um resumo de teste suficientemente longo para passar na validação de comprimento mínimo de 100 palavras. Ele descreve uma reunião de teste onde vários tópicos foram discutidos, incluindo a abertura de uma nova conta, a solicitação de um cartão de crédito e a discussão sobre possíveis investimentos futuros. A reunião foi produtiva e resultou em vários itens de ação para ambas as partes. O cliente, João Silva, parecia satisfeito com as propostas apresentadas pelo banqueiro. O objetivo deste texto é apenas satisfazer o validador de comprimento do Pydantic para que o teste unitário possa ser executado com sucesso sem falhar nesta etapa crucial."
        extracted = ExtractedMeeting(
            meeting_id="MTG-002",
            title="Reunião de Abertura de Conta",
            participants=["João Silva", "Maria Santos"],
            customer_id="CUST456",
            customer_name="João Silva",
            banker_id="BKR789",
            banker_name="Maria Santos",
            meet_date=meet_date,
            duration_minutes=45,
            meet_type="Primeira Reunião",
            summary="Cliente interessado em abrir conta corrente e cartão de crédito",
            summary=long_summary,
            key_points=["Abertura de conta", "Cartão de crédito", "Seguro"],
            action_items=["Enviar documentação", "Agendar retorno"]
            action_items=["Enviar documentação", "Agendar retorno"],
            topics=["Conta Corrente", "Cartão de Crédito"]
        )
        assert extracted.duration_minutes == 45
        assert len(extracted.key_points) == 3
        assert len(extracted.action_items) == 2
    
    def test_extracted_meeting_summary_length_validation(self):
        """Testa validação de comprimento do summary."""
        base_data = {
            "meeting_id": "MTG-003",
            "customer_id": "CUST-003",
            "customer_name": "João",
            "banker_id": "BANK-003",
            "banker_name": "Maria",
            "title": "Teste",
            "participants": ["João"],
            "meet_date": datetime(2025, 1, 15, 14, 30),
            "meet_type": "Teste",
            "key_points": [],
            "action_items": [],
            "topics": []
        }

        # Summary muito curto
        with pytest.raises(ValidationError) as exc_info:
            ExtractedMeeting(
                title="Teste",
                participants=["João"],
                meet_date=datetime(2025, 1, 15, 14, 30),
                meet_type="Teste",
                **base_data,
                summary="Muito curto"  # < 100 caracteres
            )
        
        assert "Summary must be between 100 and 200 words" in str(exc_info.value)
        assert "summary deve ter 100-200 palavras" in str(exc_info.value)
        
        # Summary muito longo
        long_summary = "Este é um resumo muito longo que excede o limite de 200 palavras permitidas pelo sistema de validação do Pydantic. " * 10
        with pytest.raises(ValidationError) as exc_info:
            ExtractedMeeting(
                title="Teste",
                participants=["João"],
                meet_date=datetime(2025, 1, 15, 14, 30),
                meet_type="Teste",
                **base_data,
                summary=long_summary
            )
        
        assert "Summary must be between 100 and 200 words" in str(exc_info.value)
        assert "summary deve ter 100-200 palavras" in str(exc_info.value)


class TestAnalyzedMeeting:
    """Testes para o schema AnalyzedMeeting."""
    
    def test_analyzed_meeting_minimal(self):
        """Testa AnalyzedMeeting com campos mínimos."""
        long_summary = "Este é um resumo de teste suficientemente longo para passar na validação de comprimento mínimo de 100 palavras. Ele descreve uma reunião de teste onde vários tópicos foram discutidos, incluindo a abertura de uma nova conta, a solicitação de um cartão de crédito e a discussão sobre possíveis investimentos futuros. A reunião foi produtiva e resultou em vários itens de ação para ambas as partes. O cliente, João Silva, parecia satisfeito com as propostas apresentadas pelo banqueiro. O objetivo deste texto é apenas satisfazer o validador de comprimento do Pydantic para que o teste unitário possa ser executado com sucesso sem falhar nesta etapa crucial."
        analyzed = AnalyzedMeeting(
            meeting_id="MTG-001",
            customer_id="CUST-001",
            customer_name="João Silva",
            banker_id="BANK-001",
            banker_name="Maria Santos",
            meet_type="Primeira Reunião",
            meet_date=datetime(2025, 1, 15, 14, 30),
            sentiment_label="positive",
            sentiment_score=0.85,
            summary="Análise positiva da reunião com cliente satisfeito"
            summary=long_summary,
            key_points=["Ponto chave 1"],
            action_items=["Ação 1"]
        )
        assert analyzed.sentiment_label == "positive"
        assert analyzed.sentiment_score == 0.85
    
    def test_analyzed_meeting_full(self):
        """Testa AnalyzedMeeting com todos os campos."""
        analyzed = AnalyzedMeeting(
            meeting_id="MTG-002",
            customer_id="CUST-002",
            customer_name="João Silva",
            banker_id="BANK-002",
            banker_name="Maria Santos",
            meet_type="Primeira Reunião",
            meet_date=datetime(2025, 1, 15, 14, 30),
            sentiment_label="positive",
            sentiment_score=0.85,
            summary="Análise positiva da reunião com cliente satisfeito e engajado",
            summary="Este é um resumo de teste suficientemente longo para passar na validação de comprimento mínimo de 100 palavras. Ele descreve uma reunião de teste onde vários tópicos foram discutidos, incluindo a abertura de uma nova conta, a solicitação de um cartão de crédito e a discussão sobre possíveis investimentos futuros. A reunião foi produtiva e resultou em vários itens de ação para ambas as partes. O cliente, João Silva, parecia satisfeito com as propostas apresentadas pelo banqueiro. O objetivo deste texto é apenas satisfazer o validador de comprimento do Pydantic para que o teste unitário possa ser executado com sucesso sem falhar nesta etapa crucial.",
            key_points=["Cliente satisfeito", "Produto adequado"],
            action_items=["Fazer follow-up", "Enviar proposta"],
            risks=["Cliente sem comprovante de renda"]
        )
        assert analyzed.sentiment_label == "positive"
        assert len(analyzed.risks) == 1
        assert analyzed.risks[0] == "Cliente sem comprovante de renda"
    
    def test_analyzed_meeting_sentiment_validation(self):
        """Testa validação de consistência entre sentiment_label e sentiment_score."""
        base_data = {
            "meeting_id": "MTG-003",
            "customer_id": "CUST-003",
            "customer_name": "João",
            "banker_id": "BANK-003",
            "banker_name": "Maria",
            "meet_type": "Teste",
            "meet_date": datetime(2025, 1, 15, 14, 30),
            "summary": "Este é um resumo de teste suficientemente longo para passar na validação de comprimento mínimo de 100 palavras. Ele descreve uma reunião de teste onde vários tópicos foram discutidos, incluindo a abertura de uma nova conta, a solicitação de um cartão de crédito e a discussão sobre possíveis investimentos futuros. A reunião foi produtiva e resultou em vários itens de ação para ambas as partes. O cliente, João Silva, parecia satisfeito com as propostas apresentadas pelo banqueiro. O objetivo deste texto é apenas satisfazer o validador de comprimento do Pydantic para que o teste unitário possa ser executado com sucesso sem falhar nesta etapa crucial.",
            "key_points": [],
            "action_items": []
        }

        # Score inconsistente com label
        with pytest.raises(ValidationError) as exc_info:
            AnalyzedMeeting(
                **base_data,
                sentiment_label="positive",
                sentiment_score=0.3,  # Score baixo para "positive"
                summary="Análise da reunião"
            )
        
        assert "Sentiment score inconsistent with label" in str(exc_info.value)
        assert "inconsistent with label 'positive'" in str(exc_info.value)
        
        # Score muito alto para "negative"
        with pytest.raises(ValidationError) as exc_info:
            AnalyzedMeeting(
                **base_data,
                sentiment_label="negative",
                sentiment_score=0.8,  # Score alto para "negative"
                summary="Análise da reunião"
            )
        
        assert "Sentiment score inconsistent with label" in str(exc_info.value)
        assert "inconsistent with label 'negative'" in str(exc_info.value)
    
    def test_analyzed_meeting_score_range_validation(self):
        """Testa validação de range do sentiment_score."""
        base_data = {
            "meeting_id": "MTG-004",
            "customer_id": "CUST-004",
            "customer_name": "João",
            "banker_id": "BANK-004",
            "banker_name": "Maria",
            "meet_type": "Teste",
            "meet_date": datetime(2025, 1, 15, 14, 30),
            "summary": "Este é um resumo de teste suficientemente longo para passar na validação de comprimento mínimo de 100 palavras. Ele descreve uma reunião de teste onde vários tópicos foram discutidos, incluindo a abertura de uma nova conta, a solicitação de um cartão de crédito e a discussão sobre possíveis investimentos futuros. A reunião foi produtiva e resultou em vários itens de ação para ambas as partes. O cliente, João Silva, parecia satisfeito com as propostas apresentadas pelo banqueiro. O objetivo deste texto é apenas satisfazer o validador de comprimento do Pydantic para que o teste unitário possa ser executado com sucesso sem falhar nesta etapa crucial.",
            "key_points": [],
            "action_items": []
        }
        # Score fora do range
        with pytest.raises(ValidationError) as exc_info:
            AnalyzedMeeting(
                **base_data,
                sentiment_label="neutral",
                sentiment_score=1.5,  # > 1.0
                summary="Análise da reunião"
            )
        
        assert "Sentiment score must be between 0.0 and 1.0" in str(exc_info.value)
        assert "less_than_equal" in str(exc_info.value)
    
    def test_analyzed_meeting_valid_combinations(self):
        """Testa combinações válidas de sentiment_label e sentiment_score."""
        base_data = {
            "meeting_id": "MTG-005",
            "customer_id": "CUST-005",
            "customer_name": "João",
            "banker_id": "BANK-005",
            "banker_name": "Maria",
            "meet_type": "Teste",
            "meet_date": datetime(2025, 1, 15, 14, 30),
            "summary": "Este é um resumo de teste suficientemente longo para passar na validação de comprimento mínimo de 100 palavras. Ele descreve uma reunião de teste onde vários tópicos foram discutidos, incluindo a abertura de uma nova conta, a solicitação de um cartão de crédito e a discussão sobre possíveis investimentos futuros. A reunião foi produtiva e resultou em vários itens de ação para ambas as partes. O cliente, João Silva, parecia satisfeito com as propostas apresentadas pelo banqueiro. O objetivo deste texto é apenas satisfazer o validador de comprimento do Pydantic para que o teste unitário possa ser executado com sucesso sem falhar nesta etapa crucial.",
            "key_points": [],
            "action_items": []
        }

        # Positive com score alto
        analyzed = AnalyzedMeeting(
            **base_data,
            sentiment_label="positive",
            sentiment_score=0.85,
            summary="Análise positiva"
        )
        assert analyzed.sentiment_label == "positive"
        
        # Neutral com score médio
        analyzed = AnalyzedMeeting(
            **base_data,
            sentiment_label="neutral",
            sentiment_score=0.5,
            summary="Análise neutra"
        )
        assert analyzed.sentiment_label == "neutral"
        
        # Negative com score baixo
        analyzed = AnalyzedMeeting(
            **base_data,
            sentiment_label="negative",
            sentiment_score=0.2,
            summary="Análise negativa"
        )
        assert analyzed.sentiment_label == "negative"


class TestSchemaIntegration:
    """Testes de integração entre schemas."""
    
    def test_full_flow_transcript_metadata(self):
        """Testa fluxo completo com transcript + metadata."""
        # 1. MeetingRequest com transcript + metadata
        metadata = Metadata(
            meeting_id="MTG123",
            customer_id="CUST456",
            customer_name="João Silva"
        )
        request = MeetingRequest(
            transcript="Cliente: Bom dia, gostaria de abrir uma conta.",
            metadata=metadata
        )
        
        # 2. Converter para NormalizedInput
        normalized = request.to_normalized()
        assert normalized.transcript == "Cliente: Bom dia, gostaria de abrir uma conta."
        assert normalized.meeting_id == "MTG123"
        
        # 3. Simular ExtractedMeeting
        long_summary_ext = "Este é um resumo de teste suficientemente longo para passar na validação de comprimento mínimo de 100 palavras. Ele descreve uma reunião de teste onde vários tópicos foram discutidos, incluindo a abertura de uma nova conta, a solicitação de um cartão de crédito e a discussão sobre possíveis investimentos futuros. A reunião foi produtiva e resultou em vários itens de ação para ambas as partes. O cliente, João Silva, parecia satisfeito com as propostas apresentadas pelo banqueiro. O objetivo deste texto é apenas satisfazer o validador de comprimento do Pydantic para que o teste unitário possa ser executado com sucesso sem falhar nesta etapa crucial."
        extracted = ExtractedMeeting(
            meeting_id="MTG123",
            customer_id="CUST456",
            customer_name="João Silva",
            banker_id="BANK-001",
            banker_name="Maria Santos",
            title="Reunião de Abertura de Conta",
            participants=["João Silva", "Maria Santos"],
            meet_date=datetime(2025, 1, 15, 14, 30),
            meet_type="Primeira Reunião",
            summary="Cliente interessado em abrir conta corrente e cartão de crédito para uso pessoal e profissional"
            summary=long_summary_ext,
            key_points=["Ponto chave 1"],
            action_items=["Ação 1"],
            topics=["Tópico 1"]
        )
        
        # 4. Simular AnalyzedMeeting
        long_summary_anl = "Este é um resumo de análise suficientemente longo para passar na validação de comprimento mínimo de 100 palavras. Ele descreve uma reunião de teste onde vários tópicos foram discutidos, incluindo a abertura de uma nova conta, a solicitação de um cartão de crédito e a discussão sobre possíveis investimentos futuros. A reunião foi produtiva e resultou em vários itens de ação para ambas as partes. O cliente, João Silva, parecia satisfeito com as propostas apresentadas pelo banqueiro. O objetivo deste texto é apenas satisfazer o validador de comprimento do Pydantic para que o teste unitário possa ser executado com sucesso."
        analyzed = AnalyzedMeeting(
            **extracted.model_dump(exclude={"topics"}),
            sentiment_label="positive",
            sentiment_score=0.85,
            summary="Reunião positiva com cliente engajado e interessado nos produtos oferecidos pelo banco"
            summary=long_summary_anl,
            key_points=["Ponto chave 1"],
            action_items=["Ação 1"]
        )
        
        # 5. Verificar que todos os schemas são válidos
        assert extracted.title == "Reunião de Abertura de Conta"
        assert analyzed.sentiment_label == "positive"
    
    def test_full_flow_raw_meeting(self):
        """Testa fluxo completo com raw_meeting."""
        # 1. MeetingRequest com raw_meeting
        meet_date = datetime(2025, 1, 15, 14, 30)
        raw_meeting = RawMeeting(
            meet_id="MTG123",
            customer_id="CUST456",
            customer_name="João Silva",
            banker_id="BKR789",
            banker_name="Maria Santos",
            meet_date=meet_date,
            meet_type="Primeira Reunião",
            meet_transcription="Cliente: Bom dia, gostaria de abrir uma conta."
        )
        request = MeetingRequest(raw_meeting=raw_meeting)
        
        # 2. Converter para NormalizedInput
        normalized = request.to_normalized()
        assert normalized.transcript == "Cliente: Bom dia, gostaria de abrir uma conta."
        assert normalized.meeting_id == "MTG123"
        assert normalized.customer_name == "João Silva"
        assert normalized.banker_name == "Maria Santos"
        
        # 3. Verificar idempotency_key
        key = normalized.compute_idempotency_key()
        assert key is not None
        assert len(key) == 64

