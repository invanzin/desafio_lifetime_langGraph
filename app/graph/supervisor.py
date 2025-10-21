"""
Supervisor/Router Node - LangGraph Meeting Processor v2

Este módulo implementa o nó supervisor do LangGraph, responsável por:
1. Roteamento inteligente entre agentes (Extractor, Analyzer)
2. Decisão baseada em intent explícito ou detecção automática
3. Controle de fluxo baseado em dados já processados
4. Gerenciamento de chunking para transcrições longas

ARQUITETURA DO SUPERVISOR:

1. ENTRADA: MeetingProcessorState com normalized_input preenchido
2. DECISÃO: Analisa intent e dados já processados
3. ROTEAMENTO: Direciona para extractor, analyzer, ou chunking
4. CONTROLE: Evita reprocessamento desnecessário

LÓGICA DE ROTEAMENTO:

**Prioridade 1: Intent Explícito**
- Se intent="extract" → vai para extractor (só extração)
- Se intent="analyze" → vai para analyzer (só análise, direto da transcrição)
- Se intent="both" → vai para extractor primeiro, depois analyzer (ambos explicitamente)
- Se intent=None → auto-detecta (extração + análise)

**Prioridade 2: Detecção Automática**
- Se não tem extracted_data → vai para extractor
- Se tem extracted_data mas não tem analyzed_data → vai para analyzer

**Prioridade 3: Chunking**
- Se transcrição > 4000 tokens → vai para chunking primeiro
- Depois processa chunks individualmente

**Prioridade 4: Finalização**
- Se tem todos os dados necessários → finaliza

ESTADOS DE FLUXO:

1. "routing" → Analisando para onde direcionar
2. "chunking" → Dividindo transcrição grande
3. "extracting" → Executando extractor
4. "analyzing" → Executando analyzer
5. "completed" → Processamento finalizado
6. "error" → Erro encontrado

EXEMPLO DE USO:

```python
# Estado inicial
state = {
    "normalized_input": NormalizedInput(transcript="...", intent="analyze"),
    "extracted_data": None,
    "analyzed_data": None,
    "current_step": "routing"
}

# Supervisor decide
next_state = supervisor_node(state)
# Resultado: current_step = "analyzing" (vai direto para analyzer, sem extractor)
```

PRINCÍPIOS DE DESIGN:

- **Simplicidade**: Lógica clara e direta
- **Eficiência**: Evita reprocessamento desnecessário
- **Flexibilidade**: Suporta diferentes cenários de uso
- **Observabilidade**: Logs detalhados de decisões
- **Resiliência**: Tratamento de erros e casos extremos
"""

import logging
from typing import Optional, Literal
from datetime import datetime

from app.models.schemas_common import NormalizedInput
from app.models.schemas_chunk import Chunk, ChunkResult
from app.graph.state import MeetingProcessorState

# Configuração de logging
logger = logging.getLogger(__name__)

# Constantes
MAX_TOKENS_FOR_DIRECT_PROCESSING = 4000  # ~3000 palavras
TOKENS_PER_WORD_ESTIMATE = 1.3  # Estimativa conservadora


def supervisor_node(state: MeetingProcessorState) -> MeetingProcessorState:
    """
    Nó supervisor responsável pelo roteamento inteligente entre agentes.
    
    Este é o "cérebro" do LangGraph que decide qual agente executar próximo
    baseado no estado atual e no intent da requisição.
    
    Args:
        state: Estado atual do LangGraph contendo todos os dados de processamento
        
    Returns:
        MeetingProcessorState: Estado atualizado com próxima ação a ser executada
        
    Lógica de Decisão:
        1. Verifica se há erros críticos → finaliza com erro
        2. Analisa intent explícito → direciona conforme solicitado
        3. Detecta automaticamente o que falta processar
        4. Verifica se precisa de chunking → divide transcrição
        5. Finaliza se todos os dados estão prontos
        
    Logs:
        - [SUPERVISOR] Decision: {decision} | Intent: {intent} | Step: {step}
        - [SUPERVISOR] Routing to: {next_agent} | Reason: {reason}
        - [SUPERVISOR] Chunking required: {chunk_count} chunks for {token_count} tokens
    """
    request_id = state.get("request_id", "unknown")
    logger.info(f"[{request_id}] [SUPERVISOR] Starting routing decision")
    
    try:
        # 1. Verificar se há erros críticos
        if state.get("errors") and len(state["errors"]) > 0:
            logger.error(f"[{request_id}] [SUPERVISOR] Critical errors found: {state['errors']}")
            return {
                **state,
                "current_step": "error",
                "processing_steps": state["processing_steps"] + ["supervisor_error"]
            }
        
        # 2. Obter dados necessários
        normalized_input = state["normalized_input"]
        if not normalized_input:
            error_msg = "normalized_input is required for routing"
            logger.error(f"[{request_id}] [SUPERVISOR] {error_msg}")
            return {
                **state,
                "errors": state["errors"] + [error_msg],
                "current_step": "error",
                "processing_steps": state["processing_steps"] + ["supervisor_error"]
            }
        
        # 3. Extrair informações do input
        intent = getattr(normalized_input, 'intent', None)
        transcript = normalized_input.transcript
        extracted_data = state.get("extracted_data")
        analyzed_data = state.get("analyzed_data")
        
        logger.info(f"[{request_id}] [SUPERVISOR] Decision context - Intent: {intent}, "
                   f"Has extracted: {extracted_data is not None}, "
                   f"Has analyzed: {analyzed_data is not None}")
        
        # 4. Decidir próxima ação
        decision = _make_routing_decision(
            intent=intent,
            transcript=transcript,
            extracted_data=extracted_data,
            analyzed_data=analyzed_data,
            request_id=request_id
        )
        
        # 5. Atualizar estado com decisão
        updated_state = {
            **state,
            "current_step": decision["next_step"],
            "processing_steps": state["processing_steps"] + ["supervisor_routing"]
        }
        
        # 6. Log da decisão
        logger.info(f"[{request_id}] [SUPERVISOR] Decision: {decision['decision']} | "
                   f"Next step: {decision['next_step']} | "
                   f"Reason: {decision['reason']}")
        
        # 7. Adicionar informações específicas baseadas na decisão
        if decision["next_step"] == "chunking":
            chunk_count = decision.get("chunk_count", 0)
            token_count = decision.get("token_count", 0)
            logger.info(f"[{request_id}] [SUPERVISOR] Chunking required: {chunk_count} chunks "
                       f"for {token_count} tokens")
        
        return updated_state
        
    except Exception as e:
        error_msg = f"Supervisor routing error: {str(e)}"
        logger.error(f"[{request_id}] [SUPERVISOR] {error_msg}")
        return {
            **state,
            "errors": state["errors"] + [error_msg],
            "current_step": "error",
            "processing_steps": state["processing_steps"] + ["supervisor_exception"]
        }


def _make_routing_decision(
    intent: Optional[str],
    transcript: str,
    extracted_data: Optional[object],
    analyzed_data: Optional[object],
    request_id: str
) -> dict:
    """
    Toma a decisão de roteamento baseada no estado atual.
    
    Args:
        intent: Intent explícito da requisição ("extract", "analyze", "both", ou None)
        transcript: Texto da transcrição
        extracted_data: Dados já extraídos (se houver)
        analyzed_data: Dados já analisados (se houver)
        request_id: ID da requisição para logs
        
    Returns:
        dict: Decisão contendo next_step, decision, reason e metadados
    """
    
    # 1. Verificar se transcrição precisa de chunking
    # TODO: Implementar chunking quando necessário
    # Por enquanto, processamos transcrições grandes diretamente
    estimated_tokens = _estimate_token_count(transcript)
    needs_chunking = estimated_tokens > MAX_TOKENS_FOR_DIRECT_PROCESSING
    
    if needs_chunking:
        logger.warning(f"[{request_id}] [SUPERVISOR] Large transcript detected "
                      f"({estimated_tokens} tokens), processing directly for now")
        # Continue com processamento normal - chunking será implementado depois
    
    # 2. Roteamento baseado em intent explícito
    if intent == "extract":
        if extracted_data:
            logger.info(f"[{request_id}] [SUPERVISOR] Intent=extract but already extracted, "
                       f"checking if analysis needed")
            if analyzed_data:
                return {
                    "next_step": "completed",
                    "decision": "complete_extract_only",
                    "reason": "Extract completed, analysis not requested"
                }
            else:
                return {
                    "next_step": "completed",
                    "decision": "complete_extract_only",
                    "reason": "Extract completed, analysis not requested by intent"
                }
        else:
            return {
                "next_step": "extracting",
                "decision": "route_to_extractor",
                "reason": "Intent=extract, no extracted data yet"
            }
    
    elif intent == "analyze":
        if analyzed_data:
            return {
                "next_step": "completed",
                "decision": "complete_analyze_only",
                "reason": "Analyze completed as requested"
            }
        else:
            # Intent=analyze: analisar sentimento diretamente da transcrição
            return {
                "next_step": "analyzing",
                "decision": "route_to_analyzer_direct",
                "reason": "Intent=analyze, analyzing sentiment directly from transcript"
            }
    
    elif intent == "both":
        if extracted_data and analyzed_data:
            return {
                "next_step": "completed",
                "decision": "complete_both_explicit",
                "reason": "Both extract and analyze completed as requested"
            }
        elif extracted_data and not analyzed_data:
            return {
                "next_step": "analyzing",
                "decision": "route_to_analyzer_after_extract",
                "reason": "Intent=both, extraction done, need analysis"
            }
        elif not extracted_data and analyzed_data:
            # Caso estranho: tem análise mas não tem extração
            logger.warning(f"[{request_id}] [SUPERVISOR] Inconsistent state: intent=both "
                          f"but has analyzed_data without extracted_data")
            return {
                "next_step": "extracting",
                "decision": "fix_inconsistent_both_state",
                "reason": "Intent=both but inconsistent state, extracting first"
            }
        else:
            # Intent=both: extrair primeiro, depois analisar
            return {
                "next_step": "extracting",
                "decision": "route_to_extractor_for_both",
                "reason": "Intent=both, need extraction first, then analysis"
            }
    
    # 3. Roteamento automático (sem intent explícito)
    if not extracted_data and not analyzed_data:
        return {
            "next_step": "extracting",
            "decision": "auto_extract_first",
            "reason": "No intent specified, auto-detecting: extraction needed first"
        }
    
    elif extracted_data and not analyzed_data:
        return {
            "next_step": "analyzing",
            "decision": "auto_analyze_after_extract",
            "reason": "Auto-detecting: extraction done, analysis needed"
        }
    
    elif extracted_data and analyzed_data:
        return {
            "next_step": "completed",
            "decision": "complete_both",
            "reason": "Both extraction and analysis completed"
        }
    
    # 4. Caso extremo: tem analyzed mas não tem extracted (não deveria acontecer)
    elif analyzed_data and not extracted_data:
        logger.warning(f"[{request_id}] [SUPERVISOR] Inconsistent state: has analyzed_data "
                      f"but no extracted_data")
        return {
            "next_step": "extracting",
            "decision": "fix_inconsistent_state",
            "reason": "Inconsistent state: analysis without extraction, fixing"
        }
    
    # 5. Fallback (não deveria chegar aqui)
    else:
        logger.warning(f"[{request_id}] [SUPERVISOR] Unexpected state in routing decision")
        return {
            "next_step": "completed",
            "decision": "fallback_complete",
            "reason": "Unexpected state, completing processing"
        }


def _estimate_token_count(text: str) -> int:
    """
    Estima o número de tokens em um texto.
    
    Usa estimativa conservadora baseada em palavras e caracteres.
    Para precisão exata, seria necessário usar tiktoken, mas para
    decisões de chunking, esta estimativa é suficiente.
    
    Args:
        text: Texto para estimar tokens
        
    Returns:
        int: Número estimado de tokens
    """
    if not text:
        return 0
    
    # Estimativa conservadora: palavras * 1.3 + caracteres especiais
    words = len(text.split())
    chars = len(text)
    
    # Estimativa baseada em palavras (mais precisa para texto natural)
    word_based = int(words * TOKENS_PER_WORD_ESTIMATE)
    
    # Estimativa baseada em caracteres (fallback)
    char_based = int(chars / 4)  # ~4 caracteres por token
    
    # Usar a maior estimativa (mais conservadora)
    return max(word_based, char_based)


def _estimate_chunk_count(total_tokens: int) -> int:
    """
    Estima quantos chunks serão necessários para uma transcrição.
    
    Args:
        total_tokens: Número total de tokens da transcrição
        
    Returns:
        int: Número estimado de chunks necessários
    """
    if total_tokens <= MAX_TOKENS_FOR_DIRECT_PROCESSING:
        return 1
    
    # Calcular chunks com 20% de sobreposição
    chunk_size = int(MAX_TOKENS_FOR_DIRECT_PROCESSING * 0.8)  # 80% do limite
    chunks = (total_tokens + chunk_size - 1) // chunk_size  # Ceiling division
    
    return max(chunks, 2)  # Mínimo 2 chunks


# ============================================================================
# FUNÇÕES DE CONTROLE DE FLUXO (USADAS PELO LANGGRAPH)
# ============================================================================

def should_extract(state: MeetingProcessorState) -> bool:
    """
    Condição para executar o nó extractor.
    
    Args:
        state: Estado atual do LangGraph
        
    Returns:
        bool: True se deve executar o extractor
    """
    return state["current_step"] == "extracting"


def should_analyze(state: MeetingProcessorState) -> bool:
    """
    Condição para executar o nó analyzer.
    
    Args:
        state: Estado atual do LangGraph
        
    Returns:
        bool: True se deve executar o analyzer
    """
    return state["current_step"] == "analyzing"


def should_chunk(state: MeetingProcessorState) -> bool:
    """
    Condição para executar o chunking da transcrição.
    
    Args:
        state: Estado atual do LangGraph
        
    Returns:
        bool: True se deve executar o chunking
    """
    return state["current_step"] == "chunking"


def should_complete(state: MeetingProcessorState) -> bool:
    """
    Condição para finalizar o processamento.
    
    Args:
        state: Estado atual do LangGraph
        
    Returns:
        bool: True se deve finalizar o processamento
    """
    return state["current_step"] == "completed"


def should_error(state: MeetingProcessorState) -> bool:
    """
    Condição para tratar erro no processamento.
    
    Args:
        state: Estado atual do LangGraph
        
    Returns:
        bool: True se deve tratar erro
    """
    return state["current_step"] == "error"


# ============================================================================
# UTILITÁRIOS DE ROTEAMENTO
# ============================================================================

def get_routing_summary(state: MeetingProcessorState) -> dict:
    """
    Gera um resumo do estado atual para debugging e observabilidade.
    
    Args:
        state: Estado atual do LangGraph
        
    Returns:
        dict: Resumo do estado atual
    """
    normalized_input = state.get("normalized_input")
    
    return {
        "request_id": state.get("request_id", "unknown"),
        "current_step": state.get("current_step", "unknown"),
        "intent": getattr(normalized_input, 'intent', None) if normalized_input else None,
        "has_extracted_data": state.get("extracted_data") is not None,
        "has_analyzed_data": state.get("analyzed_data") is not None,
        "has_chunks": state.get("chunks") is not None,
        "processing_steps": state.get("processing_steps", []),
        "error_count": len(state.get("errors", [])),
        "cache_hit": state.get("cache_hit", False),
        "retry_count": state.get("retry_count", 0)
    }


def validate_routing_state(state: MeetingProcessorState) -> list:
    """
    Valida o estado atual e retorna problemas encontrados.
    
    Args:
        state: Estado atual do LangGraph
        
    Returns:
        list: Lista de problemas encontrados (vazia se tudo OK)
    """
    problems = []
    
    # Verificar campos obrigatórios
    if not state.get("normalized_input"):
        problems.append("Missing normalized_input")
    
    if not state.get("request_id"):
        problems.append("Missing request_id")
    
    if not state.get("current_step"):
        problems.append("Missing current_step")
    
    # Verificar consistência de dados
    extracted_data = state.get("extracted_data")
    analyzed_data = state.get("analyzed_data")
    
    if analyzed_data and not extracted_data:
        problems.append("Inconsistent state: has analyzed_data but no extracted_data")
    
    # Verificar se current_step é válido
    valid_steps = ["routing", "chunking", "extracting", "analyzing", "completed", "error"]
    current_step = state.get("current_step")
    if current_step and current_step not in valid_steps:
        problems.append(f"Invalid current_step: {current_step}")
    
    return problems
