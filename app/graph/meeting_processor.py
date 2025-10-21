"""
Meeting Processor Graph - LangGraph Meeting Processor v2

Este módulo implementa o grafo principal do LangGraph que orquestra todo o fluxo
de processamento de reuniões. O grafo conecta os nós (supervisor, extractor, analyzer)
e define as condições de roteamento entre eles.

ARQUITETURA DO GRAFO:

1. ENTRY POINT: supervisor_node (sempre começa aqui)
2. NÓS: supervisor, extractor, analyzer
3. EDGES CONDICIONAIS: baseados no current_step do state
4. END POINT: completed ou error

FLUXO DO GRAFO:

```
[START] → supervisor_node → [CONDIÇÕES]
                                ↓
                    ┌─────────────────────────┐
                    │ should_extract()?       │
                    │ should_analyze()?       │
                    │ should_complete()?      │
                    │ should_error()?         │
                    └─────────────────────────┘
                                ↓
                    ┌─────────────────────────┐
                    │ extractor_node          │
                    │ analyzer_node           │
                    │ completed               │
                    │ error                   │
                    └─────────────────────────┘
                                ↓
                        [END/RESPONSE]
```

CONDIÇÕES DE ROTEAMENTO:

- should_extract(): current_step == "extracting"
- should_analyze(): current_step == "analyzing"  
- should_complete(): current_step == "completed"
- should_error(): current_step == "error"

ESTADOS FINAIS:

- "completed": Processamento bem-sucedido
- "error": Erro encontrado durante processamento

EXEMPLO DE USO:

```python
from app.graph.meeting_processor import create_meeting_processor_graph

# Criar grafo
graph = create_meeting_processor_graph()

# Estado inicial
initial_state = {
    "normalized_input": NormalizedInput(transcript="...", intent="both"),
    "extracted_data": None,
    "analyzed_data": None,
    "current_step": "routing",
    "processing_steps": [],
    "errors": [],
    "request_id": "req-123",
    "cache_hit": False,
    "retry_count": 0
}

# Executar grafo
final_state = await graph.ainvoke(initial_state)
```

PRINCÍPIOS DE DESIGN:

- **Simplicidade**: Grafo linear com condições claras
- **Robustez**: Tratamento de erros em todos os nós
- **Observabilidade**: Logs detalhados em cada transição
- **Flexibilidade**: Suporta todos os tipos de intent
- **Performance**: Execução eficiente com mínimo overhead
"""

import logging
from typing import Dict, Any
from langgraph.graph import StateGraph, END
from langgraph.graph.state import CompiledGraph

from app.graph.state import MeetingProcessorState
from app.graph.supervisor import (
    supervisor_node,
    should_extract,
    should_analyze,
    should_complete,
    should_error
)
from app.graph.extractor_agent import extractor_node
from app.graph.analyzer_agent import analyzer_node

# Configuração de logging
logger = logging.getLogger(__name__)


def create_meeting_processor_graph() -> CompiledGraph:
    """
    Cria e compila o grafo principal do LangGraph para processamento de reuniões.
    
    Este grafo implementa o fluxo completo de processamento:
    1. Supervisor decide roteamento baseado em intent
    2. Extractor processa dados estruturados (se necessário)
    3. Analyzer processa análise de sentimento (se necessário)
    4. Finalização com resultado completo
    
    Returns:
        CompiledGraph: Grafo compilado pronto para execução
        
    Raises:
        Exception: Se houver erro na criação ou compilação do grafo
        
    Example:
        >>> graph = create_meeting_processor_graph()
        >>> result = await graph.ainvoke(initial_state)
    """
    try:
        logger.info("Creating Meeting Processor Graph...")
        
        # 1. Criar StateGraph
        workflow = StateGraph(MeetingProcessorState)
        
        # 2. Adicionar nós
        workflow.add_node("supervisor", supervisor_node)
        workflow.add_node("extractor", extractor_node)
        workflow.add_node("analyzer", analyzer_node)
        
        # 3. Definir entry point
        workflow.set_entry_point("supervisor")
        
        # 4. Adicionar edges condicionais
        workflow.add_conditional_edges(
            "supervisor",
            _route_from_supervisor,
            {
                "extractor": "extractor",
                "analyzer": "analyzer", 
                "completed": END,
                "error": END
            }
        )
        
        workflow.add_conditional_edges(
            "extractor",
            _route_from_extractor,
            {
                "supervisor": "supervisor",  # Volta para supervisor para decidir próximo passo
                "analyzer": "analyzer",      # Se intent="both", vai direto para analyzer
                "completed": END,            # Se intent="extract", finaliza
                "error": END
            }
        )
        
        workflow.add_conditional_edges(
            "analyzer",
            _route_from_analyzer,
            {
                "completed": END,
                "error": END
            }
        )
        
        # 5. Compilar grafo
        compiled_graph = workflow.compile()
        
        logger.info("Meeting Processor Graph created and compiled successfully")
        return compiled_graph
        
    except Exception as e:
        logger.error(f"Failed to create Meeting Processor Graph: {str(e)}")
        raise


def _route_from_supervisor(state: MeetingProcessorState) -> str:
    """
    Função de roteamento a partir do nó supervisor.
    
    Determina qual nó executar próximo baseado no current_step
    definido pelo supervisor.
    
    Args:
        state: Estado atual do LangGraph
        
    Returns:
        str: Nome do próximo nó a ser executado
        
    Logs:
        - [GRAPH] Routing from supervisor: {current_step} → {next_node}
    """
    request_id = state.get("request_id", "unknown")
    current_step = state.get("current_step", "unknown")
    
    # Mapear current_step para próximo nó
    routing_map = {
        "extracting": "extractor",
        "analyzing": "analyzer",
        "completed": "completed",
        "error": "error"
    }
    
    next_node = routing_map.get(current_step, "error")
    
    logger.info(f"[{request_id}] [GRAPH] Routing from supervisor: {current_step} → {next_node}")
    
    return next_node


def _route_from_extractor(state: MeetingProcessorState) -> str:
    """
    Função de roteamento a partir do nó extractor.
    
    Determina o próximo passo após a extração baseado no intent
    e nos dados já processados.
    
    Args:
        state: Estado atual do LangGraph
        
    Returns:
        str: Nome do próximo nó a ser executado
        
    Logs:
        - [GRAPH] Routing from extractor: intent={intent} → {next_node}
    """
    request_id = state.get("request_id", "unknown")
    normalized_input = state.get("normalized_input")
    intent = getattr(normalized_input, 'intent', None) if normalized_input else None
    errors = state.get("errors", [])
    
    # Se há erros, finalizar com erro
    if errors:
        logger.error(f"[{request_id}] [GRAPH] Errors found after extraction: {errors}")
        return "error"
    
    # Determinar próximo passo baseado no intent
    if intent == "extract":
        # Intent="extract": só extração, finalizar
        logger.info(f"[{request_id}] [GRAPH] Intent=extract, extraction completed → completed")
        return "completed"
    
    elif intent == "both":
        # Intent="both": extração feita, ir para análise
        logger.info(f"[{request_id}] [GRAPH] Intent=both, extraction completed → analyzer")
        return "analyzer"
    
    elif intent is None:
        # Intent=None (auto-detecção): extração feita, ir para análise
        logger.info(f"[{request_id}] [GRAPH] Intent=auto, extraction completed → analyzer")
        return "analyzer"
    
    else:
        # Intent="analyze" não deveria chegar no extractor
        logger.warning(f"[{request_id}] [GRAPH] Unexpected intent={intent} in extractor, going to supervisor")
        return "supervisor"


def _route_from_analyzer(state: MeetingProcessorState) -> str:
    """
    Função de roteamento a partir do nó analyzer.
    
    Após a análise, sempre finaliza o processamento.
    
    Args:
        state: Estado atual do LangGraph
        
    Returns:
        str: Nome do próximo nó a ser executado (sempre "completed")
        
    Logs:
        - [GRAPH] Routing from analyzer: {status} → completed
    """
    request_id = state.get("request_id", "unknown")
    errors = state.get("errors", [])
    
    # Se há erros, finalizar com erro
    if errors:
        logger.error(f"[{request_id}] [GRAPH] Errors found after analysis: {errors}")
        return "error"
    
    # Análise concluída com sucesso
    logger.info(f"[{request_id}] [GRAPH] Analysis completed successfully → completed")
    return "completed"


# ============================================================================
# UTILITÁRIOS PARA DEBUGGING E OBSERVABILIDADE
# ============================================================================

def get_graph_summary() -> Dict[str, Any]:
    """
    Retorna um resumo da estrutura do grafo para debugging.
    
    Returns:
        dict: Resumo da estrutura do grafo
    """
    return {
        "nodes": ["supervisor", "extractor", "analyzer"],
        "entry_point": "supervisor",
        "end_points": ["completed", "error"],
        "routing_conditions": {
            "supervisor": ["extracting", "analyzing", "completed", "error"],
            "extractor": ["supervisor", "analyzer", "completed", "error"],
            "analyzer": ["completed", "error"]
        },
        "supported_intents": ["extract", "analyze", "both", None],
        "flow_examples": {
            "intent=extract": "supervisor → extractor → completed",
            "intent=analyze": "supervisor → analyzer → completed", 
            "intent=both": "supervisor → extractor → analyzer → completed",
            "intent=None": "supervisor → extractor → analyzer → completed"
        }
    }


def validate_graph_state(state: MeetingProcessorState) -> Dict[str, Any]:
    """
    Valida o estado atual do grafo e retorna problemas encontrados.
    
    Args:
        state: Estado atual do LangGraph
        
    Returns:
        dict: Resultado da validação com problemas encontrados
    """
    problems = []
    warnings = []
    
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
    valid_steps = ["routing", "extracting", "analyzing", "completed", "error"]
    current_step = state.get("current_step")
    if current_step and current_step not in valid_steps:
        problems.append(f"Invalid current_step: {current_step}")
    
    # Verificar intent
    normalized_input = state.get("normalized_input")
    if normalized_input:
        intent = getattr(normalized_input, 'intent', None)
        valid_intents = ["extract", "analyze", "both", None]
        if intent not in valid_intents:
            warnings.append(f"Unusual intent value: {intent}")
    
    return {
        "valid": len(problems) == 0,
        "problems": problems,
        "warnings": warnings,
        "current_step": current_step,
        "has_extracted_data": extracted_data is not None,
        "has_analyzed_data": analyzed_data is not None,
        "processing_steps": state.get("processing_steps", []),
        "error_count": len(state.get("errors", []))
    }
