"""
LangGraph State Schema - Meeting Processor v2

Este módulo define o estado compartilhado (state) usado pelo LangGraph para gerenciar
o fluxo de processamento de reuniões. O state funciona como uma "memória compartilhada"
que todos os agentes (nodes) podem ler e escrever durante o processamento de uma requisição.

ARQUITETURA DO STATE:

1. ENTRADA:
   - normalized_input: Dados normalizados da reunião (transcript + metadados opcionais)
     Este é o ponto de entrada principal, contendo todas as informações necessárias
     para processamento. Substitui a necessidade de manter raw_request separado.

2. PROCESSAMENTO DE CHUNKS (para documentos grandes):
   - chunks: Lista de chunks quando o documento precisa ser dividido (>4K tokens)
   - chunk_results: Resultados do processamento de cada chunk individual
   
   Quando uma transcrição é muito grande, ela é dividida em chunks menores para
   processamento eficiente. Cada chunk é processado independentemente e os
   resultados são armazenados aqui.

3. SAÍDAS:
   - extracted_data: Resultado da extração de informações estruturadas
   - analyzed_data: Resultado da análise de sentimento e insights
   
   Estas são as saídas finais dos agentes Extract e Analyze respectivamente.

4. CONTROLE DE FLUXO:
   - current_step: Indica qual etapa do processamento está sendo executada
   - processing_steps: Histórico de todas as etapas já executadas
   - errors: Lista de erros encontrados durante o processamento
   
   Esses campos permitem rastrear o progresso e debuggar problemas no fluxo.

5. METADADOS DE REQUISIÇÃO:
   - request_id: Identificador único para correlação de logs
   - cache_hit: Indica se o resultado veio do cache (idempotência)
   - retry_count: Contador de tentativas de retry

PRINCÍPIOS DE DESIGN:

- Single Source of Truth: Cada informação é armazenada em apenas um lugar
- Simplicidade: Campos mínimos necessários para o fluxo funcionar
- Clareza: Nomes descritivos que indicam claramente o propósito
- Flexibilidade: Suporta tanto processamento simples quanto com chunking
- Observabilidade: Campos suficientes para debugging e monitoramento

FLUXO TÍPICO:

1. Inicialização: normalized_input preenchido, demais campos None/[]
2. Chunking (se necessário): chunks e chunk_results preenchidos
3. Extração: extracted_data preenchido
4. Análise: analyzed_data preenchido
5. Finalização: Todos os campos de saída preenchidos

EXEMPLO DE USO:

```python
# Estado inicial
initial_state = {
    "normalized_input": NormalizedInput(transcript="...", meeting_id="MTG123"),
    "chunks": None,
    "chunk_results": None,
    "extracted_data": None,
    "analyzed_data": None,
    "current_step": "normalizing",
    "processing_steps": [],
    "errors": [],
    "request_id": "req-123",
    "cache_hit": False,
    "retry_count": 0
}

# Após processamento
final_state = {
    "normalized_input": normalized_input,
    "chunks": None,  # Não precisou chunking
    "chunk_results": None,
    "extracted_data": ExtractedMeeting(...),
    "analyzed_data": AnalyzedMeeting(...),
    "current_step": "completed",
    "processing_steps": ["normalizing", "extracting", "analyzing"],
    "errors": [],
    "request_id": "req-123",
    "cache_hit": False,
    "retry_count": 0
}
```

Note:
    Este state foi projetado seguindo as melhores práticas do LangGraph:
    - Evita duplicação de dados (raw_request não é necessário)
    - Mantém simplicidade e clareza
    - Suporta tanto processamento simples quanto complexo
    - Facilita debugging e observabilidade
"""

from typing import TypedDict, Optional, List, Dict, Any
from datetime import datetime

from app.models.schemas_common import NormalizedInput
from app.models.schemas_extract import ExtractedMeeting
from app.models.schemas_analyze import AnalyzedMeeting
from app.models.schemas_chunk import Chunk, ChunkResult





class MeetingProcessorState(TypedDict):
    """
    Estado compartilhado do LangGraph para processamento de reuniões.
    
    Este TypedDict define a estrutura de dados que é passada entre todos os
    agentes (nodes) do LangGraph durante o processamento de uma requisição.
    """
    
    # ENTRADA
    normalized_input: Optional[NormalizedInput]
    
    # PROCESSAMENTO DE CHUNKS
    chunks: Optional[List[Chunk]]
    chunk_results: Optional[List[ChunkResult]]
    
    # SAÍDAS
    extracted_data: Optional[ExtractedMeeting]
    analyzed_data: Optional[AnalyzedMeeting]
    
    # CONTROLE DE FLUXO
    current_step: str
    processing_steps: List[str]
    errors: List[str]
    
    # METADADOS DE REQUISIÇÃO
    request_id: str
    cache_hit: bool
    retry_count: int
