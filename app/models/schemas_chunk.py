"""
Schemas para chunking de texto.

Este módulo define as estruturas de dados para representar chunks de texto
e os resultados do processamento desses chunks.
"""

from typing import Dict, Any, Optional


class Chunk:
    """
    Representa um pedaço de uma transcrição grande para processamento paralelo.
    
    Quando uma transcrição excede o limite de tokens recomendado (~4K tokens),
    ela é dividida em chunks menores que podem ser processados independentemente
    pelos agentes Extract e Analyze. Cada chunk mantém informações sobre sua
    posição original no documento e metadados específicos.
    
    Atributos:
        id (str): Identificador único do chunk (ex: "chunk_001", "chunk_002")
        text (str): Texto do chunk extraído da transcrição original
        start_index (int): Posição inicial do chunk no documento original (índice de caractere)
        end_index (int): Posição final do chunk no documento original (índice de caractere)
        token_count (int): Número aproximado de tokens do chunk (para controle de limite)
        metadata (Optional[Dict[str, Any]]): Metadados adicionais do chunk (speaker, topic, etc.)
    
    Exemplo:
        >>> chunk = Chunk(
        ...     id="chunk_001",
        ...     text="Cliente: Bom dia... Banker: Olá, como posso ajudar?",
        ...     start_index=0,
        ...     end_index=45,
        ...     token_count=12,
        ...     metadata={"speaker": "both", "topic": "greeting"}
        ... )
    """
    def __init__(self, id: str, text: str, start_index: int, end_index: int, token_count: int, metadata: Optional[Dict[str, Any]] = None):
        self.id = id
        self.text = text
        self.start_index = start_index
        self.end_index = end_index
        self.token_count = token_count
        self.metadata = metadata if metadata is not None else {}


class ChunkResult:
    """
    Resultado do processamento de um chunk individual pelos agentes.
    
    Armazena os resultados da execução dos agentes Extract e Analyze em um chunk
    específico. Permite rastrear sucessos e falhas por chunk, facilitando o
    debug e permitindo retry granular. Cada chunk pode ter resultados diferentes
    ou falhar independentemente dos outros.
    
    Atributos:
        chunk_id (str): ID do chunk que foi processado (referência ao Chunk.id)
        data (Any): Dados processados (extracted ou analyzed)
        error (Optional[str]): Mensagem de erro se o processamento falhou
                              None se o processamento foi bem-sucedido
    
    Estados possíveis:
        - Sucesso: data preenchido, error=None
        - Falha: error preenchido, data=None
        - Parcial: um campo preenchido, outro None (ex: extract OK, analyze falhou)
    
    Exemplo:
        >>> result = ChunkResult(
        ...     chunk_id="chunk_001",
        ...     data=ExtractedMeeting(...),  # Dados extraídos com sucesso
        ...     error=None                   # Sem erros
        ... )
        
        >>> failed_result = ChunkResult(
        ...     chunk_id="chunk_002",
        ...     data=None,                   # Falhou no processamento
        ...     error="Rate limit exceeded"  # Erro específico
        ... )
    """
    def __init__(self, chunk_id: str, data: Any = None, error: Optional[str] = None):
        self.chunk_id = chunk_id
        self.data = data
        self.error = error