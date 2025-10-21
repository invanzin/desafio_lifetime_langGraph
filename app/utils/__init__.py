"""
Utilitários básicos para o projeto V2.
"""

import os
import time
import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)


def get_model_from_env() -> str:
    """Obtém o modelo OpenAI das variáveis de ambiente."""
    return os.getenv("OPENAI_MODEL", "gpt-4o")


def log_retry_attempt(retry_state):
    """Log básico para tentativas de retry."""
    logger.warning(f"Retry attempt {retry_state.attempt_number} failed")


def sanitize_transcript_for_log(transcript: str, max_chars: int = 100) -> str:
    """Sanitiza transcrição para logs (versão simplificada)."""
    if len(transcript) <= max_chars:
        return transcript
    return transcript[:max_chars] + "..."


def prepare_metadata_for_prompt(normalized_input) -> str:
    """Prepara metadados para o prompt (versão simplificada)."""
    metadata_parts = []
    
    if normalized_input.meeting_id:
        metadata_parts.append(f"Meeting ID: {normalized_input.meeting_id}")
    if normalized_input.customer_name:
        metadata_parts.append(f"Customer: {normalized_input.customer_name}")
    if normalized_input.banker_name:
        metadata_parts.append(f"Banker: {normalized_input.banker_name}")
    if normalized_input.meet_type:
        metadata_parts.append(f"Type: {normalized_input.meet_type}")
    if normalized_input.meet_date:
        metadata_parts.append(f"Date: {normalized_input.meet_date}")
    
    return "\n".join(metadata_parts) if metadata_parts else "No metadata provided"


def repair_json(json_str: str) -> str:
    """Repara JSON básico (versão simplificada)."""
    # Versão muito básica - apenas remove caracteres problemáticos
    json_str = json_str.strip()
    if not json_str.startswith('{'):
        # Tenta encontrar o primeiro {
        start = json_str.find('{')
        if start != -1:
            json_str = json_str[start:]
    if not json_str.endswith('}'):
        # Tenta encontrar o último }
        end = json_str.rfind('}')
        if end != -1:
            json_str = json_str[:end + 1]
    return json_str


def extract_and_record_token_usage(response, model: str, request_id: str):
    """Extrai e registra uso de tokens (versão simplificada)."""
    try:
        if hasattr(response, 'usage') and response.usage:
            usage = response.usage
            logger.info(f"[{request_id}] Token usage - Model: {model}, "
                       f"Prompt: {usage.prompt_tokens}, "
                       f"Completion: {usage.completion_tokens}, "
                       f"Total: {usage.total_tokens}")
    except Exception as e:
        logger.warning(f"[{request_id}] Could not extract token usage: {e}")


# Funções de métricas simplificadas (apenas logs por enquanto)
def record_openai_request(model: str, status: str):
    """Registra requisição OpenAI (versão simplificada)."""
    logger.debug(f"OpenAI request - Model: {model}, Status: {status}")


def record_openai_error(error_type: str):
    """Registra erro OpenAI (versão simplificada)."""
    logger.warning(f"OpenAI error - Type: {error_type}")


def record_repair_attempt(status: str):
    """Registra tentativa de reparo (versão simplificada)."""
    logger.info(f"JSON repair attempt - Status: {status}")