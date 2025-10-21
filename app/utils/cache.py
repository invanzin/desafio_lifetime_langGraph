# ============================================================================
# CACHE EM MEMÓRIA PARA IDEMPOTÊNCIA
# ============================================================================

# Cache em memória: {idempotency_key: (result_dict, timestamp)}
_cache: Dict[str, Tuple[dict, datetime]] = {}

# TTL do cache em horas (24h = 1 dia)
CACHE_TTL_HOURS = int(os.getenv("CACHE_TTL_HOURS", "24"))


def get_from_cache(idempotency_key: str) -> Optional[dict]:
    """
    Busca um resultado no cache se ainda válido (dentro do TTL).
    
    Args:
        idempotency_key: Chave de idempotência SHA-256
        
    Returns:
        Dict com resultado se encontrado e válido, None caso contrário
    """
    if idempotency_key in _cache:
        result, timestamp = _cache[idempotency_key]
        
        # Verifica se ainda está dentro do TTL
        if datetime.now() - timestamp < timedelta(hours=CACHE_TTL_HOURS):
            logger.info(
                f"[CACHE HIT] idempotency_key={idempotency_key[:16]}... | "
                f"age={(datetime.now() - timestamp).total_seconds():.1f}s | "
                f"cache_size={len(_cache)}"
            )
            return result
        else:
            # Cache expirado, remove
            del _cache[idempotency_key]
            logger.info(
                f"[CACHE EXPIRED] idempotency_key={idempotency_key[:16]}... | "
                f"age={(datetime.now() - timestamp).total_seconds():.1f}s"
            )
    
    logger.debug(f"[CACHE MISS] idempotency_key={idempotency_key[:16]}...")
    return None


def save_to_cache(idempotency_key: str, result: dict) -> None:
    """
    Salva um resultado no cache com timestamp atual.
    
    Args:
        idempotency_key: Chave de idempotência SHA-256
        result: Dicionário com o resultado a ser cacheado
    """
    _cache[idempotency_key] = (result, datetime.now())
    logger.info(
        f"[CACHE SAVE] idempotency_key={idempotency_key[:16]}... | "
        f"cache_size={len(_cache)} | ttl={CACHE_TTL_HOURS}h"
    )


def clear_cache() -> int:
    """
    Limpa todo o cache e retorna quantos itens foram removidos.
    
    Returns:
        Número de itens removidos do cache
    """
    count = len(_cache)
    _cache.clear()
    logger.info(f"[CACHE CLEARED] removed={count} items")
    return count