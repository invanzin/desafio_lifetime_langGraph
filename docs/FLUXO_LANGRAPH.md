[1 tool called]

## 🎯 **FLUXO VISUAL COMPLETO - LANGGRAPH + ROUTER**

Vou criar um fluxo detalhado baseado nos documentos e na arquitetura LangGraph:

---

## 📥 **1. REQUISIÇÃO DE ENTRADA**

### **Endpoint Único:**
```http
POST /process
Content-Type: application/json

{
  "transcript": "Cliente: Estou muito satisfeito com os resultados...",
  "intent": "analyze",  // "extract" | "analyze" | null (auto-detect)
  "metadata": {
    "meeting_id": "MTG-001",
    "customer_id": "CUST-001", 
    "customer_name": "TechCorp Ltda",
    "banker_id": "BKR-001",
    "banker_name": "Ana Silva",
    "meet_type": "Segunda Reunião",
    "meet_date": "2025-09-12T11:00:00Z"
  }
}
```

---

## 🔍 **2. VALIDAÇÃO PYDANTIC**

### **Schema de Entrada:**
```python
# app/models/schemas.py
class ProcessRequest(BaseModel):
    transcript: str = Field(..., min_length=10, max_length=50000)
    intent: Optional[Literal["extract", "analyze"]] = None
    metadata: Optional[MeetingMetadata] = None
    
    @validator('transcript')
    def validate_transcript(cls, v):
        if len(v.split()) < 5:
            raise ValueError('Transcrição deve ter pelo menos 5 palavras')
        return v

class MeetingMetadata(BaseModel):
    meeting_id: Optional[str] = None
    customer_id: Optional[str] = None
    customer_name: Optional[str] = None
    banker_id: Optional[str] = None
    banker_name: Optional[str] = None
    meet_type: Optional[str] = None
    meet_date: Optional[datetime] = None
```

**✅ Validações:**
- Transcript: 10-50.000 chars, mínimo 5 palavras
- Intent: "extract", "analyze" ou null
- Metadata: campos opcionais com validação de formato

---

## 🔄 **3. NORMALIZAÇÃO**

### **Função de Normalização:**
```python
# app/utils/normalizer.py
def normalize_request(request: ProcessRequest) -> NormalizedInput:
    """
    Converte ProcessRequest para formato interno padronizado.
    """
    return NormalizedInput(
        transcript=request.transcript,
        meeting_id=request.metadata.meeting_id if request.metadata else None,
        customer_id=request.metadata.customer_id if request.metadata else None,
        customer_name=request.metadata.customer_name if request.metadata else None,
        banker_id=request.metadata.banker_id if request.metadata else None,
        banker_name=request.metadata.banker_name if request.metadata else None,
        meet_type=request.metadata.meet_type if request.metadata else None,
        meet_date=request.metadata.meet_date if request.metadata else None,
        intent=request.intent
    )
```

**✅ Saída:** `NormalizedInput` com todos os campos padronizados

---

## 🔑 **4. GERAÇÃO DE IDEMPOTENCY KEY**

### **Função de Geração:**
```python
# app/utils/idempotency.py
def compute_idempotency_key(normalized: NormalizedInput) -> str:
    """
    Gera chave SHA-256 para idempotência.
    """
    key_data = f"{normalized.meeting_id or ''}{normalized.meet_date or ''}{normalized.customer_id or ''}"
    
    if not key_data.strip():
        return "no-idempotency-key-available"
    
    return hashlib.sha256(key_data.encode()).hexdigest()
```

**✅ Entrada:** `NormalizedInput`
**✅ Saída:** SHA-256 hash (64 chars) ou "no-idempotency-key-available"

---

## 💾 **5. VERIFICAÇÃO DO CACHE**

### **Função de Cache:**
```python
# app/utils/cache.py
async def get_from_cache(idempotency_key: str) -> Optional[dict]:
    """
    Busca resultado no cache Redis ou memória.
    """
    if idempotency_key == "no-idempotency-key-available":
        return None
        
    # Tenta Redis primeiro
    if redis_client:
        try:
            data = await redis_client.get(f"idem:{idempotency_key}")
            if data:
                return json.loads(data)
        except Exception:
            pass
    
    # Fallback para memória
    if idempotency_key in _memory_cache:
        result, timestamp = _memory_cache[idempotency_key]
        if datetime.now() - timestamp < timedelta(hours=CACHE_TTL_HOURS):
            return result
        else:
            del _memory_cache[idempotency_key]
    
    return None
```

**✅ Entrada:** `idempotency_key` (string)
**✅ Saída:** `dict` com resultado ou `None` (cache miss)

---

## 🚀 **6. LANGGRAPH STATE CREATION**

### **Estado Inicial:**
```python
# app/models/state.py
class MeetingState(TypedDict):
    # Input
    transcript: str
    intent: Optional[str]
    metadata: dict
    
    # Processing
    idempotency_key: str
    chunks: List[str]  # Para transcrições longas
    current_chunk: int
    
    # Agent Results
    extracted_data: Optional[dict]
    sentiment_analysis: Optional[dict]
    
    # Final Output
    final_result: Optional[dict]
    request_id: str
    cache_hit: bool

# Criação do estado
initial_state = MeetingState(
    transcript=normalized.transcript,
    intent=normalized.intent,
    metadata=normalized.model_dump(),
    idempotency_key=idempotency_key,
    chunks=[],  # Será preenchido se necessário
    current_chunk=0,
    extracted_data=None,
    sentiment_analysis=None,
    final_result=None,
    request_id=request_id,
    cache_hit=False
)
```

---

## 🔀 **7. SUPERVISOR/ROUTER AGENT**

### **Função do Supervisor:**
```python
# app/agents/supervisor.py
async def supervisor_agent(state: MeetingState) -> MeetingState:
    """
    Router que decide qual agente usar baseado na requisição.
    """
    # 1. Verifica se precisa chunking
    if len(state["transcript"].split()) > MAX_WORDS_PER_CHUNK:
        state["chunks"] = chunk_transcript(state["transcript"])
        state["current_chunk"] = 0
    
    # 2. Decide roteamento
    intent = state["intent"]
    
    if intent == "extract":
        state["next_agent"] = "extractor"
    elif intent == "analyze":
        state["next_agent"] = "analyzer"
    else:
        # Auto-detecção baseada em keywords
        transcript_lower = state["transcript"].lower()
        
        # Heurística simples
        if any(word in transcript_lower for word in ["satisfeito", "feliz", "preocupado", "insatisfeito"]):
            state["next_agent"] = "analyzer"
        elif any(word in transcript_lower for word in ["empréstimo", "investimento", "produto"]):
            state["next_agent"] = "extractor"
        else:
            # LLM-based routing (mais inteligente)
            state["next_agent"] = await llm_route_decision(state)
    
    return state

def route_decision(state: MeetingState) -> str:
    """Função que o LangGraph usa para rotear."""
    return state["next_agent"]

async def llm_route_decision(state: MeetingState) -> str:
    """
    Usa LLM para decidir qual agente usar.
    """
    prompt = f"""
    Analise esta transcrição e decida se precisa de:
    - "extract": extração de dados estruturados (empréstimos, produtos, informações factuais)
    - "analyze": análise de sentimento e insights (satisfação, preocupações, riscos)
    
    Transcrição: {state["transcript"][:500]}...
    
    Responda apenas: extract ou analyze
    """
    
    response = await call_openai_simple(prompt, temperature=0.0)
    return response.strip().lower()
```

**✅ Entrada:** `MeetingState`
**✅ Saída:** `MeetingState` com `next_agent` definido

---

## 🔧 **8. CHUNKING (Para Transcrições Longas)**

### **Função de Chunking:**
```python
# app/utils/chunker.py
def chunk_transcript(transcript: str, max_words: int = 1000) -> List[str]:
    """
    Divide transcrição longa em chunks menores.
    """
    words = transcript.split()
    chunks = []
    
    for i in range(0, len(words), max_words):
        chunk = " ".join(words[i:i + max_words])
        chunks.append(chunk)
    
    return chunks

async def process_chunks(state: MeetingState, agent_func) -> MeetingState:
    """
    Processa transcrição em chunks e agrega resultados.
    """
    if not state["chunks"]:
        # Processamento normal (sem chunking)
        return await agent_func(state)
    
    results = []
    
    for i, chunk in enumerate(state["chunks"]):
        # Atualiza estado com chunk atual
        chunk_state = state.copy()
        chunk_state["transcript"] = chunk
        chunk_state["current_chunk"] = i
        
        # Processa chunk
        result = await agent_func(chunk_state)
        results.append(result)
    
    # Agrega resultados
    state["final_result"] = aggregate_results(results)
    return state

def aggregate_results(results: List[dict]) -> dict:
    """
    Combina resultados de múltiplos chunks.
    """
    # Para Extractor: merge de key_points, action_items
    # Para Analyzer: média dos sentiment_scores, merge de risks
    pass
```

**✅ Entrada:** `transcript` (string longa)
**✅ Saída:** `List[str]` (chunks) ou processamento agregado

---

## 🔍 **9. EXTRACTOR AGENT**

### **Função do Extractor:**
```python
# app/agents/extractor_agent.py
async def extractor_agent(state: MeetingState) -> MeetingState:
    """
    Extrai dados estruturados da transcrição.
    """
    # 1. Prepara prompt
    prompt = EXTRACTION_PROMPT.format(
        transcript=state["transcript"],
        metadata=state["metadata"]
    )
    
    # 2. Chama OpenAI com retry
    response = await call_openai_with_retry(
        prompt=prompt,
        temperature=0.0,  # Determinístico
        request_id=state["request_id"]
    )
    
    # 3. Valida resposta
    try:
        extracted = ExtractedMeeting(**response)
        state["extracted_data"] = extracted.model_dump()
    except ValidationError as e:
        # Repair automático
        response = await repair_json(prompt, response, e)
        extracted = ExtractedMeeting(**response)
        state["extracted_data"] = extracted.model_dump()
    
    # 4. Define resultado final
    state["final_result"] = state["extracted_data"]
    
    return state

EXTRACTION_PROMPT = """
Você é um especialista em análise de reuniões bancárias.
Extraia informações estruturadas da transcrição.

Transcrição: {transcript}
Metadados disponíveis: {metadata}

Retorne JSON com:
- meeting_id, customer_id, customer_name, banker_id, banker_name
- meet_type, meet_date
- summary (100-200 palavras)
- key_points (array de strings)
- action_items (array de strings)  
- topics (array de strings)
- source, idempotency_key
"""
```

**✅ Entrada:** `MeetingState` com transcript
**✅ Saída:** `MeetingState` com `extracted_data` e `final_result`

---

## 🧠 **10. ANALYZER AGENT**

### **Função do Analyzer:**
```python
# app/agents/analyzer_agent.py
async def analyzer_agent(state: MeetingState) -> MeetingState:
    """
    Analisa sentimento e gera insights da transcrição.
    """
    # 1. Prepara prompt
    prompt = ANALYSIS_PROMPT.format(
        transcript=state["transcript"],
        metadata=state["metadata"]
    )
    
    # 2. Chama OpenAI com retry
    response = await call_openai_with_retry(
        prompt=prompt,
        temperature=0.2,  # Levemente criativo para análise
        request_id=state["request_id"]
    )
    
    # 3. Valida resposta
    try:
        analyzed = AnalyzedMeeting(**response)
        state["sentiment_analysis"] = analyzed.model_dump()
    except ValidationError as e:
        # Repair automático
        response = await repair_json(prompt, response, e)
        analyzed = AnalyzedMeeting(**response)
        state["sentiment_analysis"] = analyzed.model_dump()
    
    # 4. Valida consistência sentiment_label ↔ sentiment_score
    validate_sentiment_consistency(analyzed)
    
    # 5. Define resultado final
    state["final_result"] = state["sentiment_analysis"]
    
    return state

ANALYSIS_PROMPT = """
Analise o sentimento e gere insights estratégicos da transcrição.

Transcrição: {transcript}
Metadados disponíveis: {metadata}

Retorne JSON com:
- meeting_id, customer_id, customer_name, banker_id, banker_name
- meet_type, meet_date
- sentiment_label ("positive" | "neutral" | "negative")
- sentiment_score (0.0-1.0, consistente com sentiment_label)
- summary (100-200 palavras)
- key_points (array de strings)
- action_items (array de strings)
- risks (array de strings, opcional)
- source, idempotency_key

IMPORTANTE: sentiment_label deve ser consistente com sentiment_score:
- positive: sentiment_score >= 0.6
- neutral: sentiment_score entre 0.4 e 0.6
- negative: sentiment_score < 0.4
"""

def validate_sentiment_consistency(analyzed: AnalyzedMeeting):
    """
    Valida consistência entre sentiment_label e sentiment_score.
    """
    score = analyzed.sentiment_score
    label = analyzed.sentiment_label
    
    if label == "positive" and score < 0.6:
        raise ValidationError("sentiment_label='positive' requer sentiment_score >= 0.6")
    elif label == "neutral" and not (0.4 <= score <= 0.6):
        raise ValidationError("sentiment_label='neutral' requer sentiment_score entre 0.4 e 0.6")
    elif label == "negative" and score >= 0.4:
        raise ValidationError("sentiment_label='negative' requer sentiment_score < 0.4")
```

**✅ Entrada:** `MeetingState` com transcript
**✅ Saída:** `MeetingState` com `sentiment_analysis` e `final_result`

---

## 💾 **11. SALVAMENTO NO CACHE**

### **Função de Cache:**
```python
# app/utils/cache.py
async def save_to_cache(idempotency_key: str, result: dict) -> None:
    """
    Salva resultado no cache Redis ou memória.
    """
    if idempotency_key == "no-idempotency-key-available":
        return
    
    # Tenta Redis primeiro
    if redis_client:
        try:
            ttl_seconds = CACHE_TTL_HOURS * 3600
            await redis_client.setex(
                f"idem:{idempotency_key}",
                ttl_seconds,
                json.dumps(result)
            )
            logger.info(f"[CACHE SAVE] [REDIS] {idempotency_key[:16]}...")
            return
        except Exception as e:
            logger.warning(f"Redis falhou: {e}")
    
    # Fallback para memória
    _memory_cache[idempotency_key] = (result, datetime.now())
    logger.info(f"[CACHE SAVE] [MEMORY] {idempotency_key[:16]}...")
```

**✅ Entrada:** `idempotency_key` (string), `result` (dict)
**✅ Saída:** `None` (salva no cache)

---

## 📊 **12. MÉTRICAS E LOGS**

### **Função de Métricas:**
```python
# app/utils/metrics.py
async def record_processing_metrics(
    agent_type: str,
    duration: float,
    cache_hit: bool,
    success: bool,
    request_id: str
) -> None:
    """
    Registra métricas de processamento.
    """
    # Métricas Prometheus
    processing_duration_seconds.labels(agent=agent_type).observe(duration)
    
    if cache_hit:
        cache_hits_total.labels(backend="redis").inc()
    else:
        cache_misses_total.labels(backend="redis").inc()
    
    if success:
        logger.info(f"[SUCCESS] [{request_id}] {agent_type} concluído | duration={duration:.2f}s")
    else:
        logger.error(f"[ERROR] [{request_id}] {agent_type} falhou | duration={duration:.2f}s")
```

---

## 📤 **13. RESPOSTA FINAL**

### **Endpoint Response:**
```python
# app/main.py
@app.post("/process")
async def process_meeting(request: ProcessRequest, http_request: Request):
    request_id = str(uuid.uuid4())
    start_time = time.time()
    
    try:
        # 1. Validação Pydantic (automática)
        # 2. Normalização
        normalized = normalize_request(request)
        
        # 3. Idempotency key
        idempotency_key = compute_idempotency_key(normalized)
        
        # 4. Verifica cache
        cached = await get_from_cache(idempotency_key)
        if cached:
            # Cache HIT
            duration = time.time() - start_time
            await record_processing_metrics("cache", duration, True, True, request_id)
            
            return JSONResponse(
                status_code=200,
                content=cached,
                headers={"X-Request-ID": request_id, "X-Cache-Hit": "true"}
            )
        
        # 5. Cria estado LangGraph
        initial_state = MeetingState(
            transcript=normalized.transcript,
            intent=normalized.intent,
            metadata=normalized.model_dump(),
            idempotency_key=idempotency_key,
            chunks=[],
            current_chunk=0,
            extracted_data=None,
            sentiment_analysis=None,
            final_result=None,
            request_id=request_id,
            cache_hit=False
        )
        
        # 6. Executa grafo LangGraph
        result = await meeting_graph.ainvoke(initial_state)
        
        # 7. Salva no cache
        await save_to_cache(idempotency_key, result["final_result"])
        
        # 8. Métricas
        duration = time.time() - start_time
        agent_type = initial_state["next_agent"]
        await record_processing_metrics(agent_type, duration, False, True, request_id)
        
        # 9. Resposta
        return JSONResponse(
            status_code=200,
            content=result["final_result"],
            headers={"X-Request-ID": request_id, "X-Cache-Hit": "false"}
        )
        
    except Exception as e:
        duration = time.time() - start_time
        await record_processing_metrics("error", duration, False, False, request_id)
        
        return JSONResponse(
            status_code=500,
            content={"error": "internal_error", "request_id": request_id}
        )
```

---

## 🎯 **RESUMO DO FLUXO:**

```
1. POST /process → ProcessRequest (Pydantic)
2. normalize_request() → NormalizedInput
3. compute_idempotency_key() → SHA-256 hash
4. get_from_cache() → dict ou None
5. Se cache HIT → retorna imediatamente
6. Se cache MISS → cria MeetingState
7. supervisor_agent() → decide roteamento
8. chunk_transcript() → List[str] (se necessário)
9. extractor_agent() OU analyzer_agent() → processa
10. validate_sentiment_consistency() → valida (se analyzer)
11. save_to_cache() → salva resultado
12. record_processing_metrics() → métricas
13. JSONResponse → retorna resultado final
```

**🎯 Sobre Chunking:** Excelente ideia! Para transcrições >1000 palavras, divide em chunks, processa cada um, e agrega os resultados. Isso resolve limitações de tokens e melhora qualidade da análise.

**Quer que eu implemente alguma parte específica primeiro?** 🚀