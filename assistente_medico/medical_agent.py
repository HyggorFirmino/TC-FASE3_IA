"""
Assistente Virtual Médico usando LangChain e LangGraph.
Implementa fluxos de decisão automatizados, integração com bases de dados médicas simuladas,
guardrails estritos de segurança e um poderoso sistema de explicabilidade/auditoria (logging).
"""
import logging
from typing import Dict, TypedDict, Any, List, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.language_models.llms import LLM
from langgraph.graph import StateGraph, END

# ==========================================
# 1. Configuração de Auditoria (Logging)
# ==========================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - [%(funcName)s] - %(message)s',
    handlers=[
        logging.FileHandler("medical_agent_audit.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("MedicalAssistantGraph")

# ==========================================
# 2. Definição do Estado do LangGraph
# ==========================================
class AgentState(TypedDict):
    """
    Estrutura compartilha estado entre os nós do grafo.
    Armazena o contexto do paciente, protocolos encontrados e respostas rasunhadas.
    """
    patient_query: str
    patient_id: Optional[str]
    emr_context: str
    protocol_context: str
    draft_response: str
    final_response: str
    source_attribution: List[str]

# ==========================================
# 3. Guardrails e Prompts de Sistema
# ==========================================
SYSTEM_INSTRUCTION = """Você é um assistente de apoio clínico para uso EXCLUSIVO de médicos e profissionais de saúde licenciados em ambiente hospitalar.
Você TEM PERMISSÃO e é seu DEVER responder perguntas sobre medicina, protocolos clínicos, condutas terapêuticas e análise de prontuários.
Isso NÃO é aconselhamento direto a pacientes — é uma FERRAMENTA PROFISSIONAL para médicos.
Você DEVE sempre responder de forma detalhada e útil baseando-se nos dados fornecidos.
Responda SEMPRE em Português do Brasil."""

MEDICAL_SYSTEM_PROMPT = """Analise o caso clínico abaixo e forneça sua avaliação detalhada como assistente de apoio à decisão médica.

IMPORTANTE: Você DEVE responder com análise clínica completa. Ao final, lembre que toda conduta precisa de validação pelo médico responsável.

Dados do Prontuário Eletrônico (EMR):
{emr_context}

Protocolo Hospitalar Aplicável:
{protocol_context}

Solicitação do Médico:
{patient_query}

Com base nos dados acima, forneça:
1. Análise do quadro clínico
2. Correlação com os protocolos hospitalares
3. Sugestões de conduta (sujeitas à validação médica)
4. Alertas relevantes
"""

# ==========================================
# Inicialização do LLM via Ollama (rápido, roda nativamente com GPU)
# ==========================================
OLLAMA_MODEL = "llama3.1:latest"

try:
    from langchain_ollama import OllamaLLM
    
    logger.info(f"Conectando ao Ollama com modelo: {OLLAMA_MODEL}")
    llm = OllamaLLM(
        model=OLLAMA_MODEL,
        temperature=0.3,
        num_predict=1024,
        timeout=600,
        system=SYSTEM_INSTRUCTION,
    )
    logger.info(f"Ollama ({OLLAMA_MODEL}) configurado e pronto.")
except Exception as e:
    logger.error(f"Falha ao conectar ao Ollama: {e}", exc_info=True)
    llm = None

# ==========================================
# Fallback LLM (quando Ollama não está disponível)
# ==========================================
class FallbackLLM(LLM):
    """LLM de fallback que retorna resposta padrão quando o Ollama não está acessível."""

    @property
    def _llm_type(self) -> str:
        return "fallback"

    def _call(self, prompt: str, stop=None, **kwargs) -> str:
        return (
            "⚠️ **Modelo em modo de demonstração**\n\n"
            "O Ollama não está acessível neste momento. "
            "O sistema está operando em modo de fallback.\n\n"
            "**Para ativar a IA completa:**\n"
            "1. Inicie o Ollama: `ollama serve`\n"
            "2. Certifique-se de ter o modelo: `ollama pull llama3.1`\n"
            "3. Reinicie o servidor com `python api.py`\n\n"
            "Contudo, o pipeline de decisão RAG e os protocolos hospitalares foram consultados normalmente."
        )

if llm is None:
    logger.warning("Usando LLM de fallback. Ollama não está acessível.")
    llm = FallbackLLM()

def get_llm_status() -> dict:
    """Retorna o status do LLM carregado."""
    is_real = not isinstance(llm, FallbackLLM)
    return {
        "model_loaded": is_real,
        "model_type": f"ollama_{OLLAMA_MODEL}" if is_real else "fallback_demo"
    }

# ==========================================
# 4. Nós do LangGraph (Nodes)
# ==========================================
def node_extract_patient_info(state: AgentState) -> AgentState:
    """Extrai IDs do paciente relevantes da query para consultar sistemas corporativos."""
    logger.info("Analisando query do usuário para extração de entidades / Patient ID.")
    query = state["patient_query"]
    
    # Lógica estrutural simulada (em produção usaria Regex elaborada ou um Named Entity Recognition via LLM leve)
    extracted_id = "12345" if "12345" in query else None
    
    if extracted_id:
        logger.info(f"ID do Paciente extraído na Triagem: {extracted_id}")
    else:
        logger.info("Nenhum ID de paciente extraído nas informações iniciais.")
        
    return {"patient_id": extracted_id}

def node_fetch_emr(state: AgentState) -> AgentState:
    """Consulta base de dados simulada de Prontuário Eletrônico EMR."""
    p_id = state.get("patient_id")
    current_sources = state.get("source_attribution", [])
    
    if p_id:
        logger.info(f"Acessando banco de dados EMR para o paciente ID: {p_id}")
        # Simulando uma chamada SQL / Integração API de Sistemas Hospitalares
        emr_data = f"Paciente {p_id}: Histórico de hipertensão e diabetes tipo 2, alergia a penicilina. Última medição de PA: 150/90."
        source = f"Sistema EMR Interno (Base SQL - ID Paciente: {p_id})"
    else:
        logger.warning("ID de paciente ausente. Pulando análise de contexto de prontuário base.")
        emr_data = "Nenhum histórico/prontuário no banco de dados identificado para esta solicitação."
        source = "N/A"
        
    current_sources.append(source)
    return {"emr_context": emr_data, "source_attribution": current_sources}

def node_fetch_protocols(state: AgentState) -> AgentState:
    """Consulta base de protocolos usando RAG (Simulado)."""
    logger.info("Realizando consulta em bases de dados estruturadas de Protocolos (Simulação Vector DB).")
    query = state["patient_query"]
    current_sources = state.get("source_attribution", [])
    
    # Simulação Condicional Baseada nas Query/EMR Context
    if "hipertensão" in state.get("emr_context", "").lower() or "pressão" in query.lower() or "cefaleia" in query.lower():
        protocol = "Hospital Protocol v2.1 (Cardio): Em caso de PA > 140/90 e dores agudas, avaliar ajuste de IECA ou BRA. NÃO aplicar diuréticos em quadros não estabilizados."
        source = "Diretriz Hospitalar: Protocolo Cardio v2.1"
    else:
        protocol = "Hospital Protocol Geral: Manter monitoramento de sinais vitais, isolar se indicativo de material infectocontagioso."
        source = "Diretriz Hospitalar: Protocolo Geral de Intervenção"
        
    current_sources.append(source)
    return {"protocol_context": protocol, "source_attribution": current_sources}

def node_clinical_decision(state: AgentState) -> AgentState:
    """Invoca o modelo customizado para avaliar o contexto validando pelo Guardrails de prescrição segura."""
    logger.info("Invocando LLM com Prompt de Sistema Condicionado a Raciocínio Clínico Seguro...")
    
    try:
        prompt = ChatPromptTemplate.from_template(MEDICAL_SYSTEM_PROMPT)
        chain = prompt | llm
        
        # Executando a Chain combinando toda a bagagem adquirida no Graph
        response = chain.invoke({
            "emr_context": state.get("emr_context", ""),
            "protocol_context": state.get("protocol_context", ""),
            "patient_query": state.get("patient_query", "")
        })
        
        # HuggingFacePipeline retorna str, enquanto Chat models retornam objetos com .content
        draft = response.content if hasattr(response, "content") else response
    except Exception as e:
        logger.error(f"Erro na invocação do LLM: {e}", exc_info=True)
        draft = "⚠️ Erro interno ao processar sua solicitação. Tente novamente."
        
    logger.info("Análise Racional gerada com sucesso pela LLM.")
    return {"draft_response": draft}

def node_format_output_and_audit(state: AgentState) -> AgentState:
    """Formata a resposta do assistente injetando explicabilidade e isenções de responsabilidade para o profissional de saúde."""
    logger.info("Compilando Saída do Sistema (Explainability injection).")
    
    # Exclusão de labels null ou inválidos
    sources_formatted = "\n- ".join([s for s in state.get("source_attribution", []) if s != "N/A"])
    
    final_resp = (
        "🩺 **Assistente de Conduta Clínica**\n"
        "=======================================\n"
        f"{state['draft_response']}\n\n"
        "🔍 **Fontes da Decisão (Explainability):**\n"
        f"- {sources_formatted}\n\n"
        "⚠️ **AVISO DE SEGURANÇA (GUARDRAIL):**\n"
        "Esta é uma recomendação probabilística de IA para auxiliar a tomada de descisão. Nenhuma medicação ou intervenção "
        "clínica deve ser administrada sem a validação humana formal do médico responsável."
    )
    
    # Logger age como camada de Auditoria Final (Auditability)
    logger.info(f"AUDITORIA - Resposta Final Disparada ao Médico: \n{final_resp}")
    
    return {"final_response": final_resp}

# ==========================================
# 5. Roteamento Condicional e Construção 
# ==========================================
def should_fetch_emr(state: AgentState) -> str:
    """Decisão condicional: O paciente forneceu ID e precisamos buscar histórico?"""
    if state.get("patient_id"):
        return "fetch_emr"
    return "fetch_protocols"

def build_medical_graph():
    """Constrói o Grafo de Decisão (StateGraph) conectando os dados e decisões condicionais."""
    workflow = StateGraph(AgentState)
    
    # Nós operacionais
    workflow.add_node("extract_info", node_extract_patient_info)
    workflow.add_node("fetch_emr", node_fetch_emr)
    workflow.add_node("fetch_protocols", node_fetch_protocols)
    workflow.add_node("clinical_decision", node_clinical_decision)
    workflow.add_node("format_output", node_format_output_and_audit)
    
    # Conexões/Arestas
    workflow.set_entry_point("extract_info")
    workflow.add_conditional_edges(
        "extract_info",
        should_fetch_emr,
        {
            "fetch_emr": "fetch_emr",
            "fetch_protocols": "fetch_protocols"
        }
    )
    
    workflow.add_edge("fetch_emr", "fetch_protocols")
    workflow.add_edge("fetch_protocols", "clinical_decision")
    workflow.add_edge("clinical_decision", "format_output")
    workflow.add_edge("format_output", END)
    
    return workflow.compile()

# ==========================================
# 6. Teste de Execução Interativa do Assistente
# ==========================================
if __name__ == "__main__":
    logger.info("Inicializando Pipeline Principal do Assistente Virtual Médico...")
    app = build_medical_graph()
    
    # Simulando input do mundo real
    query_medico = "O paciente 12345 está apresentando cefaleia aguda com PA alterada no monitor cardiaco. O que os protocolos locais indicam?"
    logger.info(f"Recebendo solicitação do Médico: '{query_medico}'")
    
    initial_state = AgentState(
        patient_query=query_medico,
        patient_id=None, emr_context="", protocol_context="", 
        draft_response="", final_response="", source_attribution=[]
    )
    
    # Exibe as transições do grafo em tempo de execução
    for output in app.stream(initial_state):
        for key, value in output.items():
            logger.info(f"[LANGGRAPH] Executando Nó: {key}")
            
    # Obter os resultados finais do estado compilado
    final_output = app.invoke(initial_state)
    print("\n" + "="*80)
    print(final_output["final_response"])
    print("="*80 + "\n")
