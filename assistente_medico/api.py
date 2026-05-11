from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import uvicorn
import logging
from medical_agent import build_medical_graph, AgentState, get_llm_status

app = FastAPI(title="Assistente Médico API")

# Setup folder de arquivos estáticos da interface web
app.mount("/static", StaticFiles(directory="static"), name="static")

class ChatRequest(BaseModel):
    message: str

# Inicializar o grafo (Modelo) em memória
logger = logging.getLogger("MedicalAssistantAPI")
graph = None

try:
    graph = build_medical_graph()
    logger.info("Grafo de decisões LangGraph carregado com sucesso no Backend Web.")
except Exception as e:
    logger.error(f"Erro ao inicializar o Grafo LangGraph: {e}", exc_info=True)

@app.post("/chat")
async def chat_endpoint(req: ChatRequest):
    """Endpoint que a UI consome para mandar perguntas ao LangGraph."""
    if graph is None:
        return {"error": "O motor de decisão não foi inicializado. Verifique os logs do servidor."}

    try:
        initial_state = AgentState(
            patient_query=req.message,
            patient_id=None, emr_context="", protocol_context="", 
            draft_response="", final_response="", source_attribution=[]
        )
        
        final_output = graph.invoke(initial_state)
        return {"reply": final_output["final_response"]}
    except Exception as e:
        logger.error(f"Erro ao processar mensagem do chat: {e}", exc_info=True)
        return {"error": f"Erro interno ao processar sua solicitação: {str(e)}"}

@app.get("/status")
def status_endpoint():
    """Status do sistema: verifica se o LLM está carregado e se o grafo está pronto."""
    llm_info = get_llm_status()
    return {
        "graph_ready": graph is not None,
        **llm_info
    }

@app.get("/")
def read_root():
    """Servir HTML da tela de Chat."""
    return FileResponse("static/index.html")

if __name__ == "__main__":
    print("Iniciando Servidor Web do Assistente Médico na porta 8000...")
    print("Acesse http://localhost:8000 no seu navegador.")
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True, timeout_keep_alive=600)
