# Assistente Virtual Médico - AI Agent Clínico 🩺

Este projeto fornece a base de código modularizada para um **Assistente Virtual Médico**, projetado para apoiar médicos e profissionais de saúde na tomada de decisões seguras.

O arcabouço técnico é sustentado em frameworks orquestradores como o **LangGraph** (agentic workflows) para processos decisivos condicionados, inferência via **Ollama** (modelos LLaMA rodando localmente com aceleração GPU) e scripts de Data Science focados no Treinamento Adaptativo (via **QLoRA**) de Modelos de Linguagem Foundation Open-Source.

---

## 🏗️ Estrutura do Projeto

| Arquivo/Pasta | Descrição |
|---|---|
| `requirements.txt` | Dependências do projeto (LangGraph, LangChain, Ollama, FastAPI, Transformers, Presidio, etc). |
| `data_prep_finetuning.py` | Pipeline de dados que carrega bases reais (**PubMedQA** e **MedQuAD**), anonimiza PHI via **Microsoft Presidio** e executa fine-tuning com **QLoRA** usando `SFTTrainer` do HuggingFace `trl`. |
| `medical_agent.py` | Agente inteligente orientado a Grafos (**LangGraph**): extrai dados da dúvida → consulta EMR simulado → busca protocolo hospitalar em VectorDB simulado → gera parecer clínico via **Ollama** (`llama3.1`). Inclui `FallbackLLM` para modo demonstração quando o Ollama não está acessível. |
| `api.py` | Servidor web **FastAPI** que expõe o agente como API REST (`/chat`, `/status`) e serve a interface web. |
| `static/` | Interface web de chat (HTML, CSS, JS) com design premium, renderização de Markdown via **marked.js** e indicador de digitação. |
| `medical_agent_audit.log` | Log de auditoria gerado automaticamente com o rastro completo de execução do grafo. |

---

## ⚙️ Principais Funcionalidades

1. **Fine-Tuning com Segurança (LGPD):** Os dados de treinamento (PubMedQA + MedQuAD) passam pelo motor de anonimização **Microsoft Presidio**, que censura identificadores diretos (nomes, datas, locais) antes do treino em rede neural.
2. **Integração Agentic via LangGraph:** A lógica processual avança por nós e arestas (Edges) com **Roteamento Condicional** — se o paciente fornece um ID de prontuário, o agente consulta o EMR antes de prosseguir para os protocolos hospitalares.
3. **Inferência Local com Ollama:** O modelo `llama3.1` roda nativamente via **Ollama** com aceleração GPU, eliminando dependência de APIs externas. Quando o Ollama não está disponível, o sistema opera em modo fallback de demonstração.
4. **Interface Web (Chat):** Frontend em HTML/CSS/JS servido pelo FastAPI, com design moderno (glassmorphism, animações), renderização de Markdown das respostas e indicador de digitação em tempo real.
5. **Guardrails Rigorosos:** System Prompts estritos impedem a emissão de prescrições diretas — toda resposta inclui disclaimer obrigatório indicando que a validação do médico responsável é necessária.
6. **Explicabilidade e Auditoria:** Loggers do Python geram um rastro completo (`medical_agent_audit.log`) auditável para revisões éticas e gerenciais, incluindo atribuição de fontes (EMR, Protocolos) em cada resposta.

---

## 🚀 Como Configurar e Executar

### 1. Preparação do Ambiente
```bash
python -m venv venv
# No Windows PowerShell: .\venv\Scripts\Activate.ps1
# No Linux/Mac: source venv/bin/activate
```

### 2. Instalação das Bibliotecas
```bash
pip install -r requirements.txt

# Para utilizar o módulo de Anonimização da Microsoft (Presidio) em Português:
python -m spacy download pt_core_news_lg
```

### 3. Instalar e Configurar o Ollama
O agente médico utiliza o **Ollama** para inferência local do LLM. Instale e configure:

```bash
# Instalar o Ollama (https://ollama.ai)
# Após instalar, baixe o modelo:
ollama pull llama3.1

# Inicie o servidor (se não estiver rodando automaticamente):
ollama serve
```
> **Obs:** Com o Ollama rodando e o modelo `llama3.1` baixado, o agente conecta automaticamente. Caso o Ollama não esteja acessível, o sistema opera em **modo fallback** (respostas demonstrativas) sem travar.

### 4. Rodando o Pipeline de Fine-Tuning (Data Science)
O script baixa datasets reais (PubMedQA + MedQuAD), anonimiza com Presidio e executa fine-tuning via QLoRA no modelo `TinyLlama` (leve para simulação local):
```bash
python data_prep_finetuning.py
```
> **Obs:** Ter aceleração **CUDA (PyTorch GPU)** encurta significativamente o tempo de pipeline. Recomendado GPU (NVIDIA RTX 30XX/40XX+) ou submeter em notebook com A100.

### 5. Executando o Servidor Web (Interface de Chat)
Inicie a API FastAPI que serve a interface web e o endpoint de chat:
```bash
python api.py
```
Acesse **http://localhost:8000** no navegador para interagir com o assistente via chat.

### 6. Execução Direta do Agente (Terminal)
Para testar o agente diretamente no terminal, sem a interface web:
```bash
python medical_agent.py
```
Você visualizará todo o percurso LangGraph ser exibido no terminal e o arquivo `medical_agent_audit.log` será gerado como prova de operação.

---

## 🔗 Endpoints da API (FastAPI)

| Método | Rota | Descrição |
|---|---|---|
| `GET` | `/` | Serve a interface web de chat |
| `POST` | `/chat` | Envia uma mensagem ao agente e recebe a resposta (`{ "message": "..." }`) |
| `GET` | `/status` | Retorna status do sistema: grafo carregado, modelo LLM ativo e tipo |

---

## 📦 Dependências Principais

| Biblioteca | Função |
|---|---|
| `langchain` / `langgraph` | Orquestração do fluxo agentivo (nós, arestas, roteamento condicional) |
| `langchain-ollama` | Integração com o servidor Ollama para inferência local |
| `fastapi` / `uvicorn` | Servidor web e API REST |
| `transformers` / `peft` / `trl` | Fine-tuning do LLM com QLoRA |
| `presidio-analyzer` / `presidio-anonymizer` | Anonimização de dados sensíveis (PHI) |
| `datasets` | Carregamento dos datasets PubMedQA e MedQuAD |
| `torch` / `bitsandbytes` | Backend de deep learning com quantização 4-bit |
| `spacy` | Suporte NLP para anonimização em Português |


Pasta complementar: https://drive.google.com/drive/folders/10RKbCJBV49XxioiRI4PcKwIv8CipxYDC?usp=drive_link