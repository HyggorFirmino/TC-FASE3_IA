"""
Script de Preparação de Dados para Fine-Tuning (Mock Funcional)
Este script demonstra um pipeline de preparação de dados médicos para fine-tuning utilizando QLoRA.
Ele implementa:
1. Coleta e amostragem de dados médicos.
2. Anonimização de PHI (Personal Health Information).
3. Formatação no padrão de chat (System, User, Assistant).
4. Configuração base para o treinamento com SFTTrainer.
"""

import json
import torch
from datasets import load_dataset
from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig


def download_and_sample_dataset(dataset_name="qiaoyan/PubMedQA-Apollo", num_samples=20):
    """
    1. Coleta e Amostragem (Fatiamento)
    Faz o download de um dataset médico real e recorta uma pequena fração
    para poupar tempo e recursos computacionais durante o desenvolvimento.
    """
    print(f"🚀 Baixando dataset '{dataset_name}' da Hugging Face...")
    # Carregando a divisão 'train' do dataset
    dataset = load_dataset(dataset_name, split="train")
    
    # Selecionando apenas as primeiras N linhas (fatiamento de arrays / select)
    sampled_dataset = dataset.select(range(num_samples))
    print(f"✅ Amostragem concluída. Total de exemplos selecionados: {len(sampled_dataset)}")
    
    return sampled_dataset


def anonymize_medical_text(text: str, analyzer: AnalyzerEngine, anonymizer: AnonymizerEngine) -> str:
    """
    2. Anonimização (Segurança)
    Detecta e mascara Informações Pessoais de Saúde (PHI) no texto.
    Substitui entidades sensíveis como Nomes por tags, ex: <PERSON>.
    """
    if not isinstance(text, str):
        return str(text)

    # O analisador busca entidades no texto (nome, localização, número de telefone)
    results = analyzer.analyze(
        text=text, 
        entities=["PERSON", "LOCATION", "PHONE_NUMBER"], 
        language='en'
    )
    
    # O anonimizador aplica a substituição com base nos resultados encontrados
    anonymized_result = anonymizer.anonymize(text=text, analyzer_results=results)
    
    return anonymized_result.text


def process_and_format_dataset(dataset, output_file="mock_medical_dataset.jsonl"):
    """
    3. Formatação
    Processa as amostras, aplicando anonimização e formatando na estrutura
    de mensagens de chat (System, User, Assistant). Salva em JSONL.
    """
    print("🛡️ Iniciando a anonimização e formatação dos dados...")
    
    # Instanciando motores do Microsoft Presidio
    analyzer = AnalyzerEngine()
    anonymizer = AnonymizerEngine()
    
    formatted_data = []
    
    for row in dataset:
        # Extrai os campos. 'instruction' e 'output' são comuns em datasets formatados,
        # mas pode variar (ex: 'question' e 'answer').
        question = row.get("instruction", row.get("question", "Descreva os sintomas do paciente."))
        answer = row.get("output", row.get("answer", "Sem resposta médica registrada."))
            
        # Aplica a anonimização de segurança nos textos
        safe_question = anonymize_medical_text(question, analyzer, anonymizer)
        safe_answer = anonymize_medical_text(answer, analyzer, anonymizer)
        
        # Estrutura clássica de fine-tuning para conversas (System, User, Assistant)
        messages = [
            {"role": "system", "content": "Você é um assistente médico virtual útil, seguro e baseado em evidências."},
            {"role": "user", "content": safe_question},
            {"role": "assistant", "content": safe_answer}
        ]
        
        formatted_data.append({"messages": messages})
        
    # Salvando localmente em formato .jsonl
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in formatted_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
            
    print(f"✅ Arquivo gerado com sucesso: {output_file}")
    return output_file


def configure_qlora_training(data_path="mock_medical_dataset.jsonl", model_name="mistralai/Mistral-7B-v0.1"):
    """
    4. Simulação do Fine-Tuning (QLoRA)
    Deixa o pipeline configurado com os hiperparâmetros de quantização e adaptadores LoRA.
    """
    print("⚙️ Configurando o pipeline de fine-tuning QLoRA...")
    
    # a. Configuração BitsAndBytes para quantização em 4-bit
    # Permite carregar modelos enormes consumindo uma fração da memória VRAM original
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16 # ou torch.bfloat16 em GPUs compatíveis
    )
    
    # b. Configuração dos adaptadores LoRA (Low-Rank Adaptation)
    # Treina apenas um pequeno conjunto de matrizes extras em vez do modelo inteiro
    peft_config = LoraConfig(
        r=16, # Rank dimension (expressividade vs performance)
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], # Foco nas camadas de atenção
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    # c. Configurações de Treinamento
    training_args = SFTConfig(
        output_dir="./resultados_finetuning",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=5,
        max_steps=10, # Apenas para demonstração
        save_strategy="epoch"
    )
    
    print(f"✅ Arquitetura de SFTTrainer pronta para uso com o modelo base: {model_name}")
    print("💡 Para iniciar o treinamento real, as instâncias abaixo seriam descomentadas e trainer.train() executado.")
    
    # ======= EXEMPLO DE INSTANCIAÇÃO REAL =======
    # O bloco abaixo demonstra a instanciação final do treinamento.
    # Não será executado para evitar downloads pesados de dezenas de GB durante o mock.
    
    """
    # 1. Carrega os dados formatados
    train_dataset = load_dataset("json", data_files=data_path, split="train")
    
    # 2. Instancia o Tokenizador
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    
    # 3. Carrega o Modelo Base Quantizado
    model = AutoModelForCausalLM.from_pretrained(
        model_name, 
        quantization_config=bnb_config, 
        device_map="auto"
    )
    
    # 4. Inicializa o SFTTrainer
    # Obs: `processing_class` é utilizado em versões atuais do TRL, substituindo o antigo `tokenizer`
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        peft_config=peft_config,
        max_seq_length=512,
        processing_class=tokenizer, 
        args=training_args,
    )
    
    # 5. Inicia o Treinamento
    # trainer.train()
    """


if __name__ == "__main__":
    print("-" * 50)
    print("🤖 Assistente Médico Virtual - Preparação de Dados")
    print("-" * 50)
    
    # Executa a pipeline
    raw_data = download_and_sample_dataset()
    output_path = process_and_format_dataset(raw_data)
    configure_qlora_training(data_path=output_path)
    
    print("-" * 50)
    print("🎯 Pipeline mock finalizada!")
