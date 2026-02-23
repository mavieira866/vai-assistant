"""
PoC: Assistente de Desenvolvimento com LLM para Regras de Negócio em PDF
Versão: 2.0 - Com suporte a múltiplos modelos e correções
"""

import os
import glob
import re
import json
from typing import List, Dict, Tuple
import google.generativeai as genai
from dotenv import load_dotenv
import chromadb
from chromadb.utils import embedding_functions
import sys

# Tentar diferentes bibliotecas de PDF
try:
    import fitz  # PyMuPDF
    PDF_LIB = "pymupdf"
except ImportError:
    try:
        from PyPDF2 import PdfReader
        PDF_LIB = "pypdf2"
    except ImportError:
        PDF_LIB = None
        print("AVISO: Nenhuma biblioteca de PDF encontrada. Instale pymupdf ou pypdf2.")

# Carrega variáveis de ambiente
load_dotenv()

class GeminiModelManager:
    """Gerencia modelos disponíveis do Gemini."""
    
    @staticmethod
    def get_available_models(api_key: str) -> List[Dict]:
        """
        Lista todos os modelos disponíveis na API do Gemini.
        
        Args:
            api_key: Chave da API
            
        Returns:
            Lista de modelos disponíveis
        """
        try:
            genai.configure(api_key=api_key)
            models = genai.list_models()
            
            available_models = []
            for model in models:
                model_info = {
                    'name': model.name,
                    'display_name': model.display_name,
                    'description': model.description,
                    'input_token_limit': model.input_token_limit,
                    'output_token_limit': model.output_token_limit,
                    'supported_generation_methods': model.supported_generation_methods
                }
                available_models.append(model_info)
            
            return available_models
        except Exception as e:
            print(f"Erro ao listar modelos: {e}")
            return []
    
    @staticmethod
    def find_best_model(api_key: str) -> str:
        """
        Encontra o melhor modelo disponível para generateContent.
        
        Returns:
            Nome do modelo recomendado
        """
        models = GeminiModelManager.get_available_models(api_key)
        
        # Prioridade de modelos
        model_priority = [
            'gemini-1.5-flash',
            'gemini-1.5-flash-001',
            'gemini-1.0-pro',
            'gemini-pro',
            'models/gemini-pro'
        ]
        
        # Modelos compatíveis com generateContent
        compatible_models = []
        for model in models:
            if 'generateContent' in model['supported_generation_methods']:
                compatible_models.append(model['name'])
        
        # Escolhe o primeiro modelo disponível na lista de prioridade
        for preferred in model_priority:
            for available in compatible_models:
                if preferred in available.lower():
                    return available
        
        # Se não encontrar, usa o primeiro compatível
        if compatible_models:
            return compatible_models[0]
        
        # Fallback
        return "gemini-pro"

class PDFTextExtractor:
    """Classe para extrair texto de arquivos PDF."""
    
    @staticmethod
    def extract_text_from_pdf(file_path: str) -> str:
        """
        Extrai texto de um arquivo PDF.
        """
        if PDF_LIB == "pymupdf":
            return PDFTextExtractor._extract_with_pymupdf(file_path)
        elif PDF_LIB == "pypdf2":
            return PDFTextExtractor._extract_with_pypdf2(file_path)
        else:
            raise ImportError("Instale pymupdf: pip install pymupdf")
    
    @staticmethod
    def _extract_with_pymupdf(file_path: str) -> str:
        """Extrai texto usando PyMuPDF."""
        text = ""
        try:
            with fitz.open(file_path) as doc:
                for page in doc:
                    text += page.get_text() + "\n"
        except Exception as e:
            print(f"Erro ao extrair texto com PyMuPDF: {e}")
        return text
    
    @staticmethod
    def _extract_with_pypdf2(file_path: str) -> str:
        """Extrai texto usando PyPDF2."""
        text = ""
        try:
            reader = PdfReader(file_path)
            for page in reader.pages:
                text += page.extract_text() + "\n"
        except Exception as e:
            print(f"Erro ao extrair texto com PyPDF2: {e}")
        return text
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Limpa e normaliza o texto extraído do PDF."""
        # Remove múltiplos espaços e quebras de linha
        text = re.sub(r'\s+', ' ', text)
        
        # Remove caracteres especiais problemáticos
        text = re.sub(r'[^\x00-\x7F\u00C0-\u017F]+', ' ', text)
        
        # Corrige problemas comuns de extração de PDF
        text = re.sub(r'(?<=\w)-\s+(?=\w)', '', text)
        text = re.sub(r'\s+([.,;:!?])', r'\1', text)
        
        return text.strip()

class DevLLMAssistantPDF:
    def __init__(self, api_key: str = None, model: str = None):
        """
        Inicializa o assistente com suporte a PDFs.
        
        Args:
            api_key: Chave da API do Google Gemini
            model: Modelo específico (None para auto-detecção)
        """
        if api_key is None:
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("API key não encontrada. Configure GEMINI_API_KEY no .env")
        
        # Configura a API do Gemini
        genai.configure(api_key=api_key)
        
        # Detecta o melhor modelo disponível
        if model is None:
            model = GeminiModelManager.find_best_model(api_key)
            print(f"📊 Modelo selecionado automaticamente: {model}")
        
        self.model_name = model
        self.model = genai.GenerativeModel(model)
        
        # Lista modelos disponíveis
        print("\n🔍 Listando modelos disponíveis...")
        available_models = GeminiModelManager.get_available_models(api_key)
        print(f"📋 Total de modelos: {len(available_models)}")
        
        # Mostra apenas modelos compatíveis com generateContent
        compatible = [m for m in available_models if 'generateContent' in m['supported_generation_methods']]
        print(f"✅ Modelos compatíveis com generateContent: {len(compatible)}")
        for i, model_info in enumerate(compatible[:5]):  # Mostra até 5
            print(f"  {i+1}. {model_info['name']} - {model_info.get('display_name', '')}")
        
        if len(compatible) > 5:
            print(f"  ... e mais {len(compatible) - 5} modelos")
        
        # Inicializa o extrator de PDF
        self.pdf_extractor = PDFTextExtractor()
        
        # Configura ChromaDB
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db_pdf")
        
        # Usa um embedding model gratuito
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        
        # Tenta reusar collection ou criar nova
        try:
            self.collection = self.chroma_client.get_collection(
                name="business_rules", 
                embedding_function=self.embedding_fn
            )
            print("✅ Collection de regras de negócio carregada.")
        except:
            self.collection = self.chroma_client.create_collection(
                name="business_rules",
                embedding_function=self.embedding_fn
            )
            print("🆕 Nova collection de regras de negócio criada.")
    
    def load_pdf_content(self, file_path: str) -> Tuple[str, Dict]:
        """
        Carrega e processa o conteúdo de um arquivo PDF.
        """
        try:
            print(f"📄 Processando: {os.path.basename(file_path)}")
            
            raw_text = self.pdf_extractor.extract_text_from_pdf(file_path)
            
            if not raw_text:
                print(f"⚠️  Nenhum texto extraído de {file_path}")
                return "", {}
            
            clean_text = self.pdf_extractor.clean_text(raw_text)
            
            metadata = {
                "filename": os.path.basename(file_path),
                "filepath": file_path,
                "type": "business_rule",
                "text_length": len(clean_text),
                "pages": self._estimate_pages(clean_text)
            }
            
            # Tenta extrair título
            lines = clean_text.split('\n')
            non_empty_lines = [line.strip() for line in lines if line.strip()]
            if non_empty_lines:
                # Usa primeira linha não vazia como título
                metadata["title"] = non_empty_lines[0][:100]
                
                # Tenta encontrar seção de objetivo
                for line in non_empty_lines[:10]:
                    if 'objetivo' in line.lower() or 'regra' in line.lower():
                        metadata["objective"] = line[:200]
                        break
            
            print(f"  ✅ {len(clean_text)} caracteres extraídos")
            return clean_text, metadata
            
        except Exception as e:
            print(f"❌ Erro ao processar {file_path}: {e}")
            return "", {}
    
    def _estimate_pages(self, text: str) -> int:
        return max(1, len(text) // 3000)
    
    def index_business_rules(self, rules_folder: str, use_chunking: bool = True):
        """
        Indexa todas as regras de negócio anteriores em PDFs.
        """
        print(f"\n📚 Indexando PDFs de {rules_folder}...")
        
        # Limpa collection existente
        try:
            self.chroma_client.delete_collection("business_rules")
        except:
            pass
        
        self.collection = self.chroma_client.create_collection(
            name="business_rules",
            embedding_function=self.embedding_fn
        )
        
        pdf_files = glob.glob(os.path.join(rules_folder, "*.pdf"))
        
        if not pdf_files:
            print(f"❌ Nenhum PDF encontrado em {rules_folder}")
            return
        
        all_documents = []
        all_metadatas = []
        all_ids = []
        doc_counter = 0
        
        for file_path in pdf_files:
            content, metadata = self.load_pdf_content(file_path)
            
            if not content:
                continue
            
            # Para demonstração, limitamos o tamanho do texto
            if len(content) > 10000:
                content = content[:10000] + "... [texto truncado]"
            
            if use_chunking and len(content) > 1500:
                chunks = self._chunk_text(content)
                
                for i, chunk in enumerate(chunks):
                    chunk_metadata = metadata.copy()
                    chunk_metadata["chunk"] = f"{i+1}/{len(chunks)}"
                    chunk_metadata["is_chunk"] = True
                    
                    all_documents.append(chunk)
                    all_metadatas.append(chunk_metadata)
                    all_ids.append(f"doc_{doc_counter}_chunk_{i}")
                
                print(f"  📊 Dividido em {len(chunks)} chunks")
            else:
                metadata["is_chunk"] = False
                metadata["chunk"] = "1/1"
                
                all_documents.append(content)
                all_metadatas.append(metadata)
                all_ids.append(f"doc_{doc_counter}_full")
            
            doc_counter += 1
        
        if all_documents:
            self.collection.add(
                documents=all_documents,
                metadatas=all_metadatas,
                ids=all_ids
            )
            print(f"\n🎉 {len(pdf_files)} PDFs indexados como {len(all_documents)} chunks!")
            print(f"💾 Dados salvos em: ./chroma_db_pdf")
    
    def _chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 100) -> List[str]:
        """Divide texto em chunks menores."""
        if len(text) <= chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            
            if end < len(text):
                for break_char in ['. ', '\n', '; ', '! ', '? ', '\n\n']:
                    break_pos = text.rfind(break_char, start, end)
                    if break_pos != -1 and (break_pos - start) > chunk_size // 2:
                        end = break_pos + len(break_char.rstrip())
                        break
            
            chunks.append(text[start:end].strip())
            start = end - overlap
        
        return chunks
    
    def find_similar_rules(self, query: str, n_results: int = 5) -> List[Dict]:
        """Encontra regras de negócio anteriores similares."""
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results
            )
            
            similar_rules = []
            for i in range(len(results['documents'][0])):
                metadata = results['metadatas'][0][i]
                content = results['documents'][0][i]
                
                similar_rules.append({
                    'content': content,
                    'filename': metadata['filename'],
                    'title': metadata.get('title', metadata['filename']),
                    'similarity': 1 - results['distances'][0][i]
                })
            
            return similar_rules
            
        except Exception as e:
            print(f"❌ Erro na busca: {e}")
            return []
    
    def ask_about_business_rule(self, current_rule_pdf: str, question: str) -> str:
        """
        Faz uma pergunta sobre a regra de negócio atual.
        """
        # Carrega a regra atual
        current_rule, current_metadata = self.load_pdf_content(current_rule_pdf)
        if not current_rule:
            return "❌ Erro: Não foi possível ler a regra de negócio atual."
        
        # Encontra regras similares
        search_query = f"{current_metadata.get('title', '')} {question}"
        similar_rules = self.find_similar_rules(search_query, n_results=3)
        
        # Prepara contexto resumido
        context = "REGRA DE NEGÓCIO ATUAL:\n"
        context += f"Arquivo: {current_metadata.get('filename', 'Desconhecido')}\n"
        if 'title' in current_metadata:
            context += f"Título: {current_metadata['title']}\n"
        
        # Resumo da regra atual (primeiras 500 caracteres)
        context += f"\nConteúdo (resumo):\n{current_rule[:500]}"
        if len(current_rule) > 500:
            context += "...\n"
        
        if similar_rules:
            context += "\n\nREGRAS ANTERIORES RELACIONADAS:\n"
            for i, rule in enumerate(similar_rules, 1):
                context += f"\n--- Regra {i}: {rule['title']} ---\n"
                context += f"Similaridade: {rule['similarity']:.1%}\n"
                context += f"Conteúdo relevante:\n{rule['content'][:300]}...\n"
        
        # Cria prompt otimizado
        prompt = f"""Você é um assistente técnico especializado em análise de regras de negócio.

CONTEXTO:
{context}

PERGUNTA DO DESENVOLVEDOR:
{question}

INSTRUÇÕES:
1. Analise a regra de negócio atual
2. Considere as regras anteriores relacionadas (se houver)
3. Responda de forma prática e técnica
4. Seja específico e direto
5. Use formatação simples (bullet points quando útil)

RESPOSTA:"""
        
        try:
            print(f"🤖 Gerando resposta com {self.model_name}...")
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"❌ Erro ao gerar resposta: {str(e)}"
    
    # def test_basic_questions(self, current_rule_pdf: str):
    #     """Testa perguntas básicas para validar o sistema."""
    #     test_questions = [
    #         "Qual é o objetivo principal desta regra de negócio?",
    #         "Quais são os requisitos técnicos mencionados?",
    #         "Existem regras similares anteriores que podem ajudar?",
    #         "Que tipo de implementação você recomendaria?",
    #         "Há alguma lição aprendida de regras anteriores?"
    #     ]
        
    #     print("\n🧪 TESTANDO PERGUNTAS BÁSICAS:")
    #     print("=" * 60)
        
    #     for question in test_questions:
    #         print(f"\n❓ Pergunta: {question}")
    #         print("-" * 40)
            
    #         answer = self.ask_about_business_rule(current_rule_pdf, question)
            
    #         print(f"💡 Resposta:\n{answer[:500]}...")
    #         print("-" * 40)
    
    def interactive_mode(self, current_rule_pdf: str):
        """
        Modo interativo para fazer perguntas.
        """
        if not os.path.exists(current_rule_pdf):
            print(f"❌ Arquivo não encontrado: {current_rule_pdf}")
            return
        
        print("\n" + "="*60)
        print("🤖 ASSISTENTE DE REGRAS DE NEGÓCIO (PDF)")
        print("="*60)
        
        # Testa algumas perguntas básicas primeiro
        # self.test_basic_questions(current_rule_pdf)
        
        print("\n" + "="*60)
        print("💬 MODO INTERATIVO")
        print("="*60)
        print("Comandos disponíveis:")
        print("  - Faça qualquer pergunta sobre a regra de negócio")
        print("  - 'modelos': Lista modelos disponíveis")
        print("  - 'similar': Busca regras similares")
        print("  - 'resumo': Mostra resumo da regra atual")
        print("  - 'sair': Encerra o programa")
        print("="*60)
        
        while True:
            try:
                question = input("\n❓ Sua pergunta: ").strip()
                
                if question.lower() in ['sair', 'exit', 'quit']:
                    print("👋 Encerrando...")
                    break
                
                if question.lower() == 'modelos':
                    print("\n📋 Modelos carregados:")
                    print(f"  • Modelo atual: {self.model_name}")
                    continue
                
                if question.lower() == 'similar':
                    current_rule, metadata = self.load_pdf_content(current_rule_pdf)
                    if current_rule:
                        similar = self.find_similar_rules(current_rule[:200], n_results=3)
                        if similar:
                            print("\n🔍 Regras similares encontradas:")
                            for rule in similar:
                                print(f"  📄 {rule['filename']} ({rule['similarity']:.1%} similar)")
                                print(f"     {rule['title'][:100]}")
                        else:
                            print("ℹ️  Nenhuma regra similar encontrada.")
                    continue
                
                if question.lower() == 'resumo':
                    current_rule, metadata = self.load_pdf_content(current_rule_pdf)
                    if current_rule:
                        print("\n📋 RESUMO DA REGRA ATUAL:")
                        print(f"Arquivo: {metadata.get('filename')}")
                        if 'title' in metadata:
                            print(f"Título: {metadata['title']}")
                        print(f"Tamanho: {len(current_rule)} caracteres")
                        print("\n📝 Conteúdo (primeiras 10 linhas):")
                        lines = current_rule.split('\n')[:10]
                        for line in lines:
                            if line.strip():
                                print(f"  {line[:100]}")
                    continue
                
                if not question:
                    continue
                
                print("⏳ Processando...")
                answer = self.ask_about_business_rule(current_rule_pdf, question)
                
                print("\n" + "="*60)
                print("💡 RESPOSTA:")
                print("="*60)
                print(answer)
                print("="*60)
                
            except KeyboardInterrupt:
                print("\n\n⚠️  Interrompido pelo usuário.")
                break
            except Exception as e:
                print(f"❌ Erro: {e}")

def create_sample_files():
    """Cria arquivos de exemplo para teste."""
    import tempfile
    import shutil
    
    # Pasta de regras
    rules_folder = "./business_rules"
    os.makedirs(rules_folder, exist_ok=True)
    
    # Conteúdo dos exemplos (simulando PDFs como arquivos txt)
    samples = {
        "regra_frete.txt": """REGRA DE NEGÓCIO: CÁLCULO DE FRETE

OBJETIVO:
Calcular automaticamente o valor do frete para pedidos online.

DETALHES:
- Baseado em CEP de origem e destino
- Considera peso e dimensões
- Três modalidades: Econômica, Padrão, Expressa

IMPLEMENTAÇÃO ANTERIOR:
Usou API ViaCEP e tabela de taxas em banco de dados.""",
        
        "regra_desconto.txt": """REGRA DE NEGÓCIO: DESCONTOS PROGRESSIVOS

OBJETIVO:
Aplicar descontos automáticos baseados no valor total do pedido.

FAIXAS:
- R$ 100-500: 5%
- R$ 501-1000: 10%
- Acima de R$ 1000: 15%

LIÇÕES APRENDIDAS:
Problemas com cálculos de múltiplos itens foram resolvidos com serviço centralizado.""",
        
        "current_task.txt": """REGRA DE NEGÓCIO: SISTEMA DE PONTOS

OBJETIVO:
Implementar programa de fidelidade com pontos por compras.

REGRAS:
1. R$ 1 = 1 ponto
2. Pontos válidos por 12 meses
3. Resgate mínimo: 500 pontos

REQUISITOS TÉCNICOS:
- API para consulta de saldo
- Dashboard administrativo
- Sistema de notificações"""
    }
    
    # Cria arquivos
    for filename, content in samples.items():
        filepath = os.path.join(rules_folder, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"✅ Criado: {filename}")
    
    # Converte para PDF (simulação - na prática seriam PDFs reais)
    print("\n💡 Na implementação real, substitua estes arquivos .txt por PDFs reais.")

def main():
    """Função principal."""
    print("\n" + "="*60)
    print("🚀 POC: ASSISTENTE DE REGRAS DE NEGÓCIO COM LLM")
    print("="*60)
    
    # Verifica API key
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("❌ ERRO: GEMINI_API_KEY não encontrada no arquivo .env")
        print("\n📋 CONFIGURAÇÃO:")
        print("1. Obtenha uma API key em: https://makersuite.google.com/app/apikey")
        print("2. Crie um arquivo .env com:")
        print("   GEMINI_API_KEY=sua_chave_aqui")
        print("\n💡 A versão gratuita tem limite de 60 requisições por minuto.")
        return
    
    # Pasta de regras
    RULES_FOLDER = "./business_rules"
    CURRENT_RULE = "./business_rules/current_task.txt"  # Para teste
    
    # Cria exemplos se necessário
    if not os.path.exists(RULES_FOLDER) or len(os.listdir(RULES_FOLDER)) < 2:
        print("\n📝 Criando arquivos de exemplo...")
        create_sample_files()
    
    try:
        # Inicializa assistente
        print("\n🔧 Inicializando assistente...")
        assistant = DevLLMAssistantPDF(api_key=api_key, model='models/gemini-2.5-flash')
        
        # Indexa regras
        print("\n📚 Indexando documentos...")
        assistant.index_business_rules(RULES_FOLDER, use_chunking=True)
        
        # Modo interativo
        assistant.interactive_mode(CURRENT_RULE)
        
    except Exception as e:
        print(f"\n❌ ERRO CRÍTICO: {e}")
        print("\n🔧 Solução de problemas:")
        print("1. Verifique sua API key")
        print("2. Tente um modelo específico:")
        print("   assistant = DevLLMAssistantPDF(api_key=api_key, model='gemini-pro')")
        print("3. Instale todas as dependências:")
        print("   pip install google-generativeai python-dotenv chromadb sentence-transformers pymupdf")

if __name__ == "__main__":
    main()