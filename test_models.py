import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("❌ Configure GEMINI_API_KEY no arquivo .env")
    print("💡 Obtenha uma chave em: https://makersuite.google.com/app/apikey")
    exit(1)

genai.configure(api_key=api_key)

print("🔍 Testando conexão e listando modelos...")
print("=" * 60)

try:
    # Teste simples de conexão
    print("✅ API Key configurada")
    
    # Listar modelos
    models = genai.list_models()

    # print(f"\n📊 Total de modelos encontrados: {len(models)}")
    
    print("\n🎯 MODELOS SUPORTADOS PARA generateContent:")
    print("-" * 60)
    
    generate_content_models = []
    
    for model in models:
        if 'generateContent' in model.supported_generation_methods:
            generate_content_models.append(model)
            print(f"\n✅ {model.name}")
            print(f"   Nome para exibição: {model.display_name}")
            print(f"   Descrição: {model.description}")
            print(f"   Tokens de entrada: {model.input_token_limit:,}")
            print(f"   Métodos suportados: {model.supported_generation_methods}")
    
    print(f"\n🎯 Total de modelos com generateContent: {len(generate_content_models)}")
    
    if generate_content_models:
        print("\n💡 RECOMENDAÇÕES:")
        print("=" * 60)
        
        # Priorizar modelos específicos
        priority_order = [
            'gemini-1.5-flash',
            'gemini-1.5-pro',
            'gemini-pro',
            'gemini-1.0-pro'
        ]
        
        for priority in priority_order:
            for model in generate_content_models:
                if priority in model.name.lower():
                    print(f"🚀 Use este modelo: {model.name}")
                    print(f"   Comando: assistant = DevLLMAssistantPDF(model='{model.name}')")
                    break
        
        # Se não encontrar na lista de prioridade, usa o primeiro
        if generate_content_models:
            first_model = generate_content_models[0].name
            print(f"\n🔧 Modelo padrão sugerido: {first_model}")
    
    print("\n📝 MODELOS DISPONÍVEIS (todos):")
    print("-" * 60)
    for model in models[:10]:  # Mostra apenas os 10 primeiros
        print(f"• {model.name} - {model.display_name}")
    
    if len(models) > 10:
        print(f"... e mais {len(models) - 10} modelos")

except Exception as e:
    print(f"❌ Erro: {e}")
    print("\n🔧 Solução de problemas:")
    print("1. Verifique se sua API key é válida")
    print("2. Atualize a biblioteca: pip install --upgrade google-generativeai")
    print("3. Tente criar uma nova API key")