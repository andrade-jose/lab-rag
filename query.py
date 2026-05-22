from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

# 1. Conecta no banco
embeddings = OllamaEmbeddings(model="nomic-embed-text")
db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
retriever = db.as_retriever(search_kwargs={"k": 3})

# 2. Prompt
prompt = ChatPromptTemplate.from_template("""
Você é um assistente que responde perguntas baseado nos trechos abaixo.
Use as informações dos trechos para responder. Seja direto e objetivo.
Se houver informação relevante, use-a mesmo que parcial.

Trechos do documento:
{context}

Pergunta: {question}

Resposta:""")

# 3. Chain
llm = ChatOllama(model="gemma3:1b")

chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
)

# 4. Loop interativo
print("\n💬 RAG ativo! Digite 'sair' para encerrar.\n")

while True:
    pergunta = input("Você: ").strip()
    
    if pergunta.lower() == "sair":
        print("Encerrando...")
        break
    
    if not pergunta:
        continue
    
    resposta = chain.invoke(pergunta)
    print(f"\nAssistente: {resposta.content}\n")